//! Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later.
//! Raw byte-address loads. Adapted from larp-more-better v0.6.1
//! W4-LOAD-VECTORIZE-ALIGN (GPL-3.0-or-later).
//!
//! Only combine demanded consecutive dwords. DXIL raw buffer bounds are
//! per component, so a partial read still returns zero for exactly the
//! out-of-view dwords. A status result, structured offset, gap, changing
//! clamp, or possible wrap invalidates that equivalence.
//!
//! Adapted from larp-more-better v0.6.3, GPL-3.0-or-later.
//! The `LARP_E3_LOAD_VEC_WIDE` rules (i32 runs, the
//! 192-instruction uniform span, shifted and clamped offsets, table spans)
//! use the per-hash span and pressure budget. Even short runs must keep
//! the block peak neutral by default. Only an explicit wide opt-in allows
//! growth, and then only strictly inside the current occupancy tier.

use std::collections::BTreeMap;

use super::opt::pressure::{HALF_REG, block_register_peaks, keeps_occupancy, scalar_peak, widening_peaks};
use super::opt::{Effect, LOADS, WidenTrial};
use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V, for_each_operand, pred, successors};
use crate::emit::shader::{
    ROOT_CBV_SPACE, SHIFT_STRUCTURE, SLOT_SHIFTS, SLOT_STRIDES_COUNT, SLOT_TABLES,
};

const MAX_SPAN: usize = 64;
const UNIFORM_SPAN: usize = 192;
const RAW_LIMIT: u32 = 0x7fff_ffc0;
const TABLE_BYTES: u32 = 1 << 29;

// A span override controls search distance, never the safety checks.
// Older coalescers lack wave uniformity proofs and take only the short span.
pub(super) fn load_span() -> usize {
    crate::emit::by_hash::current_tune()
        .and_then(|tv| tv.load_vec_span)
        .map_or(UNIFORM_SPAN, usize::from)
}

pub(super) fn short_span() -> usize {
    load_span().min(MAX_SPAN)
}

pub(super) fn wide_requested() -> bool {
    crate::emit::e3_load_vec_wide()
}

pub(super) fn widening_fits(before: usize, after: usize, wide: bool) -> bool {
    if after <= before {
        return true;
    }
    // Keep a register of slack at every allocation boundary, including
    // Ada's 40/48/64/80 steps. Count half registers before rounding.
    let limit = before.div_ceil(HALF_REG).max(1).next_multiple_of(8);
    wide && after.div_ceil(HALF_REG) < limit && keeps_occupancy(before, after)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Facts {
    zeros: u32,
    max: u32,
}

impl Facts {
    const UNKNOWN: Self = Self {
        zeros: 0,
        max: u32::MAX,
    };
    const ZERO: Self = Self { zeros: 32, max: 0 };

    fn new(zeros: u32, max: u32) -> Self {
        let zeros = zeros.min(32);
        // Round the upper bound down to the known multiple, including
        // when a multiply/shift may have discarded high bits.
        Self {
            zeros,
            max: max & u32::MAX.checked_shl(zeros).unwrap_or(0),
        }
    }

    fn join(self, rhs: Self) -> Self {
        Self {
            zeros: self.zeros.min(rhs.zeros),
            max: self.max.max(rhs.max),
        }
    }

    fn bin(self, op: Bin, rhs: Self, constant: Option<u32>) -> Self {
        let common = self.zeros.min(rhs.zeros);
        let (a, b) = (self.max, rhs.max);
        match op {
            Bin::Add => Self::new(common, a.saturating_add(b)),
            Bin::Sub => Self::new(common, u32::MAX),
            Bin::And => Self::new(self.zeros.max(rhs.zeros), a.min(b)),
            Bin::Or | Bin::Xor => {
                let or_bound = u32::MAX.checked_shr(a.leading_zeros()).unwrap_or(0)
                    | u32::MAX.checked_shr(b.leading_zeros()).unwrap_or(0);
                Self::new(common, a.saturating_add(b).min(or_bound))
            }
            Bin::Mul => Self::new(self.zeros + rhs.zeros, a.saturating_mul(b)),
            Bin::Shl | Bin::LShr => match constant {
                Some(k) if k < 32 && op == Bin::Shl => {
                    Self::new(self.zeros + k, a.saturating_mul(1 << k))
                }
                Some(k) if k < 32 => Self::new(self.zeros.saturating_sub(k), a >> k),
                _ => Self::UNKNOWN,
            },
            Bin::URem if constant.is_some_and(|k| k > 0) => Self::new(0, a.min(b - 1)),
            Bin::UDiv if constant.is_some_and(|k| k > 0) => Self::new(0, a / b),
            _ => Self::UNKNOWN,
        }
    }
}

#[derive(Clone, Copy)]
enum RawBase {
    Heap,
    RootSrv(u32),
    RootUav,
    Other,
}

#[derive(Clone, Copy, Default)]
enum Uses {
    #[default]
    None,
    One(u32),
    Several,
    Invalid,
}

#[derive(Clone, Copy)]
struct Load {
    id: u32,
    pos: usize,
    delta: u32,
    width: u32,
}

impl Module {
    pub(crate) fn optimize_raw_loads_and_alignment(&mut self, passes: u32) -> bool {
        if !crate::emit::lower::env_switch_on("LARP_LOAD_VEC_ALIGN") {
            return false;
        }
        let mut changed = false;
        if passes & LOADS != 0 && load_span() != 0 {
            changed |= self.join_table_words() != 0;
            changed |= self.fuse_cbuffer_rows(false);
            changed |= self.vectorize_raw_loads();
            if clamped_runs_on() {
                changed |= self.combine_clamped_runs() != 0;
            }
            if wrapping_runs_on() {
                changed |= self.combine_wrapping_runs() != 0;
            }
            if wide_requested() && super::d2::d2_opt() {
                changed |= super::d2::guard_in_heap_shifts(self);
            }
        }
        changed | (self.propagate_raw_alignment() != 0)
    }

    fn raw_op(&self, v: V) -> Option<&Op> {
        let V::Inst(i) = v else { return None };
        Some(&self.insts[i as usize].op)
    }

    fn raw_k(&self, v: V) -> Option<u32> {
        let (32, k) = self.int_k(v)? else { return None };
        Some(k as u32)
    }

    fn raw_field(&self, v: V, field: usize) -> Option<V> {
        let V::Const(c) = v else { return None };
        let Const::Aggregate(fields) = &self.consts[c as usize].1 else {
            return None;
        };
        Some(V::Const(*fields.get(field)?))
    }

    // Only plain RawBuffer SRVs/UAVs. Structured, coherent and ordered views
    // have different addressing or ordering requirements.
    fn raw_base(&self, handle: V) -> Option<RawBase> {
        let Op::Call(f, args) = self.raw_op(handle)? else {
            return None;
        };
        let &[_, source, props] = args.as_slice() else {
            return None;
        };
        if self.funcs[*f as usize].name != "dx.op.annotateHandle"
            || !matches!(self.raw_k(self.raw_field(props, 0)?), Some(11 | 0x100b))
        {
            return None;
        }
        let Some(Op::Call(f, args)) = self.raw_op(source) else {
            return Some(RawBase::Other);
        };
        match (self.funcs[*f as usize].name.as_str(), args.as_slice()) {
            ("dx.op.createHandleFromHeap", [_, _, sampler, _])
                if self.int_k(*sampler) == Some((1, 0)) =>
            {
                Some(RawBase::Heap)
            }
            ("dx.op.createHandleFromBinding", [_, bind, index, _]) => {
                let slot = self.raw_k(self.raw_field(*bind, 0)?)?;
                if self.raw_k(self.raw_field(*bind, 1)?) != Some(slot)
                    || self.raw_k(*index) != Some(slot)
                    || self.raw_k(self.raw_field(*bind, 2)?) != Some(ROOT_CBV_SPACE)
                {
                    return Some(RawBase::Other);
                }
                match self.int_k(self.raw_field(*bind, 3)?) {
                    Some((8, 0)) => Some(RawBase::RootSrv(slot)),
                    Some((8, 1)) => Some(RawBase::RootUav),
                    _ => None,
                }
            }
            _ => Some(RawBase::Other),
        }
    }

    fn raw_undef(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef))
    }

    pub(super) fn is_shift_word(&self, id: u32) -> bool {
        self.raw_scalar(id).is_some_and(|(_, h, _)| {
            matches!(self.raw_base(h), Some(RawBase::RootSrv(slot)) if slot == u32::from(SLOT_SHIFTS))
        })
    }

    fn raw_shift_word(&self, v: V, facts: &[Facts]) -> bool {
        let Some(&Op::Extract(load, lane @ 0..=3)) = self.raw_op(v) else {
            return false;
        };
        let Some(Op::Call(f, args)) = self.raw_op(load) else {
            return false;
        };
        let &[_, h, addr, unused, mask, _] = args.as_slice() else {
            return false;
        };
        // A root SRV has no hardware bounds check. Only use the host's
        // value range for an aligned dword inside the shift table.
        let offset = self.raw_facts(facts, addr);
        if offset.zeros < 2 || offset.max > 4 * (SLOT_STRIDES_COUNT - lane - 1) {
            return false;
        }
        matches!(
            self.funcs[*f as usize].name.as_str(),
            "dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32"
        ) && self.raw_undef(unused)
            && self
                .int_k(mask)
                .is_some_and(|(bits, m)| bits == 8 && m & (1 << lane) != 0)
            && matches!(self.raw_base(h), Some(RawBase::RootSrv(r)) if r == u32::from(SLOT_SHIFTS))
    }

    fn raw_facts(&self, facts: &[Facts], v: V) -> Facts {
        if let V::Inst(i) = v {
            facts[i as usize]
        } else if let Some(k) = self.raw_k(v) {
            Facts::new(k.trailing_zeros(), k)
        } else {
            Facts::UNKNOWN
        }
    }

    fn raw_transfer(&self, id: u32, facts: &[Facts], reached: &[bool]) -> Facts {
        let get = |v| self.raw_facts(facts, v);
        match &self.insts[id as usize].op {
            Op::Phi(inc) => inc
                .iter()
                .filter(|(_, b)| reached[*b])
                .map(|&(v, _)| get(v))
                .reduce(Facts::join)
                .unwrap_or(Facts::UNKNOWN),
            Op::Select(_, a, b) => get(*a).join(get(*b)),
            Op::Bin(Bin::AShr, a, b) => match self.raw_k(*b) {
                Some(k) if k < 32 && get(*a).max <= i32::MAX as u32 => {
                    let af = get(*a);
                    Facts::new(af.zeros.saturating_sub(k), af.max >> k)
                }
                _ => Facts::UNKNOWN,
            },
            Op::Bin(op, a, b) => get(*a).bin(*op, get(*b), self.raw_k(*b)),
            Op::Cast(Cast::ZExt, v) => match self.types[self.type_of(*v).0 as usize] {
                TypeDef::Int(n) if n < 32 => Facts::new(0, (1 << n) - 1),
                _ => Facts::UNKNOWN,
            },
            // t253 also carries a ray-tracing sentinel. Never infer extra
            // alignment from a runtime view bias.
            Op::Extract(..) if self.raw_shift_word(V::Inst(id), facts) => {
                Facts::new(0, SHIFT_STRUCTURE.max(12))
            }
            Op::Cast(Cast::Bitcast, v) if self.raw_shift_word(*v, facts) => {
                Facts::new(0, SHIFT_STRUCTURE.max(12))
            }
            Op::Call(f, args) => match (self.funcs[*f as usize].name.as_str(), args.as_slice()) {
                ("dx.op.binary.i32", [code, a, b]) => {
                    let (a, b) = (get(*a), get(*b));
                    match self.raw_k(*code) {
                        Some(39) => a.join(b),                                          // UMax
                        Some(40) => Facts::new(a.zeros.min(b.zeros), a.max.min(b.max)), // UMin
                        _ => Facts::UNKNOWN,
                    }
                }
                ("dx.op.tertiary.i32", [code, a, b, c])
                    if matches!(self.raw_k(*code), Some(48 | 49)) =>
                {
                    get(*a)
                        .bin(Bin::Mul, get(*b), None)
                        .bin(Bin::Add, get(*c), None)
                }
                ("dx.op.tertiary.i32", [code, w, off, x]) if self.raw_k(*code) == Some(52) => {
                    let Some(w) = self.raw_k(*w).map(|w| w & 31) else {
                        return Facts::UNKNOWN;
                    };
                    if w == 0 {
                        return Facts::ZERO;
                    }
                    let field_max = (1u32 << w) - 1;
                    if let Some(off) = self.raw_k(*off).map(|o| o & 31) {
                        let eff = w.min(32 - off);
                        let taken = (1u32 << eff) - 1;
                        let xf = get(*x);
                        let zeros = xf.zeros.saturating_sub(off);
                        if zeros >= eff {
                            Facts::ZERO
                        } else {
                            let shifted = xf.max >> off;
                            let max = if shifted <= taken { shifted } else { taken };
                            Facts::new(zeros, max)
                        }
                    } else {
                        Facts::new(0, field_max)
                    }
                }
                ("dx.op.unaryBits.i32", [code, _]) if self.raw_k(*code) == Some(31) => {
                    Facts::new(0, 32)
                }
                ("dx.op.legacyF32ToF16", [code, _]) if self.raw_k(*code) == Some(130) => {
                    Facts::new(0, 0xFFFF)
                }
                ("dx.op.threadIdInGroup.i32" | "dx.op.flattenedThreadIdInGroup.i32", _) => {
                    Facts::new(0, 1023)
                }
                ("dx.op.waveGetLaneIndex", _) => Facts::new(0, 127),
                ("dx.op.waveGetLaneCount", _) => Facts::new(0, 128),
                _ => Facts::UNKNOWN,
            },
            _ => Facts::UNKNOWN,
        }
    }

    // Optimistic fixed point for loop phis. Widen growing ranges after
    // eight sweeps. No optimistic fact may escape an unfinished analysis.
    fn raw_analysis(&self, reached: &[bool]) -> Vec<Facts> {
        let mut facts = vec![Facts::UNKNOWN; self.insts.len()];
        let mut ids = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in block.phis.iter().chain(&block.body) {
                if Some(self.insts[id as usize].ty) == self.ty_i32 {
                    facts[id as usize] = Facts::ZERO;
                    ids.push(id);
                }
            }
        }
        for pass in 0..34 {
            let mut changed = false;
            for &id in &ids {
                let next = self.raw_transfer(id, &facts, reached);
                let old = &mut facts[id as usize];
                let mut joined = old.join(next);
                if pass >= 8 && joined.max > old.max {
                    joined.max = u32::MAX;
                }
                if joined != *old {
                    *old = joined;
                    changed = true;
                }
            }
            if !changed {
                return facts;
            }
        }
        facts.fill(Facts::UNKNOWN);
        facts
    }

    /// raw_window and root UAV binding round down to 16 bytes. The system
    /// SRVs are whole host buffers. Keep title SRVs at their original alignment.
    pub(crate) fn propagate_raw_alignment(&mut self) -> usize {
        let reached = self.reached();
        let mut facts = None;
        let mut upgrades = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &block.body {
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                let at = match (self.funcs[*f as usize].name.as_str(), args.len()) {
                    ("dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32", 6)
                        if self.raw_k(args[0]) == Some(139) =>
                    {
                        5
                    }
                    ("dx.op.rawBufferStore.f32" | "dx.op.rawBufferStore.i32", 10)
                        if self.raw_k(args[0]) == Some(140) =>
                    {
                        9
                    }
                    _ => continue,
                };
                let cap = match self.int_k(args[at - 1]) {
                    Some((8, 3)) => 3,
                    Some((8, 7 | 15)) => 4,
                    _ => continue,
                };
                if !self.raw_undef(args[3]) {
                    continue;
                }
                match self.raw_base(args[1]) {
                    Some(RawBase::Heap | RawBase::RootUav) => {}
                    Some(RawBase::RootSrv(r)) if (u32::from(SLOT_TABLES)..=255).contains(&r) => {}
                    _ => continue,
                }
                let facts = facts.get_or_insert_with(|| self.raw_analysis(&reached));
                let align = 1 << self.raw_facts(facts, args[2]).zeros.min(cap);
                if self
                    .raw_k(args[at])
                    .is_some_and(|old| old >= 4 && old < align)
                {
                    upgrades.push((id, at, align));
                }
            }
        }
        for &(id, at, align) in &upgrades {
            let value = self.i32(align);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[at] = value;
            }
        }
        upgrades.len()
    }

    // A status extraction observes the entire operation. Even a single such
    // use (or passing the aggregate through a phi) rules out changing its mask.
    fn raw_uses(&self) -> Vec<Uses> {
        let mut uses = vec![Uses::None; self.insts.len()];
        for md in &self.mds {
            if let super::MdDef::Value(_, V::Inst(id)) = *md {
                uses[id as usize] = Uses::Invalid;
            }
        }
        for block in &self.blocks {
            for &id in block.phis.iter().chain(&block.body) {
                match &self.insts[id as usize].op {
                    Op::Extract(V::Inst(src), 0) => {
                        let slot = &mut uses[*src as usize];
                        *slot = match slot {
                            Uses::None => Uses::One(id),
                            Uses::Invalid => Uses::Invalid,
                            _ => Uses::Several,
                        };
                    }
                    op => for_each_operand(op, |v| {
                        if let V::Inst(i) = v {
                            uses[i as usize] = Uses::Invalid;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(i), ..)) = block.term {
                uses[i as usize] = Uses::Invalid;
            }
        }
        uses
    }

    fn raw_scalar(&self, id: u32) -> Option<(u32, V, V)> {
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        let &[code, h, addr, unused, mask, align] = args.as_slice() else {
            return None;
        };
        if !matches!(
            self.funcs[*f as usize].name.as_str(),
            "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32"
        ) || self.raw_k(code) != Some(139)
            || !self.raw_undef(unused)
            || self.int_k(mask) != Some((8, 1))
            || self.raw_k(align) != Some(4)
        {
            return None;
        }
        Some((*f, h, addr))
    }

    fn raw_binary(&self, v: V, opcode: u32) -> Option<(V, V)> {
        let Op::Call(f, args) = self.raw_op(v)? else {
            return None;
        };
        let &[code, a, b] = args.as_slice() else {
            return None;
        };
        (self.funcs[*f as usize].name == "dx.op.binary.i32" && self.raw_k(code) == Some(opcode))
            .then_some((a, b))
    }

    fn raw_const_side(&self, a: V, b: V) -> Option<(V, u32)> {
        self.raw_k(b)
            .map(|k| (a, k))
            .or_else(|| self.raw_k(a).map(|k| (b, k)))
    }

    // Tequila lowers shifted(off, s) to UMax(off, off+s). Only substitute
    // the sum if it cannot overflow. Likewise only peel an inactive UMin.
    fn raw_unbounded(&self, v: V, facts: &[Facts]) -> V {
        let max = |x| self.raw_facts(facts, x).max;
        if let Some((a, b)) = self.raw_binary(v, 40) {
            for (inner, limit) in [(a, b), (b, a)] {
                // Bindless views also use min(offset, RAW_LIMIT - bias)
                // before adding the bias. Require a lower bound on that
                // particular clamp, even for the last dword of the run.
                let floor = match self.raw_op(limit) {
                    Some(&Op::Bin(Bin::Sub, top, bias)) => {
                        self.raw_k(top).and_then(|k| k.checked_sub(max(bias)))
                    }
                    _ => self.raw_k(limit),
                };
                if floor.is_some_and(|k| max(inner) <= k) {
                    return inner;
                }
            }
        }
        // v0.6.3 match_shifted: the pre-UMax form of the carry guard.
        // The comparison is false only under the same no-wrap proof.
        if let Some(&Op::Select(cond, off, sum)) = self.raw_op(v)
            && let Some(&Op::Cmp(pred::IULT, lhs, bias)) = self.raw_op(cond)
            && lhs == sum
            && let Some(&Op::Bin(Bin::Add, x, y)) = self.raw_op(sum)
            && ((x == off && y == bias) || (x == bias && y == off))
            && max(x).checked_add(max(y)).is_some()
        {
            return sum;
        }
        if let Some((a, b)) = self.raw_binary(v, 39) {
            for (sum, off) in [(a, b), (b, a)] {
                if let Some(&Op::Bin(Bin::Add, x, y)) = self.raw_op(sum)
                    && (x == off || y == off)
                    && max(x).checked_add(max(y)).is_some()
                {
                    return sum;
                }
            }
        }
        v
    }

    // Up to four SSA terms (typically base, scaled index, view shift) and a displacement.
    // Keep any other expression opaque. The proof below uses the maximum of
    // the *whole sum*, not just the alignment of its unshifted base.
    fn raw_address(&self, v: V, facts: &[Facts]) -> Option<([Option<V>; 4], u32)> {
        let mut terms = [None; 4];
        let mut delta = 0u32;
        let mut pending = vec![v];
        let mut budget = 16;
        while let Some(v) = pending.pop() {
            if budget == 0 {
                return None;
            }
            budget -= 1;
            if let Some(k) = self.raw_k(v) {
                delta = delta.checked_add(k)?;
                continue;
            }
            let inner = self.raw_unbounded(v, facts);
            if inner != v {
                pending.push(inner);
                continue;
            }
            if let Some(&Op::Bin(Bin::Add, a, b)) = self.raw_op(v) {
                pending.extend([a, b]);
            } else if let Some(&Op::Bin(Bin::Or, a, b)) = self.raw_op(v)
                && let Some((base, k)) = self.raw_const_side(a, b)
                && u64::from(k) < (1u64 << self.raw_facts(facts, base).zeros)
            {
                delta = delta.checked_add(k)?;
                pending.push(base);
            } else {
                *terms.iter_mut().find(|x| x.is_none())? = Some(v);
            }
        }
        terms.sort_unstable();
        Some((terms, delta))
    }

    pub(crate) fn vectorize_raw_loads(&mut self) -> bool {
        self.combine_raw(false) != 0
    }

    /// Discover table reads from the lowered IR, before CSE obscures the
    /// guest address. No state needs to be recorded during lowering.
    pub(crate) fn join_table_words(&mut self) -> usize {
        self.combine_raw(true)
    }

    fn table_offset(&self, byte: V) -> Option<(Base, u32)> {
        // Static lookups in lower::heap_index add the displacement AFTER
        // compression. Dynamic heap_slot lookups add it BEFORE compression.
        let byte = match self.raw_binary(byte, 40) {
            Some((a, b)) => {
                let (v, limit) = self.raw_const_side(a, b)?;
                if limit != RAW_LIMIT {
                    return None;
                }
                v
            }
            None => byte,
        };
        let (packed, extra) = match self.raw_op(byte) {
            Some(&Op::Bin(Bin::Add, a, b)) => self.raw_const_side(a, b)?,
            _ => (byte, 0),
        };
        let &Op::Bin(Bin::Shl, index, two) = self.raw_op(packed)? else {
            return None;
        };
        let &Op::Bin(Bin::LShr, addr, five) = self.raw_op(index)? else {
            return None;
        };
        // Thus the outer UMin can never change any matching address.
        if self.raw_k(two) != Some(2)
            || self.raw_k(five) != Some(5)
            || extra > RAW_LIMIT - (TABLE_BYTES - 4)
            || extra % 4 != 0
        {
            return None;
        }
        if extra == 0
            && let Some(&Op::Bin(Bin::Add, a, b)) = self.raw_op(addr)
            && let Some((root, k)) = self.raw_const_side(a, b)
            && k % 32 == 0
        {
            return Some((Base::Guest(root), k >> 3));
        }
        Some((Base::Packed(addr), extra))
    }

    fn combine_raw(&mut self, tables: bool) -> usize {
        self.combine_with_span(tables, load_span())
    }

    fn combine_with_span(&mut self, tables: bool, span_limit: usize) -> usize {
        if span_limit == 0 || self.blocks.is_empty() {
            return 0;
        }
        let reached = self.reached();
        let effects = self.effects();
        let mut facts = None;
        let mut uses = None;
        let mut plain_uses = None;
        let mut uniform = None;
        let mut runs = Vec::new();
        let mut guarded = Vec::new();
        let mut peaks: Option<Option<Vec<usize>>> = None;
        let wide = !tables && wide_requested() && super::d2::d2_opt()
            && super::d2::deschoist_mode() != Some(crate::emit::by_hash::tune_table::D2DeschoistMode::Off);
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] || block.body.len() < 2 || (tables && self.whole_quad.contains(&b)) {
                continue;
            }
            let mut epoch = 0;
            let mut srv_epoch = 0;
            let mut groups = BTreeMap::<_, Vec<Load>>::new();
            for (pos, &id) in block.body.iter().enumerate() {
                match self.insts[id as usize].op {
                    Op::Call(f, _) if effects[f as usize] != Effect::Writes => {}
                    // D2-4: an LDS store cannot alias an SRV. UAVs and unknown
                    // pointers still stop the run, as do all barriers/atomics.
                    Op::Store(ptr, _) if wide && super::d2::is_lds_address(self, ptr) => {
                        epoch += 1;
                        continue;
                    }
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Call(..) => {
                        epoch += 1;
                        srv_epoch = epoch;
                        continue;
                    }
                    _ => continue,
                }
                let Some((f, handle, addr, width)) = (if tables {
                    self.raw_scalar(id).map(|(f, h, a)| (f, h, a, 1))
                } else {
                    self.raw_plain(id)
                }) else {
                    continue;
                };
                let Some(source) = self.raw_base(handle) else {
                    continue;
                };
                let (base, delta) = if tables {
                    if !matches!(source, RawBase::RootSrv(r) if r == u32::from(SLOT_TABLES))
                        || self.funcs[f as usize].name != "dx.op.rawBufferLoad.i32"
                    {
                        continue;
                    }
                    let Some(offset) = self.table_offset(addr) else {
                        continue;
                    };
                    offset
                } else {
                    let facts = facts.get_or_insert_with(|| self.raw_analysis(&reached));
                    let Some((terms, delta)) = self.raw_address(addr, facts) else {
                        continue;
                    };
                    // DXIL scalar alignment already guarantees dword alignment
                    // on dynamic views. Reject contradictory constant offsets.
                    if terms == [None; 4] && !delta.is_multiple_of(4) {
                        continue;
                    }
                    (Base::Sum(terms), delta)
                };
                if tables {
                    let uses = uses.get_or_insert_with(|| self.raw_uses());
                    if !matches!(uses[id as usize], Uses::One(_) | Uses::Several) {
                        continue;
                    }
                } else {
                    let plain_uses = plain_uses.get_or_insert_with(|| self.lane_uses());
                    let Some(lanes) = plain_uses[id as usize].as_ref() else {
                        continue;
                    };
                    if lanes.is_empty() || lanes.iter().any(|&(_, lane)| lane >= width) {
                        continue;
                    }
                }
                let read_epoch = if wide && super::d2::is_raw_srv(self, handle) {
                    srv_epoch
                } else {
                    epoch
                };
                groups
                    .entry((read_epoch, f, handle, base))
                    .or_default()
                    .push(Load {
                        id,
                        pos,
                        delta,
                        width,
                    });
            }

            let mut branch: Option<(u32, Vec<(u32, u32)>)> = None;
            for ((_, _, _, base), mut loads) in groups {
                if loads.len() < 2 {
                    continue;
                }
                loads.sort_unstable_by_key(|l| (l.delta, std::cmp::Reverse(l.width), l.pos));
                loads.dedup_by_key(|l| l.delta);
                let max = match base {
                    Base::Sum(terms) => terms
                        .into_iter()
                        .flatten()
                        .map(|v| u64::from(self.raw_facts(facts.as_ref().unwrap(), v).max))
                        .sum(),
                    Base::Packed(_) => u64::from(TABLE_BYTES - 4),
                    Base::Guest(_) => 0, // checked at run time below
                };
                let mut used = vec![false; loads.len()];
                if tables {
                    for width in [4, 3, 2] {
                        if matches!(base, Base::Guest(_))
                            && (width == 3
                                || branch
                                    .as_ref()
                                    .is_some_and(|(_, words)| words.len() >= width))
                        {
                            continue;
                        }
                        for (i, run) in loads.windows(width).enumerate() {
                            if used[i..i + width].contains(&true)
                                || !run
                                    .windows(2)
                                    .all(|p| p[0].delta.checked_add(4) == Some(p[1].delta))
                                || max + u64::from(run[width - 1].delta) + 3 > u64::from(u32::MAX)
                            {
                                continue;
                            }
                            let first = run.iter().min_by_key(|l| l.pos).unwrap();
                            let span = run.iter().map(|l| l.pos).max().unwrap() - first.pos;
                            if span > span_limit || span > MAX_SPAN {
                                continue;
                            }
                            if matches!(base, Base::Guest(_)) {
                                if first.id != run[0].id {
                                    continue;
                                }
                                let members: Option<Vec<_>> = run
                                    .iter()
                                    .map(|l| {
                                        let Uses::One(out) = uses.as_ref().unwrap()[l.id as usize]
                                        else {
                                            return None;
                                        };
                                        block.body[l.pos + 1..]
                                            .contains(&out)
                                            .then_some((l.id, out))
                                    })
                                    .collect();
                                let Some(members) = members else { continue };
                                branch = Some((first.id, members));
                                break;
                            }
                            used[i..i + width].fill(true);
                            runs.push((b, base, *first, run.to_vec()));
                        }
                    }
                } else {
                    for target_dwords in [4u32, 3, 2] {
                        for i in 0..loads.len() {
                            if used[i] {
                                continue;
                            }
                            let run_start = loads[i].delta;
                            let Some(mut cur_end) = run_start.checked_add(4 * loads[i].width)
                            else {
                                continue;
                            };
                            if cur_end - run_start > 4 * target_dwords {
                                continue;
                            }
                            let mut indices = vec![i];
                            for j in i + 1..loads.len() {
                                if used[j] || loads[j].delta < cur_end {
                                    continue;
                                }
                                if loads[j].delta > cur_end {
                                    break;
                                }
                                let Some(next_end) = loads[j].delta.checked_add(4 * loads[j].width)
                                else {
                                    break;
                                };
                                if next_end - run_start > 4 * target_dwords {
                                    break;
                                }
                                cur_end = next_end;
                                indices.push(j);
                                if cur_end - run_start == 4 * target_dwords {
                                    break;
                                }
                            }
                            if indices.len() < 2
                                || cur_end - run_start != 4 * target_dwords
                                || max + u64::from(cur_end - 1) > u64::from(u32::MAX)
                            {
                                continue;
                            }
                            let run: Vec<Load> = indices.iter().map(|&idx| loads[idx]).collect();
                            let first = run.iter().min_by_key(|l| l.pos).unwrap();
                            let span = run.iter().map(|l| l.pos).max().unwrap() - first.pos;
                            if span > span_limit {
                                continue;
                            }
                            if span > MAX_SPAN {
                                if span > UNIFORM_SPAN {
                                    continue;
                                }
                                let uni = uniform.get_or_insert_with(|| self.wave_uniformity());
                                if !run.iter().all(|l| uni.at(V::Inst(l.id), b)) {
                                    continue;
                                }
                                let peaks =
                                    peaks.get_or_insert_with(|| block_register_peaks(self));
                                if !long_span_fits(peaks.as_deref(), b, target_dwords as usize) {
                                    continue;
                                }
                            }
                            for &idx in &indices {
                                used[idx] = true;
                            }
                            runs.push((b, base, *first, run));
                        }
                    }
                }
            }
            if let Some((first, words)) = branch {
                guarded.push((b, first, words));
            }
        }
        let count = runs.len() + guarded.len();
        if count == 0 {
            return 0;
        }
        let trial = WidenTrial::new(self);
        // One hot block should not veto unrelated Load2/Load4 runs.
        // Retry once, only for straight-line runs with unchanged CFG IDs.
        if guarded.is_empty() && runs.iter().any(|r| r.0 != runs[0].0) {
            self.apply_raw_runs(&runs);
            let mut rejected = vec![false; self.blocks.len()];
            if trial.finish_reporting(self, |b| rejected[b] = true) {
                return count;
            }
            runs.retain(|r| !rejected[r.0]);
            if runs.is_empty() || runs.len() == count {
                return 0;
            }
            let trial = WidenTrial::new(self);
            self.apply_raw_runs(&runs);
            return if trial.finish(self) { runs.len() } else { 0 };
        }
        if !runs.is_empty() {
            self.apply_raw_runs(&runs);
        }
        for (b, first, members) in guarded {
            let start = self.blocks[b]
                .body
                .iter()
                .position(|&id| id == first)
                .unwrap();
            self.guarded_table_run(b, start, &members);
        }
        if trial.finish(self) { count } else { 0 }
    }

    fn apply_raw_runs(&mut self, runs: &[(usize, Base, Load, Vec<Load>)]) {
        let mut lanes = vec![None; self.insts.len()];
        let mut before = BTreeMap::new();
        for &(b, base, anchor, ref run) in runs {
            let total_dwords: u32 = run.iter().map(|l| l.width).sum();
            let mask = self.i8(((1u32 << total_dwords) - 1) as u8);
            let diff = anchor.delta - run[0].delta;
            let mut addr = self.raw_plain(anchor.id).unwrap().2;
            if diff != 0 {
                // The lowest address may be defined after the first load.
                // Derive it from the dominating address, never a forward use.
                addr = match base {
                    Base::Sum([None, None, None, None]) => self.i32(run[0].delta),
                    Base::Sum([None, None, None, Some(v)]) if run[0].delta == 0 => v,
                    _ => {
                        let k = self.i32(diff);
                        let sub = self.bin(b, Bin::Sub, addr, k);
                        before.insert(anchor.id, self.blocks[b].body.pop().unwrap());
                        sub
                    }
                };
            }
            if let Op::Call(_, args) = &mut self.insts[anchor.id as usize].op {
                args[2] = addr;
                args[4] = mask;
            }
            for l in run {
                lanes[l.id as usize] = Some((anchor.id, (l.delta - run[0].delta) / 4));
            }
        }
        for block in &mut self.blocks {
            let mut body = Vec::with_capacity(block.body.len());
            for &id in &block.body {
                if let Some((anchor, _)) = lanes[id as usize]
                    && anchor != id
                {
                    continue;
                }
                if let Some(&sub) = before.get(&id) {
                    body.push(sub);
                }
                if let Op::Extract(V::Inst(src), lane) = self.insts[id as usize].op
                    && let Some((wide, base_lane)) = lanes[src as usize]
                {
                    self.insts[id as usize].op = Op::Extract(V::Inst(wide), base_lane + lane);
                }
                body.push(id);
            }
            block.body = body;
        }
    }

    // At most one diamond per block. Guest addition is modulo 2^32,
    // so compressed addresses advance by four modulo 2^29. On the wrap
    // path keep the scalar reads and reproduce that modulo explicitly.
    fn guarded_table_run(&mut self, b: usize, start: usize, members: &[(u32, u32)]) {
        let Op::Call(f, mut args) = self.insts[members[0].0 as usize].op.clone() else {
            unreachable!()
        };
        let byte = args[2];
        let tail = self.new_block();
        let wide = self.new_block();
        let slow = self.new_block();
        let mut body = self.blocks[b].body.split_off(start);
        body.retain(|id| !members.iter().any(|(r, out)| id == r || id == out));
        self.blocks[tail].body = body;
        self.blocks[tail].term = self.blocks[b].term.take();
        for &succ in successors(self.blocks[tail].term).iter() {
            for &phi in &self.blocks[succ].phis {
                if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                    for (_, from) in incoming {
                        if *from == b {
                            *from = tail;
                        }
                    }
                }
            }
        }

        let end = self.i32(TABLE_BYTES - 4 * members.len() as u32);
        let safe = self.cmp(b, pred::IULE, byte, end);
        self.terminate(b, Term::CondBr(safe, wide, slow));
        let mut wide_args = args.clone();
        wide_args[4] = self.i8((1 << members.len()) - 1);
        let load = self.call(wide, V::Func(f), wide_args);
        let mask = self.i32(TABLE_BYTES - 1);
        for (n, &(_, out)) in members.iter().enumerate() {
            let lane = self.extract(wide, load, n as u32);
            if n != 0 {
                let delta = self.i32(4 * n as u32);
                let at = self.bin(slow, Bin::Add, byte, delta);
                args[2] = self.bin(slow, Bin::And, at, mask);
            }
            let single = self.call(slow, V::Func(f), args.clone());
            let scalar = self.extract(slow, single, 0);
            self.set_phi(V::Inst(out), vec![(lane, wide), (scalar, slow)]);
            self.blocks[tail].phis.push(out);
        }
        self.terminate(wide, Term::Br(tail));
        self.terminate(slow, Term::Br(tail));
    }
}

// ---------------------------------------------------------------------------
// Wave 11D: guarded runs of clamped bindless reads.
// ---------------------------------------------------------------------------

/// `LARP_LOAD_VEC_CLAMP` (on unless `0`, `off` or `false`): runs of clamped
/// view reads whose base has no static bound ([`Module::combine_clamped_runs`]).
fn clamped_runs_on() -> bool {
    #[cfg(test)]
    if let Some(on) = CLAMP_OVERRIDE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::emit::lower::env_switch_on("LARP_LOAD_VEC_CLAMP"))
}

#[cfg(test)]
thread_local! {
    static CLAMP_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Rounds of [`Module::combine_clamped_runs`]: each takes at most one run
/// group per block, and a split leaves the rest of the block in a new one.
const CLAMP_ROUNDS: usize = 8;

/// A clamped view read: `UMin(inner, lb) + bias`, `inner == sum(terms) + delta`.
#[derive(Clone, Copy)]
struct ClampRead {
    id: u32,
    pos: usize,
    delta: u32,
    /// The single lane-0 extract of the read.
    out: u32,
    inner: V,
    addr: V,
    /// The `UMin` call, and whether `inner` is its first operand.
    umin_f: u32,
    inner_first: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ClampKey {
    epoch: u32,
    f: u32,
    handle: V,
    terms: [Option<V>; 4],
    lb: V,
    bias: V,
}

/// One diamond: the reads it moves, as runs of consecutive dwords.
struct ClampPlan {
    b: usize,
    key: ClampKey,
    runs: Vec<Vec<ClampRead>>,
    /// The least `Lb`, when static bounds make one compare enough.
    floor: Option<u32>,
}

impl ClampPlan {
    fn anchor(&self) -> ClampRead {
        *self.runs.iter().flatten().min_by_key(|r| r.pos).unwrap()
    }

    fn saved(&self) -> usize {
        self.runs.iter().map(|r| r.len() - 1).sum()
    }

    /// The least dword offset read, and how far past it the last one is.
    fn extent(&self) -> (u32, u32) {
        let reads = || self.runs.iter().flatten().map(|r| r.delta);
        let low = reads().min().unwrap();
        (low, reads().max().unwrap() - low)
    }

    /// Whether static bounds on `Lb` and the bias leave one compare to make.
    fn static_guard(&self) -> bool {
        self.floor.is_some_and(|floor| self.extent().1 <= floor)
    }

    /// Instructions the fast arm runs fewer than the scalar reads did: each
    /// moved read drops its load, `UMin` and bias and offset additions,
    /// except the first read's address, which the fast arm loads from; each
    /// run adds a load and maybe its base, the guard its compares and both
    /// arms a branch.
    fn fast_gain(&self) -> isize {
        let anchor = self.anchor();
        let address = |delta: u32| 2 + isize::from(delta != 0);
        let mut gain = -address(anchor.delta);
        for run in &self.runs {
            gain += run.iter().map(|r| 1 + address(r.delta)).sum::<isize>();
            gain -= 1 + isize::from(run[0].delta != anchor.delta);
        }
        let guard = if self.static_guard() { 2 } else { 6 };
        gain - guard - isize::from(anchor.delta != self.extent().0) - 2
    }
}

impl Module {
    /// The parts of a clamped view address `UMin(inner, lb) + bias` (the
    /// form `share_view_shift_bounds` leaves, `lb = K - shift` or a
    /// constant): the inner offset, the limit, the bias, the `UMin` call and
    /// the side `inner` is on, and the least `lb` when it is static and every
    /// address up to `lb + bias + 15` stays below `2^32` (a heap view's
    /// shift has no such bound).
    #[allow(clippy::type_complexity)]
    fn raw_clamped(&self, addr: V, facts: &[Facts]) -> Option<(V, V, V, u32, bool, Option<u32>)> {
        let &Op::Bin(Bin::Add, x, y) = self.raw_op(addr)? else {
            return None;
        };
        for (clamp, bias) in [(x, y), (y, x)] {
            let Some(Op::Call(umin_f, _)) = self.raw_op(clamp) else {
                continue;
            };
            let Some((a, b)) = self.raw_binary(clamp, 40) else {
                continue;
            };
            for (inner, lb, inner_first) in [(a, b, true), (b, a, false)] {
                // The limit's least value, and its greatest.
                let bounds = match self.raw_op(lb) {
                    Some(&Op::Bin(Bin::Sub, top, sub)) => {
                        let Some(top) = self.raw_k(top) else { continue };
                        top.checked_sub(self.raw_facts(facts, sub).max)
                            .map(|floor| (floor, top))
                    }
                    _ => match self.raw_k(lb) {
                        Some(k) => Some((k, k)),
                        None => continue,
                    },
                };
                // Every lane of a run of four stays below 2^32 past the bias.
                let floor = bounds.and_then(|(floor, ceiling)| {
                    (u64::from(ceiling) + u64::from(self.raw_facts(facts, bias).max) + 16
                        <= u64::from(u32::MAX))
                    .then_some(floor)
                });
                return Some((inner, lb, bias, *umin_f, inner_first, floor));
            }
        }
        None
    }

    /// Runs of clamped bindless reads whose offsets cannot be bounded
    /// statically: `UMin(S + d, Lb) + bias` for consecutive dwords `d` of one
    /// view. With `T = S + d_min` and `span = d_max - d_min`, a run-time test
    /// proves that no `T + (d - d_min)` wraps, no clamp is active and no
    /// address up to `T + span + bias + 3` wraps, so each read's address is
    /// exactly `T + (d - d_min) + bias`: there one Load2/Load3/Load4 reads
    /// the same dwords (DXIL raw bounds are per component). With static
    /// bounds on `Lb` and the bias the test is `T <= Lb - span`; otherwise
    /// it is `M >= span + 3 && T <= M - (span + 3)`, `M = UMin(Lb, ~bias)`.
    /// Otherwise the original
    /// scalar reads run, with their addresses rebuilt from the first read's
    /// inner offset by the same modular arithmetic, so every lane sees the
    /// bits it saw before, also when the offset wraps or is clamped.
    /// Each block's diamond must keep the program's register peak.
    pub(crate) fn combine_clamped_runs(&mut self) -> usize {
        if self.blocks.is_empty() || load_span() == 0 {
            return 0;
        }
        let mut tried = std::collections::BTreeSet::new();
        let mut done = 0;
        for _ in 0..CLAMP_ROUNDS {
            let plans: Vec<_> = self
                .clamp_plans()
                .into_iter()
                .filter(|p| !tried.contains(&p.anchor().id))
                .collect();
            if plans.is_empty() {
                break;
            }
            tried.extend(plans.iter().map(|p| p.anchor().id));
            if self.try_clamp_plans(&plans) {
                done += plans.len();
                continue;
            }
            if plans.len() == 1 {
                continue;
            }
            // One hot block should not veto the others.
            for p in plans {
                if self.try_clamp_plans(std::slice::from_ref(&p)) {
                    done += 1;
                }
            }
        }
        done
    }

    /// Applies `plans`, keeping them only where no block's half-register
    /// peak grows past the program's ([`WidenTrial`]) and the program's
    /// scalar SSA peak does not grow at all.
    fn try_clamp_plans(&mut self, plans: &[ClampPlan]) -> bool {
        let Some(scalars) = scalar_peak(self) else {
            return false;
        };
        let fits = self.checked_rewrite(|m| {
            let trial = WidenTrial::new(m);
            for p in plans {
                m.apply_clamp_plan(p);
            }
            trial.finish(m) && scalar_peak(m).is_some_and(|after| after <= scalars)
        });
        // A rollback drops the new blocks, but not their whole-quad marks.
        self.whole_quad.retain(|&b| b < self.blocks.len());
        fits
    }

    /// At most one plan per block: the group that saves the most reads.
    fn clamp_plans(&self) -> Vec<ClampPlan> {
        let reached = self.reached();
        let effects = self.effects();
        let mut facts = None;
        let mut uses = None;
        let span_limit = load_span();
        let mut uniform = None;
        // The limits each slow arm already failed: its reads never pay a guard again.
        let mut failed = vec![Vec::new(); self.blocks.len()];
        for block in &self.blocks {
            let Some(Term::CondBr(cond, _, slow)) = block.term else {
                continue;
            };
            let mut work = vec![(cond, 0)];
            while let Some((v, depth)) = work.pop() {
                failed[slow].push(v);
                match self.raw_op(v) {
                    Some(
                        &Op::Cmp(pred::IULE | pred::IUGE, x, y)
                        | &Op::Bin(Bin::And | Bin::Sub | Bin::Xor, x, y),
                    ) if depth < 4 => {
                        work.extend([(x, depth + 1), (y, depth + 1)]);
                    }
                    Some(Op::Call(_, args)) if depth < 4 && self.raw_binary(v, 40).is_some() => {
                        work.extend([(args[1], depth + 1), (args[2], depth + 1)]);
                    }
                    _ => {}
                }
            }
        }
        // Values read outside their own block (phis read on the edge) or
        // reinterpreted. A lane read only where it is loaded, as loaded,
        // stays a local value; any other would become a phi that later
        // passes could no longer sink or retype.
        let mut home = vec![usize::MAX; self.insts.len()];
        for (b, block) in self.blocks.iter().enumerate() {
            for &id in block.phis.iter().chain(&block.body) {
                home[id as usize] = b;
            }
        }
        let mut escapes = vec![false; self.insts.len()];
        for (b, block) in self.blocks.iter().enumerate() {
            let mut note = |v: V, local: bool| {
                if let V::Inst(i) = v
                    && (!local || home[i as usize] != b)
                {
                    escapes[i as usize] = true;
                }
            };
            for &id in &block.phis {
                for_each_operand(&self.insts[id as usize].op, |v| note(v, false));
            }
            for &id in &block.body {
                // A lane read as other bits stays where later retyping finds it.
                let local = !matches!(self.insts[id as usize].op, Op::Cast(Cast::Bitcast, _));
                for_each_operand(&self.insts[id as usize].op, |v| note(v, local));
            }
            if let Some(Term::CondBr(c, ..)) = block.term {
                note(c, true);
            }
        }
        let mut plans = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] || block.body.len() < 2 {
                continue;
            }
            let mut epoch = 0;
            let mut groups = BTreeMap::<ClampKey, Vec<ClampRead>>::new();
            for (pos, &id) in block.body.iter().enumerate() {
                match self.insts[id as usize].op {
                    Op::Call(f, _) if effects[f as usize] != Effect::Writes => {}
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Call(..) => {
                        epoch += 1;
                        continue;
                    }
                    _ => continue,
                }
                let Some((f, handle, addr)) = self.raw_scalar(id) else {
                    continue;
                };
                if self.raw_base(handle).is_none() {
                    continue;
                }
                let facts = facts.get_or_insert_with(|| self.raw_analysis(&reached));
                let Some((inner, lb, bias, umin_f, inner_first, _)) = self.raw_clamped(addr, facts)
                else {
                    continue;
                };
                let Some((terms, delta)) = self.raw_address(inner, facts) else {
                    continue;
                };
                // A constant offset has a static bound: the unguarded pass's.
                // Runs reach at most a page past their base.
                if terms == [None; 4] || delta > 4096 {
                    continue;
                }
                let uses = uses.get_or_insert_with(|| self.raw_uses());
                let Uses::One(out) = uses[id as usize] else {
                    continue;
                };
                if escapes[out as usize] || !block.body[pos + 1..].contains(&out) {
                    continue;
                }
                let key = ClampKey {
                    epoch,
                    f,
                    handle,
                    terms,
                    lb,
                    bias,
                };
                groups.entry(key).or_default().push(ClampRead {
                    id,
                    pos,
                    delta,
                    out,
                    inner,
                    addr,
                    umin_f,
                    inner_first,
                });
            }
            let facts = facts.as_ref();
            let mut best: Option<ClampPlan> = None;
            for (key, mut reads) in groups {
                if reads.len() < 3 || failed[b].contains(&key.lb) {
                    continue;
                }
                // A wave-uniform read is one request per warp (the guest's
                // scalar loads): a guard pays only for a whole record of them.
                let uni = uniform.get_or_insert_with(|| self.wave_uniformity());
                let least = if reads.iter().all(|r| uni.at(V::Inst(r.id), b)) {
                    4
                } else {
                    2
                };
                reads.sort_unstable_by_key(|r| (r.delta, r.pos));
                reads.dedup_by_key(|r| r.delta);
                let Some((_, _, _, _, _, floor)) =
                    facts.and_then(|f| self.raw_clamped(reads[0].addr, f))
                else {
                    continue;
                };
                let mut used = vec![false; reads.len()];
                let mut runs = Vec::new();
                for width in [4, 3, 2] {
                    for (i, run) in reads.windows(width).enumerate() {
                        if used[i..i + width].contains(&true)
                            || !run
                                .windows(2)
                                .all(|p| p[0].delta.checked_add(4) == Some(p[1].delta))
                        {
                            continue;
                        }
                        used[i..i + width].fill(true);
                        runs.push(run.to_vec());
                    }
                }
                // Nothing moves further up than the span: the diamond takes
                // the runs within it of its first read, later rounds the rest.
                let span = |run: &[ClampRead]| {
                    let lo = run.iter().map(|r| r.pos).min().unwrap();
                    (lo, run.iter().map(|r| r.pos).max().unwrap())
                };
                runs.retain(|run| {
                    let (lo, hi) = span(run);
                    hi - lo <= span_limit
                });
                runs.sort_unstable_by_key(|run| span(run).0);
                let Some(first) = runs.first().map(|run| span(run).0) else {
                    continue;
                };
                runs.retain(|run| span(run).1 - first <= span_limit);
                let plan = ClampPlan {
                    b,
                    key,
                    runs,
                    floor,
                };
                if plan.saved() < least || plan.fast_gain() < 1 {
                    continue;
                }
                if best.as_ref().is_none_or(|p| plan.saved() > p.saved()) {
                    best = Some(plan);
                }
            }
            plans.extend(best);
        }
        plans
    }

    fn apply_clamp_plan(&mut self, plan: &ClampPlan) {
        let b = plan.b;
        let anchor = plan.anchor();
        let ClampKey { f, lb, bias, .. } = plan.key;
        let members: Vec<ClampRead> = plan.runs.iter().flatten().copied().collect();
        let start = self.blocks[b]
            .body
            .iter()
            .position(|&id| id == anchor.id)
            .unwrap();
        let tail = self.new_block();
        let fast = self.new_block();
        let slow = self.new_block();
        let mut body = self.blocks[b].body.split_off(start);
        let later: std::collections::HashSet<u32> = body.iter().copied().collect();
        body.retain(|id| !members.iter().any(|r| *id == r.id || *id == r.out));
        self.blocks[tail].body = body;
        self.blocks[tail].term = self.blocks[b].term.take();
        // Every lane that runs `b` runs its tail: a whole quad stays whole.
        if self.whole_quad.contains(&b) {
            self.whole_quad.insert(tail);
        }
        for &succ in successors(self.blocks[tail].term).iter() {
            for &phi in &self.blocks[succ].phis {
                if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                    for (_, from) in incoming {
                        if *from == b {
                            *from = tail;
                        }
                    }
                }
            }
        }

        // Every read's inner offset is T + (d - d_min) (mod 2^32), with
        // T = inner - (d - d_min) of the first read: T + span <= Lb proves
        // that none wraps and no clamp is active.
        let (d_min, span) = plan.extent();
        let low = if anchor.delta == d_min {
            anchor.inner
        } else {
            let k = self.i32(anchor.delta - d_min);
            self.bin(b, Bin::Sub, anchor.inner, k)
        };
        let safe = if plan.static_guard() {
            let k = self.i32(span);
            let limit = self.bin(b, Bin::Sub, lb, k);
            self.cmp(b, pred::IULE, low, limit)
        } else {
            // M = UMin(Lb, ~bias): T + span + 3 <= M, without wrapping, so
            // also every byte read stays below 2^32 past the bias.
            let ones = self.i32(u32::MAX);
            let room = self.bin(b, Bin::Xor, bias, ones);
            let code = self.i32(40);
            let most = self.call(b, V::Func(anchor.umin_f), vec![code, lb, room]);
            let k = self.i32(span + 3);
            let fits = self.cmp(b, pred::IUGE, most, k);
            let limit = self.bin(b, Bin::Sub, most, k);
            let within = self.cmp(b, pred::IULE, low, limit);
            self.bin(b, Bin::And, fits, within)
        };
        self.terminate(b, Term::CondBr(safe, fast, slow));

        let Op::Call(_, template) = self.insts[anchor.id as usize].op.clone() else {
            unreachable!()
        };
        let mut lanes = BTreeMap::new();
        for run in &plan.runs {
            let mut args = template.clone();
            args[2] = if run[0].delta == anchor.delta {
                anchor.addr
            } else {
                let k = self.i32(run[0].delta.wrapping_sub(anchor.delta));
                self.bin(fast, Bin::Add, anchor.addr, k)
            };
            args[4] = self.i8((1 << run.len()) - 1);
            let wide = self.call(fast, V::Func(f), args);
            for (n, r) in run.iter().enumerate() {
                let lane = self.extract(fast, wide, n as u32);
                lanes.insert(r.out, lane);
            }
        }
        for r in &members {
            let Op::Call(_, mut args) = self.insts[r.id as usize].op.clone() else {
                unreachable!()
            };
            if matches!(r.addr, V::Inst(a) if later.contains(&a)) {
                let inner = if r.delta == anchor.delta {
                    anchor.inner
                } else {
                    let k = self.i32(r.delta.wrapping_sub(anchor.delta));
                    self.bin(slow, Bin::Add, anchor.inner, k)
                };
                let code = self.i32(40);
                let pair = if r.inner_first {
                    vec![code, inner, lb]
                } else {
                    vec![code, lb, inner]
                };
                let clamped = self.call(slow, V::Func(r.umin_f), pair);
                args[2] = self.bin(slow, Bin::Add, clamped, bias);
            }
            let single = self.call(slow, V::Func(f), args);
            let scalar = self.extract(slow, single, 0);
            self.set_phi(V::Inst(r.out), vec![(lanes[&r.out], fast), (scalar, slow)]);
            self.blocks[tail].phis.push(r.out);
        }
        self.terminate(fast, Term::Br(tail));
        self.terminate(slow, Term::Br(tail));
    }
}

// ---------------------------------------------------------------------------
// Wave 12G: guarded mixed-width runs on bases with no static bound.
// ---------------------------------------------------------------------------

/// `LARP_LOAD_VEC_MIXED` (on unless `0`, `off` or `false`): runs of plain
/// `terms + k` view reads (scalars, Load2 and Load3 mixed) whose base has no
/// static bound ([`Module::combine_wrapping_runs`]).
fn wrapping_runs_on() -> bool {
    #[cfg(test)]
    if let Some(on) = MIXED_OVERRIDE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::emit::lower::env_switch_on("LARP_LOAD_VEC_MIXED"))
}

/// `LARP_LOAD_VEC_STALE` ([`Module::drop_stale_edges`]).
fn stale_edges_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::emit::lower::env_switch_on("LARP_LOAD_VEC_STALE"))
}

#[cfg(test)]
thread_local! {
    static MIXED_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A plain view read `rawBufferLoad(h, sum(terms) + delta, mask)` of `width`
/// dwords (mask 1, 3 or 7), every use a lane extract in its own block.
#[derive(Clone)]
struct WrapRead {
    id: u32,
    pos: usize,
    delta: u32,
    width: u32,
    addr: V,
    /// Every use: a lane extract.
    outs: Vec<WrapOut>,
}

/// A lane extract of a [`WrapRead`], and the bitcast that is its one use
/// when the lane is read only as other bits.
#[derive(Clone, Copy)]
struct WrapOut {
    out: u32,
    lane: u32,
    cast: Option<u32>,
}

impl WrapRead {
    fn end(&self) -> u32 {
        self.delta + 4 * self.width
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct WrapKey {
    epoch: u32,
    f: u32,
    handle: V,
    terms: [Option<V>; 4],
}

/// One diamond: runs of reads covering consecutive dwords, at most four each.
struct WrapPlan {
    b: usize,
    key: WrapKey,
    runs: Vec<Vec<WrapRead>>,
}

impl WrapPlan {
    fn members(&self) -> impl Iterator<Item = &WrapRead> {
        self.runs.iter().flatten()
    }

    fn anchor(&self) -> &WrapRead {
        self.members().min_by_key(|r| r.pos).unwrap()
    }

    fn saved(&self) -> usize {
        self.runs.iter().map(|r| r.len() - 1).sum()
    }

    /// The least byte offset read, and how many bytes from there the plan
    /// covers (through the last byte of its highest dword).
    fn extent(&self) -> (u32, u32) {
        let low = self.members().map(|r| r.delta).min().unwrap();
        (low, self.members().map(WrapRead::end).max().unwrap() - low)
    }

    /// Instructions the fast arm runs fewer than the reads did: each moved
    /// read drops its load and (off the anchor's offset) its address add;
    /// each run adds a load and maybe an add, the guard a compare (and a
    /// subtraction when the anchor is not the lowest read), both arms a branch.
    fn fast_gain(&self) -> isize {
        let anchor = self.anchor().delta;
        let add = |delta: u32| isize::from(delta != anchor);
        let mut gain = 0;
        for run in &self.runs {
            gain += run.iter().map(|r| 1 + add(r.delta)).sum::<isize>();
            gain -= 1 + add(run[0].delta);
        }
        gain - 1 - isize::from(anchor != self.extent().0) - 2
    }
}

impl Module {
    /// Runs of plain view reads `rawBufferLoad(h, S + d, mask)` (`S` a sum of
    /// at most two terms, `mask` 1, 3 or 7) whose base has no static bound,
    /// so the unguarded passes cannot rule out that some `S + d` wraps
    /// around 2^32 (each read's address, and each of its dwords, is computed
    /// modulo 2^32 on its own). With `T = S + d_min` and `ext` the bytes from
    /// `d_min` through the last dword read, the run-time test
    /// `T <= u32::MAX - (ext - 1)` proves that no address wraps: every read's
    /// address is exactly `T + (d - d_min)`, so one Load2/Load3/Load4 per run
    /// returns the same dwords (DXIL raw bounds are per component). Otherwise
    /// the original reads run unchanged, so every lane sees the bits it saw
    /// before. Scalars and Load2/Load3 reads mix freely inside a run.
    /// Each block's diamond must keep the program's register peak.
    pub(crate) fn combine_wrapping_runs(&mut self) -> usize {
        if self.blocks.is_empty() || load_span() == 0 {
            return 0;
        }
        let mut tried = std::collections::BTreeSet::new();
        let mut done = 0;
        for _ in 0..CLAMP_ROUNDS {
            let plans: Vec<_> = self
                .wrap_plans()
                .into_iter()
                .filter(|p| !tried.contains(&p.anchor().id))
                .collect();
            if plans.is_empty() {
                break;
            }
            tried.extend(plans.iter().map(|p| p.anchor().id));
            if self.try_wrap_plans(&plans) {
                done += plans.len();
                continue;
            }
            if plans.len() == 1 {
                continue;
            }
            // One hot block should not veto the others.
            for p in plans {
                if self.try_wrap_plans(std::slice::from_ref(&p)) {
                    done += 1;
                }
            }
        }
        done
    }

    /// [`Self::try_clamp_plans`]'s gates: no block's half-register peak
    /// grows past the program's and the scalar SSA peak does not grow at all.
    fn try_wrap_plans(&mut self, plans: &[WrapPlan]) -> bool {
        let Some(scalars) = scalar_peak(self) else {
            return false;
        };
        let fits = self.checked_rewrite(|m| {
            m.drop_stale_edges();
            let Some(before) = widening_peaks(m) else {
                return false;
            };
            let trial = WidenTrial::new(m);
            let split: Vec<_> = plans.iter().map(|p| (p.b, m.apply_wrap_plan(p))).collect();
            // Stricter than the trial: the split block's parts each keep the
            // block's own peak, not just the program's (W11D saw later passes
            // turn program-peak slack into +1..+3 at the DXIL level).
            let local = widening_peaks(m).is_some_and(|after| {
                split
                    .iter()
                    .all(|&(b, new)| new.into_iter().chain([b]).all(|x| after[x] <= before[b]))
            });
            local && trial.finish(m) && scalar_peak(m).is_some_and(|after| after <= scalars)
        });
        self.whole_quad.retain(|&b| b < self.blocks.len());
        fits
    }

    /// DCE empties unreachable blocks but can leave their branches to live
    /// phis that no longer name them; the writer omits such blocks, yet
    /// [`Self::ssa_check`] (and so every checked CFG rewrite) refuses the
    /// module. Inside a trial, end each such empty unreached block with
    /// `ret` instead, as `try_late_reuse` does (`LARP_LOAD_VEC_STALE`, on
    /// unless `0`, `off` or `false`). Reached code is never touched. Only
    /// [`Self::try_wrap_plans`] uses it: on the hot corpus W11D's clamped
    /// trials it unblocks save no fast-path read and cost a peak register.
    fn drop_stale_edges(&mut self) {
        if !stale_edges_on() || self.ssa_check() != Err(super::opt::trial::Malformed::Predecessors)
        {
            return;
        }
        let tree = self.dominator_tree();
        for (b, block) in self.blocks.iter_mut().enumerate() {
            if tree.idom[b] == usize::MAX && block.body.is_empty() && block.phis.is_empty() {
                block.term = Some(Term::Ret);
            }
        }
    }

    /// A plain raw view read: its function, handle, address and width.
    fn raw_plain(&self, id: u32) -> Option<(u32, V, V, u32)> {
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        let &[code, h, addr, unused, mask, align] = args.as_slice() else {
            return None;
        };
        if !matches!(
            self.funcs[*f as usize].name.as_str(),
            "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32"
        ) || self.raw_k(code) != Some(139)
            || !self.raw_undef(unused)
            || self.raw_k(align) != Some(4)
        {
            return None;
        }
        let width = match self.int_k(mask) {
            Some((8, 1)) => 1,
            Some((8, 3)) => 2,
            Some((8, 7)) => 3,
            _ => return None,
        };
        Some((*f, h, addr, width))
    }

    /// Values read outside their own block (phis read on the edge, or a
    /// later block) or reinterpreted by a bitcast. Such a lane would become
    /// a phi later passes could no longer sink or retype (Wave 11D).
    fn lane_escapes(&self) -> Vec<bool> {
        let mut home = vec![usize::MAX; self.insts.len()];
        for (b, block) in self.blocks.iter().enumerate() {
            for &id in block.phis.iter().chain(&block.body) {
                home[id as usize] = b;
            }
        }
        let mut escapes = vec![false; self.insts.len()];
        for (b, block) in self.blocks.iter().enumerate() {
            let mut note = |v: V, local: bool| {
                if let V::Inst(i) = v
                    && (!local || home[i as usize] != b)
                {
                    escapes[i as usize] = true;
                }
            };
            for &id in &block.phis {
                for_each_operand(&self.insts[id as usize].op, |v| note(v, false));
            }
            for &id in &block.body {
                let local = !matches!(self.insts[id as usize].op, Op::Cast(Cast::Bitcast, _));
                for_each_operand(&self.insts[id as usize].op, |v| note(v, local));
            }
            if let Some(Term::CondBr(c, ..)) = block.term {
                note(c, true);
            }
        }
        escapes
    }

    /// Every use of each raw read: its lane extracts, or `None` when any
    /// use is something else (metadata, a phi, a branch, another operand).
    fn lane_uses(&self) -> Vec<Option<Vec<(u32, u32)>>> {
        let mut uses: Vec<Option<Vec<(u32, u32)>>> = vec![Some(Vec::new()); self.insts.len()];
        for md in &self.mds {
            if let super::MdDef::Value(_, V::Inst(id)) = *md {
                uses[id as usize] = None;
            }
        }
        for block in &self.blocks {
            for &id in block.phis.iter().chain(&block.body) {
                match self.insts[id as usize].op {
                    Op::Extract(V::Inst(src), lane) if !block.phis.contains(&id) => {
                        if let Some(list) = &mut uses[src as usize] {
                            list.push((id, lane));
                        }
                    }
                    ref op => for_each_operand(op, |v| {
                        if let V::Inst(i) = v {
                            uses[i as usize] = None;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(i), ..)) = block.term {
                uses[i as usize] = None;
            }
        }
        uses
    }

    /// Each value's operand count (phis, bodies, branch conditions and
    /// metadata) and its last user (`u32::MAX` for metadata or a branch).
    fn single_users(&self) -> Vec<(u32, u32)> {
        let mut users = vec![(0u32, u32::MAX); self.insts.len()];
        let mut note = |v: V, user: u32| {
            if let V::Inst(i) = v {
                let slot = &mut users[i as usize];
                *slot = (slot.0.saturating_add(1), user);
            }
        };
        for md in &self.mds {
            if let super::MdDef::Value(_, v) = *md {
                note(v, u32::MAX);
            }
        }
        for block in &self.blocks {
            for &id in block.phis.iter().chain(&block.body) {
                for_each_operand(&self.insts[id as usize].op, |v| note(v, id));
            }
            if let Some(Term::CondBr(c, ..)) = block.term {
                note(c, u32::MAX);
            }
        }
        users
    }

    /// At most one plan per block: the group that saves the most reads.
    fn wrap_plans(&self) -> Vec<WrapPlan> {
        let reached = self.reached();
        let effects = self.effects();
        let mut facts = None;
        let mut uses = None;
        let mut escapes = None;
        let mut users = None;
        let span_limit = load_span();
        let mut uniform = None;
        // A slow arm already failed `S + d_min <= K` for its terms: its reads
        // never pay that guard again.
        let mut failed = vec![Vec::new(); self.blocks.len()];
        for block in &self.blocks {
            let Some(Term::CondBr(cond, _, slow)) = block.term else {
                continue;
            };
            if let Some(&Op::Cmp(pred::IULE, mut low, limit)) = self.raw_op(cond)
                && self.raw_k(limit).is_some()
            {
                // `apply_wrap_plan` subtracts the anchor's offset past `d_min`.
                if let Some(&Op::Bin(Bin::Sub, x, k)) = self.raw_op(low)
                    && self.raw_k(k).is_some()
                {
                    low = x;
                }
                let facts = facts.get_or_insert_with(|| self.raw_analysis(&reached));
                if let Some((terms, _)) = self.raw_address(low, facts) {
                    failed[slow].push(terms);
                }
            }
        }
        let mut plans = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] || block.body.len() < 2 {
                continue;
            }
            let mut epoch = 0;
            let mut groups = BTreeMap::<WrapKey, Vec<WrapRead>>::new();
            for (pos, &id) in block.body.iter().enumerate() {
                match self.insts[id as usize].op {
                    Op::Call(f, _) if effects[f as usize] != Effect::Writes => {}
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Call(..) => {
                        epoch += 1;
                        continue;
                    }
                    _ => continue,
                }
                let Some((f, handle, addr, width)) = self.raw_plain(id) else {
                    continue;
                };
                if self.raw_base(handle).is_none() {
                    continue;
                }
                let facts = facts.get_or_insert_with(|| self.raw_analysis(&reached));
                let Some((terms, delta)) = self.raw_address(addr, facts) else {
                    continue;
                };
                // Constant offsets have a static bound (the unguarded pass's);
                // runs reach at most a page past their base.
                if terms == [None; 4] || delta > 4096 || !delta.is_multiple_of(4) {
                    continue;
                }
                let uses = uses.get_or_insert_with(|| self.lane_uses());
                let Some(lanes) = uses[id as usize].as_ref() else {
                    continue;
                };
                let escapes = escapes.get_or_insert_with(|| self.lane_escapes());
                let users = users.get_or_insert_with(|| self.single_users());
                let later = &block.body[pos + 1..];
                // A lane read only where it is loaded, as loaded, stays a local
                // value. A lane whose one use is a bitcast in the block (the
                // f32 load the later retyping turns into an i32 one) carries
                // that bitcast into both arms: the phi then holds the i32
                // value itself, never an f32 one nothing can retype.
                let outs: Option<Vec<WrapOut>> = lanes
                    .iter()
                    .map(|&(out, lane)| {
                        if lane >= width || !later.contains(&out) {
                            return None;
                        }
                        if !escapes[out as usize] {
                            return Some(WrapOut { out, lane, cast: None });
                        }
                        let (1, user) = users[out as usize] else { return None };
                        (matches!(self.insts[user as usize].op, Op::Cast(Cast::Bitcast, V::Inst(src)) if src == out)
                            && !escapes[user as usize]
                            && later.contains(&user))
                        .then_some(WrapOut { out, lane, cast: Some(user) })
                    })
                    .collect();
                let Some(outs) = outs else { continue };
                if outs.is_empty() {
                    continue;
                }
                let key = WrapKey {
                    epoch,
                    f,
                    handle,
                    terms,
                };
                groups.entry(key).or_default().push(WrapRead {
                    id,
                    pos,
                    delta,
                    width,
                    addr,
                    outs,
                });
            }
            let facts = facts.as_ref();
            let mut best: Option<WrapPlan> = None;
            for (key, mut reads) in groups {
                if reads.len() < 2 || failed[b].contains(&key.terms) {
                    continue;
                }
                // A static bound leaves the run to the unguarded passes.
                let max: u64 = key
                    .terms
                    .into_iter()
                    .flatten()
                    .map(|v| u64::from(self.raw_facts(facts.unwrap(), v).max))
                    .sum();
                let top = reads.iter().map(WrapRead::end).max().unwrap();
                if max + u64::from(top) <= u64::from(u32::MAX) {
                    continue;
                }
                // A wave-uniform read is one request per warp (the guest's
                // scalar loads): a guard pays only for a whole record of them.
                let uni = uniform.get_or_insert_with(|| self.wave_uniformity());
                let least = if reads.iter().all(|r| uni.at(V::Inst(r.id), b)) {
                    4
                } else {
                    2
                };
                reads.sort_unstable_by_key(|r| (r.delta, r.pos));
                // Two reads of one offset (any widths) never share a run.
                reads.dedup_by_key(|r| r.delta);
                // Greedy left to right: extend while the next read starts
                // where the run ends and the run stays within four dwords.
                let mut runs: Vec<Vec<WrapRead>> = Vec::new();
                let mut run: Vec<WrapRead> = Vec::new();
                for r in reads {
                    let fits = run.last().is_some_and(|l| l.end() == r.delta)
                        && run.iter().map(|x| x.width).sum::<u32>() + r.width <= 4;
                    if !fits {
                        if run.len() > 1 {
                            runs.push(std::mem::take(&mut run));
                        }
                        run.clear();
                    }
                    run.push(r);
                }
                if run.len() > 1 {
                    runs.push(run);
                }
                // Nothing moves further up than the span: the diamond takes
                // the runs within it of its first read, later rounds the rest.
                let span = |run: &[WrapRead]| {
                    let lo = run.iter().map(|r| r.pos).min().unwrap();
                    (lo, run.iter().map(|r| r.pos).max().unwrap())
                };
                runs.retain(|run| {
                    let (lo, hi) = span(run);
                    hi - lo <= span_limit
                });
                runs.sort_unstable_by_key(|run| span(run).0);
                let Some(first) = runs.first().map(|run| span(run).0) else {
                    continue;
                };
                runs.retain(|run| span(run).1 - first <= span_limit);
                let plan = WrapPlan { b, key, runs };
                if plan.saved() < least || plan.fast_gain() < 1 {
                    continue;
                }
                if best.as_ref().is_none_or(|p| plan.saved() > p.saved()) {
                    best = Some(plan);
                }
            }
            plans.extend(best);
        }
        plans
    }

    /// Splits the plan's block; returns the tail, fast and slow blocks.
    fn apply_wrap_plan(&mut self, plan: &WrapPlan) -> [usize; 3] {
        let b = plan.b;
        let anchor = plan.anchor().clone();
        let f = plan.key.f;
        let members: Vec<WrapRead> = plan.members().cloned().collect();
        let start = self.blocks[b]
            .body
            .iter()
            .position(|&id| id == anchor.id)
            .unwrap();
        let tail = self.new_block();
        let fast = self.new_block();
        let slow = self.new_block();
        let mut body = self.blocks[b].body.split_off(start);
        let later: std::collections::HashSet<u32> = body.iter().copied().collect();
        body.retain(|&id| {
            !members
                .iter()
                .any(|r| id == r.id || r.outs.iter().any(|o| o.out == id || o.cast == Some(id)))
        });
        self.blocks[tail].body = body;
        self.blocks[tail].term = self.blocks[b].term.take();
        // Every lane that runs `b` runs its tail: a whole quad stays whole.
        if self.whole_quad.contains(&b) {
            self.whole_quad.insert(tail);
        }
        for &succ in successors(self.blocks[tail].term).iter() {
            for &phi in &self.blocks[succ].phis {
                if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                    for (_, from) in incoming {
                        if *from == b {
                            *from = tail;
                        }
                    }
                }
            }
        }

        // Every read's address is T + (d - d_min) (mod 2^32), with
        // T = addr - (d - d_min) of the first read: T + ext - 1 <= u32::MAX
        // proves that none wraps, nor any dword past one.
        let (d_min, ext) = plan.extent();
        let low = if anchor.delta == d_min {
            anchor.addr
        } else {
            let k = self.i32(anchor.delta - d_min);
            self.bin(b, Bin::Sub, anchor.addr, k)
        };
        let limit = self.i32(u32::MAX - (ext - 1));
        let safe = self.cmp(b, pred::IULE, low, limit);
        self.terminate(b, Term::CondBr(safe, fast, slow));

        let Op::Call(_, template) = self.insts[anchor.id as usize].op.clone() else {
            unreachable!()
        };
        let mut lanes = BTreeMap::new();
        for run in &plan.runs {
            let mut args = template.clone();
            args[2] = if run[0].delta == anchor.delta {
                anchor.addr
            } else {
                let k = self.i32(run[0].delta.wrapping_sub(anchor.delta));
                self.bin(fast, Bin::Add, anchor.addr, k)
            };
            let width: u32 = run.iter().map(|r| r.width).sum();
            args[4] = self.i8((1 << width) - 1);
            let wide = self.call(fast, V::Func(f), args);
            for r in run {
                let at = (r.delta - run[0].delta) / 4;
                for o in &r.outs {
                    let v = self.extract(fast, wide, at + o.lane);
                    lanes.insert(o.out, self.wrap_lane(fast, v, o));
                }
            }
        }
        for r in &members {
            let Op::Call(_, mut args) = self.insts[r.id as usize].op.clone() else {
                unreachable!()
            };
            if matches!(r.addr, V::Inst(a) if later.contains(&a)) {
                args[2] = if r.delta == anchor.delta {
                    anchor.addr
                } else {
                    let k = self.i32(r.delta.wrapping_sub(anchor.delta));
                    self.bin(slow, Bin::Add, anchor.addr, k)
                };
            }
            let single = self.call(slow, V::Func(f), args);
            for o in &r.outs {
                let v = self.extract(slow, single, o.lane);
                let v = self.wrap_lane(slow, v, o);
                let phi = o.cast.unwrap_or(o.out);
                self.set_phi(V::Inst(phi), vec![(lanes[&o.out], fast), (v, slow)]);
                self.blocks[tail].phis.push(phi);
            }
        }
        self.terminate(fast, Term::Br(tail));
        self.terminate(slow, Term::Br(tail));
        [tail, fast, slow]
    }

    /// A lane as its tail phi holds it: through the lane's bitcast, if any.
    fn wrap_lane(&mut self, block: usize, v: V, o: &WrapOut) -> V {
        match o.cast {
            Some(cast) => {
                let to = self.type_of(V::Inst(cast));
                self.cast(block, Cast::Bitcast, v, to)
            }
            None => v,
        }
    }
}

/// Whether a run of `width` dwords spread past [`MAX_SPAN`] in block `b`
/// keeps the block's occupancy: the `width - 1` lanes read early stay live
/// across the span on top of the block's peak.
fn long_span_fits(peaks: Option<&[usize]>, b: usize, width: usize) -> bool {
    let Some(&peak) = peaks.and_then(|p| p.get(b)) else {
        return true;
    };
    keeps_occupancy(peak, peak + (width - 1) * HALF_REG)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Base {
    Sum([Option<V>; 4]),
    Packed(V),
    Guest(V),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Attr;
    use crate::emit::shader::{SLOT_MEMORY, Shader};

    fn thread(s: &mut Shader) -> V {
        let x = s.m.i32(0);
        s.op(s.entry, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[x])
    }

    fn raw(s: &mut Shader, h: V, at: V, mask: u8, integer: bool) -> V {
        let (name, ret) = if integer {
            (
                "rawBufferLoad.i32",
                s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]),
            )
        } else {
            ("rawBufferLoad.f32", s.t.res_ret)
        };
        let unused = s.m.undef(s.t.i32);
        let mask = s.m.i8(mask);
        let align = s.m.i32(4);
        s.op(
            s.entry,
            name,
            Attr::ReadOnly,
            ret,
            139,
            &[h, at, unused, mask, align],
        )
    }

    fn scalar(s: &mut Shader, h: V, at: V) -> V {
        let r = raw(s, h, at, 1, false);
        s.m.extract(s.entry, r, 0)
    }

    fn loads(m: &Module) -> Vec<(u8, u32)> {
        m.blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter_map(|&id| {
                let Op::Call(f, args) = &m.insts[id as usize].op else {
                    return None;
                };
                m.funcs[*f as usize]
                    .name
                    .starts_with("dx.op.rawBufferLoad.")
                    .then(|| (m.int_k(args[4]).unwrap().1 as u8, m.raw_k(args[5]).unwrap()))
            })
            .collect()
    }

    #[test]
    fn alignment_accounts_for_low_bits_view_base_and_width() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let x = thread(&mut s);
        let slot = s.m.i32(9);
        let heap = s.heap_handle(b, slot, false, false, (11, 0));
        let sys = s.root_srv_handle(SLOT_MEMORY);
        let title = s.root_srv_handle(3);
        let uav = s.root_uav_handle(0);
        let three = s.m.i32(3);
        let four = s.m.i32(4);
        let eight = s.m.i32(8);
        let stride = s.m.i32(48);
        let mask = s.m.i32(!15);
        let x16 = s.m.bin(b, Bin::Shl, x, four);
        let x8 = s.m.bin(b, Bin::Shl, x, three);
        let masked = s.m.bin(b, Bin::And, x, mask);
        let plus8 = s.m.bin(b, Bin::Add, x16, eight);
        let plus4 = s.m.bin(b, Bin::Add, x16, four);
        let or8 = s.m.bin(b, Bin::Or, x16, eight);
        let mul = s.m.bin(b, Bin::Mul, stride, x);
        let biased = s.m.bin(b, Bin::Add, masked, x);
        for (h, at, lanes) in [
            (heap, x16, 15),
            (sys, x8, 15),
            (sys, masked, 15),
            (sys, plus8, 7),
            (sys, plus4, 15),
            (heap, or8, 15),
            (uav, mul, 15),
            (heap, biased, 15),
            (title, x16, 15),
            (heap, x16, 3),
            (heap, x16, 1),
        ] {
            raw(&mut s, h, at, lanes, false);
        }
        s.m.terminate(b, Term::Ret);
        assert_eq!(s.m.propagate_raw_alignment(), 7);
        assert_eq!(
            loads(&s.m),
            [
                (15, 16),
                (15, 8),
                (15, 16),
                (7, 8),
                (15, 4),
                (15, 8),
                (15, 16),
                (15, 4),
                (15, 4),
                (3, 8),
                (1, 4)
            ]
        );
        assert_eq!(s.m.propagate_raw_alignment(), 0);
    }

    #[test]
    fn exact_width_and_original_extracts_including_reversed_order() {
        for width in 2..=4 {
            for reversed in [false, true] {
                let mut s = Shader::new(false);
                let b = s.entry;
                let h = s.root_srv_handle(SLOT_MEMORY);
                let mut outputs = Vec::new();
                for i in 0..width {
                    let lane = if reversed { width - 1 - i } else { i };
                    let at = s.m.i32(lane * 4);
                    let word = scalar(&mut s, h, at);
                    outputs.push((word, lane));
                }
                s.m.terminate(b, Term::Ret);
                assert!(s.m.vectorize_raw_loads());
                assert_eq!(loads(&s.m), [((1 << width) - 1, 4)]);
                let Some(&Op::Extract(wide, _)) = s.m.raw_op(outputs[0].0) else {
                    panic!()
                };
                for (word, lane) in outputs {
                    assert!(
                        matches!(s.m.raw_op(word), Some(&Op::Extract(src, n)) if src == wide && n == lane)
                    );
                }
                let Some(Op::Call(_, args)) = s.m.raw_op(wide) else {
                    panic!()
                };
                let start = s.m.raw_binary(args[2], 40).map_or(args[2], |(x, _)| x);
                assert_eq!(s.m.raw_k(start), Some(0));
                assert_eq!(s.m.propagate_raw_alignment(), 1);
                assert_eq!(loads(&s.m)[0].1, if width == 2 { 8 } else { 16 });
                assert!(!s.m.vectorize_raw_loads());
                assert!(!s.m.write().is_empty());
            }
        }
    }

    #[test]
    fn stores_barriers_atomics_status_other_views_and_gaps_stop_a_run() {
        for case in 0..7 {
            let mut s = Shader::new(false);
            let b = s.entry;
            let h = s.root_uav_handle(0);
            let other = s.root_uav_handle(1);
            let zero = s.m.i32(0);
            let four = s.m.i32(4);
            let undef = s.m.undef(s.t.i32);
            let one = s.m.i8(1);
            let a = raw(&mut s, h, zero, 1, false);
            s.m.extract(b, a, 0);
            match case {
                0 => {
                    s.op(
                        b,
                        "rawBufferStore.i32",
                        Attr::NoUnwind,
                        s.t.void,
                        140,
                        &[other, zero, undef, zero, undef, undef, undef, one, four],
                    );
                }
                1 => {
                    s.op(b, "barrier", Attr::NoDuplicate, s.t.void, 80, &[four]);
                }
                2 => {
                    s.op(
                        b,
                        "atomicBinOp.i32",
                        Attr::NoUnwind,
                        s.t.i32,
                        78,
                        &[h, zero, zero, undef, undef, four],
                    );
                }
                3 => {
                    s.m.extract(b, a, 4);
                }
                _ => {}
            }
            let offset = if case == 5 { s.m.i32(8) } else { four };
            scalar(&mut s, if case == 4 { other } else { h }, offset);
            s.m.terminate(b, Term::Ret);
            assert_eq!(s.m.vectorize_raw_loads(), case == 6, "case {case}");
        }
    }

    #[test]
    fn rejects_wrap_changing_clamps_and_overlapping_or() {
        for case in 0..6 {
            let mut s = Shader::new(false);
            let b = s.entry;
            let h = s.root_srv_handle(SLOT_MEMORY);
            let x = thread(&mut s);
            let four = s.m.i32(4);
            let mask = s.m.i32(0xff);
            let small = s.m.bin(b, Bin::And, x, mask);
            let aligned = s.m.bin(b, Bin::Shl, small, four);
            let base = match case {
                0 => s.m.i32(0xffff_fffc),
                1 => x,
                2 => s.m.i32(RAW_LIMIT),
                3 => small,
                4 => aligned,
                _ => s.m.i32(RAW_LIMIT - 4),
            };
            let next = if case == 0 {
                s.m.i32(0)
            } else {
                s.m.bin(
                    b,
                    if matches!(case, 3 | 4) {
                        Bin::Or
                    } else {
                        Bin::Add
                    },
                    base,
                    four,
                )
            };
            scalar(&mut s, h, base);
            scalar(&mut s, h, next);
            s.m.terminate(b, Term::Ret);
            if case < 2 {
                // Exercise the raw 32-bit proof independently of Shader::op's clamp.
                let ids = s.m.blocks[b]
                    .body
                    .iter()
                    .copied()
                    .filter(|&id| s.m.raw_scalar(id).is_some())
                    .collect::<Vec<_>>();
                for (id, addr) in ids.into_iter().zip([base, next]) {
                    if let Op::Call(_, args) = &mut s.m.insts[id as usize].op {
                        args[2] = addr;
                    }
                }
            }
            assert_eq!(s.m.vectorize_raw_loads(), case >= 4, "case {case}");
        }
    }

    #[test]
    fn dynamic_view_clamp_must_be_inactive_for_every_lane() {
        for (width, top, bounded, expected) in [
            (2, 16, true, &[3][..]),
            (4, 24, true, &[15]),
            (2, 12, true, &[1, 1]),
            // The first three dwords fit. Only the fourth may saturate.
            (4, 20, true, &[7, 1]),
            (2, 8, true, &[1, 1]),
            (2, RAW_LIMIT, false, &[1, 1]),
        ] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let h = s.root_srv_handle(SLOT_MEMORY);
            let x = thread(&mut s);
            let mask = s.m.i32(12);
            let bias = if bounded { s.m.bin(b, Bin::And, x, mask) } else { x };
            let limit = s.m.i32(top);
            let clamp = s.m.bin(b, Bin::Sub, limit, bias);
            for lane in 0..width {
                let at = s.m.i32(lane * 4);
                let args = if lane == 0 { [clamp, at] } else { [at, clamp] };
                let clamped = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &args);
                let addr = s.m.bin(b, Bin::Add, clamped, bias);
                scalar(&mut s, h, addr);
            }
            s.m.terminate(b, Term::Ret);
            s.m.vectorize_raw_loads();
            let masks: Vec<_> = loads(&s.m).into_iter().map(|(mask, _)| mask).collect();
            assert_eq!(masks, expected, "width={width} top={top}");
            assert_eq!(s.m.ssa_check(), Ok(()));
        }
    }

    #[test]
    fn carry_select_requires_matching_sum_and_no_wrap() {
        for (bounded, reversed, merge) in [(true, false, true), (false, false, false), (true, true, false)] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let h = s.root_srv_handle(SLOT_MEMORY);
            let x = thread(&mut s);
            let mask = s.m.i32(12);
            let bias = if bounded { s.m.bin(b, Bin::And, x, mask) } else { x };
            scalar(&mut s, h, bias);
            let off = s.m.i32(4);
            let sum = s.m.bin(b, Bin::Add, bias, off);
            let carry = s.m.cmp(b, pred::IULT, sum, bias);
            let addr = if reversed {
                s.m.select(b, carry, sum, off)
            } else {
                s.m.select(b, carry, off, sum)
            };
            scalar(&mut s, h, addr);
            s.m.terminate(b, Term::Ret);
            assert_eq!(s.m.vectorize_raw_loads(), merge);
            assert_eq!(s.m.ssa_check(), Ok(()));
        }
    }

    #[test]
    fn shifted_umax_needs_a_bounded_bias() {
        for bounded in [false, true] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let h = s.root_srv_handle(SLOT_MEMORY);
            let shifts = s.root_srv_handle(if bounded { SLOT_SHIFTS } else { 2 });
            let zero = s.m.i32(0);
            let table = raw(&mut s, shifts, zero, 1, true);
            let shift = s.m.extract(b, table, 0);
            scalar(&mut s, h, shift); // folded shifted(0, shift)
            for k in [4, 8, 12] {
                let off = s.m.i32(k);
                let biased = s.m.bin(b, Bin::Add, off, shift);
                let at = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 39, &[off, biased]);
                scalar(&mut s, h, at);
            }
            s.m.terminate(b, Term::Ret);
            assert_eq!(s.m.vectorize_raw_loads(), bounded);
            assert_eq!(s.m.propagate_raw_alignment(), 0);
            if bounded {
                assert_eq!(loads(&s.m), [(1, 4), (15, 4)]);
            }
        }
    }

    #[test]
    fn span_limits_depend_on_wave_uniformity() {
        for (varying, span, merge) in [
            (true, 64, true),
            (true, 65, false),
            (false, 192, true),
            (false, 193, false),
        ] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let h = s.root_srv_handle(SLOT_MEMORY);
            let x = thread(&mut s);
            let mask = s.m.i32(0xff0);
            let base = if varying {
                s.m.bin(b, Bin::And, x, mask)
            } else {
                s.m.i32(0)
            };
            let four = s.m.i32(4);
            let next = s.m.bin(b, Bin::Add, base, four);
            scalar(&mut s, h, base);
            for _ in 0..span - 3 {
                s.m.bin(b, Bin::Add, x, four);
            }
            scalar(&mut s, h, next);
            s.m.terminate(b, Term::Ret);
            assert_eq!(
                s.m.vectorize_raw_loads(),
                merge,
                "varying={varying} span={span}"
            );
        }
    }

    #[test]
    fn long_span_budget_follows_the_register_cliffs() {
        let half = |regs: usize| regs * HALF_REG;
        assert!(long_span_fits(None, 0, 4));
        assert!(long_span_fits(Some(&[half(30)]), 0, 4));
        assert!(!long_span_fits(Some(&[half(40)]), 0, 2), "40 -> 41 registers loses warps");
        assert!(long_span_fits(Some(&[half(57)]), 0, 4), "57 -> 60 stays at 64");
        assert!(!long_span_fits(Some(&[half(64)]), 0, 2));
        assert!(long_span_fits(Some(&[half(30), half(64)]), 0, 2), "per block");
    }

    /// A uniform run spread over 100 instructions while `live` other
    /// values span the block: it combines exactly when the budget allows.
    #[test]
    fn long_uniform_spans_respect_block_pressure() {
        let (mut fitting, mut refused) = (0, 0);
        for live in (0..96).step_by(3) {
            let mut s = Shader::new(false);
            let b = s.entry;
            let h = s.root_srv_handle(SLOT_MEMORY);
            let x = thread(&mut s);
            let ptr = s.m.global("spill", s.t.i32, 3);
            let held: Vec<V> = (0..live).map(|_| s.m.load(b, ptr)).collect();
            let base = s.m.i32(0);
            let four = s.m.i32(4);
            let next = s.m.i32(4);
            scalar(&mut s, h, base);
            for _ in 0..97 {
                s.m.bin(b, Bin::Add, x, four);
            }
            scalar(&mut s, h, next);
            let mut acc = x;
            for v in held {
                acc = s.m.bin(b, Bin::Add, acc, v);
            }
            s.m.store(b, ptr, acc);
            s.m.terminate(b, Term::Ret);
            let fits = long_span_fits(block_register_peaks(&s.m).as_deref(), b, 2);
            assert_eq!(s.m.vectorize_raw_loads(), fits, "live={live}");
            if fits {
                fitting += 1;
            } else {
                refused += 1;
            }
        }
        assert!(fitting > 0 && refused > 0, "fitting={fitting} refused={refused}");
    }

    #[test]
    fn table_scan_preserves_wrapping_guest_words_and_successor_phis() {
        for (dynamic, barrier, expected) in [
            (true, true, 0),
            (false, true, 0),
            (true, false, 1),
            (false, false, 1),
        ] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let exit = s.m.new_block();
            let h = s.root_srv_handle(SLOT_TABLES);
            let root = thread(&mut s);
            let five = s.m.i32(5);
            let two = s.m.i32(2);
            let mut words = Vec::new();
            for n in 0..4 {
                if barrier && n != 0 {
                    s.op(b, "barrier", Attr::NoDuplicate, s.t.void, 80, &[two]);
                }
                let k = s.m.i32(32 * n);
                let addr = if dynamic {
                    s.m.bin(b, Bin::Add, root, k)
                } else {
                    root
                };
                let slot = s.m.bin(b, Bin::LShr, addr, five);
                let mut byte = s.m.bin(b, Bin::Shl, slot, two);
                if !dynamic && n != 0 {
                    let d = s.m.i32(4 * n);
                    byte = s.m.bin(b, Bin::Add, byte, d);
                }
                let r = raw(&mut s, h, byte, 1, true);
                words.push(s.m.extract(b, r, 0));
            }
            s.m.terminate(b, Term::Br(exit));
            let phi = s.m.phi(exit, s.t.i32);
            s.m.set_phi(phi, vec![(words[0], b)]);
            s.m.terminate(exit, Term::Ret);
            assert_eq!(s.m.join_table_words(), expected);
            if !barrier && dynamic {
                let Some(Term::CondBr(safe, wide, slow)) = s.m.term(b) else {
                    panic!()
                };
                let Some(&Op::Cmp(pred::IULE, byte, end)) = s.m.raw_op(safe) else {
                    panic!()
                };
                assert_eq!(s.m.raw_k(end), Some(TABLE_BYTES - 16));
                let Some(Term::Br(tail)) = s.m.term(wide) else {
                    panic!()
                };
                assert!(matches!(s.m.raw_op(phi),Some(Op::Phi(inc)) if inc == &[(words[0],tail)]));
                assert_eq!(s.m.blocks[tail].phis.len(), 4);
                assert_eq!(loads(&s.m), [(15, 4), (1, 4), (1, 4), (1, 4), (1, 4)]);
                let offsets: Vec<_> = s.m.blocks[slow]
                    .body
                    .iter()
                    .filter_map(|&id| s.m.raw_scalar(id).map(|r| r.2))
                    .collect();
                assert_eq!(offsets[0], byte);
                for (n, &off) in offsets.iter().enumerate().skip(1) {
                    let Some(&Op::Bin(Bin::And, sum, mask)) = s.m.raw_op(off) else {
                        panic!()
                    };
                    let Some(&Op::Bin(Bin::Add, base, d)) = s.m.raw_op(sum) else {
                        panic!()
                    };
                    assert_eq!(base, byte);
                    assert_eq!(s.m.raw_k(mask), Some(TABLE_BYTES - 1));
                    assert_eq!(s.m.raw_k(d), Some(4 * n as u32));
                }
            } else if !barrier {
                assert_eq!(s.m.blocks.len(), 2);
                assert_eq!(loads(&s.m), [(15, 4)]);
            }
            assert!(!s.m.write().is_empty());
        }
    }

    #[test]
    fn reverse_phi_chain_never_leaks_optimistic_alignment() {
        for length in [4, 40] {
            let mut s = Shader::new(false);
            let h = s.root_srv_handle(SLOT_MEMORY);
            let seed = s.m.i32(4);
            let chain: Vec<_> = (0..length)
                .map(|_| {
                    let block = s.m.new_block();
                    (block, s.m.phi(block, s.t.i32))
                })
                .collect();
            let mut prev = (s.entry, seed);
            for &(block, phi) in chain.iter().rev() {
                s.m.terminate(prev.0, Term::Br(block));
                s.m.set_phi(phi, vec![(prev.1, prev.0)]);
                prev = (block, phi);
            }
            let (last, at) = prev;
            let unused = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            s.op(
                last,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h, at, unused, mask, seed],
            );
            s.m.terminate(last, Term::Ret);
            let facts = s.m.raw_analysis(&s.m.reached());
            assert_eq!(
                s.m.raw_facts(&facts, at).zeros,
                if length == 4 { 2 } else { 0 }
            );
            assert_eq!(s.m.propagate_raw_alignment(), 0);
        }
    }

    #[test]
    fn unbounded_shift_table_index_cannot_prove_a_view_bias() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let shifts = s.root_srv_handle(SLOT_SHIFTS);
        let h = s.root_srv_handle(SLOT_MEMORY);
        let index = s.m.i32(4 * SLOT_STRIDES_COUNT);
        let r = raw(&mut s, shifts, index, 1, true);
        let bias = s.m.extract(b, r, 0);
        let four = s.m.i32(4);
        let next = s.m.bin(b, Bin::Add, bias, four);
        scalar(&mut s, h, bias);
        scalar(&mut s, h, next);
        s.m.terminate(b, Term::Ret);
        assert!(!s.m.vectorize_raw_loads());
    }

    #[test]
    fn does_not_cross_blocks_or_reinterpret_structured_offsets() {
        for structured in [false, true] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let h = s.root_srv_handle(3);
            let zero = s.m.i32(0);
            let four = s.m.i32(4);
            scalar(&mut s, h, zero);
            let next = if structured {
                b
            } else {
                let next = s.m.new_block();
                s.m.terminate(b, Term::Br(next));
                next
            };
            let mask = s.m.i8(1);
            let offset = if structured { zero } else { s.m.undef(s.t.i32) };
            let r = s.op(
                next,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h, four, offset, mask, four],
            );
            s.m.extract(next, r, 0);
            s.m.terminate(next, Term::Ret);
            assert!(!s.m.vectorize_raw_loads());
        }
    }

    #[test]
    fn tune_span_caps_even_short_runs_and_zero_vetoes_earlier_passes() {
        for (limit, merges) in [(0, false), (32, false), (64, true), (192, true)] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let h = s.root_srv_handle(SLOT_MEMORY);
            let zero = s.m.i32(0);
            let four = s.m.i32(4);
            scalar(&mut s, h, zero);
            for _ in 0..36 {
                s.m.bin(b, Bin::Add, zero, four);
            }
            scalar(&mut s, h, four);
            s.m.terminate(b, Term::Ret);
            assert_eq!(s.m.combine_with_span(false, limit) != 0, merges);
            assert_eq!(s.m.ssa_check(), Ok(()));
        }

        let _hash = crate::emit::by_hash::enter_hash(0x5e19_7ce9_5da2_d6ad);
        if crate::emit::by_hash::current_tune().is_some() {
            assert_eq!(load_span(), 0);
            let mut s = Shader::new(false);
            let h = s.root_srv_handle(SLOT_MEMORY);
            for off in [0, 4] {
                let at = s.m.i32(off);
                scalar(&mut s, h, at);
            }
            s.m.terminate(s.entry, Term::Ret);
            s.m.optimise(LOADS | super::super::opt::WIDE);
            assert_eq!(loads(&s.m), [(1, 4), (1, 4)]);
        }
    }

    #[test]
    fn cbv_loads_share_only_the_exact_typed_row() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let h = s.root_cbv_handle(0);
        let mut values = Vec::new();
        for (row, lane) in [(2, 0), (2, 1), (2, 2), (2, 3), (3, 0)] {
            let index = s.m.i32(row);
            let call = s.op(
                b,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                s.t.cbuf_ret,
                59,
                &[h, index],
            );
            values.push((call, s.m.extract(b, call, lane)));
        }
        let ptr = s.m.private_global("out", s.t.i32);
        for &(_, v) in &values {
            s.m.store(b, ptr, v);
        }
        s.m.terminate(b, Term::Ret);
        assert!(s.m.fuse_cbuffer_rows(false));
        for (n, &(_, v)) in values.iter().enumerate() {
            let row = if n < 4 { values[0].0 } else { values[4].0 };
            assert!(
                matches!(s.m.raw_op(v), Some(&Op::Extract(r, lane)) if r == row && lane == n as u32 % 4)
            );
        }
        assert!(!s.m.fuse_cbuffer_rows(false));
        assert_eq!(s.m.ssa_check(), Ok(()));
    }

    #[test]
    fn only_opt_in_growth_strictly_inside_an_occupancy_tier_fits() {
        for cliff in [32, 40, 48, 64, 80, 96, 128] {
            let k = cliff * HALF_REG;
            assert!(widening_fits(k, k, false));
            assert!(!widening_fits(k - 4, k - 2, false));
            assert!(widening_fits(k - 4, k - 2, true));
            assert!(!widening_fits(k - 4, k - 1, true));
            assert!(!widening_fits(k, k + 1, true));
        }
    }

    fn overlapping_run(held_count: usize) -> Module {
        let mut s = Shader::new(false);
        let b = s.entry;
        let h = s.root_srv_handle(SLOT_MEMORY);
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let far = s.m.i32(128);
        let ptr = s.m.private_global("held", s.t.f32);
        let first = scalar(&mut s, h, zero);
        let held: Vec<_> = (0..held_count).map(|_| s.m.load(b, ptr)).collect();
        let sum = held
            .into_iter()
            .fold(first, |a, v| s.m.bin(b, Bin::Add, a, v));
        let last = scalar(&mut s, h, four);
        let keep_handle = scalar(&mut s, h, far);
        let total = s.m.bin(b, Bin::Add, sum, last);
        let total = s.m.bin(b, Bin::Add, total, keep_handle);
        s.m.store(b, ptr, total);
        s.m.terminate(b, Term::Ret);
        s.m
    }

    #[test]
    fn a_hot_block_does_not_veto_an_independent_cold_run() {
        let mut m = overlapping_run(38);
        let b = m.new_block();
        m.blocks[0].term = Some(Term::Br(b));
        // Reuse the first scalar read's view and overload, with both
        // components demanded at once in the successor.
        let id = m.blocks[0].body.iter().copied().find(|&i| m.raw_scalar(i).is_some()).unwrap();
        let Op::Call(f, mut args) = m.insts[id as usize].op.clone() else { unreachable!() };
        let a = m.call(b, V::Func(f), args.clone());
        let x = m.extract(b, a, 0);
        args[2] = m.i32(4);
        let z = m.call(b, V::Func(f), args);
        let y = m.extract(b, z, 0);
        let sum = m.bin(b, Bin::Add, x, y);
        let ty = m.float();
        let out = m.private_global("sum", ty);
        m.store(b, out, sum);
        m.terminate(b, Term::Ret);
        let before = super::super::opt::pressure::widening_peaks(&m).unwrap();
        assert!(m.vectorize_raw_loads());
        assert_eq!(loads(&m), [(1, 4), (1, 4), (1, 4), (3, 4)]);
        let after = super::super::opt::pressure::widening_peaks(&m).unwrap();
        assert!(after.iter().zip(before).all(|(&new, old)| new <= old));
        assert_eq!(m.ssa_check(), Ok(()));
    }

    #[test]
    fn short_run_is_rolled_back_when_a_later_lane_would_cross_a_cliff() {
        let mut m = overlapping_run(38);
        let peak = |m: &Module| super::super::opt::pressure::widening_peaks(m).unwrap()[0];
        assert_eq!(peak(&m), 40 * HALF_REG);
        assert!(!m.vectorize_raw_loads());
        assert_eq!(loads(&m), [(1, 4); 3]);
        assert_eq!(peak(&m), 40 * HALF_REG);
        assert_eq!(m.ssa_check(), Ok(()));
    }

    #[test]
    fn wide_override_joins_four_i32_srv_words_across_lds_only() {
        for wide in [false, true] {
            for uav in [false, true] {
                crate::emit::with_e3_load_vec_wide(wide, || {
                    let mut s = Shader::new(false);
                    let b = s.entry;
                    let h = if uav { s.root_uav_handle(0) } else { s.root_srv_handle(SLOT_MEMORY) };
                    let zero = s.m.i32(0);
                    let arr = s.m.array(1, s.t.i32);
                    let lds = s.m.global("lds", arr, 3);
                    let ptr = s.m.element(b, lds, zero);
                    for lane in [2, 1, 0, 3] {
                        let at = s.m.i32(lane * 4);
                        let r = raw(&mut s, h, at, 1, true);
                        let x = s.m.extract(b, r, 0);
                        s.m.store(b, ptr, x);
                    }
                    s.m.terminate(b, Term::Ret);
                    let merged = wide && !uav;
                    assert_eq!(s.m.vectorize_raw_loads(), merged);
                    assert_eq!(loads(&s.m), if merged { vec![(15, 4)] } else { vec![(1, 4); 4] });
                    assert!(s.m.ssa_check().is_ok());
                });
            }
        }
    }

    #[test]
    fn wide_shift_guard_requires_uniform_single_use_and_repairs_successor_phis() {
        for (wide, varying, shared, integer) in [
            (true, false, false, false), (true, false, false, true),
            (false, false, false, true), (true, true, false, true), (true, false, true, true),
        ] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let exit = s.m.new_block();
            let zero = s.m.i32(0);
            let h = s.root_srv_handle(SLOT_SHIFTS);
            let gid = if varying {
                thread(&mut s)
            } else {
                s.op(b, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[zero])
            };
            let cond = s.m.cmp(b, pred::EQ, gid, zero);
            let r = raw(&mut s, h, zero, 1, integer);
            let x = s.m.extract(b, r, 0);
            let shift = if integer { x } else { s.m.cast(b, Cast::Bitcast, x, s.t.i32) };
            if shared {
                s.m.bin(b, Bin::Add, shift, gid);
            }
            let sel = s.m.select(b, cond, zero, shift);
            s.m.terminate(b, Term::Br(exit));
            let out = s.m.phi(exit, s.t.i32);
            s.m.set_phi(out, vec![(sel, b)]);
            s.m.terminate(exit, Term::Ret);
            crate::emit::with_e3_load_vec_wide(wide, || {
                s.m.optimize_raw_loads_and_alignment(LOADS);
            });
            assert!(s.m.ssa_check().is_ok());
            assert_eq!(s.m.blocks.len() == 4, wide && !varying && !shared);
            if let Some(Term::CondBr(c, join, slow)) = s.m.term(b) {
                assert_eq!(c, cond);
                assert!(matches!(r, V::Inst(id) if s.m.blocks[slow].body.contains(&id)));
                assert!(matches!(s.m.raw_op(out), Some(Op::Phi(v)) if v == &[(sel, join)]));
            }
        }
    }

    #[test]
    fn interleaved_shift_chains_keep_both_select_ids() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let zero = s.m.i32(0);
        let eight = s.m.i32(8);
        let h = s.root_srv_handle(SLOT_SHIFTS);
        let gid = s.op(b, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[zero]);
        let cond = s.m.cmp(b, pred::EQ, gid, zero);
        let values = [zero, eight].map(|off| {
            let r = raw(&mut s, h, off, 1, true);
            s.m.extract(b, r, 0)
        });
        let selections = values.map(|v| s.m.select(b, cond, zero, v));
        let sum = s.m.bin(b, Bin::Add, selections[0], selections[1]);
        let out = s.m.private_global("out", s.t.i32);
        s.m.store(b, out, sum);
        s.m.terminate(b, Term::Ret);
        assert!(super::super::d2::guard_in_heap_shifts(&mut s.m));
        assert!(s.m.ssa_check().is_ok());
        for v in selections {
            assert!(matches!(s.m.raw_op(v), Some(Op::Phi(..))));
        }
    }

    #[test]
    fn wide_switch_allows_only_bounded_pressure_growth() {
        const CHILD: &str = "LARP_TEST_WIDE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let test = std::thread::current().name().unwrap().to_owned();
            for setting in ["0", "1", "off"] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", &test])
                    .env(CHILD, setting)
                    .env("LARP_E3_LOAD_VEC_WIDE", setting)
                    .output()
                    .unwrap();
                assert!(
                    out.status.success()
                        && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                    "{}",
                    String::from_utf8_lossy(&out.stdout)
                );
            }
            return;
        }
        let enabled = std::env::var(CHILD).unwrap() == "1";
        assert_eq!(overlapping_run(35).vectorize_raw_loads(), enabled);
        assert!(!overlapping_run(37).vectorize_raw_loads());
        assert!(!overlapping_run(38).vectorize_raw_loads());
    }

    #[test]
    fn environment_gate() {
        // Test the real process switch without changing other tests' environment.
        let name = "LARP_LOAD_VEC_ALIGN";
        if std::env::var_os("LARP_TEST_RAW_CHILD").is_none() {
            let test = std::thread::current().name().unwrap().to_owned();
            for setting in [None, Some("0"), Some("off"), Some("FALSE")] {
                let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
                cmd.args(["--exact", &test])
                    .env("LARP_TEST_RAW_CHILD", "1")
                    .env_remove(name);
                if let Some(value) = setting {
                    cmd.env(name, value);
                }
                let out = cmd.output().unwrap();
                assert!(
                    out.status.success()
                        && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                    "setting {setting:?}: {} {}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            return;
        }
        let mut s = Shader::new(false);
        let h = s.root_srv_handle(SLOT_MEMORY);
        for k in [0, 4] {
            let at = s.m.i32(k);
            scalar(&mut s, h, at);
        }
        s.m.terminate(s.entry, Term::Ret);
        let enabled = std::env::var_os(name).is_none();
        assert_eq!(s.m.optimize_raw_loads_and_alignment(LOADS), enabled);
        if enabled {
            assert_eq!(loads(&s.m), [(3, 8)]);
        } else {
            assert_eq!(loads(&s.m), [(1, 4), (1, 4)]);
        }
    }

    // Wave 11D: guarded runs of clamped bindless reads.

    /// A scalar read at `UMin(base + k, lb) + bias`, as `share_view_shift_bounds`
    /// leaves it (without the host's outer `UMin(_, 0x7fff_ffc0)`).
    fn clamped_read(s: &mut Shader, h: V, base: V, k: u32, lb: V, bias: V) -> V {
        let b = s.entry;
        let at = if k == 0 {
            base
        } else {
            let k = s.m.i32(k);
            s.m.bin(b, Bin::Add, base, k)
        };
        let i32t = s.t.i32;
        let inner = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[at, lb]);
        let addr = s.m.bin(b, Bin::Add, inner, bias);
        let r = raw(s, h, addr, 1, false);
        let V::Inst(id) = r else { unreachable!() };
        if let Op::Call(_, args) = &mut s.m.insts[id as usize].op {
            args[2] = addr;
        }
        s.m.extract(b, r, 0)
    }

    /// A word nothing bounds: read from a buffer.
    fn unknown_word(s: &mut Shader, h: V, at: u32) -> V {
        let at = s.m.i32(at);
        let r = raw(s, h, at, 1, true);
        s.m.extract(s.entry, r, 0)
    }

    /// `count` consecutive clamped reads of a 60-byte record at an unbounded
    /// index (per lane, or the same in every lane), with a view shift of
    /// `(w >> 26) & 12` or a heap view's.
    fn record_reads(heap_bias: bool, per_lane: bool, count: u32) -> Shader {
        let mut s = Shader::new(false);
        let b = s.entry;
        let table = s.root_srv_handle(SLOT_MEMORY);
        let slot = s.m.i32(9);
        let h = s.heap_handle(b, slot, false, false, (11, 0));
        let mut index = unknown_word(&mut s, table, 0);
        if per_lane {
            let lane = thread(&mut s);
            index = s.m.bin(b, Bin::Add, index, lane);
        }
        let word = unknown_word(&mut s, table, 64);
        let sixty = s.m.i32(60);
        let base = s.m.bin(b, Bin::Mul, index, sixty);
        let (k26, k12) = (s.m.i32(26), s.m.i32(12));
        let shifted = s.m.bin(b, Bin::LShr, word, k26);
        let mut bias = s.m.bin(b, Bin::And, shifted, k12);
        if heap_bias {
            let (zero, four) = (s.m.i32(0), s.m.i32(4));
            let in_heap = s.m.cmp(b, pred::SLT, word, zero);
            let offset = s.m.bin(b, Bin::Shl, word, four);
            bias = s.m.select(b, in_heap, offset, bias);
        }
        let top = s.m.i32(0x7fff_ffc0);
        let lb = s.m.bin(b, Bin::Sub, top, bias);
        let mut sum = None;
        for k in (0..count).map(|n| 4 * n) {
            let v = clamped_read(&mut s, h, base, k, lb, bias);
            sum = Some(match sum {
                None => v,
                Some(acc) => s.m.bin(b, Bin::Add, acc, v),
            });
        }
        // The program's hottest point is later: sixteen words live at once.
        let words: Vec<V> = (0..16)
            .map(|n| unknown_word(&mut s, table, 128 + 16 * n))
            .collect();
        let mut total = s.m.cast(b, Cast::Bitcast, sum.unwrap(), s.t.i32);
        for w in words.into_iter().rev() {
            total = s.m.bin(b, Bin::Xor, total, w);
        }
        let out = s.root_uav_handle(0);
        let (zero, undef, mask, align) = (s.m.i32(0), s.m.undef(s.t.i32), s.m.i8(1), s.m.i32(4));
        let sum = total;
        let voidt = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            voidt,
            140,
            &[out, zero, undef, sum, sum, sum, sum, mask, align],
        );
        s.m.terminate(b, Term::Ret);
        s
    }

    fn with_clamp<R>(on: bool, f: impl FnOnce() -> R) -> R {
        crate::with_translation_setting(&CLAMP_OVERRIDE, Some(on), f)
    }

    /// Masks of the float view reads in block order.
    fn view_loads(m: &Module) -> Vec<Vec<u8>> {
        m.blocks
            .iter()
            .map(|blk| {
                blk.body
                    .iter()
                    .filter_map(|&id| {
                        let Op::Call(f, args) = &m.insts[id as usize].op else {
                            return None;
                        };
                        (m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32")
                            .then(|| m.int_k(args[4]).unwrap().1 as u8)
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn clamped_record_reads_load_once_behind_a_guard_and_keep_scalars_otherwise() {
        for heap_bias in [false, true] {
            with_clamp(true, || {
                let mut s = record_reads(heap_bias, true, 4);
                let blocks = s.m.blocks.len();
                // The unguarded pass cannot bound the record index.
                assert!(!s.m.vectorize_raw_loads());
                assert_eq!(s.m.combine_clamped_runs(), 1);
                assert_eq!(s.m.blocks.len(), blocks + 3);
                assert!(s.m.ssa_check().is_ok());
                let reads = view_loads(&s.m);
                // Entry, tail, fast arm (one Load4), slow arm (the four scalars).
                assert_eq!(reads[s.entry], [] as [u8; 0]);
                assert_eq!(reads[blocks + 1], [15]);
                assert_eq!(reads[blocks + 2], [1, 1, 1, 1]);
                let Some(Term::CondBr(V::Inst(c), fast, slow)) = s.m.blocks[s.entry].term else {
                    panic!("no guard")
                };
                assert_eq!((fast, slow), (blocks + 1, blocks + 2));
                // Check the actual emitted guard. A static bias needs the
                // distance to the last dword (12), a dynamic bias needs the
                // distance to its final byte (15) and an underflow test.
                let guard = &s.m.insts[c as usize].op;
                if heap_bias {
                    let &Op::Bin(Bin::And, fits, within) = guard else {
                        panic!("{guard:?}")
                    };
                    let Some(&Op::Cmp(pred::IUGE, most, k)) = s.m.raw_op(fits) else {
                        panic!()
                    };
                    let Some(&Op::Cmp(pred::IULE, _, limit)) = s.m.raw_op(within) else {
                        panic!()
                    };
                    assert_eq!(s.m.raw_k(k), Some(15));
                    assert!(
                        matches!(s.m.raw_op(limit), Some(&Op::Bin(Bin::Sub, a, b)) if (a, b) == (most, k))
                    );
                    let (lb, room) = s.m.raw_binary(most, 40).unwrap();
                    let Some(&Op::Bin(Bin::Sub, _, bias)) = s.m.raw_op(lb) else {
                        panic!()
                    };
                    assert!(matches!(s.m.raw_op(room), Some(&Op::Bin(Bin::Xor, x, mask))
                        if x == bias && s.m.raw_k(mask) == Some(u32::MAX)));
                } else {
                    let &Op::Cmp(pred::IULE, _, limit) = guard else {
                        panic!("{guard:?}")
                    };
                    let Some(&Op::Bin(Bin::Sub, _, k)) = s.m.raw_op(limit) else {
                        panic!()
                    };
                    assert_eq!(s.m.raw_k(k), Some(12));
                }
                // The tail reads the lanes through phis, in the original order.
                assert_eq!(s.m.blocks[blocks].phis.len(), 4);
                // The slow arm never takes a guard of its own.
                assert_eq!(s.m.combine_clamped_runs(), 0);
                s.m.drop_dead();
                s.m.write();
            });
        }
    }

    #[test]
    fn wave_uniform_clamped_reads_take_a_guard_only_for_a_whole_record() {
        with_clamp(true, || {
            // One Load4 of uniform words saves three requests per warp: no guard.
            let mut s = record_reads(false, false, 4);
            assert_eq!(s.m.combine_clamped_runs(), 0);
            // A record of eight saves six.
            let mut s = record_reads(false, false, 8);
            let blocks = s.m.blocks.len();
            assert_eq!(s.m.combine_clamped_runs(), 1);
            assert_eq!(view_loads(&s.m)[blocks + 1], [15, 15]);
            assert!(s.m.ssa_check().is_ok());
        });
    }

    #[test]
    fn clamped_runs_switch_off_leaves_the_scalars() {
        with_clamp(false, || {
            let mut s = record_reads(false, true, 4);
            let blocks = s.m.blocks.len();
            assert!(!s.m.optimize_raw_loads_and_alignment(LOADS));
            assert_eq!(s.m.blocks.len(), blocks);
            assert_eq!(view_loads(&s.m)[0], [1, 1, 1, 1]);
        });
    }

    #[test]
    fn clamped_guards_imply_the_scalar_addresses_without_wrapping() {
        // Mirrors `apply_clamp_plan`: reads at UMin(S + d, Lb) + bias (all
        // mod 2^32), T = S + d_min, the vector at T + bias.
        let scalar =
            |s: u32, d: u32, lb: u32, bias: u32| s.wrapping_add(d).min(lb).wrapping_add(bias);
        let general = |t: u32, lb: u32, bias: u32, span: u32| {
            let most = lb.min(!bias);
            most >= span + 3 && t <= most - (span + 3)
        };
        let edges = |v: &[u32]| {
            let mut out = Vec::new();
            for &x in v {
                for d in [0u32, 1, 3, 4, 12, 16, 60] {
                    out.extend([x.wrapping_add(d), x.wrapping_sub(d)]);
                }
            }
            out
        };
        let ss = edges(&[0, 100, 0x7fff_ff80, 0x7fff_ffc0, 0x8000_0000, u32::MAX]);
        let biases = edges(&[0, 12, 0x7fff_ffc0, 0x8000_0000, 0x9000_0000, u32::MAX]);
        let mut checked = 0;
        for &bias in &biases {
            let lb = 0x7fff_ffc0u32.wrapping_sub(bias);
            for &s in &ss {
                for (d0, width) in [(0u32, 4u32), (36, 3), (52, 2)] {
                    let span = 4 * (width - 1);
                    let t = s.wrapping_add(d0);
                    // The static form holds only where `raw_clamped` proves
                    // Lb = K - bias without wrapping and Lb + bias + 15 < 2^32.
                    let fixed = bias <= 12 && span <= lb && t <= lb - span;
                    for guard in [fixed, general(t, lb, bias, span)] {
                        if !guard {
                            continue;
                        }
                        let base = u64::from(t) + u64::from(bias);
                        assert!(base + 4 * u64::from(width) - 1 <= u64::from(u32::MAX));
                        for n in 0..width {
                            assert_eq!(
                                u64::from(scalar(s, d0 + 4 * n, lb, bias)),
                                base + 4 * u64::from(n)
                            );
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 1000, "{checked}");
    }

    // Wave 12G: guarded mixed-width runs on unbounded bases.

    fn with_mixed<R>(on: bool, f: impl FnOnce() -> R) -> R {
        crate::with_translation_setting(&MIXED_OVERRIDE, Some(on), f)
    }

    /// Plain reads of a 136-byte record at an unbounded (per-lane) index plus
    /// a view shift `(w >> 26) & 12`: `(offset, width)` each, every lane
    /// summed (scalars through an i32 bitcast when `cast`).
    fn plain_reads(reads: &[(u32, u8)], cast: bool) -> Shader {
        let mut s = Shader::new(false);
        let b = s.entry;
        let table = s.root_srv_handle(SLOT_MEMORY);
        let slot = s.m.i32(9);
        let h = s.heap_handle(b, slot, false, false, (11, 0));
        let index = unknown_word(&mut s, table, 0);
        let lane = thread(&mut s);
        let index = s.m.bin(b, Bin::Add, index, lane);
        let word = unknown_word(&mut s, table, 64);
        let stride = s.m.i32(136);
        let base = s.m.bin(b, Bin::Mul, index, stride);
        let (k26, k12) = (s.m.i32(26), s.m.i32(12));
        let shifted = s.m.bin(b, Bin::LShr, word, k26);
        let bias = s.m.bin(b, Bin::And, shifted, k12);
        let mut total = None;
        for &(k, width) in reads {
            let k = s.m.i32(k);
            let at = s.m.bin(b, Bin::Add, base, k);
            let at = s.m.bin(b, Bin::Add, at, bias);
            let r = raw(&mut s, h, at, (1 << width) - 1, false);
            let V::Inst(id) = r else { unreachable!() };
            if let Op::Call(_, args) = &mut s.m.insts[id as usize].op {
                args[2] = at;
            }
            for lane in 0..u32::from(width) {
                let v = s.m.extract(b, r, lane);
                let v = if cast {
                    s.m.cast(b, Cast::Bitcast, v, s.t.i32)
                } else {
                    s.m.cast(b, Cast::FpToUi, v, s.t.i32)
                };
                total = Some(match total {
                    None => v,
                    Some(acc) => s.m.bin(b, Bin::Xor, acc, v),
                });
            }
        }
        // The program's hottest point is later: sixteen words live at once.
        let words: Vec<V> = (0..16)
            .map(|n| unknown_word(&mut s, table, 128 + 16 * n))
            .collect();
        let mut total = total.unwrap();
        for w in words.into_iter().rev() {
            total = s.m.bin(b, Bin::Xor, total, w);
        }
        let out = s.root_uav_handle(0);
        let (zero, undef, mask, align) = (s.m.i32(0), s.m.undef(s.t.i32), s.m.i8(1), s.m.i32(4));
        let voidt = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            voidt,
            140,
            &[out, zero, undef, total, total, total, total, mask, align],
        );
        s.m.terminate(b, Term::Ret);
        s
    }

    #[test]
    fn mixed_unbounded_reads_load_once_behind_one_compare() {
        for cast in [false, true] {
            with_mixed(true, || {
                // Load2 at 16, scalar at 24, Load2 at 28 (out of order), scalar at 36.
                let mut s = plain_reads(&[(16, 2), (28, 2), (24, 1), (36, 1)], cast);
                let blocks = s.m.blocks.len();
                // The unguarded passes cannot bound the record index.
                assert!(!s.m.vectorize_raw_loads());
                assert_eq!(s.m.combine_clamped_runs(), 0);
                assert_eq!(s.m.combine_wrapping_runs(), 1, "cast {cast}");
                assert_eq!(s.m.ssa_check(), Ok(()));
                let reads = view_loads(&s.m);
                assert_eq!(reads[s.entry], [] as [u8; 0]);
                // Fast arm: 16..24 + 24 = Load3, 28..36 + 36 = Load3.
                assert_eq!(reads[blocks + 1], [7, 7]);
                assert_eq!(reads[blocks + 2], [3, 1, 3, 1]);
                let Some(Term::CondBr(V::Inst(c), fast, slow)) = s.m.blocks[s.entry].term else {
                    panic!("no guard")
                };
                assert_eq!((fast, slow), (blocks + 1, blocks + 2));
                let Op::Cmp(pred::IULE, _, limit) = s.m.insts[c as usize].op else {
                    panic!()
                };
                // Bytes 16..40 from d_min: T + 23 <= u32::MAX.
                assert_eq!(s.m.raw_k(limit), Some(u32::MAX - 23));
                // One phi per lane, the bitcast's value where there is one.
                assert_eq!(s.m.blocks[blocks].phis.len(), 6);
                let i32t = s.t.i32;
                for &phi in &s.m.blocks[blocks].phis {
                    assert_eq!(s.m.type_of(V::Inst(phi)) == i32t, cast);
                }
                // The slow arm never takes a guard of its own.
                assert_eq!(s.m.combine_wrapping_runs(), 0);
                s.m.drop_dead();
                s.m.write();
            });
        }
    }

    #[test]
    fn mixed_runs_switch_off_and_static_bounds_leave_the_reads() {
        with_mixed(false, || {
            let mut s = plain_reads(&[(16, 2), (28, 2), (24, 1), (36, 1)], false);
            let blocks = s.m.blocks.len();
            s.m.optimize_raw_loads_and_alignment(LOADS);
            assert_eq!(s.m.blocks.len(), blocks);
            assert_eq!(view_loads(&s.m)[0], [3, 3, 1, 1]);
        });
        with_mixed(true, || {
            // A single read, or reads with a gap, need no guard.
            for reads in [&[(16, 2)][..], &[(16, 2), (28, 1)]] {
                let mut s = plain_reads(reads, false);
                assert_eq!(s.m.combine_wrapping_runs(), 0);
            }
        });
    }

    #[test]
    fn guarded_loads_respect_ordering_and_switches_in_the_driver() {
        for clamped in [false, true] {
            for fence in [false, true] {
                let mut s = if clamped {
                    record_reads(true, true, 4)
                } else {
                    plain_reads(&[(16, 2), (28, 2), (24, 1), (36, 1)], false)
                };
                let b = s.entry;
                if fence {
                    // Separate the first two reads from the last two. Neither
                    // side alone saves enough reads to pay for the guard.
                    let mode = s.m.i32(3);
                    s.op(b, "barrier", Attr::NoDuplicate, s.t.void, 80, &[mode]);
                    let id = s.m.blocks[b].body.pop().unwrap();
                    let third = s.m.blocks[b]
                        .body
                        .iter()
                        .enumerate()
                        .filter(|(_, i)| {
                            matches!(s.m.insts[**i as usize].op, Op::Call(f, _) if
                            s.m.funcs[f as usize].name == "dx.op.rawBufferLoad.f32")
                        })
                        .nth(2)
                        .unwrap()
                        .0;
                    s.m.blocks[b].body.insert(third, id);
                }
                let before = s.m.blocks.len();
                with_mixed(!clamped, || {
                    with_clamp(clamped, || {
                        s.m.optimize_raw_loads_and_alignment(LOADS);
                    })
                });
                assert_eq!(
                    s.m.blocks.len() - before,
                    if fence { 0 } else { 3 },
                    "clamped={clamped}"
                );
                assert_eq!(s.m.verify(), Ok(()));
            }
        }
    }

    #[test]
    fn wrap_guards_imply_the_member_addresses_without_wrapping() {
        // Mirrors `apply_wrap_plan`: reads at S + d (mod 2^32), each of its
        // `w` dwords at (S + d) + 4j (mod 2^32); T = S + d_min, the vector
        // at T + 4n.
        let mut checked = 0;
        for s in [
            0u32,
            4,
            0x7fff_fff0,
            0xffff_ff00,
            0xffff_ffe0,
            0xffff_ffe8,
            0xffff_fff0,
            u32::MAX - 3,
        ] {
            for (reads, ext) in [
                (&[(0u32, 2u32), (8, 1), (12, 1)][..], 16u32),
                (&[(4, 1), (8, 3)], 16),
                (&[(8, 2), (16, 2)], 16),
            ] {
                let d_min = reads[0].0;
                let t = s.wrapping_add(d_min);
                if t > u32::MAX - (ext - 1) {
                    continue;
                }
                for &(d, w) in reads {
                    for j in 0..w {
                        let scalar = s.wrapping_add(d).wrapping_add(4 * j);
                        let vector = u64::from(t) + u64::from(d - d_min) + 4 * u64::from(j);
                        assert_eq!(u64::from(scalar), vector);
                    }
                }
                checked += 1;
            }
        }
        assert!(checked > 10, "{checked}");
    }

    #[test]
    fn ubfe_countbits_four_term_and_static_mixed_width_runs() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let h = s.root_srv_handle(SLOT_MEMORY);
        let tid = thread(&mut s);
        let (k0, k2, k4, k8, k12, k16, k32) = (
            s.m.i32(0),
            s.m.i32(2),
            s.m.i32(4),
            s.m.i32(8),
            s.m.i32(12),
            s.m.i32(16),
            s.m.i32(32),
        );
        let masked_tid = s.m.bin(b, Bin::And, tid, k12);
        let or_bound = s.m.bin(b, Bin::Or, masked_tid, k4);
        let ubfe0 = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 52, &[k0, k4, tid]);
        let ubfe_aligned = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 52, &[k8, k2, or_bound]);
        let ubfe_wrap = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 52, &[k4, k0, tid]);
        let cb = s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[tid]);
        let f16 = s.m.f32(1.0f32.to_bits());
        let half = s.op(b, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f16]);
        let wc = s.op(b, "waveGetLaneCount", Attr::ReadNone, i32t, 112, &[]);
        let ashr_nonneg = s.m.bin(b, Bin::AShr, or_bound, k2);
        let facts = s.m.raw_analysis(&s.m.reached());
        assert_eq!(s.m.raw_facts(&facts, or_bound).max, 12);
        assert_eq!(s.m.raw_facts(&facts, ubfe0).max, 0);
        assert_eq!(s.m.raw_facts(&facts, ubfe_aligned).max, 3);
        assert_eq!(s.m.raw_facts(&facts, ubfe_wrap).max, 15);
        assert_eq!(s.m.raw_facts(&facts, cb).max, 32);
        assert_eq!(s.m.raw_facts(&facts, half).max, 0xFFFF);
        assert_eq!(s.m.raw_facts(&facts, wc).max, 128);
        assert_eq!(s.m.raw_facts(&facts, ashr_nonneg).max, 3);

        // 3-term bounded address + mixed-width Load2 + Load2 -> Load4, Load2 + Load1 -> Load3.
        let t1 = s.m.bin(b, Bin::Shl, ubfe_wrap, k4);
        let t2 = s.m.bin(b, Bin::Shl, cb, k4);
        let t3 = s.m.bin(b, Bin::Shl, ashr_nonneg, k4);
        let base12 = s.m.bin(b, Bin::Add, t1, t2);
        let base123 = s.m.bin(b, Bin::Add, base12, t3);
        let off8 = s.m.bin(b, Bin::Add, base123, k8);
        let off16 = s.m.bin(b, Bin::Add, base123, k16);
        let k24 = s.m.i32(24);
        let off24 = s.m.bin(b, Bin::Add, base123, k24);
        let off32 = s.m.bin(b, Bin::Add, base123, k32);
        let _ = k0;
        let l0 = raw(&mut s, h, base123, 3, false);
        let e0 = s.m.extract(b, l0, 0);
        let e1 = s.m.extract(b, l0, 1);
        let l8 = raw(&mut s, h, off8, 3, false);
        let e2 = s.m.extract(b, l8, 0);
        let e3 = s.m.extract(b, l8, 1);
        let l16 = raw(&mut s, h, off16, 3, false);
        let f0 = s.m.extract(b, l16, 0);
        let f1 = s.m.extract(b, l16, 1);
        let l24 = raw(&mut s, h, off24, 1, false);
        let f2 = s.m.extract(b, l24, 0);
        let _keep = (e0, e1, e2, e3, f0, f1, f2, off32);
        s.m.terminate(b, Term::Ret);
        assert!(s.m.vectorize_raw_loads());
        assert_eq!(loads(&s.m), [(15, 4), (7, 4)]);
        assert!(matches!(s.m.raw_op(e2), Some(&Op::Extract(src, 2)) if src == l0));
        assert!(matches!(s.m.raw_op(e3), Some(&Op::Extract(src, 3)) if src == l0));
        assert!(matches!(s.m.raw_op(f2), Some(&Op::Extract(src, 2)) if src == l16));
        assert_eq!(s.m.ssa_check(), Ok(()));
    }
}
