//! `LARP_LDS_PRELOAD` (on unless `0`, `off` or `false`): loop-invariant,
//! group-uniform raw buffer reads staged once into group shared memory.
//!
//! Hot lighting and culling loops read the same small table entries on every
//! pass and every thread (a light's record, a tile's descriptor, the host's
//! slot tables). Each read is a raw buffer load through L1TEX, issued again on
//! every iteration. When the address of such a read depends only on constants,
//! the group's id, constant-buffer loads and other such reads (no thread id, no
//! phi, nothing a loop changes), the value is the same for every thread and
//! every pass: here the first warp of the group loads those dwords once in the
//! entry (one dword per lane, a batch of up to 32 reads per load instruction),
//! stores them to shared memory behind a group barrier, and every original
//! read becomes a shared-memory read of its slot.
//!
//! What it never does:
//! - read anything the original program could not: a read is moved to the
//!   entry only when the same read runs on every path from the entry, or when
//!   its buffer comes from the view heap through a handle the program creates
//!   on every path (a descriptor's bounds then make any address safe), or when
//!   its offset is provably inside one of the host's fixed-size tables;
//! - move a read past a store: no buffer of a program that stores to buffers,
//!   textures or atomics is staged, except the host's own read-only tables;
//! - add float arithmetic: only integer address arithmetic, exact casts and
//!   selects are recomputed, and the loaded bits are kept as `i32` (a float
//!   read is a bitcast of them), so `-0.0`, NaN payloads and denormals are
//!   bit-identical;
//! - lower occupancy: the shared memory added is capped so that, on both Ada
//!   (SM 8.9: 100 KB carve-out, 24 CTAs, 48 warps per SM) and Blackwell
//!   (SM 12.0: 100 KB, 32 CTAs, 48 warps), the number of resident groups that
//!   the group's warps and its existing shared memory allow stays the same,
//!   with at most 16 KB of shared memory per group in all;
//! - touch the program's own shared memory: the staged dwords follow it after
//!   a 64-byte guard band.
//!
//! The barrier runs in the entry, before any of the program's code, so every
//! thread of the group reaches it. A program it does not understand (not a
//! compute program, an unknown shared-memory declaration, a function type it
//! would need to redeclare differently, too few loop reads to pay for the
//! barrier) is left untouched: [`Module::preload_loop_uniform_lds`] plans every
//! change before it makes the first.
//!
//! Placement (for the coordinator): after the module passes and after any
//! change of the group's shape (`widen_thread_groups`, lane pairs), with the
//! host's thread-group size, for compute programs only, then `DEAD | FOLD`.
//! Afterwards block 0 holds only the staging's prologue (the program's former
//! entry code runs after the last barrier), so nothing may later append code
//! to block 0 that reads values of that former entry code.
//!
//! GPL-3.0-or-later adaptation of larp-more-better v0.6.1
//! `emit/bitcode/lds_preload.rs`, ported to Tequila's `Module` / `Op` IR.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::{Attr, Bin, Cast, Const, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred, successors};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_TABLES};

/// One NVIDIA SM generation's shared-memory occupancy rules.
struct SmTarget {
    /// Shared memory carve-out per SM, bytes.
    carveout: u32,
    /// Shared memory the driver reserves per resident CTA, bytes.
    reserved_per_cta: u32,
    /// Allocation granularity of a CTA's shared memory, bytes.
    granularity: u32,
    max_warps: u32,
    max_ctas: u32,
}

/// Ada Lovelace (RTX 40, SM 8.9).
const ADA_SM89: SmTarget = SmTarget {
    carveout: 100 * 1024,
    reserved_per_cta: 1024,
    granularity: 128,
    max_warps: 48,
    max_ctas: 24,
};
/// Blackwell (RTX 50, SM 12.0).
const BLACKWELL_SM120: SmTarget = SmTarget {
    carveout: 100 * 1024,
    reserved_per_cta: 1024,
    granularity: 128,
    max_warps: 48,
    max_ctas: 32,
};
const TARGETS: [SmTarget; 2] = [ADA_SM89, BLACKWELL_SM120];

const D3D12_MAX_LDS_BYTES: u32 = 32 * 1024;
/// Shared memory per group in all (the program's, the guard and the staging).
const HARD_MAX_TOTAL_LDS_BYTES: u32 = 16 * 1024;
const _: () = assert!(HARD_MAX_TOTAL_LDS_BYTES <= D3D12_MAX_LDS_BYTES);
/// 64-byte guard band between the program's shared memory and the staged
/// dwords, so a write just past the program's array cannot reach them.
const PRELOAD_GUARD_DWORDS: u32 = 16;
/// Loop reads the staging must replace to pay for its barrier.
const MIN_LOOP_UNIFORM_LOAD_SITES: usize = 16;
const MIN_UNIQUE_PRELOAD_DWORDS: u32 = 8;
/// One warp loads a batch: one read per lane.
const PRELOAD_WARP_LANES: u32 = 32;
/// Reads whose address needs more than this many staged rounds stay.
const MAX_STAGE: u8 = 2;
/// Programs past these sizes are left alone (bounded compile time).
const MAX_BLOCKS: usize = 4096;
const MAX_INSTS: usize = 1 << 20;
/// `dx.op.barrier` mode: group sync with a shared-memory fence.
const BARRIER_GROUP_LDS: u32 = 1 | 8;

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `LARP_LDS_PRELOAD` forced on or off (tests on this thread only).
#[cfg(test)]
pub(crate) fn with_lds_preload<R>(on: bool, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&FORCED, Some(on), f)
}

/// `LARP_LDS_PRELOAD`: on unless set to `0`, `off` or `false`.
pub(crate) fn lds_preload_on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::emit::lower::env_switch_on("LARP_LDS_PRELOAD"))
}

/// [`Module::preload_loop_uniform_lds`] when `LARP_LDS_PRELOAD` is on.
/// `threads` is the host's thread-group size; `lds` and `lds_dwords` are the
/// shader's shared-memory global and size, updated when the module changes.
pub(crate) fn run_lds_preload(
    m: &mut Module,
    threads: [u32; 3],
    lds: &mut Option<V>,
    lds_dwords: &mut u32,
) -> bool {
    lds_preload_on() && m.preload_loop_uniform_lds(threads, lds, lds_dwords)
}

/// The shared memory one target lets a group of `cta_threads` hold in all,
/// bytes, without fewer groups resident than its warps and `existing_dwords`
/// of shared memory allow.
fn target_lds_ceiling(t: &SmTarget, cta_threads: u32, existing_dwords: u32) -> u32 {
    if cta_threads == 0 || cta_threads > 1024 {
        return 0;
    }
    let warps = cta_threads.div_ceil(32);
    let by_warps = (t.max_warps / warps).min(t.max_ctas);
    if by_warps == 0 {
        return 0;
    }
    let existing_bytes = existing_dwords.saturating_mul(4);
    if existing_bytes >= HARD_MAX_TOTAL_LDS_BYTES {
        return 0;
    }
    let billed = existing_bytes.next_multiple_of(t.granularity) + t.reserved_per_cta;
    let ctas = (t.carveout / billed).clamp(1, by_warps);
    let per_cta = t.carveout / ctas;
    if per_cta <= t.reserved_per_cta {
        return 0;
    }
    ((per_cta - t.reserved_per_cta) & !(t.granularity - 1)).min(HARD_MAX_TOTAL_LDS_BYTES)
}

/// Shared memory a group of `cta_threads` with `existing_dwords` of its own may
/// hold in all, bytes: the least of every target's ceiling.
pub(crate) fn lds_preload_ceiling_bytes(cta_threads: u32, existing_dwords: u32) -> u32 {
    TARGETS
        .iter()
        .map(|t| target_lds_ceiling(t, cta_threads, existing_dwords))
        .min()
        .unwrap_or(0)
        .min(D3D12_MAX_LDS_BYTES)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct ExprId(u32);

/// Where a raw read reads: a bound buffer or a view-heap slot, by the
/// constants that name it (interned, so equal names are equal values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum SourceKey {
    Binding { bind: V, index: ExprId, props: V },
    Heap { slot: ExprId, props: V },
}

/// Reads one batch load can serve (a heap batch takes each lane's slot).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum SourceGroup {
    Binding { bind: V, index: ExprId, props: V, comps: u32 },
    Heap { props: V, comps: u32 },
}

/// A group-uniform, loop-invariant value, as the entry recomputes it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ExprDef {
    Const(V),
    /// `dx.op.cbufferLoadLegacy` through a bound constant buffer.
    CBufLoad { func: u32, bind: V, index: ExprId, props: V, reg: ExprId },
    /// Integer arithmetic.
    Bin { op: u8, a: ExprId, b: ExprId },
    Cast { ty: Ty, op: u8, v: ExprId },
    Cmp { pred: u8, a: ExprId, b: ExprId },
    Select { cond: ExprId, t: ExprId, f: ExprId },
    Extract { agg: ExprId, comp: u32 },
    /// A `ReadNone` integer `dx.op` (`groupId`, `binary.i32` min/max...).
    PureCall { func: u32, args: Vec<ExprId> },
    /// A dword of a staged read, read back from shared memory.
    PreloadDword { cand: u32, comp: u8, ty: Ty },
}

struct ExprTable {
    defs: Vec<ExprDef>,
    ids: HashMap<ExprDef, ExprId>,
    /// The staged round that can compute it (0: from the entry's values).
    stages: Vec<u8>,
}

impl ExprTable {
    fn new() -> Self {
        Self { defs: Vec::new(), ids: HashMap::new(), stages: Vec::new() }
    }

    fn intern(&mut self, def: ExprDef, stage: u8) -> ExprId {
        if let Some(&id) = self.ids.get(&def) {
            return id;
        }
        let id = ExprId(self.defs.len() as u32);
        self.ids.insert(def.clone(), id);
        self.defs.push(def);
        self.stages.push(stage);
        id
    }

    fn stage(&self, id: ExprId) -> u8 {
        self.stages[id.0 as usize]
    }

    fn def(&self, id: ExprId) -> &ExprDef {
        &self.defs[id.0 as usize]
    }
}

/// One distinct raw read (source and offset) and every instruction making it.
struct LoadCandidate {
    source: SourceKey,
    offset: ExprId,
    stage: u8,
    insts: Vec<u32>,
    min_align: u32,
    /// The widest component mask any of its reads loads.
    max_orig_mask: u8,
    /// The widest mask of its reads in blocks every path from the entry runs.
    pdom_orig_mask: u8,
}

struct Batch {
    group: SourceGroup,
    cands: Vec<usize>,
    num_comps: u32,
    min_align: u32,
    lds_base: u32,
}

/// The `dx.op` declarations the staging calls.
struct Decls {
    handle_ty: Ty,
    annotate: u32,
    from_binding: Option<u32>,
    from_heap: Option<u32>,
}

/// Everything [`apply`] changes, decided by [`plan`] before anything changes.
struct Plan {
    exprs: ExprTable,
    cands: Vec<LoadCandidate>,
    batches: [Vec<Batch>; MAX_STAGE as usize + 1],
    cand_slot: Vec<[u32; 4]>,
    /// Extract instruction -> its staged dword.
    rewrites: BTreeMap<u32, u32>,
    /// The staged reads, without a use once their extracts read shared memory.
    dead_loads: BTreeSet<u32>,
    total_dwords: u32,
    /// The shared-memory global to grow, if there is one yet.
    lds_global: Option<u32>,
    decls: Decls,
}

fn dwords_for_mask(m: u8) -> u32 {
    if m == 0 { 0 } else { 8 - m.leading_zeros() }
}

fn bin_from_code(code: u8) -> Option<Bin> {
    Some(match code {
        0 => Bin::Add,
        1 => Bin::Sub,
        2 => Bin::Mul,
        3 => Bin::UDiv,
        4 => Bin::SDiv,
        5 => Bin::URem,
        7 => Bin::Shl,
        8 => Bin::LShr,
        9 => Bin::AShr,
        10 => Bin::And,
        11 => Bin::Or,
        12 => Bin::Xor,
        _ => return None,
    })
}

fn cast_from_code(code: u8) -> Option<Cast> {
    Some(match code {
        0 => Cast::Trunc,
        1 => Cast::ZExt,
        2 => Cast::SExt,
        11 => Cast::Bitcast,
        _ => return None,
    })
}

fn func_name(m: &Module, f: u32) -> &str {
    m.funcs[f as usize].name.as_str()
}

fn is_int(m: &Module, ty: Ty) -> bool {
    matches!(m.types[ty.0 as usize], TypeDef::Int(_))
}

fn is_scalar(m: &Module, ty: Ty) -> bool {
    matches!(m.types[ty.0 as usize], TypeDef::Int(_) | TypeDef::Float)
}

fn is_undef(m: &Module, v: V) -> bool {
    matches!(v, V::Const(c) if matches!(m.consts[c as usize].1, Const::Undef))
}

/// The integer fields of a constant aggregate of `len` integers.
fn const_fields(m: &Module, v: V, len: usize) -> Option<Vec<i64>> {
    let V::Const(c) = v else { return None };
    let Const::Aggregate(fields) = &m.consts[c as usize].1 else {
        return None;
    };
    if fields.len() != len {
        return None;
    }
    fields
        .iter()
        .map(|&f| match m.consts.get(f as usize)?.1 {
            Const::Int(x) => Some(x),
            _ => None,
        })
        .collect()
}

/// The call `v` makes to `name` with opcode `opcode`: its function and
/// arguments after the opcode.
fn dx_call<'a>(m: &'a Module, v: V, name: &str, opcode: i64) -> Option<(u32, &'a [V])> {
    let V::Inst(i) = v else { return None };
    let Op::Call(f, args) = &m.insts[i as usize].op else {
        return None;
    };
    if func_name(m, *f) != name || m.int_value(*args.first()?) != Some(opcode) {
        return None;
    }
    Some((*f, &args[1..]))
}

/// A resource handle as `annotateHandle(createHandleFrom*(...), props)`.
enum HandleSource {
    /// Binding constant, index value, props constant.
    Binding { bind: V, index: V, props: V },
    /// Slot value, props constant.
    Heap { slot: V, props: V },
}

fn handle_source(m: &Module, h: V) -> Option<HandleSource> {
    let (_, ann) = dx_call(m, h, "dx.op.annotateHandle", 216)?;
    let &[made, props] = ann else { return None };
    const_fields(m, props, 2)?;
    if let Some((_, args)) = dx_call(m, made, "dx.op.createHandleFromBinding", 217) {
        let &[bind, index, nonuniform] = args else { return None };
        const_fields(m, bind, 4)?;
        if m.int_value(nonuniform) != Some(0) {
            return None;
        }
        return Some(HandleSource::Binding { bind, index, props });
    }
    let (_, args) = dx_call(m, made, "dx.op.createHandleFromHeap", 218)?;
    let &[slot, sampler, nonuniform] = args else { return None };
    if m.int_value(sampler) != Some(0) || m.int_value(nonuniform) != Some(0) {
        return None;
    }
    Some(HandleSource::Heap { slot, props })
}

/// Names of calls that write memory a raw read could see.
fn writes_memory(name: &str) -> bool {
    let Some(op) = name.strip_prefix("dx.op.") else {
        return false;
    };
    op.starts_with("bufferStore")
        || op.starts_with("rawBufferStore")
        || op.starts_with("textureStore")
        || op.starts_with("atomic")
        || op.starts_with("writeSamplerFeedback")
}

/// Calls only a non-compute program makes.
fn graphics_only(name: &str) -> bool {
    let Some(op) = name.strip_prefix("dx.op.") else {
        return false;
    };
    [
        "storeOutput",
        "loadInput",
        "storeVertexOutput",
        "storePrimitiveOutput",
        "setMeshOutputCounts",
        "emitIndices",
        "emitStream",
        "cutStream",
        "discard",
        "attributeAtVertex",
        "dispatchMesh",
    ]
    .iter()
    .any(|p| op.starts_with(p))
}

/// Pure integer `dx.op` overloads that may be recomputed in the entry.
fn pure_int_call(name: &str) -> bool {
    matches!(
        name,
        "dx.op.groupId.i32"
            | "dx.op.unary.i32"
            | "dx.op.binary.i32"
            | "dx.op.tertiary.i32"
            | "dx.op.unaryBits.i32"
    )
}

/// The program's shared memory: absent, one `[N x i32]` global `lds` in
/// address space 3, or a shape the staging does not extend.
enum LdsState {
    Absent,
    Valid { global: u32, dwords: u32 },
    Unsupported,
}

fn lds_state(m: &Module) -> LdsState {
    let mut found = None;
    for (idx, g) in m.globals.iter().enumerate() {
        if g.space != 3 {
            continue;
        }
        if found.is_some() || g.init.is_some() || g.name != "lds" {
            return LdsState::Unsupported;
        }
        let TypeDef::Array(len, elem) = m.types[g.ty.0 as usize] else {
            return LdsState::Unsupported;
        };
        if len == 0
            || m.types[elem.0 as usize] != TypeDef::Int(32)
            || m.types[g.ptr.0 as usize] != TypeDef::Ptr(g.ty, 3)
        {
            return LdsState::Unsupported;
        }
        found = Some((idx as u32, len));
    }
    match found {
        None => LdsState::Absent,
        Some((global, dwords)) => LdsState::Valid { global, dwords },
    }
}

/// A function the staging calls is declared, if at all, with the type it
/// needs (`ret`, `params`, by their definitions).
fn decl_compatible(m: &Module, name: &str, ret: &TypeDef, params: &[TypeDef]) -> bool {
    let Some(&f) = m.func_ids.get(name) else {
        return true;
    };
    let TypeDef::Func(r, ps) = &m.types[m.funcs[f as usize].ty.0 as usize] else {
        return false;
    };
    m.types[r.0 as usize] == *ret
        && ps.len() == params.len()
        && ps.iter().zip(params).all(|(p, want)| m.types[p.0 as usize] == *want)
}

/// Lowest power-of-two byte alignment of an expression's value (up to 16).
fn expr_byte_align(m: &Module, id: ExprId, exprs: &ExprTable, memo: &mut HashMap<ExprId, u32>) -> u32 {
    if let Some(&a) = memo.get(&id) {
        return a;
    }
    let align_of = |v: u64| if v == 0 { 16 } else { 1u32 << v.trailing_zeros().min(4) };
    let const_of = |e: ExprId| match exprs.def(e) {
        ExprDef::Const(v) => m.int_k(*v).map(|(_, k)| k),
        _ => None,
    };
    let res = match exprs.def(id) {
        ExprDef::Const(v) => m.int_k(*v).map(|(_, k)| align_of(k)).unwrap_or(1),
        &ExprDef::Bin { op, a, b } => {
            let (aa, ab) = (expr_byte_align(m, a, exprs, memo), expr_byte_align(m, b, exprs, memo));
            match bin_from_code(op) {
                Some(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor) => aa.min(ab),
                Some(Bin::Mul) => aa.saturating_mul(ab).min(16),
                Some(Bin::Shl) => match const_of(b) {
                    Some(sh) if sh < 32 => aa.saturating_mul(1 << sh.min(4)).min(16),
                    _ => 1,
                },
                Some(Bin::And) => aa.max(ab),
                _ => 1,
            }
        }
        &ExprDef::Cast { op, v, .. } => {
            if cast_from_code(op) == Some(Cast::ZExt) {
                expr_byte_align(m, v, exprs, memo)
            } else {
                1
            }
        }
        &ExprDef::Select { t, f, .. } => expr_byte_align(m, t, exprs, memo).min(expr_byte_align(m, f, exprs, memo)),
        ExprDef::PureCall { func, args } => {
            // `binary.i32` UMax / UMin of two aligned values is aligned;
            // `tertiary.i32` IMad / UMad preserves gcd alignment.
            if func_name(m, *func) == "dx.op.binary.i32"
                && let [op, a, b] = args.as_slice()
                && matches!(const_of(*op), Some(39 | 40))
            {
                let (a, b) = (*a, *b);
                expr_byte_align(m, a, exprs, memo).min(expr_byte_align(m, b, exprs, memo))
            } else if func_name(m, *func) == "dx.op.tertiary.i32"
                && let [op, a, b, c] = args.as_slice()
                && matches!(const_of(*op), Some(48 | 49))
            {
                let (a, b, c) = (*a, *b, *c);
                let prod = expr_byte_align(m, a, exprs, memo)
                    .saturating_mul(expr_byte_align(m, b, exprs, memo))
                    .min(16);
                prod.min(expr_byte_align(m, c, exprs, memo))
            } else {
                1
            }
        }
        _ => 1,
    };
    memo.insert(id, res);
    res
}

/// An upper bound of an expression's value as an unsigned 32-bit integer.
fn expr_u32_max(m: &Module, id: ExprId, exprs: &ExprTable, memo: &mut HashMap<ExprId, u64>) -> u64 {
    if let Some(&hi) = memo.get(&id) {
        return hi;
    }
    let full = u64::from(u32::MAX);
    let const_of = |e: ExprId| match exprs.def(e) {
        ExprDef::Const(v) => m.int_k(*v).map(|(_, k)| k),
        _ => None,
    };
    let res = match exprs.def(id) {
        ExprDef::Const(v) => m.int_k(*v).map(|(_, k)| k & full).unwrap_or(full),
        &ExprDef::Bin { op, a, b } => {
            let (ha, hb) = (expr_u32_max(m, a, exprs, memo), expr_u32_max(m, b, exprs, memo));
            match bin_from_code(op) {
                Some(Bin::And) => ha.min(hb),
                Some(Bin::LShr) => match const_of(b) {
                    Some(sh) if sh < 32 => ha >> sh,
                    _ => full,
                },
                Some(Bin::Shl) => match const_of(b) {
                    Some(sh) if sh < 32 && (ha << sh) <= full => ha << sh,
                    _ => full,
                },
                Some(Bin::Add) if ha + hb <= full => ha + hb,
                Some(Bin::Mul) => ha.checked_mul(hb).filter(|&p| p <= full).unwrap_or(full),
                Some(Bin::Or | Bin::Xor) => {
                    let up = |x: u64| u64::from(u32::MAX.checked_shr((x as u32).leading_zeros()).unwrap_or(0));
                    (up(ha) | up(hb)).min(full)
                }
                _ => full,
            }
        }
        &ExprDef::Cast { op, v, .. } => match cast_from_code(op) {
            Some(Cast::ZExt) => expr_u32_max(m, v, exprs, memo),
            _ => full,
        },
        &ExprDef::Select { t, f, .. } => expr_u32_max(m, t, exprs, memo).max(expr_u32_max(m, f, exprs, memo)),
        ExprDef::PureCall { func, args } => {
            let name = func_name(m, *func);
            match (name, args.as_slice()) {
                // `binary.i32` UMin (40) / UMax (39).
                ("dx.op.binary.i32", [op, a, b]) if const_of(*op) == Some(40) => {
                    let (a, b) = (*a, *b);
                    expr_u32_max(m, a, exprs, memo).min(expr_u32_max(m, b, exprs, memo))
                }
                ("dx.op.binary.i32", [op, a, b]) if const_of(*op) == Some(39) => {
                    let (a, b) = (*a, *b);
                    expr_u32_max(m, a, exprs, memo).max(expr_u32_max(m, b, exprs, memo))
                }
                // `tertiary.i32` UMad (49): a * b + c without overflow.
                ("dx.op.tertiary.i32", [op, a, b, c]) if const_of(*op) == Some(49) => {
                    let (a, b, c) = (*a, *b, *c);
                    let (ha, hb, hc) = (
                        expr_u32_max(m, a, exprs, memo),
                        expr_u32_max(m, b, exprs, memo),
                        expr_u32_max(m, c, exprs, memo),
                    );
                    ha.checked_mul(hb)
                        .and_then(|p| p.checked_add(hc))
                        .filter(|&v| v <= full)
                        .unwrap_or(full)
                }
                // `tertiary.i32` Ubfe (52): width and offset taken mod 32.
                ("dx.op.tertiary.i32", [op, w, off, x]) if const_of(*op) == Some(52) => {
                    let (w, off, x) = (*w, *off, *x);
                    match const_of(w).map(|v| (v & 31) as u32) {
                        Some(0) => 0,
                        Some(w) => {
                            if let Some(o) = const_of(off).map(|v| (v & 31) as u32) {
                                let eff = w.min(32 - o);
                                let field_max = (1u64 << eff) - 1;
                                (expr_u32_max(m, x, exprs, memo) >> o).min(field_max)
                            } else {
                                (1u64 << w) - 1
                            }
                        }
                        None => full,
                    }
                }
                _ => full,
            }
        }
        _ => full,
    };
    memo.insert(id, res);
    res
}

/// Which blocks every path from the entry to a return passes through, asked
/// block by block (a search from the entry that avoids the block).
struct EntryPostdom<'a> {
    m: &'a Module,
    is_sink: Vec<bool>,
    cache: Vec<Option<bool>>,
}

impl<'a> EntryPostdom<'a> {
    fn new(m: &'a Module, rpo: &[usize], preds: &[Vec<usize>]) -> Option<Self> {
        let n = m.blocks.len();
        let mut reaches_ret = vec![false; n];
        let mut work = Vec::new();
        for &b in rpo {
            if matches!(m.blocks[b].term, Some(Term::Ret)) {
                reaches_ret[b] = true;
                work.push(b);
            }
        }
        while let Some(u) = work.pop() {
            for &p in &preds[u] {
                if !reaches_ret[p] {
                    reaches_ret[p] = true;
                    work.push(p);
                }
            }
        }
        if !reaches_ret[0] {
            return None;
        }
        let is_sink = (0..n)
            .map(|b| successors(m.blocks[b].term).is_empty() || !reaches_ret[b])
            .collect();
        Some(Self { m, is_sink, cache: vec![None; n] })
    }

    fn get(&mut self, cand: usize) -> bool {
        if cand == 0 {
            return true;
        }
        if let Some(r) = self.cache[cand] {
            return r;
        }
        let n = self.m.blocks.len();
        let mut seen = vec![false; n];
        seen[0] = true;
        seen[cand] = true;
        let mut stack = vec![0usize];
        let mut bypassed = false;
        while let Some(u) = stack.pop() {
            if self.is_sink[u] {
                bypassed = true;
                break;
            }
            for &s in successors(self.m.blocks[u].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        self.cache[cand] = Some(!bypassed);
        !bypassed
    }
}

/// The expression of an operand, if it has one.
fn val_expr(v: V, exprs: &mut ExprTable, inst_expr: &[Option<ExprId>]) -> Option<ExprId> {
    match v {
        V::Const(_) => Some(exprs.intern(ExprDef::Const(v), 0)),
        V::Inst(i) => inst_expr[i as usize],
        _ => None,
    }
}

/// Decides the staging for `m`, or why not (`None`), without changing it.
fn plan(m: &Module, threads: [u32; 3], lds_slot_global: Option<V>, lds_dwords: u32) -> Option<Plan> {
    let cta_threads = threads.iter().try_fold(1u32, |a, &t| a.checked_mul(t))?;
    if cta_threads <= PRELOAD_WARP_LANES || cta_threads > 1024 || m.pixel_stage {
        return None;
    }
    if m.blocks.is_empty() || m.blocks.len() > MAX_BLOCKS || m.insts.len() > MAX_INSTS {
        return None;
    }

    // The program's shared memory, as the shader and the module both see it.
    let (existing_dwords, lds_global) = match (lds_state(m), lds_slot_global) {
        (LdsState::Absent, None) => (lds_dwords, None),
        (LdsState::Valid { global, dwords }, Some(V::Global(g))) if g == global => (dwords.max(lds_dwords), Some(global)),
        _ => return None,
    };
    let max_lds_bytes = lds_preload_ceiling_bytes(cta_threads, existing_dwords);
    let guard = if existing_dwords > 0 { PRELOAD_GUARD_DWORDS } else { 0 };
    let base_dwords = existing_dwords.checked_add(guard)?;
    let base_bytes = base_dwords.checked_mul(4)?;
    if max_lds_bytes <= base_bytes {
        return None;
    }
    let budget_dwords = (max_lds_bytes - base_bytes) / 4;
    if budget_dwords < MIN_UNIQUE_PRELOAD_DWORDS {
        return None;
    }

    // A compute program, whose memory writes (if any) are known.
    let mut any_buf_stores = false;
    for blk in &m.blocks {
        for &i in &blk.body {
            if let Op::Call(f, _) = &m.insts[i as usize].op {
                let name = func_name(m, *f);
                if graphics_only(name) {
                    return None;
                }
                any_buf_stores |= writes_memory(name);
            }
        }
    }

    let (rpo, preds, idom) = m.analyze();
    if rpo.is_empty() || rpo[0] != 0 || !preds[0].is_empty() || m.blocks[0].term.is_none() {
        return None;
    }
    let mut postdom = EntryPostdom::new(m, &rpo, &preds)?;
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        if b == 0 || idom[b] == usize::MAX {
            return false;
        }
        b = idom[b];
    };

    // Natural loops (by back edges), and how deep each block sits.
    let n_blocks = m.blocks.len();
    let mut in_loop = vec![false; n_blocks];
    let mut loop_depth = vec![0u32; n_blocks];
    for &h in &rpo {
        let back: Vec<usize> = preds[h].iter().copied().filter(|&u| dominates(h, u)).collect();
        if back.is_empty() {
            continue;
        }
        let mut body = vec![false; n_blocks];
        body[h] = true;
        let mut stack = back;
        while let Some(u) = stack.pop() {
            if idom[u] == usize::MAX || body[u] {
                continue;
            }
            body[u] = true;
            stack.extend(preds[u].iter().copied().filter(|&p| !body[p]));
        }
        for b in 0..n_blocks {
            if body[b] {
                in_loop[b] = true;
                loop_depth[b] = loop_depth[b].saturating_add(1);
            }
        }
    }
    if !in_loop.iter().any(|&x| x) {
        return None;
    }

    // Who reads each value: extracts of the first four components (in
    // reached blocks), or anything else.
    let n_insts = m.insts.len();
    let mut reached = vec![false; n_blocks];
    for &b in &rpo {
        reached[b] = true;
    }
    let mut inst_block: Vec<Option<usize>> = vec![None; n_insts];
    let mut non_extract_use = vec![false; n_insts];
    let mut extract_users: Vec<Vec<(usize, u32, u8)>> = vec![Vec::new(); n_insts];
    for b in 0..n_blocks {
        let blk = &m.blocks[b];
        for &i in blk.phis.iter().chain(&blk.body) {
            if reached[b] {
                inst_block[i as usize] = Some(b);
            }
        }
        for &p in &blk.phis {
            for_each_operand(&m.insts[p as usize].op, |v| {
                if let V::Inst(k) = v {
                    non_extract_use[k as usize] = true;
                }
            });
        }
        for &i in &blk.body {
            match &m.insts[i as usize].op {
                &Op::Extract(V::Inst(src), comp) if comp < 4 && reached[b] => {
                    extract_users[src as usize].push((b, i, comp as u8));
                }
                op => for_each_operand(op, |v| {
                    if let V::Inst(k) = v {
                        non_extract_use[k as usize] = true;
                    }
                }),
            }
        }
        if let Some(Term::CondBr(V::Inst(k), ..)) = blk.term {
            non_extract_use[k as usize] = true;
        }
    }

    // The group-uniform, loop-invariant values, and the raw reads at them.
    let mut exprs = ExprTable::new();
    let mut inst_expr: Vec<Option<ExprId>> = vec![None; n_insts];
    let mut inst_cand: Vec<Option<u32>> = vec![None; n_insts];
    let mut cands: Vec<LoadCandidate> = Vec::new();
    let mut cand_ids: HashMap<(SourceKey, ExprId), u32> = HashMap::new();
    let mut pdom_cbuf: BTreeSet<ExprId> = BTreeSet::new();
    let mut pdom_sources: BTreeSet<SourceKey> = BTreeSet::new();
    let mut decls = Decls { handle_ty: Ty(0), annotate: u32::MAX, from_binding: None, from_heap: None };

    for _pass in 0..4 {
        let mut changed = false;
        for &b in &rpo {
            for &i in &m.blocks[b].body {
                let iu = i as usize;
                if inst_expr[iu].is_some() || inst_cand[iu].is_some() {
                    continue;
                }
                let ty = m.insts[iu].ty;
                let def = match &m.insts[iu].op {
                    &Op::Bin(op, a, c) => {
                        if !is_int(m, ty) || bin_from_code(op as u8) != Some(op) {
                            continue;
                        }
                        // Divisions only by constants that cannot trap.
                        let k = m.int_value(c);
                        let safe = match op {
                            Bin::UDiv | Bin::URem => k.is_some_and(|k| k != 0),
                            Bin::SDiv => k.is_some_and(|k| k != 0 && k != -1),
                            _ => true,
                        };
                        let (Some(ea), Some(eb)) = (val_expr(a, &mut exprs, &inst_expr), val_expr(c, &mut exprs, &inst_expr)) else {
                            continue;
                        };
                        if !safe {
                            continue;
                        }
                        let (ea, eb) = if matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor) && eb < ea {
                            (eb, ea)
                        } else {
                            (ea, eb)
                        };
                        (ExprDef::Bin { op: op as u8, a: ea, b: eb }, exprs.stage(ea).max(exprs.stage(eb)))
                    }
                    &Op::Cast(op, a) => {
                        let from = m.type_of(a);
                        let exact = match op {
                            Cast::Trunc | Cast::ZExt | Cast::SExt => is_int(m, ty) && is_int(m, from),
                            Cast::Bitcast => is_scalar(m, ty) && is_scalar(m, from),
                            _ => false,
                        };
                        let Some(ea) = val_expr(a, &mut exprs, &inst_expr).filter(|_| exact) else {
                            continue;
                        };
                        (ExprDef::Cast { ty, op: op as u8, v: ea }, exprs.stage(ea))
                    }
                    &Op::Cmp(p, a, c) => {
                        if !is_int(m, m.type_of(a)) {
                            continue;
                        }
                        let (Some(ea), Some(eb)) = (val_expr(a, &mut exprs, &inst_expr), val_expr(c, &mut exprs, &inst_expr)) else {
                            continue;
                        };
                        (ExprDef::Cmp { pred: p, a: ea, b: eb }, exprs.stage(ea).max(exprs.stage(eb)))
                    }
                    &Op::Select(c, t, f) => {
                        if !is_scalar(m, ty) {
                            continue;
                        }
                        let (Some(ec), Some(et), Some(ef)) = (
                            val_expr(c, &mut exprs, &inst_expr),
                            val_expr(t, &mut exprs, &inst_expr),
                            val_expr(f, &mut exprs, &inst_expr),
                        ) else {
                            continue;
                        };
                        let st = exprs.stage(ec).max(exprs.stage(et)).max(exprs.stage(ef));
                        (ExprDef::Select { cond: ec, t: et, f: ef }, st)
                    }
                    &Op::Extract(agg, comp) => {
                        if let V::Inst(src) = agg
                            && let Some(cand) = inst_cand[src as usize]
                        {
                            let load_st = cands[cand as usize].stage;
                            if load_st < MAX_STAGE + 1 && comp < 4 && is_scalar(m, ty) {
                                (ExprDef::PreloadDword { cand, comp: comp as u8, ty }, load_st + 1)
                            } else {
                                continue;
                            }
                        } else {
                            let Some(e) = val_expr(agg, &mut exprs, &inst_expr) else {
                                continue;
                            };
                            (ExprDef::Extract { agg: e, comp }, exprs.stage(e))
                        }
                    }
                    Op::Call(f, args) => {
                        let (f, name) = (*f, func_name(m, *f));
                        if name == "dx.op.cbufferLoadLegacy.i32" || name == "dx.op.cbufferLoadLegacy.f32" {
                            // A constant-buffer row through a bound CBV, read on every path.
                            let &[code, h, reg] = args.as_slice() else { continue };
                            if m.int_value(code) != Some(59) {
                                continue;
                            }
                            let Some(HandleSource::Binding { bind, index, props }) = handle_source(m, h) else {
                                continue;
                            };
                            if const_fields(m, bind, 4).is_none_or(|b| b[3] != 2) {
                                continue;
                            }
                            let (Some(ei), Some(er)) = (val_expr(index, &mut exprs, &inst_expr), val_expr(reg, &mut exprs, &inst_expr)) else {
                                continue;
                            };
                            let st = exprs.stage(ei).max(exprs.stage(er));
                            let def = ExprDef::CBufLoad { func: f, bind, index: ei, props, reg: er };
                            if postdom.get(b) {
                                let id = exprs.intern(def, st);
                                pdom_cbuf.insert(id);
                                inst_expr[iu] = Some(id);
                                changed = true;
                            } else if let Some(&id) = exprs.ids.get(&def)
                                && pdom_cbuf.contains(&id)
                            {
                                inst_expr[iu] = Some(id);
                                changed = true;
                            }
                            continue;
                        }
                        if pure_int_call(name) && is_int(m, ty) && m.funcs[f as usize].attr == Some(Attr::ReadNone) {
                            let mut ea = Vec::with_capacity(args.len());
                            for &a in args {
                                let Some(e) = val_expr(a, &mut exprs, &inst_expr) else { break };
                                ea.push(e);
                            }
                            if ea.len() != args.len() {
                                continue;
                            }
                            let st = ea.iter().map(|&e| exprs.stage(e)).max().unwrap_or(0);
                            (ExprDef::PureCall { func: f, args: ea }, st)
                        } else if name == "dx.op.rawBufferLoad.f32" || name == "dx.op.rawBufferLoad.i32" {
                            let Some((source, offset, st, align, mask, src)) =
                                classify_raw_load(m, args, any_buf_stores, &mut exprs, &inst_expr)
                            else {
                                continue;
                            };
                            // The handle's declarations, for the batch loads.
                            let Some((ann, made)) = handle_funcs(m, args[1]) else { continue };
                            decls.handle_ty = m.type_of(args[1]);
                            decls.annotate = ann;
                            match src {
                                HandleKind::Binding => decls.from_binding = Some(made),
                                HandleKind::Heap => decls.from_heap = Some(made),
                            }
                            let pdom = postdom.get(b);
                            if pdom {
                                pdom_sources.insert(source);
                            }
                            if st <= MAX_STAGE && !non_extract_use[iu] && !extract_users[iu].is_empty() {
                                let pdom_mask = if pdom { mask } else { 0 };
                                let key = (source, offset);
                                let id = if let Some(&id) = cand_ids.get(&key) {
                                    let c = &mut cands[id as usize];
                                    c.insts.push(i);
                                    c.min_align = c.min_align.min(align);
                                    c.max_orig_mask = c.max_orig_mask.max(mask);
                                    c.pdom_orig_mask = c.pdom_orig_mask.max(pdom_mask);
                                    id
                                } else {
                                    let id = cands.len() as u32;
                                    cands.push(LoadCandidate {
                                        source,
                                        offset,
                                        stage: st,
                                        insts: vec![i],
                                        min_align: align,
                                        max_orig_mask: mask,
                                        pdom_orig_mask: pdom_mask,
                                    });
                                    cand_ids.insert(key, id);
                                    id
                                };
                                inst_cand[iu] = Some(id);
                                changed = true;
                            }
                            continue;
                        } else {
                            continue;
                        }
                    }
                    _ => continue,
                };
                let (def, st) = def;
                inst_expr[iu] = Some(exprs.intern(def, st));
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if cands.is_empty() {
        return None;
    }

    // How often each read runs in a loop, and which components it needs.
    let n_cands = cands.len();
    let mut loop_sites = vec![0usize; n_cands];
    let mut loop_weight = vec![0u64; n_cands];
    let mut needed_mask = vec![0u8; n_cands];
    for (cid, cand) in cands.iter().enumerate() {
        for &load in &cand.insts {
            let b_load = inst_block[load as usize].unwrap_or(0);
            let mut used_in_loop = in_loop[b_load];
            for &(b_use, _, comp) in &extract_users[load as usize] {
                needed_mask[cid] |= 1 << comp;
                used_in_loop |= in_loop[b_use];
            }
            if used_in_loop {
                loop_sites[cid] += 1;
                loop_weight[cid] += 1u64 << loop_depth[b_load].clamp(1, 6);
            }
        }
    }

    // The staged reads a read's address needs (and the components of each).
    let collect_deps = |root: usize| -> BTreeMap<usize, u8> {
        let mut req: BTreeMap<usize, u8> = BTreeMap::new();
        let mut stack: Vec<ExprId> = Vec::new();
        let push_inputs = |c: &LoadCandidate, stack: &mut Vec<ExprId>| {
            stack.push(c.offset);
            match c.source {
                SourceKey::Binding { index, .. } => stack.push(index),
                SourceKey::Heap { slot, .. } => stack.push(slot),
            }
        };
        push_inputs(&cands[root], &mut stack);
        let mut seen = BTreeSet::new();
        while let Some(e) = stack.pop() {
            if !seen.insert(e) {
                continue;
            }
            match exprs.def(e) {
                ExprDef::Const(_) => {}
                &ExprDef::CBufLoad { index, reg, .. } => stack.extend([index, reg]),
                &ExprDef::Bin { a, b, .. } | &ExprDef::Cmp { a, b, .. } => stack.extend([a, b]),
                &ExprDef::Cast { v, .. } | &ExprDef::Extract { agg: v, .. } => stack.push(v),
                &ExprDef::Select { cond, t, f } => stack.extend([cond, t, f]),
                ExprDef::PureCall { args, .. } => stack.extend(args.iter().copied()),
                &ExprDef::PreloadDword { cand, comp, .. } => {
                    let entry = req.entry(cand as usize).or_insert(0);
                    let first = *entry == 0;
                    *entry |= 1 << comp;
                    if first {
                        push_inputs(&cands[cand as usize], &mut stack);
                    }
                }
            }
        }
        req
    };

    // May the entry load components `req_mask` of read `id`? The alignment it may claim.
    let mut align_memo = HashMap::new();
    let mut max_memo = HashMap::new();
    let mut execution_safe = |id: usize, req_mask: u8| -> Option<u32> {
        let req_comps = dwords_for_mask(req_mask);
        if req_comps == 0 || req_comps > 4 {
            return None;
        }
        let req_load_mask = ((1u32 << req_comps) - 1) as u8;
        let c = &cands[id];
        if req_load_mask > c.max_orig_mask {
            return None;
        }
        // The same read runs on every path: the entry may make it.
        if req_load_mask <= c.pdom_orig_mask {
            return Some(c.min_align);
        }
        // Otherwise only through a handle made on every path, at an address
        // the buffer's bounds (a heap descriptor) or a known size keep safe.
        if !pdom_sources.contains(&c.source) {
            return None;
        }
        let proven = expr_byte_align(m, c.offset, &exprs, &mut align_memo);
        if proven < 4 {
            return None;
        }
        let safe_align = c.min_align.min(proven).clamp(4, 16);
        match c.source {
            SourceKey::Heap { props, .. } if const_fields(m, props, 2)? == [11, 0] => Some(safe_align),
            SourceKey::Binding { bind, props, .. } => {
                let b = const_fields(m, bind, 4)?;
                let host_sized = b[2] == i64::from(ROOT_CBV_SPACE)
                    && b[0] == b[1]
                    && (b[0] == i64::from(SLOT_SHIFTS) || b[0] == i64::from(SLOT_STRIDES));
                if !host_sized || const_fields(m, props, 2)? != [11, 0] {
                    return None;
                }
                let max_off = expr_u32_max(m, c.offset, &exprs, &mut max_memo);
                let limit = u64::from(SLOT_STRIDES_COUNT) * 4;
                (max_off.saturating_add(u64::from(req_comps) * 4) <= limit).then_some(safe_align)
            }
            SourceKey::Heap { .. } => None,
        }
    };

    // Greedy by loop weight, each read with what its address needs, within budget.
    let mut order: Vec<usize> = (0..n_cands).filter(|&c| loop_sites[c] > 0 && needed_mask[c] != 0).collect();
    order.sort_by(|&a, &b| loop_weight[b].cmp(&loop_weight[a]).then(a.cmp(&b)));
    let mut selected = vec![false; n_cands];
    let mut sel_mask = needed_mask.clone();
    let mut eff_align: Vec<u32> = cands.iter().map(|c| c.min_align).collect();
    let mut used_dwords = 0u32;
    let mut selected_loop_sites = 0usize;
    for cid in order {
        let mut trial: Vec<(usize, u8)> = vec![(cid, sel_mask[cid])];
        trial.extend(collect_deps(cid).into_iter().map(|(dep, mask)| (dep, sel_mask[dep] | mask)));
        let mut aligns = Vec::with_capacity(trial.len());
        for &(id, mask) in &trial {
            match execution_safe(id, mask) {
                Some(a) => aligns.push(a),
                None => break,
            }
        }
        if aligns.len() != trial.len() {
            continue;
        }
        // (a read listed twice merges its masks: count it once, at its widest)
        let mut widest: BTreeMap<usize, u8> = BTreeMap::new();
        for &(id, mask) in &trial {
            *widest.entry(id).or_insert(0) |= mask;
        }
        let delta: u32 = widest
            .iter()
            .map(|(&id, &mask)| {
                let old = if selected[id] { dwords_for_mask(sel_mask[id]) } else { 0 };
                dwords_for_mask(mask).saturating_sub(old)
            })
            .sum();
        if used_dwords + delta > budget_dwords {
            continue;
        }
        for (&(id, _), &a) in trial.iter().zip(&aligns) {
            eff_align[id] = eff_align[id].min(a);
        }
        for (id, mask) in widest {
            if !selected[id] {
                selected[id] = true;
                selected_loop_sites += loop_sites[id];
            }
            sel_mask[id] |= mask;
        }
        used_dwords += delta;
    }
    if selected_loop_sites < MIN_LOOP_UNIFORM_LOAD_SITES || used_dwords < MIN_UNIQUE_PRELOAD_DWORDS {
        return None;
    }
    // A staged read's widest mask must still be one the entry may load, at
    // an alignment it may claim.
    for id in (0..n_cands).filter(|&id| selected[id]) {
        eff_align[id] = eff_align[id].min(execution_safe(id, sel_mask[id])?);
    }

    // Batches: per round, per source and width, up to a warp of reads each.
    let mut batches: [Vec<Batch>; MAX_STAGE as usize + 1] = Default::default();
    let mut cand_slot: Vec<[u32; 4]> = vec![[u32::MAX; 4]; n_cands];
    let mut next_slot = base_dwords;
    for st in 0..=MAX_STAGE {
        let mut grouped: BTreeMap<SourceGroup, Vec<usize>> = BTreeMap::new();
        let mut group_order: Vec<SourceGroup> = Vec::new();
        for cid in (0..n_cands).filter(|&c| selected[c] && cands[c].stage == st) {
            let comps = dwords_for_mask(sel_mask[cid]);
            if comps == 0 || comps > 4 {
                return None;
            }
            let group = match cands[cid].source {
                SourceKey::Binding { bind, index, props } => SourceGroup::Binding { bind, index, props, comps },
                SourceKey::Heap { props, .. } => SourceGroup::Heap { props, comps },
            };
            let list = grouped.entry(group).or_default();
            if list.is_empty() {
                group_order.push(group);
            }
            list.push(cid);
        }
        for group in group_order {
            let comps = match group {
                SourceGroup::Binding { comps, .. } | SourceGroup::Heap { comps, .. } => comps,
            };
            for chunk in grouped[&group].chunks(PRELOAD_WARP_LANES as usize) {
                let len = chunk.len() as u32;
                let base = next_slot;
                next_slot = next_slot.checked_add(len * comps)?;
                let mut min_align = 16u32;
                for (lane, &cid) in chunk.iter().enumerate() {
                    min_align = min_align.min(eff_align[cid]);
                    for c in 0..comps {
                        cand_slot[cid][c as usize] = base + c * len + lane as u32;
                    }
                }
                batches[st as usize].push(Batch { group, cands: chunk.to_vec(), num_comps: comps, min_align, lds_base: base });
            }
        }
    }
    let total_dwords = next_slot;
    if total_dwords - base_dwords != used_dwords
        || total_dwords.checked_mul(4)? > max_lds_bytes
        || total_dwords.checked_mul(4)? > D3D12_MAX_LDS_BYTES
    {
        return None;
    }

    // Every extract of a staged read has its dword.
    let mut rewrites = BTreeMap::new();
    let mut dead_loads = BTreeSet::new();
    for cid in (0..n_cands).filter(|&c| selected[c]) {
        for &load in &cands[cid].insts {
            for &(_, ext, comp) in &extract_users[load as usize] {
                let slot = cand_slot[cid][comp as usize];
                if slot == u32::MAX || !is_scalar(m, m.insts[ext as usize].ty) {
                    return None;
                }
                rewrites.insert(ext, slot);
            }
            dead_loads.insert(load);
        }
    }

    // The declarations the staging needs exist (or can be made) as it needs them.
    if decls.annotate == u32::MAX {
        return None;
    }
    let uses_heap = batches.iter().flatten().any(|b| matches!(b.group, SourceGroup::Heap { .. }));
    let uses_binding = batches.iter().flatten().any(|b| matches!(b.group, SourceGroup::Binding { .. }));
    if (uses_heap && decls.from_heap.is_none()) || (uses_binding && decls.from_binding.is_none()) {
        return None;
    }
    let cbuf_handles = exprs.defs.iter().any(|d| matches!(d, ExprDef::CBufLoad { .. }));
    if cbuf_handles && !m.func_ids.contains_key("dx.op.createHandleFromBinding") {
        return None;
    }
    let i32d = TypeDef::Int(32);
    let handle_def = m.types[decls.handle_ty.0 as usize].clone();
    if !matches!(&handle_def, TypeDef::Struct(Some(n), _) if n == "dx.types.Handle") {
        return None;
    }
    let res_ret_ok = match m.func_ids.get("dx.op.rawBufferLoad.i32") {
        None => true,
        Some(&f) => {
            let TypeDef::Func(r, ps) = &m.types[m.funcs[f as usize].ty.0 as usize] else {
                return None;
            };
            matches!(&m.types[r.0 as usize], TypeDef::Struct(Some(n), fs)
                    if n == "dx.types.ResRet.i32" && fs.len() == 5 && fs.iter().all(|t| m.types[t.0 as usize] == i32d))
                && ps.len() == 6
                && [&i32d, &handle_def, &i32d, &i32d, &TypeDef::Int(8), &i32d]
                    .iter()
                    .zip(ps)
                    .all(|(want, p)| m.types[p.0 as usize] == **want)
        }
    };
    if !res_ret_ok
        || !decl_compatible(m, "dx.op.flattenedThreadIdInGroup.i32", &i32d, &[i32d.clone()])
        || !decl_compatible(m, "dx.op.barrier", &TypeDef::Void, &[i32d.clone(), i32d.clone()])
    {
        return None;
    }

    Some(Plan {
        exprs,
        cands,
        batches,
        cand_slot,
        rewrites,
        dead_loads,
        total_dwords,
        lds_global,
        decls,
    })
}

#[derive(Clone, Copy)]
enum HandleKind {
    Binding,
    Heap,
}

/// `annotateHandle` and `createHandleFrom*` of a handle.
fn handle_funcs(m: &Module, h: V) -> Option<(u32, u32)> {
    let (ann, args) = dx_call(m, h, "dx.op.annotateHandle", 216)?;
    let &[made, _] = args else { return None };
    let V::Inst(i) = made else { return None };
    let Op::Call(f, _) = &m.insts[i as usize].op else {
        return None;
    };
    Some((ann, *f))
}

/// A raw read of a read-only raw buffer SRV: its source, offset, round,
/// claimed alignment, component mask and how its handle is made.
fn classify_raw_load(
    m: &Module,
    args: &[V],
    any_buf_stores: bool,
    exprs: &mut ExprTable,
    inst_expr: &[Option<ExprId>],
) -> Option<(SourceKey, ExprId, u8, u32, u8, HandleKind)> {
    let &[code, h, offset, element, mask, align] = args else {
        return None;
    };
    if m.int_value(code) != Some(139) || !is_undef(m, element) {
        return None;
    }
    let mask = u8::try_from(m.int_value(mask)?).ok()?;
    if !matches!(mask, 1 | 3 | 7 | 15) {
        return None;
    }
    let align = u32::try_from(m.int_value(align)?).ok()?.clamp(4, 16);
    let off = val_expr(offset, exprs, inst_expr)?;
    match handle_source(m, h)? {
        HandleSource::Binding { bind, index, props } => {
            let b = const_fields(m, bind, 4)?;
            if b[3] != 0 || const_fields(m, props, 2)? != [11, 0] {
                return None;
            }
            let host_table = b[2] == i64::from(ROOT_CBV_SPACE)
                && b[0] == b[1]
                && [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].iter().any(|&s| b[0] == i64::from(s));
            if any_buf_stores && !host_table {
                return None;
            }
            let idx = val_expr(index, exprs, inst_expr)?;
            let st = exprs.stage(idx).max(exprs.stage(off));
            Some((SourceKey::Binding { bind, index: idx, props }, off, st, align, mask, HandleKind::Binding))
        }
        HandleSource::Heap { slot, props } => {
            if any_buf_stores || const_fields(m, props, 2)? != [11, 0] {
                return None;
            }
            let sl = val_expr(slot, exprs, inst_expr)?;
            let st = exprs.stage(sl).max(exprs.stage(off));
            Some((SourceKey::Heap { slot: sl, props }, off, st, align, mask, HandleKind::Heap))
        }
    }
}

/// Declares (or finds) `dx.op.<name>` with `ret` and `params` (after the opcode).
fn dx_decl(m: &mut Module, name: &str, attr: Attr, ret: Ty, params: &[Ty]) -> V {
    let i32t = m.int(32);
    let mut all = vec![i32t];
    all.extend_from_slice(params);
    let fty = m.func_ty(ret, all);
    m.ptr(fty);
    m.function(name, fty, Some(attr), false)
}

fn call_op(m: &mut Module, block: usize, f: V, opcode: u32, args: &[V]) -> V {
    let mut all = Vec::with_capacity(args.len() + 1);
    all.push(m.i32(opcode));
    all.extend_from_slice(args);
    m.call(block, f, all)
}

struct EmitCtx<'a> {
    exprs: &'a ExprTable,
    cand_slot: &'a [[u32; 4]],
    lds: V,
    annotate: V,
    from_binding: Option<V>,
}

/// Recomputes expression `id` in `block` (the staging's own blocks, which every
/// thread of warp 0 runs).
fn emit_expr(m: &mut Module, id: ExprId, block: usize, cx: &EmitCtx<'_>, memo: &mut HashMap<ExprId, V>) -> V {
    if let ExprDef::Const(v) = cx.exprs.def(id) {
        return *v;
    }
    if let Some(&v) = memo.get(&id) {
        return v;
    }
    let v = match cx.exprs.def(id).clone() {
        ExprDef::Const(v) => v,
        ExprDef::CBufLoad { func, bind, index, props, reg } => {
            let index = emit_expr(m, index, block, cx, memo);
            let reg = emit_expr(m, reg, block, cx, memo);
            let uniform = m.bool(false);
            let made = call_op(m, block, cx.from_binding.expect("checked by plan"), 217, &[bind, index, uniform]);
            let h = call_op(m, block, cx.annotate, 216, &[made, props]);
            call_op(m, block, V::Func(func), 59, &[h, reg])
        }
        ExprDef::Bin { op, a, b } => {
            let (a, b) = (emit_expr(m, a, block, cx, memo), emit_expr(m, b, block, cx, memo));
            m.bin(block, bin_from_code(op).expect("interned from a Bin"), a, b)
        }
        ExprDef::Cast { ty, op, v } => {
            let v = emit_expr(m, v, block, cx, memo);
            m.cast(block, cast_from_code(op).expect("interned from a Cast"), v, ty)
        }
        ExprDef::Cmp { pred, a, b } => {
            let (a, b) = (emit_expr(m, a, block, cx, memo), emit_expr(m, b, block, cx, memo));
            m.cmp(block, pred, a, b)
        }
        ExprDef::Select { cond, t, f } => {
            let c = emit_expr(m, cond, block, cx, memo);
            let (t, f) = (emit_expr(m, t, block, cx, memo), emit_expr(m, f, block, cx, memo));
            m.select(block, c, t, f)
        }
        ExprDef::Extract { agg, comp } => {
            let agg = emit_expr(m, agg, block, cx, memo);
            m.extract(block, agg, comp)
        }
        ExprDef::PureCall { func, args } => {
            let args: Vec<V> = args.iter().map(|&a| emit_expr(m, a, block, cx, memo)).collect();
            m.call(block, V::Func(func), args)
        }
        ExprDef::PreloadDword { cand, comp, ty } => {
            let slot = cx.cand_slot[cand as usize][usize::from(comp)];
            let at = m.i32(slot);
            let ptr = m.element(block, cx.lds, at);
            let bits = m.load(block, ptr);
            if m.type_of(bits) == ty { bits } else { m.cast(block, Cast::Bitcast, bits, ty) }
        }
    };
    memo.insert(id, v);
    v
}

/// `vals[tid & 31]` as a select tree over the thread id's low bits.
fn lane_select_tree(m: &mut Module, block: usize, vals: &[V], tid_bits: &[V; 5]) -> V {
    if vals.len() == 1 || vals.iter().all(|&x| x == vals[0]) {
        return vals[0];
    }
    let mut layer: Vec<V> = vals.to_vec();
    layer.resize(vals.len().next_power_of_two(), vals[0]);
    let mut bit = 0;
    while layer.len() > 1 {
        let cond = tid_bits[bit];
        let mut next = Vec::with_capacity(layer.len() / 2);
        for pair in layer.chunks_exact(2) {
            next.push(if pair[0] == pair[1] { pair[0] } else { m.select(block, cond, pair[1], pair[0]) });
        }
        layer = next;
        bit += 1;
    }
    layer[0]
}

/// Makes the changes `p` decided.
fn apply(m: &mut Module, p: Plan, lds_slot_global: &mut Option<V>, lds_dwords: &mut u32) {
    let i32t = m.int(32);
    let i8t = m.int(8);
    let void = m.void();
    let arr = m.array(p.total_dwords, i32t);
    let lds = match p.lds_global {
        Some(g) => {
            let old = m.globals[g as usize].ty;
            let ptr = m.ptr_in(arr, 3);
            m.globals[g as usize].ty = arr;
            m.globals[g as usize].ptr = ptr;
            for inst in &mut m.insts {
                if let Op::Gep(ty, base, _) = &mut inst.op
                    && *base == V::Global(g)
                    && *ty == old
                {
                    *ty = arr;
                }
            }
            V::Global(g)
        }
        None => m.global("lds", arr, 3),
    };
    *lds_slot_global = Some(lds);
    *lds_dwords = p.total_dwords;

    // Every extract of a staged read reads its dword.
    let f32t = m.float();
    let ptr_i32 = m.ptr_in(i32t, 3);
    let zero = m.i32(0);
    for b in 0..m.blocks.len() {
        if !m.blocks[b].body.iter().any(|i| p.rewrites.contains_key(i)) {
            continue;
        }
        let old = std::mem::take(&mut m.blocks[b].body);
        let mut body = Vec::with_capacity(old.len() + 2 * p.rewrites.len());
        for i in old {
            if p.dead_loads.contains(&i) {
                continue;
            }
            if let Some(&slot) = p.rewrites.get(&i) {
                let at = m.i32(slot);
                let gep = m.insts.len() as u32;
                m.insts.push(Inst { ty: ptr_i32, op: Op::Gep(arr, lds, vec![zero, at]) });
                body.push(gep);
                if m.insts[i as usize].ty == i32t {
                    m.insts[i as usize].op = Op::Load(V::Inst(gep));
                } else {
                    let ld = m.insts.len() as u32;
                    m.insts.push(Inst { ty: i32t, op: Op::Load(V::Inst(gep)) });
                    body.push(ld);
                    debug_assert_eq!(m.insts[i as usize].ty, f32t);
                    m.insts[i as usize].op = Op::Cast(Cast::Bitcast, V::Inst(ld));
                }
            }
            body.push(i);
        }
        m.blocks[b].body = body;
    }
    for blk in &mut m.blocks {
        blk.body.retain(|i| !p.dead_loads.contains(i));
    }

    // The staging, in new blocks between the entry and its old code.
    let orig_body = std::mem::take(&mut m.blocks[0].body);
    let orig_term = m.blocks[0].term.take().expect("checked by plan");
    let tid_fn = dx_decl(m, "dx.op.flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, &[]);
    let tid = call_op(m, 0, tid_fn, 96, &[]);
    let one = m.i32(1);
    let mut tid_bits = [zero; 5];
    for (bit, slot) in tid_bits.iter_mut().enumerate() {
        let shifted = if bit == 0 {
            tid
        } else {
            let sh = m.i32(bit as u32);
            m.bin(0, Bin::LShr, tid, sh)
        };
        let low = m.bin(0, Bin::And, shifted, one);
        *slot = m.cmp(0, pred::NE, low, zero);
    }
    let handle_ty = p.decls.handle_ty;
    let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
    let raw_load = dx_decl(m, "dx.op.rawBufferLoad.i32", Attr::ReadOnly, res_ret, &[handle_ty, i32t, i32t, i8t, i32t]);
    let barrier = dx_decl(m, "dx.op.barrier", Attr::NoDuplicate, void, &[i32t]);
    let cx = EmitCtx {
        exprs: &p.exprs,
        cand_slot: &p.cand_slot,
        lds,
        annotate: V::Func(p.decls.annotate),
        from_binding: p
            .decls
            .from_binding
            .map(V::Func)
            .or_else(|| m.func_ids.get("dx.op.createHandleFromBinding").map(|&f| V::Func(f))),
    };

    let mut cur = 0usize;
    for stage in &p.batches {
        if stage.is_empty() {
            continue;
        }
        let mut run = m.new_block();
        let sync = m.new_block();
        let lanes = m.i32(PRELOAD_WARP_LANES);
        let first_warp = m.cmp(cur, pred::IULT, tid, lanes);
        m.terminate(cur, Term::CondBr(first_warp, run, sync));
        for batch in stage {
            let mut memo = HashMap::new();
            let len = batch.cands.len();
            let mut offsets = Vec::with_capacity(len);
            let mut slots = Vec::with_capacity(len);
            for &cid in &batch.cands {
                offsets.push(emit_expr(m, p.cands[cid].offset, run, &cx, &mut memo));
                if let SourceKey::Heap { slot, .. } = p.cands[cid].source {
                    slots.push(emit_expr(m, slot, run, &cx, &mut memo));
                }
            }
            let lane_offset = lane_select_tree(m, run, &offsets, &tid_bits);
            let lane_slot = (!slots.is_empty()).then(|| lane_select_tree(m, run, &slots, &tid_bits));
            let bind_index = match batch.group {
                SourceGroup::Binding { index, .. } => Some(emit_expr(m, index, run, &cx, &mut memo)),
                SourceGroup::Heap { .. } => None,
            };
            // A batch of fewer than 32 reads: only its lanes load.
            let (io, after) = if len < PRELOAD_WARP_LANES as usize {
                let body = m.new_block();
                let join = m.new_block();
                let limit = m.i32(len as u32);
                let active = m.cmp(run, pred::IULT, tid, limit);
                m.terminate(run, Term::CondBr(active, body, join));
                (body, Some(join))
            } else {
                (run, None)
            };
            let handle = match batch.group {
                SourceGroup::Binding { bind, props, .. } => {
                    let uniform = m.bool(false);
                    let index = bind_index.expect("a binding batch");
                    let made = call_op(m, io, V::Func(p.decls.from_binding.expect("checked by plan")), 217, &[bind, index, uniform]);
                    call_op(m, io, cx.annotate, 216, &[made, props])
                }
                SourceGroup::Heap { props, .. } => {
                    let slot = lane_slot.expect("a heap batch");
                    // The plan only accepts group-uniform slot expressions.
                    // Different byte offsets in one slot don't make the
                    // handle nonuniform, even in a full 32-lane batch.
                    let sampler = m.bool(false);
                    let nonuniform = m.bool(slots.iter().any(|&s| s != slots[0]));
                    let made = call_op(m, io, V::Func(p.decls.from_heap.expect("checked by plan")), 218, &[slot, sampler, nonuniform]);
                    call_op(m, io, cx.annotate, 216, &[made, props])
                }
            };
            let undef = m.undef(i32t);
            let mask = m.i8(((1u32 << batch.num_comps) - 1) as u8);
            let align = m.i32(batch.min_align);
            let loaded = call_op(m, io, raw_load, 139, &[handle, lane_offset, undef, mask, align]);
            for c in 0..batch.num_comps {
                let dword = m.extract(io, loaded, c);
                let base = m.i32(batch.lds_base + c * len as u32);
                let at = if len == 1 { base } else { m.bin(io, Bin::Add, base, tid) };
                let ptr = m.element(io, lds, at);
                m.store(io, ptr, dword);
            }
            if let Some(join) = after {
                m.terminate(io, Term::Br(join));
                run = join;
            }
        }
        m.terminate(run, Term::Br(sync));
        let mode = m.i32(BARRIER_GROUP_LDS);
        call_op(m, sync, barrier, 80, &[mode]);
        cur = sync;
    }

    m.blocks[cur].body.extend(orig_body);
    m.terminate(cur, orig_term);
    if cur != 0 {
        for s in successors(Some(orig_term)).iter().copied() {
            for k in 0..m.blocks[s].phis.len() {
                let phi = m.blocks[s].phis[k];
                if let Op::Phi(incoming) = &mut m.insts[phi as usize].op {
                    for (_, from) in incoming.iter_mut() {
                        if *from == 0 {
                            *from = cur;
                        }
                    }
                }
            }
        }
    }
}

impl Module {
    /// Stages the loop-invariant, group-uniform raw buffer reads of a compute
    /// program into group shared memory (module doc). `threads` is the host's
    /// thread-group size; `lds_slot_global` / `lds_dwords` are the shader's
    /// shared-memory global and size, which grow when this returns `true`.
    /// Returns `false`, with nothing changed, when it does not apply.
    pub(crate) fn preload_loop_uniform_lds(
        &mut self,
        threads: [u32; 3],
        lds_slot_global: &mut Option<V>,
        lds_dwords: &mut u32,
    ) -> bool {
        let Some(p) = plan(self, threads, *lds_slot_global, *lds_dwords) else {
            return false;
        };
        apply(self, p, lds_slot_global, lds_dwords);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    /// A value as the test interpreter holds it.
    #[derive(Clone, Debug, PartialEq)]
    enum Val {
        I(u64),
        Agg(Vec<u64>),
        /// A resource handle, by what names it.
        H(u64),
        /// Global `.0`, element `.1`.
        P(u32, u64),
    }

    /// What a buffer holds at a byte address.
    fn data(h: u64, addr: u64) -> u64 {
        (h.wrapping_mul(0x9E37_79B1) ^ addr.wrapping_mul(0x85EB_CA77) ^ (addr >> 3)) & 0xFFFF_FFFF
    }

    fn width(m: &Module, ty: Ty) -> u32 {
        match m.types[ty.0 as usize] {
            TypeDef::Int(b) => b,
            _ => 32,
        }
    }

    fn mask(bits: u32) -> u64 {
        if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
    }

    struct Thread {
        tid: u64,
        block: usize,
        from: usize,
        pc: usize,
        vals: Vec<Option<Val>>,
        done: bool,
        private: BTreeMap<(u32, u64), u64>,
        /// Stores the program makes (global, element, value), in order.
        out: Vec<(u32, u64, u64)>,
    }

    struct Shared {
        lds: Vec<u64>,
        /// Shared-memory stores: (thread, element, barrier round).
        lds_log: Vec<(u64, u64, u32)>,
        round: u32,
        /// The program's own shared memory: stores there are its output.
        guest: u64,
    }

    fn get(m: &Module, t: &Thread, v: V) -> Val {
        match v {
            V::Const(c) => {
                let (ty, k) = &m.consts[c as usize];
                match k {
                    Const::Int(x) => Val::I(*x as u64 & mask(width(m, *ty))),
                    Const::Float(b) => Val::I(u64::from(*b)),
                    Const::Undef => Val::I(0),
                    Const::Aggregate(f) => Val::Agg(
                        f.iter()
                            .map(|&f| match m.consts[f as usize].1 {
                                Const::Int(x) => x as u64,
                                _ => 0,
                            })
                            .collect(),
                    ),
                }
            }
            V::Inst(i) => t.vals[i as usize].clone().unwrap_or_else(|| panic!("%{i} read before it is made")),
            V::Global(g) => Val::P(g, 0),
            V::Func(_) => panic!("a function as a value"),
        }
    }

    fn int(v: &Val) -> u64 {
        match v {
            Val::I(x) => *x,
            v => panic!("not an integer: {v:?}"),
        }
    }

    /// Runs `t` to its next barrier (`false`) or its end (`true`).
    fn step(m: &Module, t: &mut Thread, sh: &mut Shared) -> bool {
        loop {
            let blk = &m.blocks[t.block];
            if t.pc == 0 {
                let vals: Vec<(u32, Val)> = blk
                    .phis
                    .iter()
                    .map(|&p| {
                        let Op::Phi(inc) = &m.insts[p as usize].op else { panic!("%{p}: no phi") };
                        let &(v, _) = inc.iter().find(|x| x.1 == t.from).expect("an incoming edge");
                        (p, get(m, t, v))
                    })
                    .collect();
                for (p, v) in vals {
                    t.vals[p as usize] = Some(v);
                }
            }
            while t.pc < blk.body.len() {
                let i = blk.body[t.pc];
                t.pc += 1;
                let ty = m.insts[i as usize].ty;
                let w = width(m, ty);
                let r = match &m.insts[i as usize].op {
                    &Op::Bin(op, a, b) => {
                        let (a, b) = (int(&get(m, t, a)), int(&get(m, t, b)));
                        Val::I(
                            match op {
                                Bin::Add => a.wrapping_add(b),
                                Bin::Sub => a.wrapping_sub(b),
                                Bin::Mul => a.wrapping_mul(b),
                                Bin::And => a & b,
                                Bin::Or => a | b,
                                Bin::Xor => a ^ b,
                                Bin::Shl => a << (b & 63),
                                Bin::LShr => a >> (b & 63),
                                Bin::UDiv => a / b,
                                Bin::URem => a % b,
                                op => panic!("{op:?}"),
                            } & mask(w),
                        )
                    }
                    &Op::Cast(op, a) => {
                        let x = int(&get(m, t, a));
                        let from = width(m, m.type_of(a));
                        Val::I(match op {
                            Cast::SExt if from < 64 && x >> (from - 1) & 1 == 1 => (x | !mask(from)) & mask(w),
                            _ => x & mask(w),
                        })
                    }
                    &Op::Cmp(p, a, b) => {
                        let (a, b) = (int(&get(m, t, a)), int(&get(m, t, b)));
                        Val::I(u64::from(match p {
                            pred::EQ => a == b,
                            pred::NE => a != b,
                            pred::IULT => a < b,
                            pred::IULE => a <= b,
                            pred::IUGT => a > b,
                            pred::IUGE => a >= b,
                            p => panic!("{p}"),
                        }))
                    }
                    &Op::Select(c, a, b) => {
                        if int(&get(m, t, c)) != 0 { get(m, t, a) } else { get(m, t, b) }
                    }
                    &Op::Extract(a, k) => match get(m, t, a) {
                        Val::Agg(f) => Val::I(f[k as usize]),
                        v => panic!("extract of {v:?}"),
                    },
                    Op::Gep(_, base, idx) => {
                        let Val::P(g, 0) = get(m, t, *base) else { panic!("gep base") };
                        Val::P(g, int(&get(m, t, idx[1])))
                    }
                    &Op::Load(p) => {
                        let Val::P(g, at) = get(m, t, p) else { panic!("load address") };
                        if m.globals[g as usize].space == 3 {
                            Val::I(*sh.lds.get(at as usize).unwrap_or_else(|| panic!("shared read out of bounds: {at}")))
                        } else {
                            Val::I(t.private.get(&(g, at)).copied().unwrap_or(0))
                        }
                    }
                    &Op::Store(p, v) => {
                        let Val::P(g, at) = get(m, t, p) else { panic!("store address") };
                        let v = int(&get(m, t, v));
                        if m.globals[g as usize].space == 3 {
                            assert!((at as usize) < sh.lds.len(), "shared write out of bounds: {at}");
                            sh.lds[at as usize] = v;
                            sh.lds_log.push((t.tid, at, sh.round));
                            if at < sh.guest {
                                t.out.push((g, at, v));
                            }
                        } else {
                            t.private.insert((g, at), v);
                            t.out.push((g, at, v));
                        }
                        Val::I(0)
                    }
                    Op::Call(f, args) => {
                        let args: Vec<Val> = args.iter().map(|&a| get(m, t, a)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.flattenedThreadIdInGroup.i32" => Val::I(t.tid),
                            "dx.op.groupId.i32" => Val::I(7),
                            "dx.op.createHandleFromHeap" => Val::H(int(&args[1])),
                            "dx.op.createHandleFromBinding" => {
                                let Val::Agg(b) = &args[1] else { panic!("binding") };
                                Val::H(1_000_000 + b[2] * 1000 + b[0] + int(&args[2]))
                            }
                            "dx.op.annotateHandle" => args[1].clone(),
                            "dx.op.binary.i32" => {
                                let (a, b) = (int(&args[1]), int(&args[2]));
                                Val::I(match int(&args[0]) {
                                    39 => a.max(b),
                                    40 => a.min(b),
                                    op => panic!("binary {op}"),
                                })
                            }
                            "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32" => {
                                let Val::H(h) = args[1] else { panic!("handle") };
                                let at = int(&args[2]);
                                let mut f: Vec<u64> = (0..4).map(|c| data(h, at + 4 * c)).collect();
                                f.push(1);
                                Val::Agg(f)
                            }
                            "dx.op.cbufferLoadLegacy.i32" | "dx.op.cbufferLoadLegacy.f32" => {
                                let Val::H(h) = args[1] else { panic!("handle") };
                                let row = int(&args[2]);
                                Val::Agg((0..4).map(|c| data(h, row * 16 + 4 * c)).collect())
                            }
                            "dx.op.rawBufferStore.i32" => {
                                t.out.push((u32::MAX, int(&args[2]), int(&args[4])));
                                Val::I(0)
                            }
                            "dx.op.barrier" => {
                                t.vals[i as usize] = Some(Val::I(0));
                                return false;
                            }
                            name => panic!("{name}"),
                        }
                    }
                    op => panic!("{op:?}"),
                };
                t.vals[i as usize] = Some(r);
            }
            match m.blocks[t.block].term {
                Some(Term::Br(to)) => (t.from, t.block, t.pc) = (t.block, to, 0),
                Some(Term::CondBr(c, a, b)) => {
                    let to = if int(&get(m, t, c)) != 0 { a } else { b };
                    (t.from, t.block, t.pc) = (t.block, to, 0);
                }
                _ => {
                    t.done = true;
                    return true;
                }
            }
        }
    }

    /// Runs a group of `threads` threads, barrier round by barrier round: what
    /// each thread stored, and the shared-memory log.
    fn run(m: &Module, threads: u32, guest: u32) -> (Vec<Vec<(u32, u64, u64)>>, Shared) {
        let lds_len = m
            .globals
            .iter()
            .filter(|g| g.space == 3)
            .map(|g| match m.types[g.ty.0 as usize] {
                TypeDef::Array(n, _) => n as usize,
                _ => 0,
            })
            .sum();
        let mut sh = Shared { lds: vec![0; lds_len], lds_log: Vec::new(), round: 0, guest: u64::from(guest) };
        let mut ts: Vec<Thread> = (0..threads)
            .map(|tid| Thread {
                tid: u64::from(tid),
                block: 0,
                from: usize::MAX,
                pc: 0,
                vals: vec![None; m.insts.len()],
                done: false,
                private: BTreeMap::new(),
                out: Vec::new(),
            })
            .collect();
        while ts.iter().any(|t| !t.done) {
            for t in ts.iter_mut().filter(|t| !t.done) {
                step(m, t, &mut sh);
            }
            sh.round += 1;
            assert!(sh.round < 16, "runaway barrier rounds");
        }
        (ts.into_iter().map(|t| t.out).collect(), sh)
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Src {
        Heap,
        Shifts,
        Tables,
    }

    #[derive(Clone, Copy, Debug)]
    struct Shape {
        sites: u32,
        threads: [u32; 3],
        existing: u32,
        /// A read of the source at its base offset in the entry.
        pdom_source: bool,
        /// A buffer store in the program.
        store: bool,
        source: Src,
        /// A loop read at an offset made of another loop read.
        chained: bool,
        /// Offsets from a constant-buffer row.
        cbuf: bool,
        /// Offsets from the loop counter instead.
        varying: bool,
    }

    const BASE: Shape = Shape {
        sites: 16,
        threads: [64, 1, 1],
        existing: 4,
        pdom_source: true,
        store: false,
        source: Src::Heap,
        chained: false,
        cbuf: false,
        varying: false,
    };

    fn raw(s: &mut Shader, b: usize, h: V, off: V, mask: u8) -> V {
        let undef = s.m.undef(s.t.i32);
        let (mask, align) = (s.m.i8(mask), s.m.i32(4));
        let ret = s.t.res_ret;
        s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ret, 139, &[h, off, undef, mask, align])
    }

    fn bits(s: &mut Shader, b: usize, ld: V, c: u32) -> V {
        let x = s.m.extract(b, ld, c);
        let i32t = s.t.i32;
        s.m.cast(b, Cast::Bitcast, x, i32t)
    }

    /// A compute program reading `sites` table entries in a three-pass loop and
    /// storing what it summed (to group memory when it has some).
    fn build(sh: Shape) -> (Shader, Option<V>) {
        let mut s = Shader::new(false);
        s.threads = Some(sh.threads);
        s.lds_dwords = sh.existing;
        let lds = (sh.existing > 0).then(|| s.lds());
        let e = s.entry;
        let i32t = s.t.i32;
        let h = match sh.source {
            Src::Heap => {
                let slot = s.m.i32(5);
                s.heap_handle(e, slot, false, false, (11, 0))
            }
            Src::Shifts => s.root_srv_handle(SLOT_SHIFTS),
            Src::Tables => s.root_srv_handle(SLOT_TABLES),
        };
        let base = if sh.cbuf {
            let ud = s.user_data_handle();
            let reg = s.m.i32(0);
            let ret = s.t.cbuf_ret;
            let row = s.op(e, "cbufferLoadLegacy.i32", Attr::ReadOnly, ret, 59, &[ud, reg]);
            let x = s.m.extract(e, row, 1);
            let k = s.m.i32(0x3F0);
            s.m.bin(e, Bin::And, x, k)
        } else {
            s.m.i32(0)
        };
        let zero = s.m.i32(0);
        let acc0 = if sh.pdom_source {
            let ld = raw(&mut s, e, h, base, 1);
            bits(&mut s, e, ld, 0)
        } else {
            zero
        };
        let [head, body, exit] = std::array::from_fn(|_| s.m.new_block());
        s.m.terminate(e, Term::Br(head));
        let i = s.m.phi(head, i32t);
        let acc = s.m.phi(head, i32t);
        let trips = s.m.i32(3);
        let more = s.m.cmp(head, pred::IULT, i, trips);
        s.m.terminate(head, Term::CondBr(more, body, exit));
        let mut a = acc;
        let mut first = None;
        for k in 0..sh.sites {
            let step = s.m.i32(16 * k + 16);
            let off = if sh.varying {
                let sixteen = s.m.i32(16);
                let row = s.m.bin(body, Bin::Mul, i, sixteen);
                let at = s.m.bin(body, Bin::Add, row, step);
                s.m.bin(body, Bin::Add, at, base)
            } else {
                s.m.bin(body, Bin::Add, base, step)
            };
            let ld = raw(&mut s, body, h, off, 3);
            for c in 0..2 {
                let x = bits(&mut s, body, ld, c);
                first.get_or_insert(x);
                a = s.m.bin(body, if c == 0 { Bin::Add } else { Bin::Xor }, a, x);
            }
        }
        if sh.chained && let Some(x) = first {
            let k = s.m.i32(0xF0);
            let low = s.m.bin(body, Bin::And, x, k);
            let far = s.m.i32(0x400);
            let off = s.m.bin(body, Bin::Add, low, far);
            let ld = raw(&mut s, body, h, off, 1);
            let y = bits(&mut s, body, ld, 0);
            a = s.m.bin(body, Bin::Xor, a, y);
        }
        let one = s.m.i32(1);
        let i1 = s.m.bin(body, Bin::Add, i, one);
        s.m.terminate(body, Term::Br(head));
        s.m.set_phi(i, vec![(zero, e), (i1, body)]);
        s.m.set_phi(acc, vec![(acc0, e), (a, body)]);
        let tid = s.op(exit, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        if let Some(lds) = lds {
            let three = s.m.i32(3);
            let idx = s.m.bin(exit, Bin::And, tid, three);
            let p = s.m.element(exit, lds, idx);
            s.m.store(exit, p, acc);
        } else {
            let out = s.m.private_global("out", i32t);
            s.m.store(exit, out, acc);
        }
        if sh.store {
            let slot = s.m.i32(9);
            let uav = s.heap_handle(exit, slot, false, false, (11 | 0x1000, 0));
            let undef = s.m.undef(i32t);
            let (mask, align) = (s.m.i8(1), s.m.i32(4));
            let void = s.t.void;
            s.op(exit, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, tid, undef, acc, acc, acc, acc, mask, align]);
        }
        s.m.terminate(exit, Term::Ret);
        (s, lds)
    }

    /// Builds `sh` twice, stages one, and checks every thread stores the same
    /// values in both; returns the staged module's shared memory size.
    fn staged(sh: Shape) -> Option<u32> {
        let (original, _) = build(sh);
        let (mut s, mut lds) = build(sh);
        let mut dwords = s.lds_dwords;
        let threads = sh.threads.iter().product::<u32>();
        if !s.m.preload_loop_uniform_lds(sh.threads, &mut lds, &mut dwords) {
            return None;
        }
        assert_well_formed(&s.m);
        let (want, before) = run(&original.m, threads, sh.existing);
        let (got, shared) = run(&s.m, threads, sh.existing);
        assert!(want.iter().all(|o| !o.is_empty()), "every thread stores");
        let guest = sh.existing as usize;
        assert_eq!(before.lds[..guest], shared.lds[..guest], "{sh:?}");
        assert_eq!(want, got, "{sh:?}");
        // The staging writes only past the program's memory and the guard,
        // only from the first warp, only before the program runs.
        let first_program_round = shared.lds_log.iter().filter(|w| (w.1 as u32) < sh.existing).map(|w| w.2).min();
        for &(tid, at, round) in &shared.lds_log {
            if at as u32 >= sh.existing {
                assert!(at as u32 >= sh.existing + if sh.existing > 0 { PRELOAD_GUARD_DWORDS } else { 0 });
                assert!((at as u32) < dwords);
                assert!(tid < u64::from(PRELOAD_WARP_LANES));
                assert!(first_program_round.is_none_or(|r| round < r));
            }
        }
        let Some(V::Global(g)) = lds else { panic!("a shared-memory global") };
        assert_eq!(s.m.globals[g as usize].name, "lds");
        assert_eq!(s.m.types[s.m.globals[g as usize].ty.0 as usize], TypeDef::Array(dwords, s.m.ty_i32.unwrap()));
        Some(dwords)
    }

    fn assert_well_formed(m: &Module) {
        let mut placed = vec![false; m.insts.len()];
        for blk in &m.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                assert!(!placed[i as usize], "%{i} placed twice");
                placed[i as usize] = true;
            }
        }
        let (rpo, preds, _) = m.analyze();
        for &b in &rpo {
            let blk = &m.blocks[b];
            assert!(blk.term.is_some(), "block {b} unterminated");
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&m.insts[i as usize].op, |v| {
                    if let V::Inst(d) = v {
                        assert!(placed[d as usize], "%{i} reads unplaced %{d}");
                    }
                });
            }
            for &p in &blk.phis {
                let Op::Phi(inc) = &m.insts[p as usize].op else { panic!() };
                let mut froms: Vec<usize> = inc.iter().map(|x| x.1).collect();
                froms.sort_unstable();
                let mut ps = preds[b].clone();
                ps.sort_unstable();
                assert_eq!(froms, ps, "phi %{p} in block {b}");
            }
        }
    }

    fn snapshot(m: &Module) -> (usize, Vec<String>) {
        let blocks = m.blocks.iter().map(|b| format!("{:?} {:?} {:?}", b.phis, b.body, b.term)).collect();
        (m.insts.len(), blocks)
    }

    #[test]
    fn stages_loop_uniform_heap_reads_exactly() {
        let dwords = staged(BASE).expect("staged");
        // 16 reads of two dwords after 4 of the program's and the guard.
        assert_eq!(dwords, 4 + PRELOAD_GUARD_DWORDS + 32);
        // The loop reads no buffer any more.
        let (mut s, mut lds) = build(BASE);
        let mut d = s.lds_dwords;
        assert!(s.m.preload_loop_uniform_lds(BASE.threads, &mut lds, &mut d));
        let raw_reads = |m: &Module, b: usize| {
            m.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad")))
                .count()
        };
        assert_eq!(raw_reads(&s.m, 2), 0);
        let mut staged_handles = 0;
        for block in &s.m.blocks {
            for &i in &block.body {
                if let Op::Call(f, args) = &s.m.insts[i as usize].op
                    && func_name(&s.m, *f) == "dx.op.createHandleFromHeap"
                {
                    assert_eq!(s.m.int_k(args[3]), Some((1, 0)));
                    staged_handles += 1;
                }
            }
        }
        assert_eq!(staged_handles, 2, "one original and one uniform preload handle");
        let barriers = s
            .m
            .insts
            .iter()
            .filter(|i| matches!(&i.op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.barrier"))
            .count();
        assert_eq!(barriers, 1);
    }

    #[test]
    fn stages_chained_cbuffer_and_root_table_reads() {
        for sh in [
            Shape { chained: true, ..BASE },
            Shape { cbuf: true, ..BASE },
            Shape { cbuf: true, chained: true, sites: 20, ..BASE },
            Shape { source: Src::Shifts, ..BASE },
            Shape { existing: 0, ..BASE },
            Shape { threads: [8, 8, 2], ..BASE },
            Shape { sites: 40, threads: [256, 1, 1], ..BASE },
        ] {
            let dwords = staged(sh).unwrap_or_else(|| panic!("{sh:?} not staged"));
            let threads = sh.threads.iter().product();
            assert!(dwords * 4 <= lds_preload_ceiling_bytes(threads, sh.existing), "{sh:?}");
        }
        // Two rounds (and two barriers) for the chained read.
        let (mut s, mut lds) = build(Shape { chained: true, ..BASE });
        let mut d = s.lds_dwords;
        assert!(s.m.preload_loop_uniform_lds(BASE.threads, &mut lds, &mut d));
        let barriers = s.m.insts.iter().filter(|i| matches!(&i.op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.barrier")).count();
        assert_eq!(barriers, 2);
    }

    #[test]
    fn leaves_unsafe_or_unprofitable_programs_untouched() {
        for sh in [
            // Offsets that change with the loop.
            Shape { varying: true, ..BASE },
            // No read of the source on every path: a heap slot may be invalid there.
            Shape { pdom_source: false, ..BASE },
            // A buffer store: a read may not move past it.
            Shape { store: true, ..BASE },
            // A root table without a known size, read only in the loop.
            Shape { source: Src::Tables, ..BASE },
            // Too few loop reads to pay for a barrier.
            Shape { sites: 8, ..BASE },
            // One warp: nothing to share.
            Shape { threads: [32, 1, 1], ..BASE },
            Shape { threads: [2048, 1, 1], ..BASE },
        ] {
            let (mut s, mut lds) = build(sh);
            let before = snapshot(&s.m);
            let ty = lds.map(|g| s.m.type_of(g));
            let mut d = s.lds_dwords;
            assert!(!s.m.preload_loop_uniform_lds(sh.threads, &mut lds, &mut d), "{sh:?}");
            assert_eq!(snapshot(&s.m), before, "{sh:?}");
            assert_eq!(d, sh.existing);
            assert_eq!(lds.map(|g| s.m.type_of(g)), ty);
        }
        // A pixel program never.
        let mut s = Shader::new(true);
        let mut lds = None;
        let mut d = 0;
        assert!(!s.m.preload_loop_uniform_lds([64, 1, 1], &mut lds, &mut d));
        assert!(lds.is_none());
    }

    #[test]
    fn budget_cap_is_respected() {
        let threads = [256u32, 1, 1];
        let total = 256;
        let mut staged_once = false;
        let mut refused_once = false;
        // Program memory near the ceiling leaves room for fewer reads.
        for existing in (3880..3990).step_by(6) {
            let sh = Shape { existing, threads, sites: 24, ..BASE };
            let ceiling = lds_preload_ceiling_bytes(total, existing);
            match staged(sh) {
                Some(d) => {
                    staged_once = true;
                    assert!(d * 4 <= ceiling, "existing {existing}: {d} dwords over {ceiling} bytes");
                    assert!(d * 4 <= HARD_MAX_TOTAL_LDS_BYTES);
                }
                None => refused_once = true,
            }
        }
        assert!(staged_once && refused_once);
        // Program memory past the hard cap: never.
        let sh = Shape { existing: HARD_MAX_TOTAL_LDS_BYTES / 4, threads, ..BASE };
        assert_eq!(staged(sh), None);
    }

    /// Groups of `threads` resident on target `t` with `bytes` of shared memory each.
    fn resident(t: &SmTarget, threads: u32, bytes: u32) -> u32 {
        let by_warps = (t.max_warps / threads.div_ceil(32)).min(t.max_ctas);
        by_warps.min(t.carveout / (bytes.next_multiple_of(t.granularity) + t.reserved_per_cta))
    }

    #[test]
    fn ceiling_never_costs_ada_or_blackwell_a_resident_group() {
        for threads in [33, 64, 96, 128, 192, 256, 320, 384, 512, 640, 768, 1024] {
            for existing in [0u32, 1, 16, 64, 256, 512, 1024, 2048, 3000, 3900, 4095, 4096, 8000] {
                let ceiling = lds_preload_ceiling_bytes(threads, existing);
                assert!(ceiling <= HARD_MAX_TOTAL_LDS_BYTES && ceiling % 4 == 0);
                if ceiling == 0 {
                    continue;
                }
                for t in &TARGETS {
                    assert!(
                        resident(t, threads, ceiling) >= resident(t, threads, existing * 4),
                        "{threads} threads, {existing} dwords: {ceiling} bytes"
                    );
                }
            }
        }
        // The RTX 4080's 24 groups of 64 threads keep ~3 KB each.
        assert_eq!(target_lds_ceiling(&ADA_SM89, 64, 0), 3200);
        assert_eq!(lds_preload_ceiling_bytes(0, 0), 0);
        assert_eq!(lds_preload_ceiling_bytes(1025, 0), 0);
    }

    #[test]
    fn staging_is_deterministic() {
        let sh = Shape { chained: true, cbuf: true, sites: 20, ..BASE };
        let mut runs = Vec::new();
        for _ in 0..3 {
            let (mut s, mut lds) = build(sh);
            let mut d = s.lds_dwords;
            assert!(s.m.preload_loop_uniform_lds(sh.threads, &mut lds, &mut d));
            let ops: Vec<String> = s.m.insts.iter().map(|i| format!("{:?} {:?}", i.ty, i.op)).collect();
            runs.push((snapshot(&s.m), ops, d));
        }
        assert!(runs.windows(2).all(|w| w[0] == w[1]));
    }

    #[test]
    fn switch_off_changes_nothing() {
        let (mut s, mut lds) = build(BASE);
        let before = snapshot(&s.m);
        let mut d = s.lds_dwords;
        assert!(!with_lds_preload(false, || run_lds_preload(&mut s.m, BASE.threads, &mut lds, &mut d)));
        assert_eq!(snapshot(&s.m), before);
        assert!(with_lds_preload(true, || run_lds_preload(&mut s.m, BASE.threads, &mut lds, &mut d)));
    }

    #[test]
    fn a_foreign_shared_memory_declaration_is_left_alone() {
        // The shader's handle names no global while the module has one, or another one.
        let (mut s, lds) = build(BASE);
        let before = snapshot(&s.m);
        let mut d = s.lds_dwords;
        assert!(!s.m.preload_loop_uniform_lds(BASE.threads, &mut None, &mut d));
        let other = s.m.global("lds2", s.t.i32, 3);
        assert!(!s.m.preload_loop_uniform_lds(BASE.threads, &mut Some(other), &mut d));
        let mut l = lds;
        assert!(!s.m.preload_loop_uniform_lds(BASE.threads, &mut l, &mut d));
        assert_eq!(snapshot(&s.m), before);
    }

    #[test]
    fn expr_align_and_max_handle_umad_ubfe_mul_or_zext() {
        let mut s = Shader::new(false);
        let i32t = s.t.i32;
        let i8t = s.m.int(8);
        let z0 = s.m.i32(0);
        let ter = s.op(s.entry, "tertiary.i32", Attr::ReadNone, i32t, 49, &[z0, z0, z0]);
        let bin = s.op(s.entry, "binary.i32", Attr::ReadNone, i32t, 39, &[z0, z0]);
        let Op::Call(ter_f, _) = s.m.insts[match ter { V::Inst(i) => i as usize, _ => unreachable!() }].op else { unreachable!() };
        let Op::Call(bin_f, _) = s.m.insts[match bin { V::Inst(i) => i as usize, _ => unreachable!() }].op else { unreachable!() };
        let mut t = ExprTable::new();
        let c = |t: &mut ExprTable, s: &mut Shader, v: u32| t.intern(ExprDef::Const(s.m.i32(v)), 0);
        let (c0, c2, c4, c8, c12, c16, c39, c49, c52) = (
            c(&mut t, &mut s, 0),
            c(&mut t, &mut s, 2),
            c(&mut t, &mut s, 4),
            c(&mut t, &mut s, 8),
            c(&mut t, &mut s, 12),
            c(&mut t, &mut s, 16),
            c(&mut t, &mut s, 39),
            c(&mut t, &mut s, 49),
            c(&mut t, &mut s, 52),
        );
        let k_big = c(&mut t, &mut s, 0x8000_0000);
        let u8_k = t.intern(ExprDef::Const(s.m.int_const(i8t, 12)), 0);
        let zext = t.intern(ExprDef::Cast { ty: i32t, op: Cast::ZExt as u8, v: u8_k }, 0);
        let ubfe = t.intern(ExprDef::PureCall { func: ter_f, args: vec![c52, c4, c2, c12] }, 0);
        let ubfe0 = t.intern(ExprDef::PureCall { func: ter_f, args: vec![c52, c0, c2, c12] }, 0);
        let umad = t.intern(ExprDef::PureCall { func: ter_f, args: vec![c49, c4, c8, c16] }, 0);
        let mul = t.intern(ExprDef::Bin { op: Bin::Mul as u8, a: c8, b: c4 }, 0);
        let mul_ovf = t.intern(ExprDef::Bin { op: Bin::Mul as u8, a: k_big, b: c4 }, 0);
        let or = t.intern(ExprDef::Bin { op: Bin::Or as u8, a: c8, b: c4 }, 0);
        let umax = t.intern(ExprDef::PureCall { func: bin_f, args: vec![c39, c8, c12] }, 0);
        let mut am = HashMap::new();
        let mut mm = HashMap::new();
        assert_eq!(expr_byte_align(&s.m, zext, &t, &mut am), 4);
        assert_eq!(expr_byte_align(&s.m, umad, &t, &mut am), 16);
        assert_eq!(expr_u32_max(&s.m, zext, &t, &mut mm), 12);
        assert_eq!(expr_u32_max(&s.m, ubfe, &t, &mut mm), 3);
        assert_eq!(expr_u32_max(&s.m, ubfe0, &t, &mut mm), 0);
        assert_eq!(expr_u32_max(&s.m, umad, &t, &mut mm), 48);
        assert_eq!(expr_u32_max(&s.m, mul, &t, &mut mm), 32);
        assert_eq!(expr_u32_max(&s.m, mul_ovf, &t, &mut mm), u64::from(u32::MAX));
        assert_eq!(expr_u32_max(&s.m, or, &t, &mut mm), 15);
        assert_eq!(expr_u32_max(&s.m, umax, &t, &mut mm), 12);
    }

    /// The bounds Wave 1 added stay sound at their edges: a `Ubfe` field
    /// that runs past bit 31 keeps only the bits left above its offset, an
    /// unknown width or offset bounds nothing more than its mask allows, a
    /// `UMad` that may overflow bounds nothing, and an `IMad` keeps the
    /// alignment of its product and addend (so a heap read the entry may not
    /// prove safe is never staged on a guess).
    #[test]
    fn expr_bounds_stay_sound_at_field_and_overflow_edges() {
        let mut s = Shader::new(false);
        let i32t = s.t.i32;
        let z0 = s.m.i32(0);
        let ter = s.op(s.entry, "tertiary.i32", Attr::ReadNone, i32t, 49, &[z0, z0, z0]);
        let Op::Call(ter_f, _) = s.m.insts[match ter { V::Inst(i) => i as usize, _ => unreachable!() }].op else { unreachable!() };
        let mut t = ExprTable::new();
        let c = |t: &mut ExprTable, s: &mut Shader, v: u32| t.intern(ExprDef::Const(s.m.i32(v)), 0);
        let (c1, c4, c8, c16, c24, c48, c49, c52) = (
            c(&mut t, &mut s, 1),
            c(&mut t, &mut s, 4),
            c(&mut t, &mut s, 8),
            c(&mut t, &mut s, 16),
            c(&mut t, &mut s, 24),
            c(&mut t, &mut s, 48),
            c(&mut t, &mut s, 49),
            c(&mut t, &mut s, 52),
        );
        let ones = c(&mut t, &mut s, u32::MAX);
        let big = c(&mut t, &mut s, 0x1_0000);
        // an operand the analysis knows nothing of
        let unknown = t.intern(ExprDef::Cast { ty: i32t, op: Cast::SExt as u8, v: ones }, 0);
        let pure = |t: &mut ExprTable, args: Vec<ExprId>| t.intern(ExprDef::PureCall { func: ter_f, args }, 0);
        // Ubfe(width 16, offset 24, x): 8 bits remain above the offset.
        let past_top = pure(&mut t, vec![c52, c16, c24, ones]);
        // Ubfe(width 16, unknown offset, x): at most the 16-bit mask.
        let any_off = pure(&mut t, vec![c52, c16, unknown, ones]);
        // Ubfe(unknown width, offset 4, x): anything.
        let any_width = pure(&mut t, vec![c52, unknown, c4, ones]);
        // Ubfe(width 32 = 0 mod 32): zero.
        let k32 = c(&mut t, &mut s, 32);
        let wrap_width = pure(&mut t, vec![c52, k32, c4, ones]);
        // UMad(0x10000, 0x10000, 1) overflows 32 bits.
        let umad_ovf = pure(&mut t, vec![c49, big, big, c1]);
        // IMad(x * 16 + 8): 8-byte aligned; IMad(x * 4 + 1): unaligned.
        let imad8 = pure(&mut t, vec![c48, unknown, c16, c8]);
        let imad1 = pure(&mut t, vec![c48, c4, unknown, c1]);
        let (mut am, mut mm) = (HashMap::new(), HashMap::new());
        let full = u64::from(u32::MAX);
        assert_eq!(expr_u32_max(&s.m, past_top, &t, &mut mm), 0xFF);
        assert_eq!(expr_u32_max(&s.m, any_off, &t, &mut mm), 0xFFFF);
        assert_eq!(expr_u32_max(&s.m, any_width, &t, &mut mm), full);
        assert_eq!(expr_u32_max(&s.m, wrap_width, &t, &mut mm), 0);
        assert_eq!(expr_u32_max(&s.m, umad_ovf, &t, &mut mm), full);
        assert_eq!(expr_u32_max(&s.m, unknown, &t, &mut mm), full);
        assert_eq!(expr_byte_align(&s.m, imad8, &t, &mut am), 8);
        assert_eq!(expr_byte_align(&s.m, imad1, &t, &mut am), 1);
        assert_eq!(expr_byte_align(&s.m, unknown, &t, &mut am), 1);
    }
}
