//! Unified group / wave / divergent uniformity analysis
//! ([`UniformAnalysis`]) and the wave-operation folding built on it
//! ([`Module::fold_analysed_wave_ops`]).
//!
//! Ported from larp-more-better v0.6.3
//! (`crates/larp-shader/src/emit/bitcode/uniform_analysis.rs`),
//! GPL-3.0-or-later. Adapted to this fork's IR (two-operand `Op::Bin`, no
//! half types), with the solution cache ([`UniformityCache`]) held by the
//! caller instead of the module, without LMB's test-only legacy oracle, and
//! gated on `LARP_UNIFORM_ANALYSIS` ([`uniform_analysis_on`]).
//!
//! Hardened against LMB in two places, both only ever lowering a level:
//! - `undef` is divergent (each lane may see its own value), except as the
//!   unused offset operand of a raw buffer read.
//! - a group-shared load is divergent: lanes of one wave need not read it at
//!   one time under independent thread scheduling.
//!
//! Each value gets the lowest level that holds of it:
//! - [`Level::Group`]: the same in every lane of the thread group;
//! - [`Level::Wave`]: the same in every lane of a host wave that runs it
//!   together;
//! - [`Level::Divergent`]: anything else.
//!
//! A value read outside a loop it was made in may come from a different
//! iteration in each lane when the lanes leave that loop apart (temporal
//! divergence): [`UniformAnalysis::at`] gives the level where it is read, and
//! a phi at a join of a divergent branch, or at the header of a loop that a
//! divergent branch sends round by different latches, takes that branch's
//! level.

use std::cell::RefCell;
use std::sync::Arc;

use super::d2::OptContext;
use super::opt::{Effect, Tree, map_operands, resolve};
use super::reuse::is_host_table_handle;
use super::{Const, FxHashMap, Module, Op, Term, TypeDef, V, for_each_operand, successors};

/// `LARP_UNIFORM_ANALYSIS` (default on; `0`, `off` or `false` turns it off):
/// fold wave operations on values [`UniformAnalysis`] proves wave-uniform
/// ([`Module::fold_analysed_wave_ops`], [`Module::read_lane_elim`]).
pub(crate) fn uniform_analysis_on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::emit::lower::env_switch_on("LARP_UNIFORM_ANALYSIS"))
}

#[cfg(test)]
thread_local! {
    /// Tests force [`uniform_analysis_on`] either way.
    pub(crate) static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Level {
    Group,
    Wave,
    Divergent,
}

/// What the analysis may assume of the program it runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Scope {
    /// Reads of the host's slot tables are group-uniform at a uniform
    /// address whatever the program stores.
    pub(super) host_tables: bool,
    /// The thread group is one wave: what is wave-uniform is group-uniform.
    pub(super) wave_is_group: bool,
}

impl Scope {
    /// Any program.
    pub(super) fn plain() -> Self {
        Self {
            host_tables: true,
            wave_is_group: false,
        }
    }

    /// Any program, with the host's slot tables read-only.
    pub(super) fn tables() -> Self {
        Self {
            host_tables: true,
            wave_is_group: false,
        }
    }

    /// A program run as `ctx` says: a compute group of no more threads than
    /// the fewest lanes a wave has is one wave.
    pub(super) fn of_context(ctx: &OptContext) -> Self {
        let threads = ctx
            .threads
            .map(|t| t[0].saturating_mul(t[1]).saturating_mul(t[2]))
            .unwrap_or(0);
        let wave = ctx
            .wave_size
            .unwrap_or(if ctx.host_wave_min != 0 { ctx.host_wave_min } else { 4 });
        Self {
            host_tables: true,
            wave_is_group: ctx.is_compute && !ctx.is_mesh && threads > 0 && threads <= wave,
        }
    }
}

/// Solutions of [`UniformAnalysis`] for one module, by scope, while the
/// module stays as it was when they were solved.
#[derive(Default)]
pub(super) struct UniformityCache(RefCell<Solutions>);

#[derive(Default)]
struct Solutions {
    image: Vec<u64>,
    probe: Vec<u64>,
    solved: Vec<(Scope, Arc<UniformAnalysis>)>,
}

impl Solutions {
    fn sync(&mut self, m: &Module) {
        let mut probe = std::mem::take(&mut self.probe);
        m.image(&mut probe);
        if probe != self.image {
            self.solved.clear();
            std::mem::swap(&mut self.image, &mut probe);
        }
        self.probe = probe;
    }
}

impl UniformityCache {
    /// The analysis of `m` in `scope`, solved again only if `m` changed.
    pub(super) fn get(&self, m: &Module, scope: Scope) -> Arc<UniformAnalysis> {
        let mut solutions = self.0.borrow_mut();
        solutions.sync(m);
        if let Some((_, hit)) = solutions.solved.iter().find(|(s, _)| *s == scope) {
            return Arc::clone(hit);
        }
        let analysis = Arc::new(UniformAnalysis::new(m, scope));
        solutions.solved.push((scope, Arc::clone(&analysis)));
        analysis
    }
}

fn value_word(v: V) -> u64 {
    match v {
        V::Global(i) => u64::from(i),
        V::Func(i) => 1 << 32 | u64::from(i),
        V::Const(i) => 2 << 32 | u64::from(i),
        V::Inst(i) => 3 << 32 | u64::from(i),
    }
}

fn push_text(out: &mut Vec<u64>, text: &str) {
    out.push(text.len() as u64);
    for chunk in text.as_bytes().chunks(8) {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        out.push(u64::from_le_bytes(word));
    }
}

fn push_values(out: &mut Vec<u64>, values: &[V]) {
    out.push(values.len() as u64);
    out.extend(values.iter().map(|&v| value_word(v)));
}

impl Module {
    /// Everything the analysis reads of the module, as words: equal images,
    /// equal analyses.
    fn image(&self, out: &mut Vec<u64>) {
        out.clear();
        out.push(self.types.len() as u64);
        for def in &self.types {
            match def {
                TypeDef::Void => out.push(0),
                TypeDef::Int(bits) => out.extend([1, u64::from(*bits)]),
                TypeDef::Float => out.push(2),
                TypeDef::Double => out.push(3),
                TypeDef::Ptr(to, space) => out.extend([5, u64::from(to.0), u64::from(*space)]),
                TypeDef::Struct(name, fields) => {
                    out.push(6);
                    match name {
                        Some(name) => {
                            out.push(1);
                            push_text(out, name);
                        }
                        None => out.push(0),
                    }
                    out.push(fields.len() as u64);
                    out.extend(fields.iter().map(|t| u64::from(t.0)));
                }
                TypeDef::Array(len, of) => out.extend([7, u64::from(*len), u64::from(of.0)]),
                TypeDef::Vector(len, of) => out.extend([9, u64::from(*len), u64::from(of.0)]),
                TypeDef::Func(ret, params) => {
                    out.extend([8, u64::from(ret.0), params.len() as u64]);
                    out.extend(params.iter().map(|t| u64::from(t.0)));
                }
            }
        }
        out.push(self.consts.len() as u64);
        for (ty, value) in &self.consts {
            out.push(u64::from(ty.0));
            match value {
                Const::Int(x) => out.extend([0, *x as u64]),
                Const::Float(x) => out.extend([2, u64::from(*x)]),
                Const::Undef => out.push(3),
                Const::Aggregate(parts) => {
                    out.extend([4, parts.len() as u64]);
                    out.extend(parts.iter().map(|&part| u64::from(part)));
                }
            }
        }
        out.push(self.globals.len() as u64);
        for global in &self.globals {
            push_text(out, &global.name);
            out.extend([
                u64::from(global.ty.0),
                u64::from(global.ptr.0),
                u64::from(global.space),
                global.init.map_or(0, |init| u64::from(init) + 1),
                u64::from(global.private),
            ]);
        }
        out.push(self.funcs.len() as u64);
        for func in &self.funcs {
            push_text(out, &func.name);
            out.extend([
                u64::from(func.ty.0),
                func.attr.map_or(0, |attr| attr as u64),
                u64::from(func.body),
            ]);
        }
        out.push(self.insts.len() as u64);
        for inst in &self.insts {
            out.push(u64::from(inst.ty.0));
            match &inst.op {
                Op::Bin(op, a, b) => out.extend([*op as u64, value_word(*a), value_word(*b)]),
                Op::Cast(op, v) => out.extend([1 << 32 | *op as u64, value_word(*v)]),
                Op::Cmp(pred, a, b) => {
                    out.extend([2 << 32 | u64::from(*pred), value_word(*a), value_word(*b)]);
                }
                Op::Select(c, t, f) => {
                    out.extend([3 << 32, value_word(*c), value_word(*t), value_word(*f)]);
                }
                Op::Extract(v, field) => out.extend([4 << 32 | u64::from(*field), value_word(*v)]),
                Op::Call(f, args) => {
                    out.push(5 << 32 | u64::from(*f));
                    push_values(out, args);
                }
                Op::Phi(incoming) => {
                    out.extend([6 << 32, incoming.len() as u64]);
                    for &(v, from) in incoming {
                        out.extend([value_word(v), from as u64]);
                    }
                }
                Op::Gep(ty, base, indices) => {
                    out.extend([7 << 32 | u64::from(ty.0), value_word(*base)]);
                    push_values(out, indices);
                }
                Op::Load(p) => out.extend([8 << 32, value_word(*p)]),
                Op::Store(p, v) => out.extend([9 << 32, value_word(*p), value_word(*v)]),
                Op::AtomicRmw(op, p, v) => {
                    out.extend([10 << 32 | *op as u64, value_word(*p), value_word(*v)]);
                }
                Op::CmpXchg(p, old, new) => {
                    out.extend([11 << 32, value_word(*p), value_word(*old), value_word(*new)]);
                }
            }
        }
        out.push(self.blocks.len() as u64);
        for block in &self.blocks {
            out.push(block.phis.len() as u64);
            out.extend(block.phis.iter().map(|&i| u64::from(i)));
            out.push(block.body.len() as u64);
            out.extend(block.body.iter().map(|&i| u64::from(i)));
            match block.term {
                None => out.push(0),
                Some(Term::Br(to)) => out.extend([1, to as u64]),
                Some(Term::CondBr(c, t, f)) => out.extend([2, value_word(c), t as u64, f as u64]),
                Some(Term::Ret) => out.push(3),
            }
        }
    }

    /// Whether any reached call may write a buffer or texture the program
    /// can also read (outputs, discards and barriers write none).
    fn writes_resources(&self) -> bool {
        let effects = self.effects();
        self.blocks.iter().flat_map(|b| &b.body).any(|&i| {
            let Op::Call(f, _) = &self.insts[i as usize].op else {
                return false;
            };
            if effects[*f as usize] != Effect::Writes {
                return false;
            }
            let name = self.funcs[*f as usize].name.as_str();
            let Some(name) = name.strip_prefix("dx.op.") else {
                return true;
            };
            !matches!(
                name.split('.').next().unwrap_or(name),
                "storeOutput"
                    | "storeVertexOutput"
                    | "storePrimitiveOutput"
                    | "storePatchConstant"
                    | "emitIndices"
                    | "setMeshOutputCounts"
                    | "emitStream"
                    | "cutStream"
                    | "emitThenCutStream"
                    | "discard"
                    | "barrier"
            )
        })
    }

    /// A pointer into a constant table: an initialised global nothing writes.
    fn is_const_global_ptr(&self, mut ptr: V) -> bool {
        for _ in 0..8 {
            match ptr {
                V::Global(g) => {
                    return self
                        .globals
                        .get(g as usize)
                        .is_some_and(|g| g.init.is_some() && !g.private);
                }
                V::Inst(i) => match &self.insts[i as usize].op {
                    Op::Gep(_, base, _) => ptr = *base,
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// A UAV, or a handle whose annotation is unknown.
    fn is_uav_handle(&self, h: V) -> bool {
        let kind = (|| {
            let V::Inst(i) = h else { return None };
            let Op::Call(f, args) = &self.insts.get(i as usize)?.op else {
                return None;
            };
            if self.funcs.get(*f as usize)?.name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let (_, Const::Aggregate(fields)) = self.consts.get(props as usize)? else {
                return None;
            };
            match &self.consts.get(*fields.first()? as usize)?.1 {
                Const::Int(kind) => Some(*kind),
                _ => None,
            }
        })();
        kind.is_none_or(|kind| kind & 0x1000 != 0)
    }

    /// Whether a call [`Self::fold_analysed_wave_ops`] may fold is in a
    /// block (only first-lane reads with `broadcasts` off).
    fn has_foldable_wave_ops(&self, broadcasts: bool) -> bool {
        let foldable: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let Some(short) = f.name.strip_prefix("dx.op.") else {
                    return false;
                };
                match short.split('.').next().unwrap_or(short) {
                    "waveReadLaneFirst" => true,
                    "waveReadLaneAt" | "waveAnyTrue" | "waveAllTrue" | "waveActiveBit"
                    | "waveActiveOp" | "waveActiveAllEqual" => broadcasts,
                    _ => false,
                }
            })
            .collect();
        foldable.contains(&true)
            && self.blocks.iter().flat_map(|b| &b.body).any(|&i| {
                matches!(&self.insts[i as usize].op, Op::Call(f, _) if foldable[*f as usize])
            })
    }

    /// Folds wave operations on values the unified analysis proves
    /// wave-uniform where they are read: `waveReadLaneFirst(x)` gives `x`;
    /// outside pixel programs also `waveReadLaneAt(x, _)`, `waveAnyTrue(x)`,
    /// `waveAllTrue(x)`, `waveActiveBit(and|or, x)` and
    /// `waveActiveOp(min|max, x)` give `x` and `waveActiveAllEqual(x)` gives
    /// `true`.
    pub(super) fn fold_analysed_wave_ops(&mut self, cache: &UniformityCache, scope: Scope) -> bool {
        // Helper lanes and the exchange of a wave64 program's halves make
        // pixel broadcasts a matter for `fold_uniform_wave_reads` alone.
        let broadcasts = !self.pixel_stage;
        if self.blocks.is_empty() || !self.has_foldable_wave_ops(broadcasts) {
            return false;
        }
        let ua = cache.get(self, scope);
        let n = self.insts.len();
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut substituted = Vec::new();
        let mut all_equal = Vec::new();
        for &b in &ua.order {
            for &i in &self.blocks[b].body {
                let inst = &self.insts[i as usize];
                let Op::Call(f, args) = &inst.op else { continue };
                let Some(short) = self.funcs[*f as usize].name.strip_prefix("dx.op.") else {
                    continue;
                };
                let code = args.first().and_then(|&op| self.int_k(op)).map(|(_, k)| k);
                let lit = |k: usize| args.get(k).and_then(|&v| self.int_k(v)).map(|(_, x)| x);
                let Some(&x) = args.get(1) else { continue };
                if !ua.is_wave_at(x, b) {
                    continue;
                }
                let family = short.split('.').next().unwrap_or(short);
                let same = match (family, code) {
                    ("waveReadLaneFirst", Some(118)) => args.len() == 2,
                    _ if !broadcasts => false,
                    ("waveReadLaneAt", Some(117)) => args.len() == 3,
                    ("waveAnyTrue", Some(113)) | ("waveAllTrue", Some(114)) => args.len() == 2,
                    ("waveActiveBit", Some(120)) => args.len() == 3 && matches!(lit(2), Some(0 | 1)),
                    ("waveActiveOp", Some(119)) => args.len() == 4 && matches!(lit(2), Some(2 | 3)),
                    ("waveActiveAllEqual", Some(115)) => {
                        if args.len() == 2 && matches!(self.types[inst.ty.0 as usize], TypeDef::Int(1)) {
                            all_equal.push(i);
                        }
                        false
                    }
                    _ => false,
                };
                if same && self.type_of(x) == inst.ty {
                    repl[i as usize] = Some(x);
                    substituted.push(i);
                }
            }
        }
        ua.keep_uniform_substitutions(&mut repl, &substituted);
        if !all_equal.is_empty() {
            let yes = self.bool(true);
            for i in all_equal {
                repl[i as usize] = Some(yes);
            }
        }
        if repl.iter().all(Option::is_none) {
            return false;
        }
        for b in 0..self.blocks.len() {
            for k in 0..self.blocks[b].phis.len() {
                let p = self.blocks[b].phis[k];
                map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
            }
            for k in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[k];
                map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
            self.blocks[b].body.retain(|&i| repl[i as usize].is_none());
        }
        true
    }
}

#[derive(PartialEq)]
struct Cycle {
    header: usize,
    parent: Option<usize>,
    depth: u32,
    member: Vec<bool>,
    latches: Vec<usize>,
    exits: Vec<(usize, usize)>,
    rets: Vec<usize>,
}

#[derive(Default, PartialEq)]
struct Spread {
    joins: Vec<usize>,
    cycles: Vec<usize>,
    headers: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Fork {
    Branch(usize),
    Exit(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Pure,
    Uniform,
    Ballot,
    Copy,
    LaneAt,
    Reduce,
    Bits,
    RawLoad,
    Varying,
}

fn classify(m: &Module, f: u32, args: &[V]) -> Class {
    let name = m.funcs[f as usize].name.as_str();
    let Some(short) = name.strip_prefix("dx.op.") else {
        return Class::Varying;
    };
    let family = short.split('.').next().unwrap_or(short);
    let derivative = args
        .first()
        .and_then(|&op| m.int_k(op))
        .is_some_and(|(_, code)| matches!(code, 83..=86));
    match family {
        "groupId" | "waveGetLaneCount" => Class::Uniform,
        "waveActiveBallot" => Class::Ballot,
        "waveReadLaneFirst" | "waveAnyTrue" | "waveAllTrue" | "waveActiveAllEqual" => Class::Copy,
        "waveReadLaneAt" => Class::LaneAt,
        "waveActiveOp" => Class::Reduce,
        "waveActiveBit" => Class::Bits,
        "rawBufferLoad" => Class::RawLoad,
        "unary" if derivative => Class::Varying,
        "unary" | "unaryBits" | "binary" | "binaryWithTwoOuts" | "binaryWithCarryOrBorrow"
        | "tertiary" | "quaternary" | "makeDouble" | "splitDouble" | "isSpecialFloat"
        | "cbufferLoadLegacy" | "cbufferLoad" | "getDimensions" | "createHandle"
        | "createHandleFromBinding" | "createHandleFromHeap" | "annotateHandle" => Class::Pure,
        _ if family.starts_with("dot") || family.starts_with("legacyF") => Class::Pure,
        _ => Class::Varying,
    }
}

fn table_handle(m: &Module, args: &[V]) -> bool {
    args.get(1).is_some_and(|&h| is_host_table_handle(m, h))
}

fn lane_op(m: &Module, args: &[V]) -> Option<u64> {
    args.get(2).and_then(|&v| m.int_k(v)).map(|(_, x)| x)
}

fn rlf_source(m: &Module, v: V) -> Option<V> {
    let V::Inst(i) = v else { return None };
    let Op::Call(f, args) = &m.insts[i as usize].op else {
        return None;
    };
    if m.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst.") {
        args.get(1).copied()
    } else {
        None
    }
}

fn find_cycles(m: &Module, tree: &Tree) -> (Vec<Cycle>, Vec<Option<usize>>) {
    let n = m.blocks.len();
    let mut cycles: Vec<Cycle> = Vec::new();
    let mut innermost = vec![None; n];
    for &h in &tree.order {
        let mut latches: Vec<usize> = tree.preds[h]
            .iter()
            .copied()
            .filter(|&p| tree.dominates(h, p))
            .collect();
        latches.sort_unstable();
        latches.dedup();
        if latches.is_empty() {
            continue;
        }
        let mut member = vec![false; n];
        member[h] = true;
        let mut stack = latches.clone();
        while let Some(b) = stack.pop() {
            if !member[b] {
                member[b] = true;
                stack.extend(tree.preds[b].iter().copied());
            }
        }
        let id = cycles.len();
        let parent = innermost[h];
        let depth = parent.map_or(1, |p: usize| cycles[p].depth + 1);
        let mut exits = Vec::new();
        let mut rets = Vec::new();
        for &b in &tree.order {
            if !member[b] {
                continue;
            }
            innermost[b] = Some(id);
            match m.blocks[b].term {
                Some(Term::Ret) => rets.push(b),
                term => {
                    for &s in successors(term).iter() {
                        if !member[s] && !exits.contains(&(b, s)) {
                            exits.push((b, s));
                        }
                    }
                }
            }
        }
        cycles.push(Cycle {
            header: h,
            parent,
            depth,
            member,
            latches,
            exits,
            rets,
        });
    }
    (cycles, innermost)
}

/// The levels of every value of a module (see the module documentation).
#[derive(PartialEq)]
pub(super) struct UniformAnalysis {
    scope: Scope,
    store_free: bool,
    reducible: bool,
    /// Reached blocks, each after the blocks dominating it.
    order: Vec<usize>,
    rank: Vec<usize>,
    preds: Vec<Vec<usize>>,
    /// By instruction: its reached block (`usize::MAX`: none).
    owner: Vec<usize>,
    /// By constant: `undef`, or made with one.
    undef: Vec<bool>,
    /// By instruction: its level where it is made.
    def: Vec<Level>,
    /// By instruction: its highest level where it is read.
    uses: Vec<Level>,
    /// By instruction: the outermost cycle whose iterations can change it.
    vary: Vec<Option<usize>>,
    cycles: Vec<Cycle>,
    innermost: Vec<Option<usize>>,
    exit_level: Vec<Level>,
    join_level: Vec<Level>,
    spreads: FxHashMap<Fork, Spread>,
}

impl UniformAnalysis {
    pub(super) fn new(m: &Module, scope: Scope) -> Self {
        let blocks = m.blocks.len();
        let insts = m.insts.len();
        let mut undef = vec![false; m.consts.len()];
        for (i, (_, c)) in m.consts.iter().enumerate() {
            undef[i] = match c {
                Const::Undef => true,
                // Aggregates name earlier constants.
                Const::Aggregate(parts) => parts
                    .iter()
                    .any(|&p| undef.get(p as usize).copied().unwrap_or(true)),
                _ => false,
            };
        }
        let mut ua = Self {
            scope,
            store_free: !m.writes_resources(),
            reducible: true,
            order: Vec::new(),
            rank: vec![usize::MAX; blocks],
            preds: vec![Vec::new(); blocks],
            owner: vec![usize::MAX; insts],
            undef,
            def: vec![Level::Group; insts],
            uses: vec![Level::Group; insts],
            vary: vec![None; insts],
            cycles: Vec::new(),
            innermost: vec![None; blocks],
            exit_level: Vec::new(),
            join_level: vec![Level::Group; blocks],
            spreads: FxHashMap::default(),
        };
        if blocks == 0 {
            return ua;
        }
        let tree = m.dominator_tree();
        for (k, &b) in tree.order.iter().enumerate() {
            ua.rank[b] = k;
            for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                ua.owner[i as usize] = b;
            }
        }
        for &b in &tree.order {
            for &s in successors(m.blocks[b].term).iter() {
                if ua.rank[s] <= ua.rank[b] && !tree.dominates(s, b) {
                    ua.reducible = false;
                }
            }
        }
        if ua.reducible {
            (ua.cycles, ua.innermost) = find_cycles(m, &tree);
        }
        ua.exit_level = vec![Level::Group; ua.cycles.len()];
        ua.order = tree.order;
        ua.preds = tree.preds;
        ua.find_vary(m);
        ua.solve(m);
        ua.collect_uses(m);
        ua
    }

    fn depth(&self, cycle: Option<usize>) -> u32 {
        cycle.map_or(0, |c| self.cycles[c].depth)
    }

    fn lift(&self, mut cycle: Option<usize>, block: usize) -> Option<usize> {
        while let Some(c) = cycle {
            if self.cycles[c].member[block] {
                return Some(c);
            }
            cycle = self.cycles[c].parent;
        }
        None
    }

    fn table_load(&self, m: &Module, args: &[V]) -> bool {
        self.scope.host_tables && table_handle(m, args)
    }

    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(c) if self.undef.get(c as usize).copied().unwrap_or(true))
    }

    /// Whether instruction `i` gives the same result for the same operands
    /// whenever it runs (its value changes only with theirs).
    fn steady(&self, m: &Module, i: u32, b: usize) -> bool {
        match &m.insts[i as usize].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => {
                true
            }
            Op::Load(p) => m.is_const_global_ptr(*p),
            Op::Call(f, args) => match classify(m, *f, args) {
                Class::Pure | Class::Uniform => true,
                Class::RawLoad => self.store_free || self.table_load(m, args),
                Class::Copy | Class::LaneAt => self.passes_through(args, b),
                Class::Reduce => matches!(lane_op(m, args), Some(2 | 3)) && self.passes_through(args, b),
                Class::Bits => matches!(lane_op(m, args), Some(0 | 1)) && self.passes_through(args, b),
                _ => false,
            },
            _ => false,
        }
    }

    fn passes_through(&self, args: &[V], b: usize) -> bool {
        args.get(1).is_some_and(|&v| self.at_raw(v, b) <= Level::Wave)
    }

    fn find_vary(&mut self, m: &Module) {
        for k in 0..self.order.len() {
            let b = self.order[k];
            for &i in &m.blocks[b].phis {
                self.vary[i as usize] = self.innermost[b];
            }
            for &i in &m.blocks[b].body {
                let vary = if self.steady(m, i, b) {
                    let mut deepest = None;
                    for_each_operand(&m.insts[i as usize].op, |v| {
                        if let V::Inst(o) = v {
                            let o = o as usize;
                            let c = if self.owner[o] == usize::MAX {
                                self.innermost[b]
                            } else {
                                self.lift(self.vary[o], b)
                            };
                            if self.depth(c) > self.depth(deepest) {
                                deepest = c;
                            }
                        }
                    });
                    deepest
                } else {
                    self.innermost[b]
                };
                self.vary[i as usize] = vary;
            }
        }
    }

    fn at_raw(&self, v: V, block: usize) -> Level {
        let k = match v {
            V::Inst(k) => k as usize,
            _ if self.is_undef(v) => return Level::Divergent,
            _ => return Level::Group,
        };
        let home = self.owner[k];
        if home == usize::MAX {
            return Level::Divergent;
        }
        let mut level = self.def[k];
        if level == Level::Divergent || home == block {
            return level;
        }
        let Some(varies) = self.vary[k] else {
            return level;
        };
        let limit = self.cycles[varies].depth;
        let mut cycle = self.innermost[home];
        while let Some(c) = cycle {
            let cy = &self.cycles[c];
            if cy.member[block] {
                break;
            }
            if cy.depth <= limit {
                level = level.max(self.exit_level[c]);
            }
            cycle = cy.parent;
        }
        level
    }

    fn solve(&mut self, m: &Module) {
        loop {
            self.propagate(m);
            let (joins, exits) = self.forks(m);
            let vary = self.vary.clone();
            self.find_vary(m);
            if joins == self.join_level && exits == self.exit_level && vary == self.vary {
                break;
            }
            self.join_level = joins;
            self.exit_level = exits;
        }
    }

    fn propagate(&mut self, m: &Module) {
        loop {
            let mut changed = false;
            for k in 0..self.order.len() {
                let b = self.order[k];
                let blk = &m.blocks[b];
                for &i in blk.phis.iter().chain(&blk.body) {
                    let level = self.define(m, i, b);
                    if level > self.def[i as usize] {
                        self.def[i as usize] = level;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn define(&self, m: &Module, i: u32, b: usize) -> Level {
        let op = &m.insts[i as usize].op;
        if !self.reducible && (matches!(op, Op::Phi(_)) || !self.steady(m, i, b)) {
            return Level::Divergent;
        }
        let at = |v: V| self.at_raw(v, b);
        match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Gep(..) => {
                let mut level = Level::Group;
                for_each_operand(op, |v| level = level.max(at(v)));
                level
            }
            Op::Select(c, t, f) => {
                if t == f {
                    at(*t)
                } else if rlf_source(m, *t) == Some(*f) || rlf_source(m, *f) == Some(*t) {
                    at(*t).max(at(*f))
                } else {
                    at(*c).max(at(*t)).max(at(*f))
                }
            }
            // Group-shared memory may change between the lanes' reads.
            Op::Load(p) if m.is_const_global_ptr(*p) => at(*p),
            Op::Load(_) => Level::Divergent,
            Op::Phi(incoming) => self.merge(incoming, b),
            Op::Call(f, args) => self.call(m, *f, args, b),
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Level::Divergent,
        }
    }

    fn merge(&self, incoming: &[(V, usize)], b: usize) -> Level {
        let mut level = Level::Group;
        let mut first = None;
        let mut same = true;
        for &(v, p) in incoming {
            if p >= self.rank.len() || self.rank[p] == usize::MAX {
                continue;
            }
            match first {
                None => first = Some(v),
                Some(f) => same &= f == v,
            }
            level = level.max(self.at_raw(v, b));
        }
        if same {
            level
        } else {
            level.max(self.join_level[b])
        }
    }

    fn call(&self, m: &Module, f: u32, args: &[V], b: usize) -> Level {
        let arg = |k: usize| args.get(k).map_or(Level::Divergent, |&v| self.at_raw(v, b));
        match classify(m, f, args) {
            Class::Pure => args.iter().fold(Level::Group, |l, &v| l.max(self.at_raw(v, b))),
            Class::Uniform => Level::Group,
            Class::Ballot => Level::Wave,
            Class::Copy => arg(1).min(Level::Wave),
            Class::LaneAt => {
                let value = arg(1);
                if value <= Level::Wave {
                    value
                } else if arg(2) <= Level::Wave {
                    Level::Wave
                } else {
                    Level::Divergent
                }
            }
            Class::Reduce if matches!(lane_op(m, args), Some(2 | 3)) => arg(1).min(Level::Wave),
            Class::Bits if matches!(lane_op(m, args), Some(0 | 1)) => arg(1).min(Level::Wave),
            Class::Reduce | Class::Bits => Level::Wave,
            Class::RawLoad => {
                let Some(&handle) = args.get(1) else {
                    return Level::Divergent;
                };
                // The unused offset of a raw read is `undef`.
                let addr = args
                    .iter()
                    .skip(1)
                    .filter(|&&v| !self.is_undef(v))
                    .fold(Level::Group, |l, &v| l.max(self.at_raw(v, b)));
                if self.store_free || self.table_load(m, args) {
                    addr
                } else if m.is_uav_handle(handle) {
                    Level::Divergent
                } else {
                    addr.max(Level::Wave)
                }
            }
            Class::Varying => Level::Divergent,
        }
    }

    fn forks(&mut self, m: &Module) -> (Vec<Level>, Vec<Level>) {
        let mut joins = self.join_level.clone();
        let mut exits = self.exit_level.clone();
        if !self.reducible {
            return (joins, exits);
        }
        for k in 0..self.order.len() {
            let d = self.order[k];
            let Some(Term::CondBr(c, t, f)) = m.blocks[d].term else {
                continue;
            };
            if t == f {
                continue;
            }
            let level = self.at_raw(c, d);
            if level == Level::Group {
                continue;
            }
            let spread = self.spread_of(m, Fork::Branch(d));
            raise(spread, level, &mut joins, &mut exits);
        }
        let mut deepest_first: Vec<usize> = (0..self.cycles.len()).collect();
        deepest_first.sort_by_key(|&c| std::cmp::Reverse(self.cycles[c].depth));
        for c in deepest_first {
            let level = exits[c];
            if level == Level::Group {
                continue;
            }
            let spread = self.spread_of(m, Fork::Exit(c));
            raise(spread, level, &mut joins, &mut exits);
        }
        (joins, exits)
    }

    fn spread_of(&mut self, m: &Module, fork: Fork) -> &Spread {
        if !self.spreads.contains_key(&fork) {
            let spread = self.spread(m, fork);
            self.spreads.insert(fork, spread);
        }
        &self.spreads[&fork]
    }

    /// Where the lanes a fork parts can meet again: the joins after it, the
    /// cycles they can leave apart and the headers they can go round apart.
    fn spread(&self, m: &Module, fork: Fork) -> Spread {
        let n = m.blocks.len();
        let (starts, mut candidate) = match fork {
            Fork::Branch(d) => {
                let Some(Term::CondBr(_, t, f)) = m.blocks[d].term else {
                    return Spread::default();
                };
                (vec![(d, t), (d, f)], self.innermost[d])
            }
            Fork::Exit(c) => (self.cycles[c].exits.clone(), self.cycles[c].parent),
        };
        let none = u32::MAX;
        let mut label = vec![none; n];
        let mut into: FxHashMap<usize, Vec<u32>> = FxHashMap::default();
        let mut low = usize::MAX;
        for (k, &(s, x)) in starts.iter().enumerate() {
            low = low.min(self.rank[s]);
            if self.rank[x] > self.rank[s] {
                into.entry(x).or_default().push((n + k) as u32);
            }
        }
        let mut out = Spread::default();
        if low == usize::MAX {
            return out;
        }
        for &b in &self.order[low + 1..] {
            let mut first = none;
            let mut multi = false;
            let mut see = |l: u32| {
                if first == none {
                    first = l;
                } else if first != l {
                    multi = true;
                }
            };
            if let Some(labels) = into.get(&b) {
                labels.iter().for_each(|&l| see(l));
            }
            for &p in &self.preds[b] {
                if self.rank[p] < self.rank[b] && label[p] != none {
                    see(label[p]);
                }
            }
            if multi {
                label[b] = b as u32;
                out.joins.push(b);
            } else {
                label[b] = first;
            }
        }
        while let Some(c) = candidate {
            let cy = &self.cycles[c];
            let mut stay: Vec<u32> = cy
                .latches
                .iter()
                .map(|&t| label[t])
                .filter(|&l| l != none)
                .collect();
            let mut leave: Vec<u32> = cy
                .exits
                .iter()
                .map(|&(u, _)| label[u])
                .chain(cy.rets.iter().map(|&r| label[r]))
                .filter(|&l| l != none)
                .collect();
            for (k, &(s, x)) in starts.iter().enumerate() {
                if !cy.member[s] {
                    continue;
                }
                if x == cy.header {
                    stay.push((n + k) as u32);
                } else if !cy.member[x] {
                    leave.push((n + k) as u32);
                }
            }
            stay.sort_unstable();
            stay.dedup();
            leave.sort_unstable();
            leave.dedup();
            let mut all = stay.clone();
            all.extend_from_slice(&leave);
            all.sort_unstable();
            all.dedup();
            if !stay.is_empty() && !leave.is_empty() && all.len() >= 2 {
                out.cycles.push(c);
            }
            if stay.len() >= 2 {
                out.headers.push(cy.header);
            }
            candidate = cy.parent;
        }
        out
    }

    fn collect_uses(&mut self, m: &Module) {
        let mut uses = self.def.clone();
        for &b in &self.order {
            let blk = &m.blocks[b];
            let mut note = |v: V| {
                if let V::Inst(k) = v {
                    let level = self.at_raw(v, b);
                    let slot = &mut uses[k as usize];
                    *slot = (*slot).max(level);
                }
            };
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&m.insts[i as usize].op, &mut note);
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                note(c);
            }
        }
        self.uses = uses;
    }

    fn map(&self, level: Level) -> Level {
        if self.scope.wave_is_group && level == Level::Wave {
            Level::Group
        } else {
            level
        }
    }

    pub(super) fn reducible(&self) -> bool {
        self.reducible
    }

    /// Whether `v` is a constant or made in a reached block.
    pub(super) fn reached(&self, v: V) -> bool {
        match v {
            V::Inst(k) => self.owner.get(k as usize).is_some_and(|&b| b != usize::MAX),
            _ => true,
        }
    }

    /// The level of `v` in its own block.
    pub(super) fn defined_level(&self, v: V) -> Level {
        match v {
            V::Inst(_) if !self.reached(v) => Level::Divergent,
            V::Inst(k) => self.map(self.def[k as usize]),
            _ if self.is_undef(v) => Level::Divergent,
            _ => Level::Group,
        }
    }

    /// The level of `v` where `block` reads it.
    pub(super) fn at(&self, v: V, block: usize) -> Level {
        if block >= self.rank.len() {
            return Level::Divergent;
        }
        self.map(self.at_raw(v, block))
    }

    /// The level of `v` wherever it is read.
    pub(super) fn level(&self, v: V) -> Level {
        match v {
            V::Inst(_) if !self.reached(v) => Level::Divergent,
            V::Inst(k) => self.map(self.uses[k as usize]),
            _ if self.is_undef(v) => Level::Divergent,
            _ => Level::Group,
        }
    }

    pub(super) fn is_group(&self, v: V) -> bool {
        self.level(v) == Level::Group
    }

    pub(super) fn is_wave(&self, v: V) -> bool {
        self.level(v) <= Level::Wave
    }

    pub(super) fn is_group_at(&self, v: V, block: usize) -> bool {
        self.at(v, block) == Level::Group
    }

    pub(super) fn is_wave_at(&self, v: V, block: usize) -> bool {
        self.at(v, block) <= Level::Wave
    }

    fn holds_at(&self, value: V, block: usize, level: Level) -> bool {
        match value {
            V::Inst(_) => self.reached(value) && self.at(value, block) <= level,
            _ => !self.is_undef(value) || level == Level::Divergent,
        }
    }

    /// Whether `v`, after the replacements `repl`, still holds `level` in
    /// `block` (and every replacement on the way at its own home).
    pub(super) fn resolves_at(&self, repl: &[Option<V>], v: V, block: usize, level: Level) -> bool {
        let value = resolve(repl, v);
        let mut link = v;
        while let V::Inst(id) = link
            && let Some(next) = repl[id as usize]
        {
            let home = self.owner[id as usize];
            if home != usize::MAX && !self.holds_at(value, home, Level::Wave) {
                return false;
            }
            link = next;
        }
        self.holds_at(value, block, level)
    }

    /// Drops the substitutions (of `substituted`) whose final value is not
    /// wave-uniform where the substituted instruction was.
    pub(super) fn keep_uniform_substitutions(&self, repl: &mut [Option<V>], substituted: &[u32]) {
        loop {
            let mut dropped = false;
            for &id in substituted {
                let home = self.owner[id as usize];
                if repl[id as usize].is_none() || home == usize::MAX {
                    continue;
                }
                let value = resolve(repl, V::Inst(id));
                if !self.holds_at(value, home, Level::Wave) {
                    repl[id as usize] = None;
                    dropped = true;
                }
            }
            if !dropped {
                break;
            }
        }
    }

    /// The level at which the lanes leave the loop headed by `block`.
    pub(super) fn header_exit(&self, block: usize) -> Option<Level> {
        let c = self.innermost.get(block).copied().flatten()?;
        (self.cycles[c].header == block).then(|| self.exit_level[c])
    }
}

fn raise(spread: &Spread, level: Level, joins: &mut [Level], exits: &mut [Level]) {
    for &b in spread.joins.iter().chain(&spread.headers) {
        joins[b] = joins[b].max(level);
    }
    for &c in &spread.cycles {
        exits[c] = exits[c].max(level);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Ty, pred};
    use super::*;

    fn module() -> Module {
        let mut m = Module::default();
        let void = m.void();
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        m.function("main", fty, None, true);
        m
    }

    fn dx(m: &mut Module, b: usize, name: &str, ret: Ty, opcode: u32, args: &[V]) -> V {
        let i32t = m.int(32);
        let mut params = vec![i32t];
        params.extend(args.iter().map(|&a| m.type_of(a)));
        let fty = m.func_ty(ret, params);
        let f = m.function(name, fty, Some(Attr::ReadNone), false);
        let mut all = vec![m.i32(opcode)];
        all.extend_from_slice(args);
        m.call(b, f, all)
    }

    fn thread(m: &mut Module, b: usize) -> V {
        let i32t = m.int(32);
        let zero = m.i32(0);
        dx(m, b, "dx.op.threadId.i32", i32t, 93, &[zero])
    }

    fn group(m: &mut Module, b: usize) -> V {
        let i32t = m.int(32);
        let zero = m.i32(0);
        dx(m, b, "dx.op.groupId.i32", i32t, 94, &[zero])
    }

    fn first_lane(m: &mut Module, b: usize, v: V) -> V {
        let i32t = m.int(32);
        dx(m, b, "dx.op.waveReadLaneFirst.i32", i32t, 118, &[v])
    }

    fn analyse(m: &Module) -> UniformAnalysis {
        UniformAnalysis::new(m, Scope::tables())
    }

    struct Counted {
        m: Module,
        counter: V,
        exit: usize,
        latch: usize,
        bound: V,
    }

    fn counted_loop(divergent_exit: bool, divergent_step: bool) -> Counted {
        let mut m = module();
        let i32t = m.int(32);
        let entry = m.new_block();
        let header = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let n = group(&mut m, entry);
        let tid = thread(&mut m, entry);
        m.terminate(entry, Term::Br(header));
        let counter = m.phi(header, i32t);
        let bound = if divergent_exit { tid } else { n };
        let c = m.cmp(header, pred::IULT, counter, bound);
        m.terminate(header, Term::CondBr(c, latch, exit));
        let step = if divergent_step { tid } else { m.i32(1) };
        let next = m.bin(latch, Bin::Add, counter, step);
        m.terminate(latch, Term::Br(header));
        m.terminate(exit, Term::Ret);
        let zero = m.i32(0);
        m.set_phi(counter, vec![(zero, entry), (next, latch)]);
        Counted {
            m,
            counter,
            exit,
            latch,
            bound,
        }
    }

    #[test]
    fn loop_carried_uniform_counter() {
        let uniform = counted_loop(false, false);
        let ua = analyse(&uniform.m);
        assert_eq!(ua.defined_level(uniform.counter), Level::Group);
        assert_eq!(ua.level(uniform.counter), Level::Group);
        assert_eq!(ua.level(uniform.bound), Level::Group);
        assert!(ua.is_group(uniform.counter));
        assert!(ua.reducible());

        let divergent_exit = counted_loop(true, false);
        let ua = analyse(&divergent_exit.m);
        assert_eq!(ua.defined_level(divergent_exit.counter), Level::Group);
        assert_eq!(ua.at(divergent_exit.counter, divergent_exit.latch), Level::Group);
        assert_eq!(ua.header_exit(1), Some(Level::Divergent));

        let stepped = counted_loop(false, true);
        let ua = analyse(&stepped.m);
        assert_eq!(ua.defined_level(stepped.counter), Level::Divergent);
    }

    fn diamond(cond: impl FnOnce(&mut Module, usize) -> V) -> (Module, V, V, V) {
        let mut m = module();
        let i32t = m.int(32);
        let entry = m.new_block();
        let left = m.new_block();
        let right = m.new_block();
        let join = m.new_block();
        let g = group(&mut m, entry);
        let c = cond(&mut m, entry);
        m.terminate(entry, Term::CondBr(c, left, right));
        m.terminate(left, Term::Br(join));
        m.terminate(right, Term::Br(join));
        let picked = m.phi(join, i32t);
        let same = m.phi(join, i32t);
        let one = m.i32(1);
        let two = m.i32(2);
        m.set_phi(picked, vec![(one, left), (two, right)]);
        m.set_phi(same, vec![(g, left), (g, right)]);
        m.terminate(join, Term::Ret);
        (m, picked, same, c)
    }

    #[test]
    fn divergent_branch_phi() {
        let (m, picked, same, _) = diamond(|m, b| {
            let tid = thread(m, b);
            let zero = m.i32(0);
            m.cmp(b, pred::EQ, tid, zero)
        });
        let ua = analyse(&m);
        assert_eq!(ua.defined_level(picked), Level::Divergent);
        assert_eq!(ua.defined_level(same), Level::Group);

        let (m, picked, _, c) = diamond(|m, b| {
            let tid = thread(m, b);
            let first = first_lane(m, b, tid);
            let zero = m.i32(0);
            m.cmp(b, pred::EQ, first, zero)
        });
        let ua = analyse(&m);
        assert_eq!(ua.defined_level(c), Level::Wave);
        assert_eq!(ua.defined_level(picked), Level::Wave);

        let (m, picked, same, _) = diamond(|m, b| {
            let g = group(m, b);
            let zero = m.i32(0);
            m.cmp(b, pred::EQ, g, zero)
        });
        let ua = analyse(&m);
        assert_eq!(ua.defined_level(picked), Level::Group);
        assert_eq!(ua.defined_level(same), Level::Group);
    }

    #[test]
    fn temporal_divergence_at_loop_exit() {
        for divergent in [true, false] {
            let Counted {
                mut m,
                counter,
                exit,
                ..
            } = counted_loop(divergent, false);
            let i32t = m.int(32);
            let header = 1;
            let k = group(&mut m, header);
            let five = m.i32(5);
            let fixed = m.bin(header, Bin::Add, k, five);
            let lcssa = m.phi(exit, i32t);
            m.set_phi(lcssa, vec![(counter, header)]);
            let after = m.bin(exit, Bin::Add, counter, five);
            let kept = m.bin(exit, Bin::Add, fixed, five);
            let ua = analyse(&m);
            let outside = if divergent { Level::Divergent } else { Level::Group };
            assert_eq!(ua.defined_level(counter), Level::Group);
            assert_eq!(ua.at(counter, header), Level::Group);
            assert!(ua.is_group_at(counter, header));
            assert_eq!(ua.at(counter, exit), outside);
            assert_eq!(ua.level(counter), outside);
            assert_eq!(ua.defined_level(lcssa), outside);
            assert_eq!(ua.defined_level(after), outside);
            assert_eq!(ua.defined_level(kept), Level::Group);
            assert_eq!(ua.level(fixed), Level::Group);
        }
    }

    #[test]
    fn wave_op_inside_loop_versus_after_it() {
        for divergent in [true, false] {
            let Counted {
                mut m,
                counter,
                exit,
                latch,
                ..
            } = counted_loop(divergent, false);
            let header = 1;
            let tid = thread(&mut m, header);
            let inside = first_lane(&mut m, header, tid);
            let g = group(&mut m, 0);
            let invariant = first_lane(&mut m, header, g);
            let carried = first_lane(&mut m, header, counter);
            let one = m.i32(1);
            let used = m.bin(latch, Bin::Add, inside, one);
            let after = first_lane(&mut m, exit, tid);
            let mixed = m.bin(exit, Bin::Add, inside, after);
            let ua = analyse(&m);
            let outside = if divergent { Level::Divergent } else { Level::Wave };
            assert_eq!(ua.defined_level(inside), Level::Wave);
            assert_eq!(ua.at(inside, latch), Level::Wave);
            assert_eq!(ua.defined_level(used), Level::Wave);
            assert_eq!(ua.at(inside, exit), outside);
            assert_eq!(ua.defined_level(after), Level::Wave);
            assert_eq!(ua.defined_level(mixed), outside);
            assert_eq!(ua.level(inside), outside);
            assert!(ua.is_wave_at(inside, latch));
            assert_eq!(ua.is_wave(inside), !divergent);
            assert_eq!(ua.defined_level(invariant), Level::Group);
            assert_eq!(ua.at(invariant, exit), Level::Group);
            assert_eq!(ua.defined_level(carried), Level::Group);
            let carried_outside = if divergent { Level::Divergent } else { Level::Group };
            assert_eq!(ua.at(carried, exit), carried_outside);
        }
    }

    #[test]
    fn divergent_latches_make_the_header_divergent() {
        // header: p = phi [0, entry], [1, a], [2, b]; br tid==0 ? a : b;
        // a, b -> header (two latches the lanes take apart); exit on group.
        let mut m = module();
        let i32t = m.int(32);
        let entry = m.new_block();
        let header = m.new_block();
        let body = m.new_block();
        let a = m.new_block();
        let b = m.new_block();
        let exit = m.new_block();
        let tid = thread(&mut m, entry);
        let g = group(&mut m, entry);
        m.terminate(entry, Term::Br(header));
        let p = m.phi(header, i32t);
        let zero = m.i32(0);
        let more = m.cmp(header, pred::NE, g, zero);
        m.terminate(header, Term::CondBr(more, body, exit));
        let split = m.cmp(body, pred::EQ, tid, zero);
        m.terminate(body, Term::CondBr(split, a, b));
        m.terminate(a, Term::Br(header));
        m.terminate(b, Term::Br(header));
        m.terminate(exit, Term::Ret);
        let one = m.i32(1);
        let two = m.i32(2);
        m.set_phi(p, vec![(zero, entry), (one, a), (two, b)]);
        let ua = analyse(&m);
        assert_eq!(ua.defined_level(p), Level::Divergent);
    }

    fn bind_table(m: &mut Module, b: usize, register: u32) -> V {
        use crate::emit::shader::ROOT_CBV_SPACE;
        let i32t = m.int(32);
        let i8t = m.int(8);
        let handle_ty = m.named_struct("dx.types.Handle", vec![]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let lower = m.i32(register);
        let space = m.i32(ROOT_CBV_SPACE);
        let class = m.i8(0);
        let bind = m.aggregate(bind_ty, &[lower, lower, space, class]);
        let zero = m.i32(0);
        let no = m.bool(false);
        let raw = dx(m, b, "dx.op.createHandleFromBinding", handle_ty, 217, &[bind, zero, no]);
        let kind = m.i32(11);
        let props = m.aggregate(props_ty, &[kind, zero]);
        dx(m, b, "dx.op.annotateHandle", handle_ty, 216, &[raw, props])
    }

    fn raw_load(m: &mut Module, b: usize, handle: V, index: V) -> V {
        let i32t = m.int(32);
        let undef = m.undef(i32t);
        let mask = m.i8(1);
        let align = m.i32(4);
        let ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        dx(m, b, "dx.op.rawBufferLoad.i32", ret, 139, &[handle, index, undef, mask, align])
    }

    fn raw_store(m: &mut Module, b: usize, handle: V, index: V, load: V) {
        let i32t = m.int(32);
        let void = m.void();
        let undef = m.undef(i32t);
        let word = m.extract(b, load, 0);
        let handle_ty = m.type_of(handle);
        let fty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t]);
        let f = m.function("dx.op.rawBufferStore.i32", fty, None, false);
        let op = m.i32(140);
        m.call(b, f, vec![op, handle, index, undef, word]);
    }

    fn table_module(register: u32) -> (Module, V) {
        let mut m = module();
        let b = m.new_block();
        let handle = bind_table(&mut m, b, register);
        let index = group(&mut m, b);
        let load = raw_load(&mut m, b, handle, index);
        raw_store(&mut m, b, handle, index, load);
        m.terminate(b, Term::Ret);
        (m, load)
    }

    #[test]
    fn slot_table_loads_are_group_uniform_despite_stores() {
        use crate::emit::shader::SLOT_TABLES;
        let (m, load) = table_module(SLOT_TABLES as u32);
        assert_eq!(analyse(&m).defined_level(load), Level::Group);
        // Another root view in the same space: an SRV (kind 11) read beside
        // the program's own stores is only wave-uniform.
        let (m, load) = table_module(SLOT_TABLES as u32 + 7);
        assert_eq!(analyse(&m).defined_level(load), Level::Wave);
    }

    #[test]
    fn table_load_stays_steady_across_a_divergent_exit() {
        use crate::emit::shader::SLOT_TABLES;
        for (register, outside) in [(SLOT_TABLES as u32, Level::Group), (SLOT_TABLES as u32 + 7, Level::Divergent)] {
            let Counted { mut m, exit, .. } = counted_loop(true, false);
            let header = 1;
            let handle = bind_table(&mut m, 0, register);
            let index = group(&mut m, 0);
            let load = raw_load(&mut m, header, handle, index);
            raw_store(&mut m, exit, handle, index, load);
            let ua = analyse(&m);
            assert_eq!(ua.at(load, exit), outside);
        }
    }

    #[test]
    fn single_wave_group_maps_wave_to_group() {
        let mut m = module();
        let b = m.new_block();
        let tid = thread(&mut m, b);
        let first = first_lane(&mut m, b, tid);
        m.terminate(b, Term::Ret);
        let narrow = Scope {
            host_tables: true,
            wave_is_group: true,
        };
        assert_eq!(UniformAnalysis::new(&m, narrow).level(first), Level::Group);
        assert_eq!(analyse(&m).level(first), Level::Wave);
        assert_eq!(UniformAnalysis::new(&m, narrow).level(tid), Level::Divergent);
    }

    #[test]
    fn scope_of_context_knows_one_wave_compute_groups() {
        let ctx = |is_compute: bool, threads: [u32; 3], wave_size: Option<u32>| OptContext {
            is_compute,
            is_mesh: false,
            threads: Some(threads),
            wave_size,
            host_wave_min: 32,
            host_wave_max: 32,
        };
        assert!(Scope::of_context(&ctx(true, [32, 1, 1], None)).wave_is_group);
        assert!(Scope::of_context(&ctx(true, [8, 4, 1], None)).wave_is_group);
        assert!(!Scope::of_context(&ctx(true, [64, 1, 1], None)).wave_is_group);
        assert!(Scope::of_context(&ctx(true, [64, 1, 1], Some(64))).wave_is_group);
        assert!(!Scope::of_context(&ctx(false, [32, 1, 1], None)).wave_is_group);
        let mut unknown = ctx(true, [32, 1, 1], None);
        unknown.threads = None;
        assert!(!Scope::of_context(&unknown).wave_is_group);
        assert_eq!(Scope::plain(), Scope::tables());
    }

    #[test]
    fn select_between_value_and_its_first_lane() {
        let mut m = module();
        let b = m.new_block();
        let tid = thread(&mut m, b);
        let g = group(&mut m, b);
        let zero = m.i32(0);
        let c = m.cmp(b, pred::EQ, tid, zero);
        let g_first = first_lane(&mut m, b, g);
        let kept = m.select(b, c, g, g_first);
        let t_first = first_lane(&mut m, b, tid);
        let mixed = m.select(b, c, tid, t_first);
        let plain = m.select(b, c, g, zero);
        m.terminate(b, Term::Ret);
        let ua = analyse(&m);
        assert_eq!(ua.level(kept), Level::Group);
        assert_eq!(ua.level(mixed), Level::Divergent);
        assert_eq!(ua.level(plain), Level::Divergent);
    }

    #[test]
    fn undef_and_shared_loads_are_divergent() {
        let mut m = module();
        let b = m.new_block();
        let i32t = m.int(32);
        let undef = m.undef(i32t);
        let g = group(&mut m, b);
        let sum = m.bin(b, Bin::Add, g, undef);
        let shared = m.global("lds", i32t, 3);
        let read = m.load(b, shared);
        m.terminate(b, Term::Ret);
        let ua = analyse(&m);
        assert_eq!(ua.level(undef), Level::Divergent);
        assert_eq!(ua.defined_level(sum), Level::Divergent);
        assert_eq!(ua.defined_level(read), Level::Divergent);
        assert_eq!(ua.defined_level(g), Level::Group);
    }

    #[test]
    fn irreducible_cycles_fall_back_to_divergent_phis() {
        let mut m = module();
        let i32t = m.int(32);
        let entry = m.new_block();
        let a = m.new_block();
        let b = m.new_block();
        let exit = m.new_block();
        let g = group(&mut m, entry);
        let zero = m.i32(0);
        let c = m.cmp(entry, pred::EQ, g, zero);
        m.terminate(entry, Term::CondBr(c, a, b));
        let p = m.phi(a, i32t);
        m.terminate(a, Term::CondBr(c, b, exit));
        m.terminate(b, Term::Br(a));
        m.set_phi(p, vec![(zero, entry), (g, b)]);
        let sum = m.bin(exit, Bin::Add, g, g);
        m.terminate(exit, Term::Ret);
        let ua = analyse(&m);
        assert!(!ua.reducible());
        assert_eq!(ua.level(p), Level::Divergent);
        assert_eq!(ua.level(sum), Level::Group);
    }

    #[test]
    fn cache_reuses_until_the_module_changes() {
        let Counted { mut m, counter, .. } = counted_loop(false, false);
        let cache = UniformityCache::default();
        let a = cache.get(&m, Scope::plain());
        let b = cache.get(&m, Scope::plain());
        assert!(Arc::ptr_eq(&a, &b));
        let narrow = Scope {
            host_tables: true,
            wave_is_group: true,
        };
        assert!(!Arc::ptr_eq(&a, &cache.get(&m, narrow)));
        let one = m.i32(1);
        m.bin(3, Bin::Add, counter, one);
        let c = cache.get(&m, Scope::plain());
        assert!(!Arc::ptr_eq(&a, &c));
        assert!(*c == UniformAnalysis::new(&m, Scope::plain()));
    }

    fn sink(m: &mut Module, b: usize, v: V) {
        let ty = m.type_of(v);
        let ptr = m.global("out", ty, 3);
        m.store(b, ptr, v);
    }

    fn stored(m: &Module, b: usize) -> Vec<V> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match m.insts[i as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn folds_wave_ops_on_wave_uniform_values() {
        let mut m = module();
        let b = m.new_block();
        let i1 = m.int(1);
        let i32t = m.int(32);
        let tid = thread(&mut m, b);
        let g = group(&mut m, b);
        let zero = m.i32(0);
        let first = first_lane(&mut m, b, tid);
        // `first` is wave-uniform: reading it again changes nothing.
        let again = first_lane(&mut m, b, first);
        let flag = m.cmp(b, pred::EQ, g, zero);
        let any = dx(&mut m, b, "dx.op.waveAnyTrue", i1, 113, &[flag]);
        let all = dx(&mut m, b, "dx.op.waveAllTrue", i1, 114, &[flag]);
        let eq = dx(&mut m, b, "dx.op.waveActiveAllEqual.i32", i1, 115, &[g]);
        let three = m.i32(3);
        let unsigned = m.i8(1);
        let max = dx(&mut m, b, "dx.op.waveActiveOp.i32", i32t, 119, &[first, three, unsigned]);
        let sum_op = m.i32(0);
        let sum = dx(&mut m, b, "dx.op.waveActiveOp.i32", i32t, 119, &[first, sum_op, unsigned]);
        let lane = m.i32(5);
        let at = dx(&mut m, b, "dx.op.waveReadLaneAt.i32", i32t, 117, &[g, lane]);
        let varying = first_lane(&mut m, b, tid);
        for v in [again, any, all, eq, max, sum, at, varying] {
            sink(&mut m, b, v);
        }
        m.terminate(b, Term::Ret);
        let cache = UniformityCache::default();
        assert!(m.fold_analysed_wave_ops(&cache, Scope::plain()));
        let yes = m.bool(true);
        assert_eq!(stored(&m, b), vec![first, flag, flag, yes, first, sum, g, varying]);
        assert!(!m.fold_analysed_wave_ops(&cache, Scope::plain()));
    }

    #[test]
    fn pixel_programs_fold_only_first_lane_reads() {
        let mut m = module();
        m.pixel_stage = true;
        let b = m.new_block();
        let i1 = m.int(1);
        let g = group(&mut m, b);
        let zero = m.i32(0);
        let first = first_lane(&mut m, b, g);
        let flag = m.cmp(b, pred::EQ, g, zero);
        let any = dx(&mut m, b, "dx.op.waveAnyTrue", i1, 113, &[flag]);
        sink(&mut m, b, first);
        sink(&mut m, b, any);
        m.terminate(b, Term::Ret);
        assert!(m.fold_analysed_wave_ops(&UniformityCache::default(), Scope::plain()));
        assert_eq!(stored(&m, b), vec![g, any]);
    }

    #[test]
    fn wave_value_after_a_divergent_exit_is_not_folded() {
        let Counted {
            mut m, exit, latch, ..
        } = counted_loop(true, false);
        let header = 1;
        let tid = thread(&mut m, header);
        let inside = first_lane(&mut m, header, tid);
        let in_loop = first_lane(&mut m, latch, inside);
        sink(&mut m, latch, in_loop);
        let after = first_lane(&mut m, exit, inside);
        sink(&mut m, exit, after);
        assert!(m.fold_analysed_wave_ops(&UniformityCache::default(), Scope::plain()));
        assert_eq!(stored(&m, latch), vec![inside]);
        assert_eq!(stored(&m, exit), vec![after]);
    }

    #[test]
    fn switch_gates_the_pipeline_fold() {
        for on in [true, false] {
            FORCE.with(|f| f.set(Some(on)));
            let mut m = module();
            let b = m.new_block();
            let g = group(&mut m, b);
            let one = m.i32(1);
            let x = m.bin(b, Bin::Add, g, one);
            let first = first_lane(&mut m, b, x);
            let i32t = m.int(32);
            let ptr = m.global("out", i32t, 3);
            m.store(b, ptr, first);
            m.terminate(b, Term::Ret);
            m.set_wave_uniform(false, false);
            m.optimise(super::super::opt::FOLD | super::super::opt::DEAD);
            let stored = stored(&m, b)[0];
            if on {
                assert_eq!(stored, x);
            }
        }
        FORCE.with(|f| f.set(None));
    }
}
