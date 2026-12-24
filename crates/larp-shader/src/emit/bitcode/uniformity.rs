//! Conservative uniformity proofs for values and loop recurrences, and the
//! read-lane elimination built on them ([`Module::read_lane_elim`]).
//!
//! Ported from larp-more-better v0.6.3
//! (`crates/larp-shader/src/emit/bitcode/uniformity.rs`), GPL-3.0-or-later.
//! Adapted to this fork's IR (two-operand `Op::Bin`, no `det` hash sets) and
//! gated with the unified analysis on `LARP_UNIFORM_ANALYSIS`
//! ([`super::uniform_analysis::uniform_analysis_on`]) instead of LMB's
//! epoch-3 switch. The host's read-only slot tables are always group-uniform
//! here, as in `reuse.rs`.

use super::opt::{Tree, map_operands, resolve};
use super::reuse::is_host_table_handle;
use super::{Const, FxHashMap, Module, Op, Term, V};

/// Whether `v` is provably the same in every active lane of the group,
/// whatever block reads it. Phis, loads and every lane-dependent call are
/// not ([`Control::uniform_phis`] proves loop recurrences into `memo`).
pub(super) fn uniform(m: &Module, v: V, memo: &mut [Option<bool>], depth: u32) -> bool {
    match v {
        V::Const(i) => match m.consts.get(i as usize).map(|c| &c.1) {
            Some(Const::Undef) | None => false,
            Some(Const::Aggregate(fields)) => {
                fields.iter().all(|&f| uniform(m, V::Const(f), memo, depth))
            }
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
            let mut same = |v| uniform(m, v, memo, depth - 1);
            let value = match &m.insts[i].op {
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
                    // Wave operations are uniform only within one dynamic
                    // iteration (`uniform_at` in `read_lane_elim`); here only
                    // the host's read-only slot tables are.
                    let slot_table_load = name.starts_with("dx.op.rawBufferLoad.")
                        && args.len() >= 3
                        && is_host_table_handle(m, args[1]);
                    if slot_table_load {
                        same(args[1])
                            && same(args[2])
                            && args[3..].iter().all(|&a| undef(m, a) || same(a))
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

/// An `undef` constant: the unused offset of a raw buffer read.
fn undef(m: &Module, v: V) -> bool {
    matches!(v, V::Const(c) if matches!(m.consts.get(c as usize), Some((_, Const::Undef))))
}

/// Natural loop with a single outside entry (`entry -> header`) and reducible body.
pub(super) struct Loop {
    pub(super) header: usize,
    pub(super) entry: usize,
    /// By block: in the loop.
    pub(super) body: Vec<bool>,
}

/// Dominance, loop nesting, and SSA definition placement for a [`Module`]
/// (with at least one block).
pub(super) struct Control {
    pub(super) tree: Tree,
    /// By instruction: its reached block (`usize::MAX`: none).
    pub(super) owner: Vec<usize>,
    pub(super) loops: Vec<Loop>,
    /// By block: its preorder interval in the dominator tree.
    spans: Vec<(usize, usize)>,
    /// By block: the headers of the natural loops it is in.
    containing: Vec<Vec<usize>>,
    /// Every retreating edge goes to a block that dominates its source.
    reducible: bool,
}

impl Control {
    /// Analyzes dominance intervals and natural loops of `m`.
    pub(super) fn new(m: &Module) -> Self {
        let tree = m.dominator_tree();
        let n = m.blocks.len();
        let mut spans = vec![(0, 0); n];
        let mut sequence = 0;
        let mut work = vec![(0, false)];
        while let Some((b, exit)) = work.pop() {
            if exit {
                spans[b].1 = sequence;
            } else {
                spans[b].0 = sequence;
                sequence += 1;
                work.push((b, true));
                work.extend(tree.children[b].iter().rev().map(|&child| (child, false)));
            }
        }
        let mut owner = vec![usize::MAX; m.insts.len()];
        for &b in &tree.order {
            for &i in m.blocks[b].body.iter().chain(&m.blocks[b].phis) {
                owner[i as usize] = b;
            }
        }
        let mut rank = vec![usize::MAX; n];
        for (i, &b) in tree.order.iter().enumerate() {
            rank[b] = i;
        }
        let mut control = Self {
            tree,
            owner,
            loops: Vec::new(),
            spans,
            containing: vec![Vec::new(); n],
            reducible: true,
        };
        let order = control.tree.order.clone();
        for &header in &order {
            let (mut pending, entries): (Vec<_>, Vec<_>) = control.tree.preds[header]
                .iter()
                .copied()
                .partition(|&p| control.dominates(header, p));
            control.reducible &= entries.iter().all(|&p| rank[p] < rank[header]);
            if pending.is_empty() {
                continue;
            }
            let mut body = vec![false; n];
            body[header] = true;
            while let Some(b) = pending.pop() {
                if !body[b] {
                    body[b] = true;
                    pending.extend(control.tree.preds[b].iter().copied());
                }
            }
            for b in (0..n).filter(|&b| body[b]) {
                control.containing[b].push(header);
            }
            if let [entry] = entries[..]
                && (0..n).filter(|&b| body[b]).all(|b| control.dominates(header, b))
            {
                control.loops.push(Loop {
                    header,
                    entry,
                    body,
                });
            }
        }
        control
    }

    /// Whether block `a` dominates block `b` (both reached).
    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        self.spans[a].0 <= self.spans[b].0 && self.spans[b].0 < self.spans[a].1
    }

    /// Whether `v` is defined in a block dominating `block`.
    pub(super) fn available(&self, v: V, block: usize) -> bool {
        match v {
            V::Inst(i) => {
                let owner = self.owner[i as usize];
                owner != usize::MAX && self.dominates(owner, block)
            }
            _ => true,
        }
    }

    /// A wave value defined in a loop may come from a different iteration in
    /// each lane after the exit reconverges. Within that loop, a dominated
    /// use can only see the defining dynamic iteration.
    pub(super) fn same_iteration(&self, from: usize, to: usize) -> bool {
        from == to
            || (self.reducible
                && self.dominates(from, to)
                && self.containing[from]
                    .iter()
                    .all(|header| self.containing[to].contains(header)))
    }

    /// Header phis of single-entry loops whose recurrences and every branch
    /// inside the loop are uniform: the group goes round such a loop together.
    pub(super) fn uniform_phis(&self, m: &Module) -> Vec<Option<bool>> {
        let mut proven = vec![None; m.insts.len()];
        for lp in &self.loops {
            let mut phis = m.blocks[lp.header].phis.clone();
            while !phis.is_empty() {
                let mut assumed = proven.clone();
                for &i in &phis {
                    assumed[i as usize] = Some(true);
                }
                let mut same = |v| uniform(m, v, &mut assumed, 48);
                let count = phis.len();
                phis.retain(|&i| match &m.insts[i as usize].op {
                    Op::Phi(incoming) => incoming.iter().all(|&(v, _)| same(v)),
                    _ => false,
                });
                if phis.len() != count {
                    continue;
                }
                // A varying exit or back edge can desynchronize otherwise
                // identical recurrences.
                if (0..lp.body.len()).filter(|&b| lp.body[b]).all(|b| match m.blocks[b].term {
                    Some(Term::CondBr(c, t, f)) if t != f => same(c),
                    _ => true,
                }) {
                    for i in phis {
                        proven[i as usize] = Some(true);
                    }
                }
                break;
            }
        }
        proven
    }
}

/// A wave operation whose result is the same in every lane that runs it
/// together.
fn wave_uniform_result(name: &str) -> bool {
    name.starts_with("dx.op.waveReadLaneFirst.")
        || name.starts_with("dx.op.waveActiveOp.")
        || name.starts_with("dx.op.waveActiveBit.")
        || name.starts_with("dx.op.waveActiveAllEqual.")
        || matches!(name, "dx.op.waveActiveBallot" | "dx.op.waveAnyTrue" | "dx.op.waveAllTrue")
}

/// Whether `v` is the same in every lane of a wave that reads it together in
/// `use_blk`: [`uniform`], or made of wave operations run in the same
/// dynamic loop iteration as the read. `local` remembers what was found for
/// this `use_blk` (a value found not uniform at a smaller depth stays so:
/// fewer folds, never a wrong one).
fn uniform_at(
    m: &Module,
    ctrl: &Control,
    use_blk: usize,
    v: V,
    memo: &mut [Option<bool>],
    local: &mut FxHashMap<u32, bool>,
    depth: u32,
) -> bool {
    if uniform(m, v, memo, depth) {
        return true;
    }
    let V::Inst(i) = v else { return false };
    if depth == 0 {
        return false;
    }
    if let Some(&known) = local.get(&i) {
        return known;
    }
    let idx = i as usize;
    let owner = ctrl.owner[idx];
    if owner == usize::MAX {
        return false;
    }
    let value = uniform_at_op(m, ctrl, use_blk, idx, owner, memo, local, depth);
    local.insert(i, value);
    value
}

#[allow(clippy::too_many_arguments)]
fn uniform_at_op(
    m: &Module,
    ctrl: &Control,
    use_blk: usize,
    idx: usize,
    owner: usize,
    memo: &mut [Option<bool>],
    local: &mut FxHashMap<u32, bool>,
    depth: u32,
) -> bool {
    let mut at = |x: V| uniform_at(m, ctrl, use_blk, x, memo, local, depth - 1);
    match &m.insts[idx].op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) => at(*a) && at(*b),
        Op::Cast(_, x) | Op::Extract(x, _) => at(*x),
        Op::Select(c, a, b) => at(*c) && at(*a) && at(*b),
        Op::Call(f, args) => {
            let name = m.funcs[*f as usize].name.as_str();
            if wave_uniform_result(name) {
                // Lanes see one wave result only in the iteration that made it.
                return ctrl.same_iteration(owner, use_blk);
            }
            let pure_unary = name.starts_with("dx.op.unary.")
                && !args
                    .first()
                    .and_then(|&op| m.int_k(op))
                    .is_some_and(|(_, code)| matches!(code, 83..=86));
            let table_load = name.starts_with("dx.op.rawBufferLoad.")
                && args.len() >= 3
                && is_host_table_handle(m, args[1]);
            let same_fn = pure_unary
                || name.starts_with("dx.op.binary.")
                || name.starts_with("dx.op.tertiary.")
                || name.starts_with("dx.op.cbufferLoadLegacy.");
            if table_load {
                args.iter().all(|&a| undef(m, a) || at(a))
            } else {
                same_fn && args.iter().all(|&a| at(a))
            }
        }
        _ => false,
    }
}

impl Module {
    /// `ReadLaneElimination`: replaces `dx.op.waveReadLaneFirst(118, u)` by
    /// `u` wherever `u` is provably wave-uniform in the read's block (each
    /// wave-made part of `u` from the same dynamic loop iteration).
    pub(super) fn read_lane_elim(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let is_rlf = |m: &Module, i: u32| -> Option<V> {
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                return None;
            };
            (m.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst.")
                && args.len() == 2
                && m.int_k(args[0]) == Some((32, 118)))
            .then(|| args[1])
        };
        if !self.funcs.iter().any(|f| f.name.starts_with("dx.op.waveReadLaneFirst.")) {
            return false;
        }
        let n = self.insts.len();
        let ctrl = Control::new(self);
        let mut memo = vec![None; n];
        let mut local = FxHashMap::default();
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut any = false;
        for &b in &ctrl.tree.order {
            local.clear();
            for &i in &self.blocks[b].body {
                if let Some(src) = is_rlf(self, i)
                    && uniform_at(self, &ctrl, b, src, &mut memo, &mut local, 16)
                {
                    repl[i as usize] = Some(src);
                    any = true;
                }
            }
        }
        if !any {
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

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Module, Op, Term, Ty, V, pred};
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

    fn sink(m: &mut Module, b: usize, v: V) {
        let i32t = m.int(32);
        let ptr = m.global("out", i32t, 3);
        m.store(b, ptr, v);
    }

    fn stored(m: &Module, b: usize) -> V {
        m.blocks[b]
            .body
            .iter()
            .rev()
            .find_map(|&i| match m.insts[i as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            })
            .expect("a store")
    }

    #[test]
    fn context_free_uniformity() {
        let mut m = module();
        let b = m.new_block();
        let g = group(&mut m, b);
        let tid = thread(&mut m, b);
        let one = m.i32(1);
        let i32t = m.int(32);
        let undef = m.undef(i32t);
        let sum = m.bin(b, Bin::Add, g, one);
        let mixed = m.bin(b, Bin::Add, g, tid);
        let with_undef = m.bin(b, Bin::Add, g, undef);
        m.terminate(b, Term::Ret);
        let mut memo = vec![None; m.insts.len()];
        assert!(uniform(&m, sum, &mut memo, 16));
        assert!(!uniform(&m, mixed, &mut memo, 16));
        assert!(!uniform(&m, with_undef, &mut memo, 16));
        assert!(!uniform(&m, tid, &mut memo, 16));
    }

    #[test]
    fn read_lane_of_uniform_value_is_the_value() {
        let mut m = module();
        let b = m.new_block();
        let g = group(&mut m, b);
        let one = m.i32(1);
        let sum = m.bin(b, Bin::Add, g, one);
        let first = first_lane(&mut m, b, sum);
        sink(&mut m, b, first);
        m.terminate(b, Term::Ret);
        assert!(m.read_lane_elim());
        assert_eq!(stored(&m, b), sum);
    }

    #[test]
    fn read_lane_of_thread_id_stays() {
        let mut m = module();
        let b = m.new_block();
        let tid = thread(&mut m, b);
        let first = first_lane(&mut m, b, tid);
        sink(&mut m, b, first);
        m.terminate(b, Term::Ret);
        assert!(!m.read_lane_elim());
        assert_eq!(stored(&m, b), first);
    }

    /// entry -> header; header: wave value, br c, latch, exit; latch -> header.
    fn loop_with_wave_value(divergent_exit: bool) -> (Module, V, usize, usize) {
        let mut m = module();
        let i32t = m.int(32);
        let entry = m.new_block();
        let header = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let tid = thread(&mut m, entry);
        let n = group(&mut m, entry);
        m.terminate(entry, Term::Br(header));
        let counter = m.phi(header, i32t);
        let inner = first_lane(&mut m, header, tid);
        let bound = if divergent_exit { tid } else { n };
        let c = m.cmp(header, pred::IULT, counter, bound);
        m.terminate(header, Term::CondBr(c, latch, exit));
        let one = m.i32(1);
        let next = m.bin(latch, Bin::Add, counter, one);
        m.terminate(latch, Term::Br(header));
        m.terminate(exit, Term::Ret);
        let zero = m.i32(0);
        m.set_phi(counter, vec![(zero, entry), (next, latch)]);
        (m, inner, latch, exit)
    }

    #[test]
    fn wave_value_in_same_iteration_folds_but_not_after_exit() {
        let (mut m, inner, latch, exit) = loop_with_wave_value(true);
        let in_loop = first_lane(&mut m, latch, inner);
        sink(&mut m, latch, in_loop);
        let after = first_lane(&mut m, exit, inner);
        sink(&mut m, exit, after);
        assert!(m.read_lane_elim());
        assert_eq!(stored(&m, latch), inner);
        assert_eq!(stored(&m, exit), after, "lanes leave the loop in different iterations");
    }

    #[test]
    fn control_finds_single_entry_loops_and_iterations() {
        let (m, _, latch, exit) = loop_with_wave_value(false);
        let ctrl = Control::new(&m);
        assert_eq!(ctrl.loops.len(), 1);
        let lp = &ctrl.loops[0];
        assert_eq!((lp.header, lp.entry), (1, 0));
        assert!(lp.body[1] && lp.body[latch] && !lp.body[exit]);
        assert!(ctrl.same_iteration(1, latch));
        assert!(!ctrl.same_iteration(1, exit));
        assert!(ctrl.dominates(0, exit));
    }

    #[test]
    fn uniform_phis_need_uniform_branches() {
        for divergent in [false, true] {
            let (m, _, _, _) = loop_with_wave_value(divergent);
            let ctrl = Control::new(&m);
            let proven = ctrl.uniform_phis(&m);
            let counter = m.blocks[1].phis[0] as usize;
            assert_eq!(proven[counter], (!divergent).then_some(true));
        }
    }
}
