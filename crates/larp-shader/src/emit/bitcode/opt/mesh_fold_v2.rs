//! Folded mesh read motion. Adapted from larp-more-better v0.6.1
//! (mesh_fold_v2.rs and pressure.rs, GPL-3.0-or-later), with the v0.6.3
//! (GPL-3.0-or-later) Wave 4 levers:
//!
//! - `LARP_E3_MESH_FOLD_DYN` (default on): past the fixed uniform budget,
//!   further reads of the folded loop move while the measured register peak
//!   keeps the warp's occupancy on an NVIDIA SM (`pressure::keeps_occupancy`), found
//!   by the rollback-safe bisection of `trial.rs`.
//! - `LARP_MESH_GUARD_MERGE` (opt-in on NVIDIA wave32 hosts): runs of output
//!   stores behind the same guard, each in its own diamond, become one
//!   diamond in any mesh program, folded or not
//!   ([`Module::merge_mesh_output_guards`]).

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

use super::pressure::keeps_occupancy;
use super::trial::Fit;
use super::{
    Bin, Const, Effect, Module, Op, Term, Tree, Ty, TypeDef, V, bitcode_passes, for_each_operand,
    pred, successors,
};

thread_local! {
    static MESH_FOLD_DYN_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// `LARP_E3_MESH_FOLD_DYN` (default on; `0`, `off` or `false` turns it off).
pub(crate) fn mesh_fold_dyn_enabled() -> bool {
    if let Some(on) = MESH_FOLD_DYN_OVERRIDE.with(Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        bitcode_passes::switch_default_on(std::env::var("LARP_E3_MESH_FOLD_DYN").ok().as_deref())
    })
}

/// Runs `f` with [`mesh_fold_dyn_enabled`] forced on this thread.
#[cfg(test)]
pub(super) fn with_mesh_fold_dyn<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            MESH_FOLD_DYN_OVERRIDE.with(|o| o.set(self.0));
        }
    }
    let _reset = Reset(MESH_FOLD_DYN_OVERRIDE.with(|o| o.replace(Some(on))));
    f()
}

/// `LARP_MESH_GUARD_MERGE` (opt-in `1`), only on an NVIDIA wave32 host.
pub(crate) fn mesh_guard_merge_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::emit::lower::host_nvidia()
        && crate::emit::lower::host_uses_wave32()
        && *ON.get_or_init(|| {
            bitcode_passes::switch_opt_in(std::env::var("LARP_MESH_GUARD_MERGE").ok().as_deref())
        })
}

const HALF_REG: usize = 2;
const MAX_UNIFORM_SCALARS: usize = 24;
type Hoist = Vec<(usize, u32)>;

/// Weight in half-registers. Charge the entire aggregate, including status.
fn weight(m: &Module, ty: Ty) -> usize {
    match &m.types[ty.0 as usize] {
        TypeDef::Void | TypeDef::Func(..) => 0,
        TypeDef::Int(1..=16) => 1,
        TypeDef::Double | TypeDef::Int(33..) | TypeDef::Ptr(..) => 4,
        TypeDef::Float | TypeDef::Int(..) => HALF_REG,
        TypeDef::Struct(Some(name), _) if name == "dx.types.Handle" => HALF_REG,
        TypeDef::Struct(_, fields) => fields.iter().map(|&t| weight(m, t)).sum(),
        TypeDef::Array(n, t) | TypeDef::Vector(n, t) => *n as usize * weight(m, *t),
    }
}

/// Check that every path from the header reaches the latch within this
/// iteration. Reverse postorder is topological once the latch edge is cut.
/// A bypass, nested cycle or return fails closed, including infinite paths.
fn reaches_latch(m: &Module, tree: &Tree, header: usize, latch: usize) -> bool {
    let mut must = vec![false; m.blocks.len()];
    must[latch] = true;
    for &b in tree.order.iter().rev() {
        if b == latch {
            continue;
        }
        let succ = successors(m.blocks[b].term);
        must[b] = !succ.is_empty() && succ.iter().all(|&s| must[s]);
        if b == header {
            break;
        }
    }
    must[header]
}

impl Module {
    pub(in crate::emit::bitcode) fn mesh_readonly_handle(&self, h: V) -> bool {
        let Some([_, _, V::Const(props)]) = self.call_args(h, "dx.op.annotateHandle") else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[*props as usize].1 else {
            return false;
        };
        // No UAV, rasterizer-ordered or globally coherent views.
        fields.first().is_some_and(
            |&word| matches!(self.int_k(V::Const(word)), Some((32, flags)) if flags & 0x7000 == 0),
        )
    }

    /// Group uniformity, stricter than wave uniformity. A phi of two
    /// constants can still select a different count on each virtual slice.
    pub(in crate::emit::bitcode) fn mesh_uniform_values(&self, order: &[usize]) -> Vec<bool> {
        let ff = self.fixed_funcs();
        let mut uniform = vec![false; self.insts.len()];
        let mut uniform_control = true;
        for &b in order {
            let block = &self.blocks[b];
            if uniform_control {
                for &id in &block.phis {
                    if let Op::Phi(incoming) = &self.insts[id as usize].op {
                        uniform[id as usize] = !incoming.is_empty()
                            && incoming
                                .iter()
                                .all(|&(v, _)| self.uniform_value(v, &uniform));
                    }
                }
            }
            for &id in &block.body {
                uniform[id as usize] = match &self.insts[id as usize].op {
                    Op::Call(_, args) if self.dx_code(id) == Some(118) => {
                        args.len() == 2 && self.uniform_value(args[1], &uniform)
                    }
                    _ => self.uniform_inst(id, &uniform, true, &ff),
                };
            }
            if let Some(Term::CondBr(cond, ..)) = block.term {
                uniform_control &= self.uniform_value(cond, &uniform);
            }
        }
        uniform
    }

    /// Once the latch post-dominates the header, the strict dominators of
    /// the latch below the header are precisely the blocks every slice runs.
    /// This avoids building a second whole-function post-dominator tree.
    fn always_run_blocks(&self, tree: &Tree, header: usize, latch: usize) -> Option<Vec<usize>> {
        if !Self::dominates(&tree.idom, header, latch) || !reaches_latch(self, tree, header, latch)
        {
            return None;
        }
        let mut chain = Vec::new();
        let mut b = tree.idom[latch];
        while b != header {
            chain.push(b);
            b = tree.idom[b];
        }
        chain.reverse();
        Some(chain)
    }

    fn steady_read_hoists(&self, tree: &Tree, preheader: usize, chain: &[usize]) -> Vec<Hoist> {
        let uniform = self.mesh_uniform_values(&tree.order);
        let mut steady = BTreeSet::new();
        for &b in &tree.order {
            if Self::dominates(&tree.idom, b, preheader) {
                let block = &self.blocks[b];
                steady.extend(
                    block
                        .phis
                        .iter()
                        .chain(&block.body)
                        .copied()
                        .filter(|&i| uniform[i as usize]),
                );
            }
        }
        let mut arithmetic = BTreeMap::new();
        let mut hoists = Vec::new();
        let mut rank = 0;
        for &b in chain {
            for &id in &self.blocks[b].body {
                if !uniform[id as usize] {
                    continue;
                }
                let op = &self.insts[id as usize].op;
                let mut available = true;
                for_each_operand(op, |v| {
                    if let V::Inst(d) = v {
                        available &= steady.contains(&d) || arithmetic.contains_key(&d);
                    }
                });
                if !available {
                    continue;
                }
                rank += 1;
                if !matches!(self.dx_code(id), Some(59 | 68 | 118 | 139 | 216..=218)) {
                    arithmetic.insert(id, (rank, b));
                    continue;
                }

                // Pull just the address/sizing work needed for this read.
                // Removing on discovery handles diamonds without recursion.
                let mut work = vec![id];
                let mut needed = Vec::new();
                while let Some(i) = work.pop() {
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if let V::Inst(d) = v
                            && let Some((r, block)) = arithmetic.remove(&d)
                        {
                            needed.push((r, block, d));
                            work.push(d);
                        }
                    });
                }
                needed.sort_unstable();
                let mut group: Hoist = needed.into_iter().map(|(_, b, i)| (b, i)).collect();
                group.push((b, id));
                steady.extend(group.iter().map(|&(_, i)| i));
                hoists.push(group);
            }
        }
        hoists
    }

    /// Fit a dependency-closed prefix in the uniform budget. Charge each
    /// result and any address arithmetic also used outside that group.
    fn hoist_fitting_mesh_reads(&mut self, preheader: usize, groups: Vec<Hoist>) -> usize {
        if groups.is_empty() {
            return 0;
        }
        let mut uses = self.instruction_uses();
        let mut budget = MAX_UNIFORM_SCALARS * HALF_REG;
        let mut moved = 0;
        let mut taken = BTreeSet::new();
        let mut sources = BTreeSet::new();
        for group in &groups {
            for &(_, id) in group {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(i) = v {
                        uses[i as usize] -= 1;
                    }
                });
            }
            let cost: usize = group
                .iter()
                .enumerate()
                .filter(|&(n, &(_, i))| n + 1 == group.len() || uses[i as usize] > 0)
                .map(|(_, &(_, id))| weight(self, self.insts[id as usize].ty))
                .sum();
            if cost > budget {
                break;
            }
            budget -= cost;
            for &(b, id) in group {
                taken.insert(id);
                sources.insert(b);
                self.blocks[preheader].body.push(id);
            }
            moved += 1;
        }
        for b in sources {
            self.blocks[b].body.retain(|id| !taken.contains(id));
        }
        if moved < groups.len() && mesh_fold_dyn_enabled() {
            moved += self.hoist_fitting_occupancy(preheader, &groups[moved..]);
        }
        moved
    }

    /// `LARP_E3_MESH_FOLD_DYN`: the longest further prefix of `rest` whose
    /// measured register peak keeps the occupancy of the loop as it stands.
    /// Every group was proven movable; only the budget held it back.
    fn hoist_fitting_occupancy(&mut self, preheader: usize, rest: &[Hoist]) -> usize {
        let before = self.register_peak();
        let (taken, _) = self.apply_fitting(
            rest.len(),
            Fit::Prefix,
            |after| keeps_occupancy(before, after),
            |m, take| {
                for &n in take {
                    for &(b, id) in &rest[n] {
                        m.blocks[b].body.retain(|&x| x != id);
                        m.blocks[preheader].body.push(id);
                    }
                }
            },
        );
        taken.len()
    }

    /// Check the induction variable and edges so a coincidental back edge
    /// in a different program cannot enable read motion.
    fn folded_mesh_loop(&self, tree: &Tree, header: usize) -> Option<(usize, usize)> {
        let [phi] = *self.blocks[header].phis.as_slice() else {
            return None;
        };
        let Op::Phi(inc) = &self.insts[phi as usize].op else {
            return None;
        };
        let &[(zero, pre), (next, latch)] = inc.as_slice() else {
            return None;
        };
        if pre == latch || header == latch || pre == header
            || tree.preds[header].len() != 2
            || !tree.preds[header].contains(&pre)
            || !tree.preds[header].contains(&latch)
            || self.int_k(zero) != Some((32, 0))
            || !matches!(self.blocks[pre].term, Some(Term::Br(h)) if h == header)
            // A successful hoist appends the accepted prefix after the
            // physical lane read. A second invocation must not reset its budget.
            || self.blocks[pre].body.last().and_then(|&i| self.dx_code(i)) != Some(96)
            || !self.blocks[pre]
                .body
                .iter()
                .any(|&i| self.dx_code(i) == Some(168))
            || !matches!(self.op_of(next), Some(&Op::Bin(Bin::Add, V::Inst(i), one))
                if i == phi && self.int_k(one) == Some((32, 1)))
        {
            return None;
        }
        let Some(Term::CondBr(c, back, exit)) = self.blocks[latch].term else {
            return None;
        };
        let &Op::Cmp(pred::IULT, n, limit) = self.op_of(c)? else {
            return None;
        };
        (back == header
            && n == next
            && matches!(self.int_k(limit), Some((32, 2..=4)))
            && matches!(self.blocks[exit].term, Some(Term::Ret)))
        .then_some((pre, latch))
    }

    fn hoist_mesh_loop(&mut self, tree: &Tree, pre: usize, header: usize, latch: usize) -> usize {
        let Some(chain) = self.always_run_blocks(tree, header, latch) else {
            return 0;
        };
        // Standalone callers may run after another optimizer. Recheck that
        // no writes or synchronization can change memory across iterations.
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                match &self.insts[i as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => return 0,
                    Op::Call(_, _)
                        if !matches!(self.dx_code(i), Some(96 | 118 | 168 | 169 | 171 | 172))
                            && !self.mesh_local_call(i) =>
                    {
                        return 0;
                    }
                    _ => {}
                }
            }
        }
        let groups = self.steady_read_hoists(tree, pre, &chain);
        self.hoist_fitting_mesh_reads(pre, groups)
    }

    pub(crate) fn hoist_folded_mesh_reads_at(
        &mut self,
        pre: usize,
        header: usize,
        latch: usize,
    ) -> usize {
        if header >= self.blocks.len() || !super::super::mesh_fold::enabled() {
            return 0;
        }
        let tree = self.dominator_tree();
        if self.folded_mesh_loop(&tree, header) != Some((pre, latch)) {
            return 0;
        }
        self.hoist_mesh_loop(&tree, pre, header, latch)
    }

    #[allow(dead_code)]
    pub(crate) fn hoist_folded_mesh_reads(&mut self) -> usize {
        if self.blocks.is_empty() || !super::super::mesh_fold::enabled() {
            return 0;
        }
        let tree = self.dominator_tree();
        for &header in &tree.order {
            if let Some((pre, latch)) = self.folded_mesh_loop(&tree, header) {
                return self.hoist_mesh_loop(&tree, pre, header, latch);
            }
        }
        0
    }
}

impl Module {
    /// The vertex or primitive index a mesh output store writes.
    fn mesh_output_index(&self, id: u32) -> Option<V> {
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        let name = self.funcs[*f as usize].name.as_str();
        (name.starts_with("dx.op.storeVertexOutput")
            || name.starts_with("dx.op.storePrimitiveOutput"))
        .then(|| args.get(5).copied())
        .flatten()
    }

    /// `head: if guard { arm } join`, `arm` holding an output store and
    /// entered from `head` alone: the guard, arm, join and output index.
    fn output_guard_diamond(&self, tree: &Tree, head: usize) -> Option<(V, usize, usize, V)> {
        let Some(Term::CondBr(guard, arm, join)) = self.blocks[head].term else {
            return None;
        };
        if arm == join
            || tree.preds[arm] != [head]
            || !self.blocks[arm].phis.is_empty()
            || !matches!(self.blocks[arm].term, Some(Term::Br(to)) if to == join)
        {
            return None;
        }
        let index = self.blocks[arm]
            .body
            .iter()
            .find_map(|&id| self.mesh_output_index(id))?;
        Some((guard, arm, join, index))
    }

    /// Whether `arm` only computes lane-local values for itself and stores
    /// outputs at `index`: its body can run in another arm of the same guard.
    fn mergeable_output_arm(&self, effects: &[Effect], escapes: &[bool], arm: usize, index: V) -> bool {
        !escapes[arm]
            && self.blocks[arm].body.iter().all(|&id| match self.mesh_output_index(id) {
                Some(at) => at == index,
                None => match &self.insts[id as usize].op {
                    Op::Call(f, _) => {
                        effects[*f as usize] == Effect::Pure
                            && !matches!(self.dx_code(id), Some(93..=96))
                    }
                    Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => {
                        true
                    }
                    _ => false,
                },
            })
    }

    /// `LARP_MESH_GUARD_MERGE` (LMB v0.6.3, standalone form): a run of
    /// diamonds that each store outputs at one index behind the same guard,
    /// joined by empty blocks, becomes one diamond holding every store in
    /// order. The guard is one SSA value, so a lane takes every arm of the
    /// run or none. Run through `checked_rewrite`.
    pub(crate) fn merge_mesh_output_guards(&mut self) -> bool {
        if self.blocks.len() < 4
            || !self.funcs.iter().any(|f| {
                f.name.starts_with("dx.op.storeVertexOutput")
                    || f.name.starts_with("dx.op.storePrimitiveOutput")
            })
        {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let mut home = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[id as usize] = b;
            }
        }
        let mut escapes = vec![false; self.blocks.len()];
        for &b in &tree.order {
            // A phi reads at the end of its predecessor: anywhere it is, it escapes.
            let mut used = |v: V, anywhere: bool| {
                if let V::Inst(id) = v
                    && let Some(&from) = home.get(id as usize)
                    && from != usize::MAX
                    && (anywhere || from != b)
                {
                    escapes[from] = true;
                }
            };
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                if let Op::Phi(incoming) = &self.insts[id as usize].op {
                    for &(v, _) in incoming {
                        used(v, true);
                    }
                } else {
                    for_each_operand(&self.insts[id as usize].op, |v| used(v, false));
                }
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                used(c, false);
            }
        }
        let mut bridged = vec![false; self.blocks.len()];
        let mut runs = Vec::new();
        for &head in &tree.order {
            if bridged[head] {
                continue;
            }
            let Some((guard, arm, mut join, index)) = self.output_guard_diamond(&tree, head) else {
                continue;
            };
            if !self.mergeable_output_arm(&effects, &escapes, arm, index) {
                continue;
            }
            let mut arms = vec![arm];
            while let Some((next_guard, next, after, _)) = self.output_guard_diamond(&tree, join)
                && next_guard == guard
                && !arms.contains(&next)
                && self.blocks[join].phis.is_empty()
                && self.blocks[join].body.is_empty()
                && tree.preds[join].len() == 2
                && self.mergeable_output_arm(&effects, &escapes, next, index)
            {
                bridged[join] = true;
                arms.push(next);
                join = after;
            }
            if arms.len() > 1 {
                runs.push((head, guard, arms, join));
            }
        }
        for (head, guard, arms, exit) in &runs {
            let (first, last) = (arms[0], arms[arms.len() - 1]);
            let last_bridge = tree.preds[last][0];
            for &arm in &arms[1..] {
                let body = std::mem::take(&mut self.blocks[arm].body);
                self.blocks[first].body.extend(body);
                self.blocks[arm].term = None;
                self.blocks[tree.preds[arm][0]].term = None;
            }
            self.blocks[*head].term = Some(Term::CondBr(*guard, first, *exit));
            self.blocks[first].term = Some(Term::Br(*exit));
            for &phi in &self.blocks[*exit].phis {
                if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                    for (_, from) in incoming.iter_mut() {
                        if *from == last {
                            *from = first;
                        } else if *from == last_bridge {
                            *from = *head;
                        }
                    }
                }
            }
        }
        !runs.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use crate::emit::bitcode::{Attr, Bin, Term, V, pred};
    use crate::emit::container::SigElement;
    use crate::emit::shader::{Mesh, SLOT_SHIFTS, Shader};

    struct Folded {
        s: Shader,
        shared: u32,
        guarded: u32,
        per_lane: u32,
        lane_read: u32,
    }

    fn row_read(s: &mut Shader, b: usize, at: V) -> V {
        let handle = s.root_srv_handle(SLOT_SHIFTS);
        let (none, mask, align) = (s.m.undef(s.t.i32), s.m.i8(1), s.m.i32(4));
        let ty = s.t.res_ret;
        s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            ty,
            139,
            &[handle, at, none, mask, align],
        )
    }

    fn inst_of(v: V) -> u32 {
        match v {
            V::Inst(i) => i,
            _ => panic!("not an instruction"),
        }
    }

    fn mesh_shell() -> Shader {
        let mut s = Shader::new(false);
        s.threads = Some([128, 1, 1]);
        s.mesh = Some(Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        });
        s.outputs.push(SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        });
        s
    }

    fn early_out_mesh() -> (Shader, u32) {
        let mut s = mesh_shell();
        let b = s.entry;
        let (void, i32t) = (s.t.void, s.t.i32);
        let tid = s.op(
            b,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        let count = s.m.i32(128);
        s.op(
            b,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            void,
            168,
            &[count, count],
        );
        let limit = s.m.i32(100);
        let inside = s.m.cmp(b, pred::IULT, tid, limit);
        let cont = s.m.new_block();
        let done = s.m.new_block();
        s.m.terminate(b, Term::CondBr(inside, cont, done));
        s.m.terminate(done, Term::Ret);
        let sixteen = s.m.i32(16);
        let four = s.m.i32(4);
        let offset = s.m.bin(cont, Bin::Shl, sixteen, four);
        let shared = row_read(&mut s, cont, offset);
        let _ = s.m.extract(cont, shared, 0);
        let z = s.m.i32(0);
        s.op(
            cont,
            "emitIndices",
            Attr::NoUnwind,
            void,
            169,
            &[tid, z, z, z],
        );
        s.m.terminate(cont, Term::Ret);
        (s, inst_of(shared))
    }

    fn folded_mesh() -> Folded {
        let mut s = mesh_shell();
        let b = s.entry;
        let (void, i32t) = (s.t.void, s.t.i32);
        let tid = s.op(
            b,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        let count = s.m.i32(128);
        s.op(
            b,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            void,
            168,
            &[count, count],
        );
        let five = s.m.i32(5);
        let near = s.m.cmp(b, pred::IULT, tid, five);
        let side = s.m.new_block();
        let join = s.m.new_block();
        s.m.terminate(b, Term::CondBr(near, side, join));
        let at_side = s.m.i32(32);
        let guarded = row_read(&mut s, side, at_side);
        s.m.terminate(side, Term::Br(join));
        let sixteen = s.m.i32(16);
        let four = s.m.i32(4);
        let offset = s.m.bin(join, Bin::Shl, sixteen, four);
        let shared = row_read(&mut s, join, offset);
        let per_lane = row_read(&mut s, join, tid);
        let k = s.m.i32(7);
        let lane_read = s.op(
            join,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[k],
        );
        let z = s.m.i32(0);
        let x = s.m.extract(join, shared, 0);
        let y = s.m.extract(join, per_lane, 0);
        let _ = s.m.extract(side, guarded, 0);
        let _ = s.m.bin(join, Bin::Add, x, y);
        s.op(
            join,
            "emitIndices",
            Attr::NoUnwind,
            void,
            169,
            &[tid, z, z, z],
        );
        s.m.terminate(join, Term::Ret);
        Folded {
            s,
            shared: inst_of(shared),
            guarded: inst_of(guarded),
            per_lane: inst_of(per_lane),
            lane_read: inst_of(lane_read),
        }
    }

    fn in_entry(s: &Shader, i: u32) -> bool {
        s.m.blocks[0].body.contains(&i)
    }

    #[test]
    fn only_guaranteed_slice_independent_reads_move() {
        let mut data = folded_mesh();
        let s = &mut data.s;
        assert_eq!(s.m.hoist_folded_mesh_reads(), 0);
        assert!(s.m.fold_mesh_wave32(4, s.t.i32));
        for i in [data.shared, data.guarded, data.per_lane, data.lane_read] {
            assert!(!in_entry(s, i));
        }
        assert!(s.m.hoist_folded_mesh_reads() >= 2);
        assert!(in_entry(s, data.shared));
        assert!(in_entry(s, data.lane_read));
        assert!(!in_entry(s, data.guarded));
        assert!(!in_entry(s, data.per_lane));
        assert_eq!(s.m.hoist_folded_mesh_reads(), 0);
        s.threads = Some([32, 1, 1]);
        assert!(!data.s.finish().is_empty());
    }

    #[test]
    fn early_return_keeps_a_constant_address_guarded() {
        let (mut s, read) = early_out_mesh();
        assert!(s.m.run_mesh_fold_passes(4, s.t.i32));
        assert!(!in_entry(&s, read));
    }

    /// Twelve shift-table reads in the body of a 128-thread mesh program.
    pub(super) fn budget_fixture() -> Shader {
        budget_reads().0
    }

    fn budget_reads() -> (Shader, Vec<u32>) {
        let mut s = mesh_shell();
        let tid = s.op(
            0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            s.t.i32,
            96,
            &[],
        );
        let count = s.m.i32(128);
        s.op(
            0,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            s.t.void,
            168,
            &[count, count],
        );
        let mut reads = Vec::new();
        let body = s.m.new_block();
        s.m.terminate(0, Term::Br(body));
        for i in 0..12 {
            let at = s.m.i32(4 * i);
            reads.push(inst_of(row_read(&mut s, body, at)));
        }
        let z = s.m.i32(0);
        s.op(
            0,
            "emitIndices",
            Attr::NoUnwind,
            s.t.void,
            169,
            &[tid, z, z, z],
        );
        s.m.terminate(body, Term::Ret);
        (s, reads)
    }

    #[test]
    fn budget_preserves_a_prefix_and_the_address_clamps() {
        let (mut s, reads) = budget_reads();
        let (pre, header, latch) = s.m.fold_mesh_wave32_ex(4, s.t.i32).unwrap();
        assert_eq!(s.m.hoist_folded_mesh_reads_at(pre, latch, header), 0);
        assert_eq!(s.m.hoist_folded_mesh_reads_at(pre, header, usize::MAX), 0);
        let moved = super::with_mesh_fold_dyn(false, || {
            s.m.hoist_folded_mesh_reads_at(pre, header, latch)
        });
        let n = reads.iter().take_while(|&&i| in_entry(&s, i)).count();
        assert_eq!(moved, n);
        assert_eq!(s.m.hoist_folded_mesh_reads(), 0);
        assert!(n > 0 && n < reads.len());
        for (index, id) in reads.into_iter().enumerate() {
            assert_eq!(in_entry(&s, id), index < n);
            let super::Op::Call(_, args) = &s.m.insts[id as usize].op else {
                panic!()
            };
            let clamp = inst_of(args[2]);
            assert_eq!(s.m.dx_code(clamp), Some(40));
            assert_eq!(in_entry(&s, clamp), index < n);
        }
    }

    #[test]
    fn intervening_barrier_invalidates_standalone_hoisting() {
        let mut data = folded_mesh();
        let s = &mut data.s;
        let (_, header, _) = s.m.fold_mesh_wave32_ex(4, s.t.i32).unwrap();
        let mode = s.m.i32(9);
        s.op(header, "barrier", Attr::NoDuplicate, s.t.void, 80, &[mode]);
        assert_eq!(s.m.hoist_folded_mesh_reads(), 0);
        assert!(!in_entry(s, data.shared));
    }
}

#[cfg(test)]
mod w4_tests {
    use super::super::pressure::resident_warps;
    use super::*;
    use crate::emit::bitcode::Attr;

    #[test]
    fn occupancy_follows_the_ada_register_cliffs() {
        assert_eq!(resident_warps(1), 48);
        assert_eq!(resident_warps(40), 48);
        assert_eq!(resident_warps(41), 42);
        assert_eq!(resident_warps(48), 42);
        assert_eq!(resident_warps(64), 32);
        assert_eq!(resident_warps(80), 25);
        let regs = |r: usize| r * HALF_REG;
        assert!(keeps_occupancy(regs(20), regs(40)));
        assert!(!keeps_occupancy(regs(40), regs(41)));
        assert!(keeps_occupancy(regs(42), regs(48)));
        assert!(!keeps_occupancy(regs(48), regs(64)));
        assert!(keeps_occupancy(regs(100), regs(90)));
        assert!(!keeps_occupancy(regs(250), regs(260)));
    }

    /// Twelve reads of the folded loop: the fixed budget moves a prefix, the
    /// dynamic one a longer prefix that keeps the measured occupancy.
    #[test]
    fn dynamic_budget_extends_the_prefix_within_occupancy() {
        let moved = |dyn_on: bool| {
            let mut s = tests::budget_fixture();
            let (pre, header, latch) = s.m.fold_mesh_wave32_ex(4, s.t.i32).unwrap();
            let before = s.m.register_peak();
            let moved =
                with_mesh_fold_dyn(dyn_on, || s.m.hoist_folded_mesh_reads_at(pre, header, latch));
            assert_eq!(s.m.ssa_check(), Ok(()));
            if dyn_on {
                assert!(keeps_occupancy(before, s.m.register_peak()) || moved == 0);
            }
            moved
        };
        let fixed = moved(false);
        let dynamic = moved(true);
        assert!(fixed > 0);
        assert!(dynamic >= fixed, "fixed={fixed} dynamic={dynamic}");
    }

    struct Outputs {
        m: Module,
        head: usize,
        arms: [usize; 2],
        exit: usize,
    }

    fn x_free(m: &mut Module, b: usize, lane: V) -> V {
        let k = m.i32(3);
        m.bin(b, Bin::Xor, lane, k)
    }

    /// `head: if g { store a } j1: if g2 { store b } exit`.
    fn output_diamonds(same_guard: bool, escape: bool) -> Outputs {
        let mut m = Module::default();
        let [head, a1, j1, a2, exit] = std::array::from_fn(|_| m.new_block());
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t, i32t]);
        let store = m.function("dx.op.storeVertexOutput.f32", ty, Some(Attr::NoUnwind), false);
        let ptr = m.global("lane", i32t, 3);
        let lane = m.load(head, ptr);
        let limit = m.i32(64);
        let g = m.cmp(head, pred::IULT, lane, limit);
        let g2 = if same_guard {
            g
        } else {
            let other = m.i32(32);
            m.cmp(head, pred::IULT, lane, other)
        };
        m.terminate(head, Term::CondBr(g, a1, j1));
        let code = m.i32(5);
        let zero = m.i32(0);
        let col = m.i8(0);
        let one = m.f32(1.0f32.to_bits());
        let x = m.bin(a1, Bin::Add, lane, zero);
        let fx = m.cast(a1, super::super::Cast::UiToFp, x, f32t);
        m.call(a1, store, vec![code, zero, zero, col, fx, lane]);
        m.terminate(a1, Term::Br(j1));
        m.terminate(j1, Term::CondBr(g2, a2, exit));
        let row = m.i32(1);
        let free = x_free(&mut m, a2, lane);
        let y = m.bin(a2, Bin::Add, free, zero);
        m.call(a2, store, vec![code, row, zero, col, one, lane]);
        m.terminate(a2, Term::Br(exit));
        if escape {
            // The second arm's value leaves it through the exit's phi.
            let merged = m.phi(exit, i32t);
            m.set_phi(merged, vec![(y, a2), (zero, j1)]);
            m.store(exit, ptr, merged);
        }
        m.terminate(exit, Term::Ret);
        Outputs { m, head, arms: [a1, a2], exit }
    }

    #[test]
    fn guard_merge_joins_a_run_of_same_guard_output_diamonds() {
        let Outputs { mut m, head, arms: [a1, a2], exit } = output_diamonds(true, false);
        assert!(m.checked_rewrite(Module::merge_mesh_output_guards));
        assert!(matches!(m.blocks[head].term, Some(Term::CondBr(_, t, f)) if t == a1 && f == exit));
        assert!(matches!(m.blocks[a1].term, Some(Term::Br(t)) if t == exit));
        let stores = m.blocks[a1]
            .body
            .iter()
            .filter(|&&i| m.mesh_output_index(i).is_some())
            .count();
        assert_eq!(stores, 2);
        assert!(m.blocks[a2].body.is_empty());
        assert_eq!(m.ssa_check(), Ok(()));
    }

    #[test]
    fn guard_merge_keeps_different_guards_and_escaping_arms_apart() {
        for (same_guard, escape) in [(false, false), (true, true)] {
            let Outputs { mut m, head, arms: [a1, _], .. } = output_diamonds(same_guard, escape);
            assert!(!m.checked_rewrite(Module::merge_mesh_output_guards));
            assert!(matches!(m.blocks[head].term, Some(Term::CondBr(_, t, _)) if t == a1));
            assert_eq!(m.ssa_check(), Ok(()));
        }
    }
}

