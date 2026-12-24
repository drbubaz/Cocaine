//! W14 mesh workgroup fold. Adapted from larp-more-better v0.6.1
//! (mesh_fold.rs, GPL-3.0-or-later) for Tequila's DXIL IR.
//! Every original slot stays owned by the same virtual thread, including
//! spare primitive clears at flat + k * group_size.

use std::collections::BTreeSet;

use super::{Attr, Bin, Module, Op, Term, Ty, V, for_each_operand, map_operands, opt, pred};
use crate::emit::shader::Shader;

pub(super) fn enabled() -> bool {
    crate::emit::lower::env_switch_on("LARP_MESH_FOLD")
}

impl Shader {
    /// Call before emitting mesh metadata and PSV. Only change both declarations
    /// of the group size when the IR actually folded.
    #[allow(dead_code)]
    pub(crate) fn try_fold_mesh_wave32(&mut self, passes: u32) -> bool {
        let Some([n @ (64 | 96 | 128), 1, 1]) = self.threads else {
            return false;
        };
        if passes & opt::FOLD == 0
            || self.entry != 0
            || self.pixel
            || self.geometry.is_some()
            || !self.mesh.is_some_and(|m| m.topology == 2)
            || self.lds_dwords != 0
            || self.wave_size.is_some_and(|w| w != 32)
            || !crate::emit::host_uses_wave32()
            || !self.m.run_mesh_fold_passes(n / 32, self.t.i32)
        {
            return false;
        }
        self.threads = Some([32, 1, 1]);
        true
    }
}

struct MeshCfg {
    order: Vec<usize>,
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
}

impl MeshCfg {
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        while a != b {
            if b == 0 {
                return false;
            }
            b = self.idom[b];
        }
        true
    }
}

struct Fold {
    cfg: MeshCfg,
    tids: BTreeSet<u32>,
    cut: usize,
    counts: u32,
    setup: BTreeSet<u32>,
}

impl Module {
    // Only accept acyclic guest control flow. This rules out re-entering
    // the count call, infinite bypasses, and folding an already folded loop.
    fn mesh_cfg(&self) -> Option<MeshCfg> {
        if !self.blocks.first()?.phis.is_empty() {
            return None;
        }
        let (order, preds, idom) = self.analyze();
        let mut seen = vec![false; self.blocks.len()];
        for &b in &order {
            self.blocks[b].term?;
            if preds[b].iter().any(|&p| !seen[p]) {
                return None;
            }
            seen[b] = true;
        }
        Some(MeshCfg { order, preds, idom })
    }

    fn mesh_once(&self, tree: &MeshCfg, block: usize) -> bool {
        tree.order
            .iter()
            .all(|&b| !matches!(self.blocks[b].term, Some(Term::Ret)) || tree.dominates(block, b))
    }

    fn mesh_calls(&self, tree: &MeshCfg, name: &str) -> Vec<(usize, u32)> {
        let mut calls = Vec::new();
        for &b in &tree.order {
            for &id in &self.blocks[b].body {
                if let Op::Call(f, _) = self.insts[id as usize].op
                    && self.funcs[f as usize].name == name
                {
                    calls.push((b, id));
                }
            }
        }
        calls
    }

    /// The two preclears can be removed if the last writer is guaranteed
    /// to execute for exactly those same lanes. Keep the last call in place
    /// so even corner values local to its arm remain available.
    fn single_mesh_export(&mut self, tree: &MeshCfg) -> bool {
        let calls = self.mesh_calls(tree, "dx.op.emitIndices");
        let &[(clear, a), (zero, b), (last, c)] = calls.as_slice() else {
            return false;
        };
        let mut key = None;
        for &(block, id) in &calls {
            let [from] = *tree.preds[block].as_slice() else {
                return false;
            };
            let Some(Term::CondBr(guard, t, skip)) = self.blocks[from].term else {
                return false;
            };
            let Op::Call(_, args) = &self.insts[id as usize].op else {
                return false;
            };
            let &[_, slot, x, y, z] = args.as_slice() else {
                return false;
            };
            if t != block
                || !matches!(self.blocks[block].term, Some(Term::Br(to)) if to == skip)
                || !self.mesh_once(tree, from)
                || key
                    .replace((guard, slot))
                    .is_some_and(|k| k != (guard, slot))
                || (id != c && ![x, y, z].iter().all(|&v| self.int_k(v) == Some((32, 0))))
            {
                return false;
            }
        }
        if clear == zero || zero == last {
            return false;
        }
        self.blocks[clear].body.retain(|&i| i != a);
        self.blocks[zero].body.retain(|&i| i != b);
        true
    }

    fn output_slot(&self, id: u32) -> Option<V> {
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        let name = self.funcs[*f as usize].name.as_str();
        (name.starts_with("dx.op.storeVertexOutput")
            || name.starts_with("dx.op.storePrimitiveOutput"))
        .then(|| args.get(5).copied())
        .flatten()
    }

    fn store_diamond(&self, tree: &MeshCfg, head: usize) -> Option<(V, usize, usize, V)> {
        let Some(Term::CondBr(guard, arm, join)) = self.blocks[head].term else {
            return None;
        };
        let slot = self.blocks[arm]
            .body
            .iter()
            .find_map(|&id| self.output_slot(id))?;
        (arm != join
            && tree.preds[arm] == [head]
            && self.blocks[arm].phis.is_empty()
            && matches!(self.blocks[arm].term, Some(Term::Br(to)) if to == join))
        .then_some((guard, arm, join, slot))
    }

    fn escaping_blocks(&self, tree: &MeshCfg) -> Vec<bool> {
        let mut home = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[id as usize] = b;
            }
        }
        let mut escapes = vec![false; self.blocks.len()];
        for &b in &tree.order {
            let mut used = |v: V| {
                if let V::Inst(id) = v {
                    let from = home[id as usize];
                    if from != usize::MAX && from != b {
                        escapes[from] = true;
                    }
                }
            };
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                for_each_operand(&self.insts[id as usize].op, &mut used);
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                used(c);
            }
        }
        escapes
    }

    fn mergeable_arm(
        &self,
        effects: &[opt::Effect],
        escapes: &[bool],
        arm: usize,
        slot: V,
    ) -> bool {
        !escapes[arm]
            && self.blocks[arm]
                .body
                .iter()
                .all(|&id| match self.output_slot(id) {
                    Some(at) => at == slot,
                    None => match self.insts[id as usize].op {
                        Op::Call(f, _) => {
                            effects[f as usize] == opt::Effect::Pure
                                && !matches!(self.dx_code(id), Some(95 | 96))
                        }
                        Op::Bin(..)
                        | Op::Cast(..)
                        | Op::Cmp(..)
                        | Op::Select(..)
                        | Op::Extract(..) => true,
                        _ => false,
                    },
                })
    }

    fn merge_mesh_guards(&mut self, tree: &MeshCfg) -> bool {
        let effects = self.effects();
        let escapes = self.escaping_blocks(tree);
        let mut bridged = vec![false; self.blocks.len()];
        let mut runs = Vec::new();
        for &head in &tree.order {
            if bridged[head] {
                continue;
            }
            let Some((guard, arm, mut join, slot)) = self.store_diamond(tree, head) else {
                continue;
            };
            if !self.mergeable_arm(&effects, &escapes, arm, slot) {
                continue;
            }
            let mut arms = vec![arm];
            while let Some((next_guard, next, after, _)) = self.store_diamond(tree, join)
                && next_guard == guard
                && self.blocks[join].phis.is_empty()
                && self.blocks[join].body.is_empty()
                && tree.preds[join].len() == 2
                && self.mergeable_arm(&effects, &escapes, next, slot)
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

    // DXIL ReadNone includes derivatives and some lane operations. Match the
    // opcode as well as its class so neither those nor new effects slip in.
    pub(super) fn mesh_local_call(&self, id: u32) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        let func = &self.funcs[*f as usize];
        let Some(name) = func.name.strip_prefix("dx.op.") else {
            return false;
        };
        let base = name.split('.').next().unwrap_or_default();
        let Some(code) = self.dx_code(id) else {
            return false;
        };
        match (base, code) {
            ("unary", 6..=7 | 12..=30)
            | ("unaryBits", 31..=34)
            | ("isSpecialFloat", 8..=11)
            | ("binary", 35..=41)
            | ("binaryWithTwoOuts", 41..=46)
            | ("tertiary", 46..=52)
            | ("quaternary", 53)
            | ("dot2", 54)
            | ("dot3", 55)
            | ("dot4", 56)
            | ("makeDouble", 101)
            | ("splitDouble", 102)
            | ("legacyF32ToF16", 130)
            | ("legacyF16ToF32", 131)
            | ("groupId", 94)
            | ("createHandleFromBinding", 217)
            | ("createHandleFromHeap", 218)
            | ("annotateHandle", 216) => func.attr == Some(Attr::ReadNone),
            ("cbufferLoadLegacy", 59)
            | ("getDimensions", 72)
            | ("bufferLoad", 68)
            | ("rawBufferLoad", 139)
            | ("textureLoad", 66)
            | ("sampleLevel", 62)
            | ("sampleGrad", 63)
            | ("sampleCmpLevelZero", 65) => {
                func.attr == Some(Attr::ReadOnly)
                    && args.get(1).is_some_and(|&h| self.mesh_readonly_handle(h))
            }
            _ => false,
        }
    }

    fn owned_mesh_slot(&self, slot: V, tids: &BTreeSet<u32>, lanes: u32) -> bool {
        let tid = |v| matches!(v, V::Inst(i) if tids.contains(&i));
        if tid(slot) {
            return true;
        }
        // Lower::mesh_pre_cull clears the excess of the declared output
        // over the guest group size. Never change that stride to 32.
        let V::Inst(i) = slot else { return false };
        let Op::Bin(Bin::Add, a, b) = self.insts[i as usize].op else {
            return false;
        };
        [(a, b), (b, a)].into_iter().any(|(v, k)| {
            tid(v) && matches!(self.int_k(k), Some((32,n)) if n < 256 && n % u64::from(lanes) == 0)
        })
    }

    /// Prove the whole fold before changing even a constant or declaration.
    fn plan_mesh_fold(&self, passes: u32, i32t: Ty) -> Option<Fold> {
        if !(2..=4).contains(&passes)
            || self.ty_i32 != Some(i32t)
            || self.pixel_stage
            || self
                .globals
                .iter()
                .any(|g| g.space != 0 || g.init.is_none() || g.private)
        {
            return None;
        }
        let cfg = self.mesh_cfg()?;
        let uniform = self.mesh_uniform_values(&cfg.order);
        let mut tids = BTreeSet::new();
        let mut count = None;
        let mut writes = Vec::new();
        for &b in &cfg.order {
            for &id in &self.blocks[b].body {
                let inst = &self.insts[id as usize];
                let (f, args) = match &inst.op {
                    Op::Call(f, args) => (&self.funcs[*f as usize], args),
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => {
                        return None;
                    }
                    Op::Bin(..)
                    | Op::Cast(..)
                    | Op::Select(..)
                    | Op::Cmp(..)
                    | Op::Gep(..)
                    | Op::Load(_)
                    | Op::Extract(..) => continue,
                };
                let name = f.name.as_str();
                match (name, self.dx_code(id)?, args.as_slice()) {
                    ("dx.op.flattenedThreadIdInGroup.i32", 96, [_])
                    | ("dx.op.threadIdInGroup.i32", 95, [_, _])
                        if inst.ty == i32t
                            && f.attr == Some(Attr::ReadNone)
                            && (args.len() == 1 || self.int_k(args[1]) == Some((32, 0))) =>
                    {
                        tids.insert(id);
                    }
                    ("dx.op.setMeshOutputCounts", 168, [_, v, p]) => {
                        if count.is_some()
                            || !self.is_void(inst.ty)
                            || [*v, *p].iter().any(|&x| {
                                self.type_of(x) != i32t
                                    || !matches!(x, V::Inst(d) if uniform[d as usize])
                                        && !matches!(self.int_k(x), Some((32, 0..=256)))
                            })
                        {
                            return None;
                        }
                        count = Some((b, id));
                    }
                    ("dx.op.emitIndices", 169, [_, slot, _, _, _])
                    | (
                        "dx.op.storeVertexOutput.f32" | "dx.op.storeVertexOutput.i32",
                        171,
                        [_, _, _, _, _, slot],
                    )
                    | (
                        "dx.op.storePrimitiveOutput.f32" | "dx.op.storePrimitiveOutput.i32",
                        172,
                        [_, _, _, _, _, slot],
                    ) => {
                        if count.is_none() || !self.is_void(inst.ty) {
                            return None;
                        }
                        writes.push((b, *slot));
                    }
                    // A broadcast of a proven group-uniform input is an identity.
                    (
                        "dx.op.waveReadLaneFirst.i32" | "dx.op.waveReadLaneFirst.f32",
                        118,
                        [_, _],
                    ) if uniform[id as usize] => {}
                    _ if self.mesh_local_call(id) => {}
                    _ => return None,
                }
            }
        }
        let (late, counts) = count?;
        if tids.is_empty()
            || writes.is_empty()
            || !self.mesh_once(&cfg, late)
            || writes.iter().any(|&(b, slot)| {
                !cfg.dominates(late, b) || !self.owned_mesh_slot(slot, &tids, passes * 32)
            })
        {
            return None;
        }

        // Preserve a uniform prologue (including its control-dependent phis).
        // A tid call itself can disappear, but no user may stay outside the loop.
        let mut cut = 0;
        for &b in &cfg.order {
            let block = &self.blocks[b];
            if block.phis.iter().any(|&i| !uniform[i as usize]) {
                break;
            }
            if cfg.dominates(b, late) {
                cut = b;
            }
            if b == late
                || block
                    .body
                    .iter()
                    .any(|i| !tids.contains(i) && !uniform[*i as usize])
                || matches!(block.term, Some(Term::CondBr(V::Inst(i), ..)) if !uniform[i as usize])
            {
                break;
            }
        }

        // Work backwards through the count operands. In SSA each definition
        // must dominate its use. Only lift mandatory, uniform instructions,
        // never a phi selected by divergent control.
        let mut setup = BTreeSet::from([counts]);
        for &b in cfg.order.iter().rev() {
            let block = &self.blocks[b];
            for &id in block.body.iter().rev() {
                if !setup.contains(&id) {
                    continue;
                }
                if !cfg.dominates(b, late) || (id != counts && !uniform[id as usize]) {
                    return None;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(d) = v {
                        setup.insert(d);
                    }
                });
            }
            if b == cut {
                break;
            }
            if block.phis.iter().any(|i| setup.contains(i)) {
                return None;
            }
        }
        // Keep pure, slice-independent entry setup in the preheader.
        // Resource reads (including CBVs) compete for the V2 budget.
        let mut available = uniform;
        for &id in &self.blocks[cut].body {
            if !available[id as usize] || setup.contains(&id) {
                continue;
            }
            let mut ready = !matches!(self.dx_code(id), Some(59 | 68 | 118 | 139));
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(i) = v {
                    ready &= available[i as usize];
                }
            });
            available[id as usize] = ready;
            if ready {
                setup.insert(id);
            }
        }
        Some(Fold {
            cfg,
            tids,
            cut,
            counts,
            setup,
        })
    }

    /// Retain the exact original count arguments and their definition order.
    /// Move the required slice to the end of the uniform prologue.
    fn early_mesh_counts(&mut self, plan: &Fold) {
        let mut setup = Vec::new();
        for &b in plan.cfg.order.iter().skip_while(|&&b| b != plan.cut) {
            self.blocks[b].body.retain(|id| {
                if !plan.setup.contains(id) {
                    return true;
                }
                if *id != plan.counts {
                    setup.push(*id);
                }
                false
            });
        }
        setup.push(plan.counts);
        self.blocks[plan.cut].body.extend(setup);
    }

    /// Here passes is the number of 32-lane slices, not the optimizer mask.
    /// The caller supplies a Wave32 mesh shader with [32 * passes, 1, 1]
    /// and must set its declared size to [32, 1, 1] on success.
    #[allow(dead_code)]
    pub(crate) fn run_mesh_fold_passes(&mut self, passes: u32, i32t: Ty) -> bool {
        let Some((preheader, header, latch)) = self.fold_mesh_wave32_ex(passes, i32t) else {
            return false;
        };
        self.hoist_folded_mesh_reads_at(preheader, header, latch);
        true
    }

    #[allow(dead_code)]
    pub(crate) fn fold_mesh_wave32(&mut self, passes: u32, i32t: Ty) -> bool {
        self.fold_mesh_wave32_ex(passes, i32t).is_some()
    }

    pub(crate) fn fold_mesh_wave32_ex(
        &mut self,
        passes: u32,
        i32t: Ty,
    ) -> Option<(usize, usize, usize)> {
        if !enabled() {
            return None;
        }
        let plan = self.plan_mesh_fold(passes, i32t)?;
        self.early_mesh_counts(&plan);
        self.single_mesh_export(&plan.cfg);
        self.merge_mesh_guards(&plan.cfg);

        let Fold {
            cfg,
            tids,
            cut,
            setup,
            ..
        } = plan;
        let body = self.new_block();
        let header = self.new_block();
        let latch = self.new_block();
        let exit = self.new_block();
        self.blocks[body].term = self.blocks[cut].term.take();
        for id in std::mem::take(&mut self.blocks[cut].body) {
            if setup.contains(&id) {
                self.blocks[cut].body.push(id);
            } else if !tids.contains(&id) {
                self.blocks[body].body.push(id);
            }
        }
        let fty = self.func_ty(i32t, vec![i32t]);
        self.ptr(fty);
        let f = self.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            fty,
            Some(Attr::ReadNone),
            false,
        );
        let opcode = self.i32(96);
        let lane = self.call(cut, f, vec![opcode]);
        self.terminate(cut, Term::Br(header));

        let iter = self.phi(header, i32t);
        let five = self.i32(5);
        let base = self.bin(header, Bin::Shl, iter, five);
        let flat = self.bin(header, Bin::Add, lane, base);
        self.terminate(header, Term::Br(body));

        // Always run every original slice, even for zero or partial counts.
        // This keeps all original guards and spare-index clears intact.
        let one = self.i32(1);
        let next = self.bin(latch, Bin::Add, iter, one);
        let limit = self.i32(passes);
        let more = self.cmp(latch, pred::IULT, next, limit);
        self.terminate(latch, Term::CondBr(more, header, exit));
        self.terminate(exit, Term::Ret);
        let zero = self.i32(0);
        self.set_phi(iter, vec![(zero, cut), (next, latch)]);

        let replace = |v: &mut V| {
            if matches!(*v, V::Inst(i) if tids.contains(&i)) {
                *v = flat;
            }
        };
        for b in cfg.order.into_iter().chain([body]) {
            let block = &mut self.blocks[b];
            block.body.retain(|i| !tids.contains(i));
            for &id in block.phis.iter().chain(&block.body) {
                let op = &mut self.insts[id as usize].op;
                if let Op::Phi(incoming) = op {
                    for (_, from) in incoming {
                        if *from == cut {
                            *from = body;
                        }
                    }
                }
                map_operands(op, replace);
            }
            match &mut block.term {
                Some(Term::Ret) => block.term = Some(Term::Br(latch)),
                Some(Term::CondBr(cond, ..)) => replace(cond),
                _ => {}
            }
        }
        Some((cut, header, latch))
    }
    #[cfg(test)]
    pub(crate) fn mesh_fold_summary(&self) -> (usize, usize, usize, usize, bool) {
        let reached = self.reached();
        let mut counts_b0 = 0;
        let mut counts_all = 0;
        let mut flat_calls = 0;
        let mut n_reached = 0;
        let mut wave_in_b0 = false;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            n_reached += 1;
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op {
                    let short = self.funcs[*f as usize]
                        .name
                        .strip_prefix("dx.op.")
                        .unwrap_or(&self.funcs[*f as usize].name);
                    if b == 0 && short.starts_with("wave") {
                        wave_in_b0 = true;
                    }
                    match args.first().and_then(|&a| self.int_value(a)) {
                        Some(168) => {
                            counts_all += 1;
                            if b == 0 {
                                counts_b0 += 1;
                            }
                        }
                        Some(96) => flat_calls += 1,
                        _ => {}
                    }
                }
            }
        }
        (counts_b0, counts_all, flat_calls, n_reached, wave_in_b0)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::{lower::TEST_HOST_WAVE32, shader::Mesh};
    use crate::with_translation_setting;

    // Tequila's lane-pair verifier is private to that pass. Check the same
    // placement, edge and dominance properties on each transformed fixture.
    fn check_ssa(m: &Module) {
        let (order, preds, idom) = m.analyze();
        let tree = MeshCfg { order, preds, idom };
        let mut defs = vec![None; m.insts.len()];
        for &b in &tree.order {
            let block = &m.blocks[b];
            for (pos, &i) in block.phis.iter().chain(&block.body).enumerate() {
                assert!(defs[i as usize].replace((b, pos)).is_none());
            }
        }
        let check = |v, b, pos| {
            if let V::Inst(i) = v {
                let (from, at) = defs[i as usize].unwrap();
                assert!(if from == b {
                    at < pos
                } else {
                    tree.dominates(from, b)
                });
            }
        };
        for &b in &tree.order {
            let block = &m.blocks[b];
            for &i in &block.phis {
                let Op::Phi(inc) = &m.insts[i as usize].op else {
                    panic!()
                };
                let mut edges: Vec<_> = inc.iter().map(|&(_, from)| from).collect();
                let mut want = tree.preds[b].clone();
                edges.sort_unstable();
                want.sort_unstable();
                want.dedup();
                assert_eq!(edges, want);
                for &(v, from) in inc {
                    assert_eq!(m.type_of(v), m.insts[i as usize].ty);
                    check(v, from, usize::MAX);
                }
            }
            for (pos, &id) in block.body.iter().enumerate() {
                for_each_operand(&m.insts[id as usize].op, |v| {
                    check(v, b, pos + block.phis.len())
                });
            }
            if let Term::CondBr(v, ..) = block.term.unwrap() {
                check(v, b, usize::MAX);
            }
        }
    }

    #[test]
    fn primitive_merge_requires_same_slot_guard_and_common_exit() {
        use super::pred;
        for kind in 0..4 {
            let mut s = Shader::new(false);
            let e = s.entry;
            let z = s.m.i32(0);
            let k = s.m.i32(8);
            let flat = s.op(
                e,
                "flattenedThreadIdInGroup.i32",
                Attr::ReadNone,
                s.t.i32,
                96,
                &[],
            );
            s.op(
                e,
                "setMeshOutputCounts",
                Attr::NoUnwind,
                s.t.void,
                168,
                &[k, k],
            );
            let inside = s.m.cmp(e, pred::IULT, flat, k);
            let other = s.m.cmp(e, pred::EQ, flat, z);
            let mut from = e;
            let exit = s.m.new_block();
            for i in 0..3 {
                let body = s.m.new_block();
                let next = s.m.new_block();
                let guard = if kind == 1 && i == 2 { other } else { inside };
                let slot = if kind == 2 && i == 1 { z } else { flat };
                s.m.terminate(from, Term::CondBr(guard, body, next));
                let v = if i == 2 { flat } else { z };
                s.op(
                    body,
                    "emitIndices",
                    Attr::NoUnwind,
                    s.t.void,
                    169,
                    &[slot, v, z, z],
                );
                s.m.terminate(
                    body,
                    Term::Br(if kind == 3 && i == 1 { exit } else { next }),
                );
                from = next;
            }
            s.m.terminate(from, Term::Br(exit));
            s.m.terminate(exit, Term::Ret);
            assert_eq!(s.m.single_mesh_export(&s.m.mesh_cfg().unwrap()), kind == 0);
            assert_eq!(
                s.m.mesh_calls(&s.m.mesh_cfg().unwrap(), "dx.op.emitIndices")
                    .len(),
                if kind == 0 { 1 } else { 3 }
            );
            check_ssa(&s.m);
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Fault {
        Clean,
        Guard,
        Slot,
        BridgePhi,
        BridgeBody,
        Competitor,
        Escape,
        Wave,
        Barrier,
    }

    fn guarded_rows(rows: u32, fault: Fault) -> (Shader, usize) {
        use super::super::{Bin, Cast};
        use super::pred;
        let mut s = Shader::new(false);
        let (e, void, i1, i32t, f32t) = (s.entry, s.t.void, s.t.i1, s.t.i32, s.t.f32);
        let flat = s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        let (z, k) = (s.m.i32(0), s.m.i32(8));
        let guard = s.m.cmp(e, pred::IULT, flat, k);
        let other = s.m.cmp(e, pred::EQ, flat, z);
        let start = s.m.new_block();
        let exit = s.m.new_block();
        let (mut head, mut first_bridge) = (start, exit);
        for row in 0..rows {
            let arm = s.m.new_block();
            let join = if row + 1 == rows {
                exit
            } else {
                s.m.new_block()
            };
            let g = if fault == Fault::Guard && row == 1 {
                other
            } else {
                guard
            };
            s.m.terminate(head, Term::CondBr(g, arm, join));
            let x = s.m.cast(arm, Cast::Bitcast, flat, f32t);
            let slot = if fault == Fault::Slot && row == 1 {
                z
            } else {
                flat
            };
            let (id, col) = (s.m.i32(row), s.m.i8(0));
            s.op(
                arm,
                "storeVertexOutput.f32",
                Attr::NoUnwind,
                void,
                171,
                &[id, z, col, x, slot],
            );
            if fault == Fault::Wave && row == 1 {
                s.op(
                    arm,
                    "waveActiveAllEqual.i32",
                    Attr::NoUnwind,
                    i1,
                    115,
                    &[flat],
                );
            }
            if fault == Fault::Barrier && row == 1 {
                let mode = s.m.i32(9);
                s.op(arm, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
            }
            if fault == Fault::Escape && row + 1 == rows {
                let kept = s.m.bin(arm, Bin::Add, flat, k);
                let phi = s.m.phi(exit, i32t);
                s.m.set_phi(phi, vec![(z, head), (kept, arm)]);
            }
            s.m.terminate(arm, Term::Br(join));
            if row == 0 && row + 1 < rows {
                first_bridge = join;
                if fault == Fault::BridgePhi {
                    let phi = s.m.phi(join, i32t);
                    s.m.set_phi(phi, vec![(z, head), (k, arm)]);
                }
                if fault == Fault::BridgeBody {
                    s.m.bin(join, Bin::Add, flat, k);
                }
            }
            head = join;
        }
        let into = if fault == Fault::Competitor {
            Term::CondBr(other, start, first_bridge)
        } else {
            Term::Br(start)
        };
        s.m.terminate(e, into);
        s.m.terminate(exit, Term::Ret);
        (s, start)
    }

    fn store_blocks(s: &Shader) -> Vec<Vec<u32>> {
        let tree = s.m.mesh_cfg().unwrap();
        tree.order
            .iter()
            .map(|&b| {
                s.m.blocks[b]
                    .body
                    .iter()
                    .copied()
                    .filter(|&id| s.m.output_slot(id).is_some())
                    .collect::<Vec<_>>()
            })
            .filter(|stores| !stores.is_empty())
            .collect()
    }

    #[test]
    fn a_run_of_guarded_rows_becomes_one_store_block() {
        let (mut s, start) = guarded_rows(4, Fault::Clean);
        let before: Vec<u32> = store_blocks(&s).concat();
        assert_eq!(store_blocks(&s).len(), 4);
        assert!(s.m.merge_mesh_guards(&s.m.mesh_cfg().unwrap()));
        assert_eq!(store_blocks(&s), vec![before]);
        let Some(Term::CondBr(_, arm, exit)) = s.m.blocks[start].term else {
            panic!("no guard")
        };
        assert!(matches!(s.m.blocks[arm].term, Some(Term::Br(to)) if to == exit));
        assert!(matches!(s.m.blocks[exit].term, Some(Term::Ret)));
        check_ssa(&s.m);
        s.m.optimise(opt::FOLD | opt::DEAD);
        check_ssa(&s.m);
        assert_eq!(store_blocks(&s).len(), 1);
    }

    #[test]
    fn a_merged_run_moves_the_exit_phi_onto_the_merged_edges() {
        use super::super::{Op, V};
        let (mut s, start) = guarded_rows(3, Fault::Clean);
        let tree = s.m.mesh_cfg().unwrap();
        let exit = tree
            .order
            .iter()
            .copied()
            .find(|&b| matches!(s.m.blocks[b].term, Some(Term::Ret)))
            .expect("exit");
        let skip = tree.preds[exit]
            .iter()
            .copied()
            .find(|&b| matches!(s.m.blocks[b].term, Some(Term::CondBr(..))))
            .expect("skip");
        let last = tree.preds[exit]
            .iter()
            .copied()
            .find(|&b| b != skip)
            .expect("last arm");
        let (taken, skipped) = (s.m.i32(1), s.m.i32(2));
        let i32t = s.t.i32;
        let phi = s.m.phi(exit, i32t);
        s.m.set_phi(phi, vec![(taken, last), (skipped, skip)]);
        assert!(s.m.merge_mesh_guards(&s.m.mesh_cfg().unwrap()));
        let Some(Term::CondBr(_, arm, _)) = s.m.blocks[start].term else {
            panic!("no guard")
        };
        let V::Inst(id) = phi else { panic!("no phi") };
        let Op::Phi(incoming) = &s.m.insts[id as usize].op else {
            panic!("no phi")
        };
        assert_eq!(incoming, &vec![(taken, arm), (skipped, start)]);
        check_ssa(&s.m);
    }

    fn refused(fault: Fault) {
        let (mut s, _) = guarded_rows(2, fault);
        let before = store_blocks(&s);
        assert!(!s.m.merge_mesh_guards(&s.m.mesh_cfg().unwrap()));
        assert_eq!(store_blocks(&s), before);
    }

    #[test]
    fn guard_merge_refuses_a_different_guard() {
        refused(Fault::Guard);
    }

    #[test]
    fn guard_merge_refuses_a_different_slot() {
        refused(Fault::Slot);
    }

    #[test]
    fn guard_merge_refuses_a_phi_in_the_bridge() {
        refused(Fault::BridgePhi);
    }

    #[test]
    fn guard_merge_refuses_code_in_the_bridge() {
        refused(Fault::BridgeBody);
    }

    #[test]
    fn guard_merge_refuses_a_competing_predecessor() {
        refused(Fault::Competitor);
    }

    #[test]
    fn guard_merge_refuses_an_arm_value_used_outside_it() {
        refused(Fault::Escape);
    }

    #[test]
    fn guard_merge_refuses_a_wave_op_or_barrier_in_an_arm() {
        refused(Fault::Wave);
        refused(Fault::Barrier);
    }

    fn mesh(n: u32) -> (Shader, V) {
        let mut s = Shader::new(false);
        s.threads = Some([n, 1, 1]);
        s.mesh = Some(Mesh {
            max_vertices: n,
            max_primitives: 2 * n,
            topology: 2,
        });
        let tid = s.op(
            0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            s.t.i32,
            96,
            &[],
        );
        (s, tid)
    }

    fn independent(n: u32) -> Shader {
        let (mut s, tid) = mesh(n);
        let (z, col, v, p) = (s.m.i32(0), s.m.i8(0), s.m.i32(n), s.m.i32(2 * n));
        let x = s.op(0, "threadIdInGroup.i32", Attr::ReadNone, s.t.i32, 95, &[z]);
        s.op(
            0,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            s.t.void,
            168,
            &[v, p],
        );
        let spare = s.m.bin(0, Bin::Add, tid, v);
        s.op(
            0,
            "emitIndices",
            Attr::NoUnwind,
            s.t.void,
            169,
            &[spare, z, z, z],
        );
        let last = s.m.i32(n - 1);
        let rev = s.m.bin(0, Bin::Sub, last, tid);
        s.op(
            0,
            "storeVertexOutput.i32",
            Attr::NoUnwind,
            s.t.void,
            171,
            &[z, z, col, rev, tid],
        );
        s.op(
            0,
            "storePrimitiveOutput.i32",
            Attr::NoUnwind,
            s.t.void,
            172,
            &[z, z, col, tid, x],
        );
        s.op(
            0,
            "emitIndices",
            Attr::NoUnwind,
            s.t.void,
            169,
            &[x, tid, rev, z],
        );
        s.m.terminate(0, Term::Ret);
        s
    }

    // Execute the integer subset used by the fixtures, including the actual
    // loop branch and phi, and collect the ordered exports of a physical lane.
    fn trace(m: &Module, lane: u32, group: u32) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        let mut values = vec![None; m.insts.len()];
        let (mut prev, mut b) = (usize::MAX, 0);
        for _ in 0..100 {
            let block = &m.blocks[b];
            for &id in block.phis.iter().chain(&block.body) {
                let val = |v: V| match v {
                    V::Inst(i) => values[i as usize].expect("undefined"),
                    _ => m.int_k(v).unwrap().1 as u32,
                };
                let x = match &m.insts[id as usize].op {
                    Op::Phi(inc) => val(inc.iter().find(|(_, from)| *from == prev).unwrap().0),
                    Op::Bin(Bin::Shl, a, k) => val(*a) << val(*k),
                    Op::Bin(Bin::Add, a, k) => val(*a) + val(*k),
                    Op::Bin(Bin::Sub, a, k) => val(*a) - val(*k),
                    Op::Cmp(pred::IULT, a, k) => u32::from(val(*a) < val(*k)),
                    Op::Select(c, t, f) => val(if val(*c) != 0 { *t } else { *f }),
                    Op::Call(_, args) => match val(args[0]) {
                        95 | 96 => lane,
                        94 => group,
                        118 => val(args[1]),
                        168 | 169 | 171 | 172 => {
                            out.push(args.iter().copied().map(val).collect());
                            continue;
                        }
                        _ => panic!(),
                    },
                    op => panic!("{op:?}"),
                };
                values[id as usize] = Some(x);
            }
            prev = b;
            b = match block.term.unwrap() {
                Term::Br(t) => t,
                Term::CondBr(V::Inst(i), t, f) => {
                    if values[i as usize].unwrap() != 0 {
                        t
                    } else {
                        f
                    }
                }
                Term::Ret => return out,
                _ => panic!(),
            };
        }
        panic!("loop did not terminate")
    }

    #[test]
    fn all_virtual_lanes_keep_exact_counts_slots_and_corners() {
        with_translation_setting(&TEST_HOST_WAVE32, Some(true), || {
            for n in [64, 96, 128] {
                let mut s = independent(n);
                let original: Vec<_> = (0..n).map(|i| trace(&s.m, i, 0)).collect();
                assert!(s.try_fold_mesh_wave32(opt::FOLD));
                assert_eq!(s.host_threads(), Some([32, 1, 1]));
                assert_eq!(s.m.mesh_fold_summary(), (1, 1, 1, 5, false));
                check_ssa(&s.m);
                for lane in 0..32 {
                    let mut expected = vec![vec![168, n, n * 2]];
                    for i in (lane..n).step_by(32) {
                        expected.extend_from_slice(&original[i as usize][1..]);
                    }
                    assert_eq!(trace(&s.m, lane, 0), expected);
                }
                assert!(!s.try_fold_mesh_wave32(opt::FOLD));
                assert!(!s.m.fold_mesh_wave32(n / 32, s.t.i32));
            }
        });
    }

    fn snapshot(s: &Shader) -> String {
        let m = &s.m;
        format!(
            "{:?}{:?}{:?}{:?}{:?}{}{}",
            s.threads,
            m.blocks,
            m.insts,
            m.types,
            m.consts,
            m.funcs.len(),
            m.globals.len()
        )
    }

    fn rejected(mut s: Shader) {
        let before = snapshot(&s);
        assert!(!s.m.run_mesh_fold_passes(2, s.t.i32));
        assert_eq!(snapshot(&s), before);
    }

    #[test]
    fn unsafe_operations_leave_the_whole_module_unchanged() {
        for (op, code, attr) in [
            ("barrier", 80, Attr::NoDuplicate),
            ("waveReadLaneAt.i32", 117, Attr::NoUnwind),
            ("quadReadLaneAt.i32", 122, Attr::NoUnwind),
            ("waveActiveOp.i32", 119, Attr::NoUnwind),
            ("unary.f32", 83, Attr::ReadNone),
            ("allocateRayQuery", 178, Attr::NoUnwind),
            ("threadId.i32", 93, Attr::ReadNone),
            ("threadIdInGroup.i32", 95, Attr::ReadNone),
            ("rawBufferStore.i32", 140, Attr::NoUnwind),
            ("atomicBinOp.i32", 78, Attr::NoUnwind),
            ("unknown", 500, Attr::ReadNone),
        ] {
            let mut s = independent(64);
            let one = s.m.i32(1);
            s.op(0, op, attr, s.t.i32, code, &[one]);
            rejected(s);
        }
        let mut s = independent(64);
        s.lds_dwords = 16;
        s.lds();
        rejected(s);
        let mut s = independent(64);
        let tid = V::Inst(s.m.blocks[0].body[0]);
        s.op(
            0,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            s.t.i32,
            118,
            &[tid],
        );
        rejected(s);
        let mut s = independent(64);
        s.m.private_global("scratch", s.t.i32);
        rejected(s);
    }

    #[test]
    fn host_and_shape_gates() {
        let mut s = independent(64);
        let before = snapshot(&s);
        with_translation_setting(&TEST_HOST_WAVE32, Some(false), || {
            assert!(!s.try_fold_mesh_wave32(opt::FOLD));
        });
        with_translation_setting(&TEST_HOST_WAVE32, Some(true), || {
            assert!(!s.try_fold_mesh_wave32(0));
            s.wave_size = Some(64);
            assert!(!s.try_fold_mesh_wave32(opt::FOLD));
            s.wave_size = None;
            s.threads = Some([32, 2, 1]);
            assert!(!s.try_fold_mesh_wave32(opt::FOLD));
            s.threads = Some([64, 1, 1]);
        });
        for passes in [0, 1, 5, u32::MAX] {
            assert!(!s.m.run_mesh_fold_passes(passes, s.t.i32));
        }
        assert!(!s.m.run_mesh_fold_passes(2, s.t.f32));
        assert_eq!(snapshot(&s), before);
    }

    #[test]
    fn counts_and_exports_require_uniformity_and_ownership() {
        for kind in 0..6 {
            let mut s = independent(64);
            let tid = V::Inst(s.m.blocks[0].body[0]);
            let z = s.m.i32(0);
            let call = s.m.blocks[0].body[2];
            let last = *s.m.blocks[0].body.last().unwrap();
            match kind {
                0 => {
                    let Op::Call(_, args) = &mut s.m.insts[call as usize].op else {
                        panic!()
                    };
                    args[1] = tid;
                }
                1 => {
                    let Op::Call(_, args) = &mut s.m.insts[last as usize].op else {
                        panic!()
                    };
                    args[1] = z;
                }
                2 => {
                    s.m.blocks[0].body.remove(2);
                }
                3 => {
                    s.op(
                        0,
                        "setMeshOutputCounts",
                        Attr::NoUnwind,
                        s.t.void,
                        168,
                        &[z, z],
                    );
                }
                4 => {
                    s.m.terminate(0, Term::Br(0));
                }
                _ => {
                    s.m.blocks[0].body.swap(2, 4);
                }
            }
            rejected(s);
        }
    }

    #[test]
    fn mesh_fold_switch_controls_both_entry_points() {
        let mut s = independent(64);
        let before = snapshot(&s);
        let setting = std::env::var("LARP_MESH_FOLD").unwrap_or_default();
        let on = !matches!(
            setting.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false"
        );
        assert_eq!(s.m.run_mesh_fold_passes(2, s.t.i32), on);
        if !on {
            assert!(!s.m.fold_mesh_wave32(2, s.t.i32));
            assert_eq!(snapshot(&s), before);
        }
    }

    #[test]
    fn uniform_diamond_stays_outside_and_divergent_phi_uses_the_new_edge() {
        let (mut s, tid) = mesh(64);
        let (z, one, half, full) = (s.m.i32(0), s.m.i32(1), s.m.i32(32), s.m.i32(64));
        let gid = s.op(0, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[z]);
        let first = s.m.cmp(0, pred::IULT, gid, one);
        let left = s.m.new_block();
        let right = s.m.new_block();
        let cut = s.m.new_block();
        let side = s.m.new_block();
        let late = s.m.new_block();
        s.m.terminate(0, Term::CondBr(first, left, right));
        s.m.terminate(left, Term::Br(cut));
        s.m.terminate(right, Term::Br(cut));
        let raw = s.m.phi(cut, s.t.i32);
        s.m.set_phi(raw, vec![(half, left), (full, right)]);
        let inside = s.m.cmp(cut, pred::IULT, tid, raw);
        s.m.terminate(cut, Term::CondBr(inside, side, late));
        s.m.terminate(side, Term::Br(late));
        let corner = s.m.phi(late, s.t.i32);
        s.m.set_phi(corner, vec![(z, cut), (tid, side)]);
        let small = s.m.cmp(late, pred::IULT, raw, full);
        let vertices = s.m.select(late, small, raw, full);
        s.op(
            late,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            s.t.void,
            168,
            &[vertices, full],
        );
        s.op(
            late,
            "emitIndices",
            Attr::NoUnwind,
            s.t.void,
            169,
            &[tid, corner, z, z],
        );
        s.m.terminate(late, Term::Ret);
        let (pre, _, _) = s.m.fold_mesh_wave32_ex(2, s.t.i32).unwrap();
        assert_eq!(pre, cut);
        check_ssa(&s.m);
        for group in 0..2 {
            for lane in 0..32 {
                let count = if group == 0 { 32 } else { 64 };
                let high = if group == 0 { 0 } else { lane + 32 };
                assert_eq!(
                    trace(&s.m, lane, group),
                    vec![
                        vec![168, count, 64],
                        vec![169, lane, lane, 0, 0],
                        vec![169, lane + 32, high, 0, 0]
                    ]
                );
            }
        }
    }

    #[test]
    fn late_counts_hoist_only_when_mandatory_and_group_uniform() {
        for fault in 0..4 {
            let (mut s, tid) = mesh(64);
            let (z, k) = (s.m.i32(0), s.m.i32(64));
            let gid = s.op(0, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[z]);
            let v = s.op(
                0,
                "waveReadLaneFirst.i32",
                Attr::NoUnwind,
                s.t.i32,
                118,
                &[gid],
            );
            let p = s.op(
                0,
                "waveReadLaneFirst.i32",
                Attr::NoUnwind,
                s.t.i32,
                118,
                &[k],
            );
            let side = s.m.new_block();
            let late = s.m.new_block();
            let exit = s.m.new_block();
            let inside = s.m.cmp(0, pred::IULT, tid, v);
            s.m.terminate(0, Term::CondBr(inside, side, late));
            s.m.terminate(side, Term::Br([late, exit, 0, late][fault]));
            let raw = if fault == 3 {
                let phi = s.m.phi(late, s.t.i32);
                s.m.set_phi(phi, vec![(z, 0), (k, side)]);
                phi
            } else {
                v
            };
            let small = s.m.cmp(late, pred::IULT, raw, k);
            let count = s.m.select(late, small, raw, k);
            s.op(
                late,
                "setMeshOutputCounts",
                Attr::NoUnwind,
                s.t.void,
                168,
                &[count, p],
            );
            s.op(
                late,
                "emitIndices",
                Attr::NoUnwind,
                s.t.void,
                169,
                &[tid, z, z, z],
            );
            s.m.terminate(late, Term::Br(exit));
            s.m.terminate(exit, Term::Ret);
            if fault != 0 {
                rejected(s);
                continue;
            }
            assert!(s.m.run_mesh_fold_passes(2, s.t.i32));
            check_ssa(&s.m);
            for group in [0, 1, 32, 63, 64, 128] {
                for lane in 0..32 {
                    assert_eq!(
                        trace(&s.m, lane, group),
                        vec![
                            vec![168, group.min(64), 64],
                            vec![169, lane, 0, 0, 0],
                            vec![169, lane + 32, 0, 0, 0]
                        ]
                    );
                }
            }
        }
    }
}
