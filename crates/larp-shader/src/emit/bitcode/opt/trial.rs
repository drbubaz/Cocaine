//! Rollback-safe trial rewrites. Ported from larp-more-better v0.6.3
//! `opt/trial.rs` (GPL-3.0-or-later) for Tequila DXIL.
//!
//! A speculative rewrite runs on the module itself after a [`Mark`] of what
//! it may change; a rewrite that reports no change, or that leaves SSA the
//! writer would reject ([`Module::ssa_check`]), is undone in full. Tequila's
//! `pairs.rs` keeps its own checker private, so this module carries one that
//! checks exactly what these passes can break: placement, terminators, phi
//! predecessors and dominance of every read.
//!
//! [`Module::apply_fitting`] bisects a list of independent candidates down
//! to the subset whose measured register peak ([`Module::register_peak`])
//! passes a budget, so a pressure-sensitive motion never trades occupancy
//! for fewer instructions.

use super::super::Block;
use super::pressure::Pressure;
use super::*;

/// The most candidate subsets one [`Module::apply_fitting`] measures.
const MOST_TRIALS: usize = 64;

/// How [`Module::apply_fitting`] treats a single candidate that does not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fit {
    /// Stop at the first one: only a prefix of the candidates is taken
    /// (later candidates depend on earlier ones).
    Prefix,
    /// Leave it out and keep trying the rest.
    #[allow(dead_code)] // LMB v0.6.3 API; the in-tree callers take prefixes.
    Skip,
}

/// What a trial rewrite may change, as it was before.
pub(super) struct Mark {
    blocks: Vec<Block>,
    insts: Vec<Inst>,
    consts: usize,
    types: usize,
    funcs: usize,
    globals: usize,
    mds: usize,
}

/// Why [`Module::ssa_check`] rejected a module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Malformed {
    /// An instruction stands in two places.
    Placed,
    /// A reached block has no terminator or branches out of the function.
    Terminator,
    /// A phi stands in a block body, or a non-phi among the phis.
    Phi,
    /// A phi names a block that does not branch to it, or misses one that does.
    Predecessors,
    /// A value is read where its definition does not dominate.
    Dominance,
}

impl Module {
    pub(super) fn mark(&self) -> Mark {
        Mark {
            blocks: self.blocks.clone(),
            insts: self.insts.clone(),
            consts: self.consts.len(),
            types: self.types.len(),
            funcs: self.funcs.len(),
            globals: self.globals.len(),
            mds: self.mds.len(),
        }
    }

    /// Puts the module back as it was at `mark`, dropping the constants,
    /// types, declarations and metadata made since.
    pub(super) fn return_to(&mut self, mark: &Mark) {
        self.blocks.clone_from(&mark.blocks);
        self.insts.clone_from(&mark.insts);
        if self.consts.len() > mark.consts {
            for constant in self.consts.drain(mark.consts..) {
                self.const_ids.remove(&constant);
            }
        }
        if self.types.len() > mark.types {
            for def in self.types.drain(mark.types..) {
                self.type_ids.remove(&def);
            }
            for cached in [
                &mut self.ty_void,
                &mut self.ty_i1,
                &mut self.ty_i8,
                &mut self.ty_i32,
                &mut self.ty_f32,
            ] {
                *cached = cached.filter(|t| (t.0 as usize) < mark.types);
            }
        }
        if self.funcs.len() > mark.funcs {
            for f in self.funcs.drain(mark.funcs..) {
                self.func_ids.remove(&f.name);
            }
        }
        self.globals.truncate(mark.globals);
        self.mds.truncate(mark.mds);
    }

    /// Runs `apply`, keeping what it did only if it reports a change and
    /// the module is still well formed ([`Self::ssa_check`]).
    pub(crate) fn checked_rewrite(&mut self, apply: impl FnOnce(&mut Self) -> bool) -> bool {
        let mark = self.mark();
        if apply(self) && self.ssa_check().is_ok() {
            return true;
        }
        self.return_to(&mark);
        false
    }

    /// Whether the reached part of the function is SSA the writer accepts:
    /// each instruction in one place, each reached block terminated within
    /// the function, phis first and naming exactly the blocks that branch to
    /// them, and every read dominated by its definition (a phi's read by the
    /// end of the predecessor it names).
    pub(crate) fn ssa_check(&self) -> Result<(), Malformed> {
        if self.blocks.is_empty() {
            return Ok(());
        }
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut reached = vec![false; n];
        for &b in &tree.order {
            reached[b] = true;
        }
        // Every edge, from reached and unreached blocks alike: a phi must
        // name each predecessor a branch names, reached or not.
        let mut preds = vec![Vec::new(); n];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &s in successors(blk.term).iter() {
                if s >= n {
                    if reached[b] {
                        return Err(Malformed::Terminator);
                    }
                    continue;
                }
                preds[s].push(b);
            }
        }
        let mut place: Vec<Option<(usize, usize)>> = vec![None; self.insts.len()];
        for &b in &tree.order {
            let blk = &self.blocks[b];
            if blk.term.is_none() {
                return Err(Malformed::Terminator);
            }
            for (k, &i) in blk.phis.iter().chain(&blk.body).enumerate() {
                if place[i as usize].replace((b, k)).is_some() {
                    return Err(Malformed::Placed);
                }
            }
            if blk.phis.iter().any(|&p| !matches!(self.insts[p as usize].op, Op::Phi(_)))
                || blk.body.iter().any(|&i| matches!(self.insts[i as usize].op, Op::Phi(_)))
            {
                return Err(Malformed::Phi);
            }
        }
        let defined_before = |v: V, b: usize, k: usize| -> bool {
            let V::Inst(d) = v else { return true };
            match place.get(d as usize).copied().flatten() {
                Some((db, dk)) if db == b => dk < k,
                Some((db, _)) => Self::dominates(&tree.idom, db, b),
                None => false,
            }
        };
        let defined_by_end = |v: V, b: usize| -> bool {
            let V::Inst(d) = v else { return true };
            match place.get(d as usize).copied().flatten() {
                Some((db, _)) => db == b || Self::dominates(&tree.idom, db, b),
                None => false,
            }
        };
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &p in &blk.phis {
                let Op::Phi(incoming) = &self.insts[p as usize].op else {
                    unreachable!()
                };
                for &(v, from) in incoming {
                    if from >= n || !preds[b].contains(&from) {
                        return Err(Malformed::Predecessors);
                    }
                    if reached[from] && !defined_by_end(v, from) {
                        return Err(Malformed::Dominance);
                    }
                }
                if preds[b].iter().any(|&from| !incoming.iter().any(|&(_, f)| f == from)) {
                    return Err(Malformed::Predecessors);
                }
            }
            let first = blk.phis.len();
            for (k, &i) in blk.body.iter().enumerate() {
                let mut ok = true;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    ok &= defined_before(v, b, first + k);
                });
                if !ok {
                    return Err(Malformed::Dominance);
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term
                && !defined_by_end(c, b)
            {
                return Err(Malformed::Dominance);
            }
        }
        Ok(())
    }

    /// The function's register peak in half registers (`pressure.rs`).
    pub(super) fn register_peak(&self) -> usize {
        Pressure::new(self).map_or(0, |p| p.peak)
    }

    /// Applies the largest subset of `0..offered` it can find whose peak
    /// after `apply` passes `fits`: all at once first, then halves of what
    /// failed, at most [`MOST_TRIALS`] measurements. `apply` must apply the
    /// candidates it is given and nothing else. Returns the candidates
    /// taken and the peak they measured.
    pub(super) fn apply_fitting(
        &mut self,
        offered: usize,
        fit: Fit,
        fits: impl Fn(usize) -> bool,
        apply: impl Fn(&mut Self, &[usize]),
    ) -> (Vec<usize>, Option<usize>) {
        let mark = self.mark();
        let (mut taken, mut peak) = (Vec::new(), None);
        let mut waiting = vec![0..offered];
        let mut refused = Vec::new();
        for _ in 0..MOST_TRIALS {
            let Some(next) = waiting.pop().filter(|next| !next.is_empty()) else {
                break;
            };
            let mut tried = taken.clone();
            tried.extend(next.clone());
            let after = (tried != refused).then(|| {
                apply(self, &tried);
                self.register_peak()
            });
            if let Some(after) = after.filter(|&after| fits(after)) {
                (taken, peak) = (tried, Some(after));
                if waiting.is_empty() {
                    return (taken, peak);
                }
            } else if next.len() > 1 {
                refused = tried;
                let half = next.start + next.len() / 2;
                waiting.push(half..next.end);
                waiting.push(next.start..half);
            } else if fit == Fit::Prefix {
                waiting.clear();
            }
            if after.is_some() {
                self.return_to(&mark);
            }
        }
        if !taken.is_empty() {
            apply(self, &taken);
        }
        (taken, peak)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// entry -> (left | right) -> join, with a value of `left` read in `join`
    /// when `cross` holds (a dominance error).
    fn diamond(cross: bool) -> (Module, V) {
        let mut m = Module::default();
        let [entry, left, right, join] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let ptr = m.global("out", ty, 3);
        let x = m.load(entry, ptr);
        let zero = m.i32(0);
        let c = m.cmp(entry, pred::NE, x, zero);
        m.terminate(entry, Term::CondBr(c, left, right));
        let l = m.bin(left, Bin::Add, x, x);
        m.terminate(left, Term::Br(join));
        m.terminate(right, Term::Br(join));
        let phi = m.phi(join, ty);
        m.set_phi(phi, vec![(l, left), (zero, right)]);
        m.store(join, ptr, if cross { l } else { phi });
        m.terminate(join, Term::Ret);
        (m, l)
    }

    #[test]
    fn checker_accepts_valid_and_names_each_defect() {
        let (m, _) = diamond(false);
        assert_eq!(m.ssa_check(), Ok(()));
        let (m, _) = diamond(true);
        assert_eq!(m.ssa_check(), Err(Malformed::Dominance));

        let (mut m, l) = diamond(false);
        let V::Inst(l) = l else { unreachable!() };
        m.blocks[0].body.push(l);
        assert_eq!(m.ssa_check(), Err(Malformed::Placed));

        let (mut m, _) = diamond(false);
        let p = m.blocks[3].phis[0];
        if let Op::Phi(incoming) = &mut m.insts[p as usize].op {
            incoming.pop();
        }
        assert_eq!(m.ssa_check(), Err(Malformed::Predecessors));

        let (mut m, _) = diamond(false);
        m.blocks[1].term = None;
        assert_eq!(m.ssa_check(), Err(Malformed::Terminator));

        let (mut m, _) = diamond(false);
        let p = m.blocks[3].phis.pop().unwrap();
        m.blocks[3].body.insert(0, p);
        assert_eq!(m.ssa_check(), Err(Malformed::Phi));
    }

    #[test]
    fn checked_rewrite_rolls_back_malformed_and_unchanged_rewrites() {
        let (mut m, l) = diamond(false);
        let before = (m.insts.len(), m.consts.len(), m.types.len(), m.funcs.len());
        // Moves `l` out of its block into one it does not dominate, after
        // making a constant, a type and a declaration: all of it is undone.
        let V::Inst(li) = l else { unreachable!() };
        assert!(!m.checked_rewrite(|m| {
            m.i32(12345);
            m.int(7);
            let void = m.void();
            let ty = m.func_ty(void, vec![]);
            m.function("dx.op.probe", ty, None, false);
            m.blocks[1].body.retain(|&i| i != li);
            m.blocks[2].body.push(li);
            true
        }));
        assert_eq!(before, (m.insts.len(), m.consts.len(), m.types.len(), m.funcs.len()));
        assert!(m.blocks[1].body.contains(&li));
        assert!(!m.func_ids.contains_key("dx.op.probe"));
        assert_eq!(m.ssa_check(), Ok(()));
        // A well-formed rewrite that reports no change is undone too.
        assert!(!m.checked_rewrite(|m| {
            m.blocks[1].body.clear();
            false
        }));
        assert!(m.blocks[1].body.contains(&li));
        // A well-formed change stays.
        let zero = m.i32(0);
        assert!(m.checked_rewrite(|m| {
            m.insts[li as usize].op = Op::Bin(Bin::Add, zero, zero);
            true
        }));
        assert!(matches!(m.insts[li as usize].op, Op::Bin(Bin::Add, a, _) if a == zero));
    }

    #[test]
    fn apply_fitting_bisects_to_what_fits() {
        // Each candidate stores one more live value; the budget allows two.
        let mut m = Module::default();
        let b = m.new_block();
        let ty = m.int(32);
        let ptr = m.global("out", ty, 3);
        let loads: Vec<V> = (0..4).map(|_| m.load(b, ptr)).collect();
        let anchor = m.load(b, ptr);
        m.store(b, ptr, anchor);
        m.terminate(b, Term::Ret);
        let base = m.register_peak();
        let budget = base + 2 * pressure::HALF_REG;
        // A candidate keeps its load live up to the end of the block.
        let apply = |m: &mut Module, take: &[usize]| {
            for &n in take {
                m.store(b, ptr, loads[n]);
            }
        };
        let (taken, peak) = m.apply_fitting(4, Fit::Skip, |p| p <= budget, apply);
        assert!(!taken.is_empty() && taken.len() < 4, "{taken:?}");
        assert!(peak.is_some_and(|p| p <= budget));
        assert!(m.register_peak() <= budget);
        assert_eq!(m.ssa_check(), Ok(()));
        // Prefix stops at the first candidate that cannot fit alone.
        let (mut m2, _) = diamond(false);
        let (taken, _) = m2.apply_fitting(3, Fit::Prefix, |_| false, |_, _| {});
        assert!(taken.is_empty());
    }
}
