//! Adapted from larp-more-better v0.6.1 (GPL-3.0-or-later) for Tequila DXIL.
//! Based on the Native-Runtime-AMD single-latch loop analysis.
//! Tequila has no guard tags. Match lower::count_iteration structurally,
//! then prove the back edge impossible by the limit *without* that test.

use super::pressure::dominates;
use super::*;

fn invert_int_pred(p: u8) -> Option<u8> {
    Some(match p {
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IULT => pred::IUGE,
        pred::IUGE => pred::IULT,
        pred::IULE => pred::IUGT,
        pred::IUGT => pred::IULE,
        pred::SLT => pred::SGE,
        pred::SGE => pred::SLT,
        pred::SLE => pred::SGT,
        pred::SGT => pred::SLE,
        _ => return None,
    })
}

fn swap_int_pred(p: u8) -> Option<u8> {
    Some(match p {
        pred::EQ => pred::EQ,
        pred::NE => pred::NE,
        pred::IULT => pred::IUGT,
        pred::IUGT => pred::IULT,
        pred::IULE => pred::IUGE,
        pred::IUGE => pred::IULE,
        pred::SLT => pred::SGT,
        pred::SGT => pred::SLT,
        pred::SLE => pred::SGE,
        pred::SGE => pred::SLE,
        _ => return None,
    })
}

fn eval_i32_cmp(p: u8, lhs: u32, rhs: u32) -> bool {
    match p {
        pred::EQ => lhs == rhs,
        pred::NE => lhs != rhs,
        pred::IULT => lhs < rhs,
        pred::IULE => lhs <= rhs,
        pred::IUGT => lhs > rhs,
        pred::IUGE => lhs >= rhs,
        pred::SLT => (lhs as i32) < (rhs as i32),
        pred::SLE => (lhs as i32) <= (rhs as i32),
        pred::SGT => (lhs as i32) > (rhs as i32),
        pred::SGE => (lhs as i32) >= (rhs as i32),
        _ => true,
    }
}

fn is_normal_or_zero_f32(x: f32) -> bool {
    x.is_finite() && (x == 0.0 || x.abs() >= f32::MIN_POSITIVE)
}

fn eval_f32_cmp_finite(p: u8, lhs: f32, rhs: f32) -> bool {
    match p {
        pred::FALSE | pred::UNO => false,
        pred::TRUE | pred::ORD => true,
        pred::OEQ | pred::UEQ => lhs == rhs,
        pred::ONE | pred::UNE => lhs != rhs,
        pred::OGT | pred::UGT => lhs > rhs,
        pred::OGE | pred::UGE => lhs >= rhs,
        pred::OLT | pred::ULT => lhs < rhs,
        pred::OLE | pred::ULE => lhs <= rhs,
        _ => true,
    }
}

struct LoopProof<'a> {
    m: &'a Module,
    tree: &'a Tree,
    header: usize,
    latch: usize,
    body: Vec<bool>,
}

impl LoopProof<'_> {
    // Require one incoming value per reachable predecessor, including a
    // nonempty set of initial values and exactly one unconditional update.
    fn recurrence(&self, phi: V) -> Option<(Vec<V>, V)> {
        let Op::Phi(incoming) = self.m.op_of(phi)? else {
            return None;
        };
        let mut edges = self.tree.preds[self.header].clone();
        let mut inits = Vec::new();
        let mut back = None;
        for &(v, from) in incoming {
            if self.tree.idom[from] == usize::MAX {
                continue;
            }
            let at = edges.iter().position(|&p| p == from)?;
            edges.swap_remove(at);
            if from == self.latch {
                back = Some(v);
            } else if self.body[from] {
                return None;
            } else {
                inits.push(v);
            }
        }
        if !edges.is_empty() || inits.is_empty() {
            return None;
        }
        Some((inits, back?))
    }

    fn k(&self, v: V) -> Option<u32> {
        let (32, x) = self.m.int_k(v)? else {
            return None;
        };
        Some(x as u32)
    }

    fn step(&self, phi: V, next: V) -> Option<u32> {
        match *self.m.op_of(next)? {
            Op::Bin(Bin::Add, a, b) if a == phi => self.k(b),
            Op::Bin(Bin::Add, a, b) if b == phi => self.k(a),
            Op::Bin(Bin::Sub, a, b) if a == phi => Some(self.k(b)?.wrapping_neg()),
            _ => None,
        }
    }

    fn guard_limit(&self, guard: V, stay: bool) -> Option<u32> {
        let Op::Cmp(p, a, b) = *self.m.op_of(guard)? else {
            return None;
        };
        let (next, limit) = match (stay, p) {
            (true, pred::IULT) | (false, pred::IUGE) => (a, self.k(b)?),
            (true, pred::IUGT) | (false, pred::IULE) => (b, self.k(a)?),
            _ => return None,
        };
        let Op::Bin(Bin::Add, x, y) = *self.m.op_of(next)? else {
            return None;
        };
        let phi = if self.k(x) == Some(1) {
            y
        } else if self.k(y) == Some(1) {
            x
        } else {
            return None;
        };
        let V::Inst(id) = phi else { return None };
        if !self.m.blocks[self.header].phis.contains(&id) {
            return None;
        }
        let (init, back) = self.recurrence(phi)?;
        (limit > 0 && back == next && init.iter().all(|&v| self.k(v) == Some(0))).then_some(limit)
    }

    // A dominating compare is insufficient if the zero arm can also enter.
    fn nonzero_on_entry(&self, n: V) -> bool {
        let mut b = self.header;
        while self.tree.idom[b] != b {
            b = self.tree.idom[b];
            let Some(Term::CondBr(c, t, f)) = self.m.blocks[b].term else {
                continue;
            };
            let Some(&Op::Cmp(p, x, y)) = self.m.op_of(c) else {
                continue;
            };
            if !(x == n && self.k(y) == Some(0) || y == n && self.k(x) == Some(0)) {
                continue;
            }
            let dest = match p {
                pred::NE => t,
                pred::EQ => f,
                _ => continue,
            };
            if self.tree.preds[dest] == [b] && dominates(&self.tree.idom, dest, self.header) {
                return true;
            }
        }
        false
    }

    fn integer_exit(&self, p: u8, lhs: V, rhs: V, limit: u32) -> bool {
        for &id in &self.m.blocks[self.header].phis {
            let phi = V::Inst(id);
            if self.m.int_bits(self.m.type_of(phi)) != Some(32) {
                continue;
            }
            let Some((init, next)) = self.recurrence(phi) else {
                continue;
            };
            let post = lhs == next;
            if !post && lhs != phi {
                continue;
            }

            // For every possible starting mask each update clears at least
            // one set bit or shifts at least one bit out of the word.
            let nonzero = self.k(rhs) == Some(0) && matches!(p, pred::NE | pred::IUGT);
            let drain = match self.m.op_of(next) {
                Some(&Op::Bin(Bin::And, a, b))
                    if (a == phi && self.step(phi, b) == Some(u32::MAX))
                        || (b == phi && self.step(phi, a) == Some(u32::MAX)) =>
                {
                    Some(32)
                }
                Some(&Op::Bin(Bin::LShr | Bin::Shl, a, shift)) if a == phi => self
                    .k(shift)
                    .filter(|s| (1..32).contains(s))
                    .map(|s| 32u32.div_ceil(s)),
                _ => None,
            };
            if nonzero && drain.is_some_and(|n| n - u32::from(post) < limit) {
                return true;
            }
            // n - (n >> 1) reaches 0 or 1 in at most 32 updates.
            if ((p == pred::IUGT && self.k(rhs) == Some(1))
                || (p == pred::IUGE && self.k(rhs) == Some(2)))
                && let Some(&Op::Bin(Bin::Sub, a, half)) = self.m.op_of(next)
                && a == phi
                && matches!(self.m.op_of(half), Some(&Op::Bin(Bin::LShr, v, s)) if v == phi && self.k(s) == Some(1))
                && 32 - u32::from(post) < limit
            {
                return true;
            }

            let Some(step) = self.step(phi, next).filter(|&s| s != 0) else {
                continue;
            };
            if let Some(bound) = self.k(rhs) {
                // Exact modular arithmetic, including signed comparisons. A
                // failed or exhausted search provides no proof.
                if init.iter().all(|&v| {
                    self.k(v).is_some_and(|start| {
                        (0..limit.min(4096)).any(|k| {
                            let x = start.wrapping_add(step.wrapping_mul(k + u32::from(post)));
                            !eval_i32_cmp(p, x, bound)
                        })
                    })
                }) {
                    return true;
                }
                // A nonnegative signed countdown cannot wrap before it exits.
                if bound == 0
                    && p == pred::SGT
                    && (step as i32) < 0
                    && init.iter().all(|&v| {
                        let hi = self.m.u32_upper_bound(v, 6);
                        hi <= i32::MAX as u32
                            && hi
                                .div_ceil(step.wrapping_neg())
                                .saturating_sub(u32::from(post))
                                < limit
                    })
                {
                    return true;
                }
            } else if step == 1 && post && init.iter().all(|&v| self.k(v) == Some(0)) {
                let hi = self.m.u32_upper_bound(rhs, 6);
                // At test k the IV is k (1-based). For NE also require a
                // single immutable, nonzero bound on every entry path.
                if (p == pred::IULT && hi <= limit)
                    || (p == pred::IULE && hi < limit)
                    || (p == pred::NE && hi <= 255 && hi <= limit && self.nonzero_on_entry(rhs))
                {
                    return true;
                }
            }
        }
        false
    }

    fn float_exit(&self, p: u8, lhs: V, rhs: V, stay: bool, limit: u32) -> bool {
        if self.m.fast_fp {
            return false;
        }
        let Some(bound) = self.m.float_k(rhs).filter(|x| is_normal_or_zero_f32(*x)) else {
            return false;
        };
        let uncast = |v| match self.m.op_of(v) {
            Some(&Op::Cast(Cast::Bitcast, inner)) => inner,
            _ => v,
        };
        for &id in &self.m.blocks[self.header].phis {
            let phi = V::Inst(id);
            let Some((init, back)) = self.recurrence(phi) else {
                continue;
            };
            let next = uncast(back);
            let post = lhs == next;
            if !post && uncast(lhs) != phi {
                continue;
            }
            if self.m.types[self.m.type_of(next).0 as usize] != TypeDef::Float {
                continue;
            }
            let step = match self.m.op_of(next) {
                Some(&Op::Bin(Bin::Add | Bin::ExactAdd, a, b)) if uncast(a) == phi => {
                    self.m.float_k(b)
                }
                Some(&Op::Bin(Bin::Add | Bin::ExactAdd, a, b)) if uncast(b) == phi => {
                    self.m.float_k(a)
                }
                Some(&Op::Bin(Bin::Sub, a, b)) if uncast(a) == phi => self.m.float_k(b).map(|v| -v),
                _ => None,
            };
            let Some(step) = step.filter(|x| x.is_normal()) else {
                continue;
            };
            if init.iter().all(|&v| {
                let Some(mut x) = self.m.float_k(v).filter(|x| is_normal_or_zero_f32(*x)) else {
                    return false;
                };
                for _ in 0..limit.min(4096) {
                    let y = x + step;
                    if !is_normal_or_zero_f32(y)
                        || y == x
                        || f64::from(y) != f64::from(x) + f64::from(step)
                    {
                        return false;
                    }
                    if eval_f32_cmp_finite(p, if post { y } else { x }, bound) != stay {
                        return true;
                    }
                    x = y;
                }
                false
            }) {
                return true;
            }
        }
        false
    }

    fn exits(&self, cond: V, stay: bool, limit: u32, depth: usize) -> bool {
        if depth == 0 {
            return false;
        }
        let sub = |v, polarity| self.exits(v, polarity, limit, depth - 1);
        match self.m.op_of(cond) {
            Some(&Op::Bin(Bin::And, a, b)) if stay => sub(a, stay) || sub(b, stay),
            Some(&Op::Bin(Bin::Or, a, b)) if !stay => sub(a, stay) || sub(b, stay),
            Some(Op::Bin(Bin::Xor, ..)) => self.m.bool_not(cond).is_some_and(|v| sub(v, !stay)),
            Some(&Op::Cmp(p, a, b)) if self.m.int_bits(self.m.type_of(a)) == Some(32) => {
                let Some(p) = (if stay { Some(p) } else { invert_int_pred(p) }) else {
                    return false;
                };
                self.integer_exit(p, a, b, limit)
                    || swap_int_pred(p).is_some_and(|q| self.integer_exit(q, b, a, limit))
            }
            Some(&Op::Cmp(p @ 0..=15, a, b))
                if self.m.types[self.m.type_of(a).0 as usize] == TypeDef::Float =>
            {
                self.float_exit(p, a, b, stay, limit)
            }
            // In particular, a lane-local bound does not prove a wave vote.
            _ => false,
        }
    }

    fn rewrite(&self) -> Option<(Term, Option<usize>)> {
        let Term::CondBr(cond, t, f) = self.m.blocks[self.latch].term? else {
            return None;
        };
        let stay = t == self.header;
        let exit = if stay { f } else { t };
        if self.body[exit] {
            return None;
        }
        let pair = match *self.m.op_of(cond)? {
            Op::Bin(Bin::And, a, b) if stay => Some((a, b)),
            Op::Bin(Bin::Or, a, b) if !stay => Some((a, b)),
            _ => None,
        };
        let (limit, real) = if let Some((a, b)) = pair {
            if let Some(n) = self.guard_limit(b, stay) {
                (n, Some(a))
            } else {
                (self.guard_limit(a, stay)?, Some(b))
            }
        } else {
            (self.guard_limit(cond, stay)?, None)
        };
        // The latch may only use the unmasked condition as evidence. A
        // direct watchdog needs an independent dominating exit.
        let mut proven = real.is_some_and(|v| self.exits(v, stay, limit, 5));
        let mut b = self.latch;
        while !proven && b != self.header {
            b = self.tree.idom[b];
            if let Some(Term::CondBr(v, yes, no)) = self.m.blocks[b].term
                && self.body[yes] != self.body[no]
            {
                proven = self.exits(v, self.body[yes], limit, 5);
            }
        }
        if !proven {
            return None;
        }
        Some(match real {
            Some(v) => (Term::CondBr(v, t, f), None),
            None => (Term::Br(self.header), Some(exit)),
        })
    }
}

impl Module {
    /// Returns true iff removing all dominator back edges `(u -> v)` (`dominates(idom, v, u)`)
    /// leaves an acyclic graph (Hecht–Ullman reducibility criterion).
    fn is_reducible_cfg(&self, tree: &Tree) -> bool {
        let n = self.blocks.len();
        let mut color = vec![0u8; n]; // 0 = unvisited, 1 = on stack, 2 = done
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for &start in &tree.order {
            if color[start] != 0 {
                continue;
            }
            color[start] = 1;
            stack.push((start, 0));
            while let Some((b, idx)) = stack.last_mut() {
                let u = *b;
                let succs = successors(self.blocks[u].term);
                if *idx < succs.len() {
                    let v = succs[*idx];
                    *idx += 1;
                    if dominates(&tree.idom, v, u) {
                        continue; // natural-loop back edge
                    }
                    match color[v] {
                        0 => {
                            color[v] = 1;
                            stack.push((v, 0));
                        }
                        1 => return false, // non-back-edge cycle => irreducible CFG
                        _ => {}
                    }
                } else {
                    color[u] = 2;
                    stack.pop();
                }
            }
        }
        true
    }

    #[allow(dead_code)]
    pub(crate) fn strip_bounded_loop_guards(&mut self) -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ENABLED.get_or_init(|| crate::emit::lower::env_switch_on("LARP_BOUNDED_LOOPS"))
            || self.blocks.is_empty()
        {
            return false;
        }
        let tree = self.dominator_tree();
        if !self.is_reducible_cfg(&tree) {
            return false;
        }
        let mut changes = Vec::new();
        for &header in &tree.order[1..] {
            let mut latches = tree.preds[header]
                .iter()
                .copied()
                .filter(|&p| dominates(&tree.idom, header, p));
            let Some(latch) = latches.next() else {
                continue;
            };
            if latches.next().is_some() {
                continue;
            }
            let mut body = vec![false; self.blocks.len()];
            body[header] = true;
            let mut work = vec![latch];
            while let Some(b) = work.pop() {
                if !std::mem::replace(&mut body[b], true) {
                    work.extend(&tree.preds[b]);
                }
            }
            let proof = LoopProof {
                m: self,
                tree: &tree,
                header,
                latch,
                body,
            };
            if let Some((term, removed)) = proof.rewrite() {
                changes.push((latch, term, removed));
            }
        }
        if changes.is_empty() {
            return false;
        }
        for (latch, term, removed) in changes {
            self.blocks[latch].term = Some(term);
            if let Some(exit) = removed {
                for &id in &self.blocks[exit].phis {
                    if let Op::Phi(edges) = &mut self.insts[id as usize].op {
                        edges.retain(|&(_, p)| p != latch);
                    }
                }
            }
        }
        let reached = self.reached();
        for (b, block) in self.blocks.iter().enumerate() {
            if reached[b] {
                for &id in &block.phis {
                    if let Op::Phi(edges) = &mut self.insts[id as usize].op {
                        edges.retain(|&(_, p)| reached[p]);
                    }
                }
            }
        }
        self.drop_dead_insts(&self.effects());
        // The removed abort path may have held the only discard call.
        self.drop_unused_functions();
        true
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn strip(mask: u32, enter: u8, again: u8, extra: bool, step: u32, limit: u32) -> bool {
        let mut m = Module::default();
        let [entry, pre, head, latch, done, abort] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let z = m.i32(0);
        let one = m.i32(1);
        let max = m.i32(mask);
        let step = m.i32(step);
        let cap = m.i32(limit);
        let n = m.bin(entry, Bin::And, max, max);
        let cond = m.cmp(entry, enter, n, z);
        m.terminate(entry, Term::CondBr(cond, pre, done));
        m.terminate(pre, Term::Br(head));
        let watchdog = m.phi(head, ty);
        let count = m.phi(head, ty);
        let next = m.bin(head, Bin::Add, count, step);
        let more = m.cmp(head, again, next, n);
        let end = if extra { m.new_block() } else { done };
        m.terminate(head, Term::CondBr(more, latch, end));
        let tick = m.bin(latch, Bin::Add, watchdog, one);
        let safe = m.cmp(latch, pred::IULT, tick, cap);
        m.terminate(latch, Term::CondBr(safe, head, abort));
        let mut iv = vec![(z, pre), (next, latch)];
        let mut tags = vec![(z, pre), (tick, latch)];
        if extra {
            m.terminate(end, Term::CondBr(cond, head, done));
            iv.push((next, end));
            tags.push((watchdog, end));
        }
        m.set_phi(count, iv);
        m.set_phi(watchdog, tags);
        m.terminate(done, Term::Ret);
        m.terminate(abort, Term::Ret);
        m.strip_bounded_loop_guards()
    }

    #[test]
    fn byte_loop_requires_a_dominating_nonzero_edge_and_one_unit_latch() {
        assert!(strip(255, pred::NE, pred::NE, false, 1, 256));
        assert!(!strip(0, pred::EQ, pred::NE, false, 1, 256));
        assert!(!strip(255, pred::EQ, pred::NE, false, 1, 256));
        assert!(!strip(256, pred::NE, pred::NE, false, 1, 256));
        assert!(!strip(255, pred::NE, pred::EQ, false, 1, 256));
        assert!(!strip(255, pred::NE, pred::NE, true, 1, 256));
        assert!(!strip(255, pred::NE, pred::NE, false, 2, 256));
        assert!(!strip(255, pred::NE, pred::NE, false, 1, 128));
    }

    fn masked(start: u32, step: u32, end: u32, limit: u32, inverted: bool) -> bool {
        let mut m = Module::default();
        let [entry, h, exit] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (start, step, end, limit) = (m.i32(start), m.i32(step), m.i32(end), m.i32(limit));
        m.terminate(entry, Term::Br(h));
        let counter = m.phi(h, ty);
        let iv = m.phi(h, ty);
        let next = m.bin(h, Bin::Add, iv, step);
        let check = m.cmp(h, if inverted { pred::EQ } else { pred::NE }, next, end);
        let tick = m.bin(h, Bin::Add, counter, one);
        let guard = m.cmp(
            h,
            if inverted { pred::IUGE } else { pred::IULT },
            tick,
            limit,
        );
        let cond = m.bin(h, if inverted { Bin::Or } else { Bin::And }, check, guard);
        m.set_phi(counter, vec![(zero, entry), (tick, h)]);
        m.set_phi(iv, vec![(start, entry), (next, h)]);
        let (t, f) = if inverted { (exit, h) } else { (h, exit) };
        m.terminate(h, Term::CondBr(cond, t, f));
        m.terminate(exit, Term::Ret);
        let changed = m.strip_bounded_loop_guards();
        let expected = if changed { check } else { cond };
        assert!(
            matches!(m.blocks[h].term,Some(Term::CondBr(c,a,b)) if c==expected && a==t && b==f)
        );
        changed
    }

    #[test]
    fn masked_counter_proof_agrees_with_modular_execution() {
        for inverted in [false, true] {
            for start in [0u32, u32::MAX - 1] {
                for step in [0u32, 1, 2, u32::MAX] {
                    for end in [0, 1, 4, 5, 9] {
                        let mut x = start;
                        let exits = (0..4).any(|_| {
                            x = x.wrapping_add(step);
                            x == end
                        });
                        assert_eq!(masked(start, step, end, 4, inverted), exits && step != 0);
                    }
                }
            }
        }
    }

    #[test]
    fn direct_watchdog_never_proves_its_own_removal() {
        let mut m = Module::default();
        let [entry, h, abort] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let (z, one, cap) = (m.i32(0), m.i32(1), m.i32(128));
        m.terminate(entry, Term::Br(h));
        let count = m.phi(h, ty);
        let tick = m.bin(h, Bin::Add, count, one);
        m.set_phi(count, vec![(z, entry), (tick, h)]);
        let ok = m.cmp(h, pred::IULT, tick, cap);
        m.terminate(h, Term::CondBr(ok, h, abort));
        m.terminate(abort, Term::Ret);
        assert!(!m.strip_bounded_loop_guards());
        assert!(matches!(m.blocks[h].term,Some(Term::CondBr(v,..)) if v==ok));
    }

    #[test]
    fn strict_float_steps_must_be_exact_finite_and_normal() {
        for (delta, fast, expected) in [
            (0.5, false, true),
            (0.1, false, false),
            (f32::NAN, false, false),
            (f32::from_bits(1), false, false),
            (0.5, true, false),
        ] {
            let mut m = Module::default();
            m.set_fast_fp(fast);
            let [entry, h, exit] = std::array::from_fn(|_| m.new_block());
            let (ty, ft) = (m.int(32), m.float());
            let (z, one, cap) = (m.i32(0), m.i32(1), m.i32(128));
            let (initial, step, bound) = (m.f32(0), m.f32(delta.to_bits()), m.f32(2f32.to_bits()));
            m.terminate(entry, Term::Br(h));
            let count = m.phi(h, ty);
            let value = m.phi(h, ft);
            let tick = m.bin(h, Bin::Add, count, one);
            let next = m.bin(h, Bin::Add, value, step);
            m.set_phi(count, vec![(z, entry), (tick, h)]);
            m.set_phi(value, vec![(initial, entry), (next, h)]);
            let ok = m.cmp(h, pred::IULT, tick, cap);
            let real = m.cmp(h, pred::OLT, next, bound);
            let both = m.bin(h, Bin::And, real, ok);
            m.terminate(h, Term::CondBr(both, h, exit));
            m.terminate(exit, Term::Ret);
            assert_eq!(m.strip_bounded_loop_guards(), expected);
        }
    }

    #[test]
    fn mask_drain_requires_enough_iterations_and_a_nonzero_shift() {
        for (shift, limit, expected) in [
            (1, 32, true),
            (1, 31, false),
            (2, 16, true),
            (0, 128, false),
            (32, 128, false),
        ] {
            let mut m = Module::default();
            let [entry, h, exit] = std::array::from_fn(|_| m.new_block());
            let ty = m.int(32);
            let (zero, one, full) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
            let (step, cap) = (m.i32(shift), m.i32(limit));
            m.terminate(entry, Term::Br(h));
            let mask = m.phi(h, ty);
            let counter = m.phi(h, ty);
            let next = m.bin(h, Bin::LShr, mask, step);
            let tick = m.bin(h, Bin::Add, counter, one);
            m.set_phi(mask, vec![(full, entry), (next, h)]);
            m.set_phi(counter, vec![(zero, entry), (tick, h)]);
            let again = m.cmp(h, pred::NE, next, zero);
            let ok = m.cmp(h, pred::IULT, tick, cap);
            let both = m.bin(h, Bin::And, again, ok);
            m.terminate(h, Term::CondBr(both, h, exit));
            m.terminate(exit, Term::Ret);
            assert_eq!(m.strip_bounded_loop_guards(), expected);
        }
    }
}
