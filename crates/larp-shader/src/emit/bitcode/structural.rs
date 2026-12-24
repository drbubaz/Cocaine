//! Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later.
//! Adapted from larp-more-better v0.6.1 (GPL-3.0-or-later) for Tequila DXIL.
//! Conditional host shift-table loads and groupshared storage reduction.
use super::{
    Attr, Bin, Cast, Const, Inst, MdDef, Module, Op, Term, TypeDef, V, for_each_operand,
    map_operands, successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS};
use std::collections::{BTreeMap, BTreeSet};

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::emit::lower::env_switch_on("LARP_T253_BYPASS"))
}

impl Module {
    /// A `dx.op.rayQuery_State*` call (`UNREAD_QUERY_STATE_DROP`).
    pub(super) fn reads_query_state(&self, i: u32) -> bool {
        matches!(&self.insts[i as usize].op,
            Op::Call(f, _) if self.funcs[*f as usize].name.starts_with("dx.op.rayQuery_State"))
    }

    /// Whether two tests are the same one: one value, or an `and` of the same two values.
    fn same_test(&self, a: V, b: V) -> bool {
        match (a, b) {
            _ if a == b => true,
            (V::Inst(x), V::Inst(y)) => {
                match (&self.insts[x as usize].op, &self.insts[y as usize].op) {
                    (Op::Bin(Bin::And, p, q), Op::Bin(Bin::And, r, s)) => p == r && q == s,
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// `FIXED_LDS_STORES` (adapted from larp-more-better v0.7.0, GPL-3.0-or-later): the
    /// constant `v` is wherever `guard` holds — a constant, a select on that same test of
    /// such a value, or a sum of two — or `None`.
    pub(crate) fn fixed_when(&self, guard: V, v: V) -> Option<u32> {
        self.fixed_when_within(guard, v, 8)
    }

    fn fixed_when_within(&self, guard: V, v: V, depth: u32) -> Option<u32> {
        if let Some((32, k)) = self.int_k(v) {
            return u32::try_from(k).ok();
        }
        let (V::Inst(i), true) = (v, depth > 0) else {
            return None;
        };
        match self.insts[i as usize].op {
            Op::Select(when, held, _) if self.same_test(guard, when) => {
                self.fixed_when_within(guard, held, depth - 1)
            }
            // (LDS addresses are i32: a sum that would wrap is not fixed)
            Op::Bin(Bin::Add, a, b) => self
                .fixed_when_within(guard, a, depth - 1)?
                .checked_add(self.fixed_when_within(guard, b, depth - 1)?),
            _ => None,
        }
    }

    fn is_t253_raw_load(&self, inst_idx: u32) -> bool {
        let call = |v: V, expected: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == expected).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[inst_idx as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        if !name.starts_with("dx.op.rawBufferLoad.") {
            return false;
        }
        let Some(annotated) = args.get(1).and_then(|&h| call(h, "dx.op.annotateHandle")) else {
            return false;
        };
        let Some(made) = annotated
            .get(1)
            .and_then(|&h| call(h, "dx.op.createHandleFromBinding"))
        else {
            return false;
        };
        let Some(&V::Const(bind)) = made.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return false;
        };
        // t253 also exists as a fault UAV. Require the exact singleton raw
        // SRV and constant uniform index emitted by Shader::root_srv_handle.
        let Some(&V::Const(props)) = annotated.get(2) else {
            return false;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return false;
        };
        let field = |n: usize| self.int_k(V::Const(*fields.get(n)?)).map(|(_, k)| k);
        let slot = u64::from(SLOT_SHIFTS);
        self.funcs[*f as usize].attr == Some(Attr::ReadOnly)
            && args
                .first()
                .is_some_and(|&op| self.int_value(op) == Some(139))
            && words
                .first()
                .is_some_and(|&k| self.int_value(V::Const(k)) == Some(11))
            && field(0) == Some(slot)
            && field(1) == Some(slot)
            && field(2) == Some(u64::from(ROOT_CBV_SPACE))
            && field(3) == Some(0)
            && made
                .get(2)
                .is_some_and(|&v| self.int_k(v) == Some((32, slot)))
            && made.get(3).is_some_and(|&v| self.int_k(v) == Some((1, 0)))
    }

    /// Unwraps `shift_v` into `(cast_opt, ext_i, load_i)` when `shift_v` is `Extract(load_t253, 0)`
    /// or `Cast(Bitcast, Extract(load_t253, 0))`.
    fn match_t253_shift_chain(&self, shift_v: V) -> Option<(Option<u32>, u32, u32)> {
        let V::Inst(top_i) = shift_v else { return None };
        let (cast_opt, ext_i) = match self.insts[top_i as usize].op {
            Op::Cast(Cast::Bitcast, V::Inst(e)) => (Some(top_i), e),
            _ => (None, top_i),
        };
        let Op::Extract(V::Inst(load_i), 0) = self.insts[ext_i as usize].op else {
            return None;
        };
        self.is_t253_raw_load(load_i)
            .then_some((cast_opt, ext_i, load_i))
    }

    fn inst_use_counts(&self, reached: &[bool]) -> Vec<u32> {
        let mut counts = vec![0u32; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        counts[u as usize] = counts[u as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                counts[c as usize] = counts[c as usize].saturating_add(1);
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Inst(u)) = md {
                counts[*u as usize] = counts[*u as usize].saturating_add(1);
            }
        }
        counts
    }

    /// Sinks `SLOT_SHIFTS` (`t253`) `rawBufferLoad` calls feeding `Select(in_heap, offset, shift)`
    /// into a conditional `!in_heap` branch diamond (`W5-T253-BYPASS`).
    #[allow(dead_code)]
    pub(crate) fn sink_t253_shifts(&mut self) -> usize {
        if !enabled() || self.blocks.is_empty() {
            return 0;
        }
        let reached = self.reached();
        let counts = self.inst_use_counts(&reached);
        let mut sunk = 0;
        for (start, &live) in reached.iter().enumerate() {
            if !live {
                continue;
            }
            let mut b = start;
            loop {
                let body = &self.blocks[b].body;
                let Some((pos, select, cond, offset, shift, mut chain, load)) =
                    body.iter().enumerate().find_map(|(pos, &id)| {
                        let Op::Select(cond, offset, shift) = self.insts[id as usize].op else {
                            return None;
                        };
                        if !matches!(cond, V::Inst(_)) {
                            return None;
                        }
                        let (cast, ext, load) = self.match_t253_shift_chain(shift)?;
                        let mut chain = BTreeSet::from([load, ext]);
                        chain.extend(cast);
                        // Do not duplicate a shared read or move it across a loop boundary.
                        chain
                            .iter()
                            .all(|&i| counts[i as usize] == 1 && body[..pos].contains(&i))
                            .then_some((pos, id, cond, offset, shift, chain, load))
                    })
                else {
                    break;
                };
                // Follow just the single-use UMin/Shl address chain, including
                // the outer raw-buffer byte clamp inserted by Shader::op.
                let Op::Call(_, args) = &self.insts[load as usize].op else {
                    unreachable!()
                };
                let mut addr = args.get(2).copied();
                while let Some(V::Inst(i)) = addr {
                    if counts[i as usize] != 1 || !body[..pos].contains(&i) {
                        break;
                    }
                    addr = match &self.insts[i as usize].op {
                        Op::Bin(Bin::Shl, index, k) if self.int_value(*k) == Some(2) => {
                            Some(*index)
                        }
                        Op::Call(f, a)
                            if self.funcs[*f as usize].name == "dx.op.binary.i32"
                                && a.len() == 3
                                && self.int_value(a[0]) == Some(40)
                                && self.int_value(a[2]).is_some() =>
                        {
                            Some(a[1])
                        }
                        _ => break,
                    };
                    chain.insert(i);
                }
                let read = self.new_block();
                let join = self.new_block();
                let tail = self.blocks[b].body.split_off(pos + 1);
                self.blocks[b].body.pop();
                let mut moved = Vec::with_capacity(chain.len());
                self.blocks[b].body.retain(|i| {
                    if chain.contains(i) {
                        moved.push(*i);
                        false
                    } else {
                        true
                    }
                });
                self.blocks[read].body = moved;
                self.blocks[read].term = Some(Term::Br(join));
                let old = self.blocks[b].term.replace(Term::CondBr(cond, join, read));
                self.insts[select as usize].op = Op::Phi(vec![(offset, b), (shift, read)]);
                self.blocks[join].phis.push(select);
                self.blocks[join].body = tail;
                self.blocks[join].term = old;
                for &succ in successors(old).iter() {
                    for &id in &self.blocks[succ].phis {
                        if let Op::Phi(incoming) = &mut self.insts[id as usize].op {
                            for (_, pred) in incoming {
                                if *pred == b {
                                    *pred = join;
                                }
                            }
                        }
                    }
                }
                sunk += 1;
                b = join;
            }
        }
        sunk
    }

    /// Return the matching metadata size. Only a single, fully understood
    /// i32 LDS array is eligible. An escaping pointer invalidates the proof.
    #[allow(dead_code)]
    pub(crate) fn strip_dead_lds(&mut self, current_lds_dwords: u32) -> u32 {
        if !enabled() || current_lds_dwords == 0 {
            return current_lds_dwords;
        }
        let mut shared = self
            .globals
            .iter()
            .enumerate()
            .filter(|(_, g)| g.space == 3);
        let Some((index, g)) = shared.next() else {
            return current_lds_dwords;
        };
        let arr = g.ty;
        let TypeDef::Array(len, elem) = self.types[arr.0 as usize] else {
            return current_lds_dwords;
        };
        if shared.next().is_some()
            || g.init.is_some()
            || len != current_lds_dwords
            || self.types[elem.0 as usize] != TypeDef::Int(32)
        {
            return current_lds_dwords;
        }
        let global = V::Global(index as u32);
        let mut geps = BTreeMap::new();
        for block in &self.blocks {
            for &i in block.phis.iter().chain(&block.body) {
                let op = &self.insts[i as usize].op;
                let mut mentions = false;
                for_each_operand(op, |v| mentions |= v == global);
                if !mentions {
                    continue;
                }
                let Op::Gep(t, base, indices) = op else {
                    return len;
                };
                if *t != arr
                    || *base != global
                    || indices.len() != 2
                    || self.int_value(indices[0]) != Some(0)
                    || self.type_of(indices[1]) != elem
                {
                    return len;
                }
                geps.insert(i, indices[1]);
            }
        }
        let pointer = |v| v == global || matches!(v, V::Inst(i) if geps.contains_key(&i));
        if self
            .mds
            .iter()
            .any(|md| matches!(md, MdDef::Value(_, v) if pointer(*v)))
        {
            return len;
        }
        let mut reads = BTreeSet::new();
        let mut stores = BTreeMap::new();
        for block in &self.blocks {
            if matches!(block.term, Some(Term::CondBr(v, ..)) if pointer(v)) {
                return len;
            }
            for &i in block.phis.iter().chain(&block.body) {
                let op = &self.insts[i as usize].op;
                let mut mentions = false;
                for_each_operand(op, |v| {
                    mentions |= matches!(v, V::Inst(p) if geps.contains_key(&p))
                });
                if !mentions {
                    continue;
                }
                match *op {
                    Op::Load(V::Inst(p)) => {
                        reads.insert(p);
                    }
                    Op::AtomicRmw(_, V::Inst(p), v) if !pointer(v) => {
                        reads.insert(p);
                    }
                    Op::CmpXchg(V::Inst(p), a, b) if !pointer(a) && !pointer(b) => {
                        reads.insert(p);
                    }
                    Op::Store(V::Inst(p), v) if !pointer(v) => {
                        stores.insert(i, p);
                    }
                    _ => return len,
                }
            }
        }
        if reads.is_empty() {
            for block in &mut self.blocks {
                block
                    .body
                    .retain(|i| !stores.contains_key(i) && !geps.contains_key(i));
            }
            self.globals.remove(index);
            let renumber = |v: &mut V| {
                if let V::Global(n) = v
                    && *n > index as u32
                {
                    *n -= 1;
                }
            };
            // drop_unused_tables visits the entire arena, including detached
            // GEPs. Clear their operands so a subsequent sweep never observes
            // a stale global index. No instruction still in a block uses it.
            for inst in &mut self.insts {
                let mut detached = false;
                map_operands(&mut inst.op, |v| {
                    detached |= *v == global;
                    renumber(v);
                });
                if detached {
                    inst.op = Op::Phi(Vec::new());
                }
            }
            for md in &mut self.mds {
                if let MdDef::Value(_, v) = md {
                    renumber(v);
                }
            }
            for v in &mut self.class_inputs {
                renumber(v);
            }
            return 0;
        }

        // With all addresses constant, preserve aliases by mapping *indices*,
        // never pointers. Atomics always count as reads even if the result dies.
        let mut dead = BTreeSet::new();
        let mut base = 0;
        let mut mapped = BTreeMap::new();
        let new_len = if geps
            .values()
            .all(|&v| self.int_k(v).is_some_and(|(_, k)| k < u64::from(len)))
        {
            let mut live: BTreeMap<_, _> = reads
                .iter()
                .map(|p| (self.int_k(geps[p]).unwrap().1, 0u32))
                .collect();
            for (rank, value) in live.values_mut().enumerate() {
                *value = rank as u32;
            }
            for (&p, &addr) in &geps {
                if let Some(&rank) = live.get(&self.int_k(addr).unwrap().1) {
                    mapped.insert(addr, self.i32(rank));
                } else {
                    dead.insert(p);
                }
            }
            for (store, p) in stores {
                if dead.contains(&p) {
                    dead.insert(store);
                }
            }
            live.len() as u32
        } else {
            // All dynamic accesses must provably fit. Never clamp an unknown
            // upper bound to the declared array length.
            let mut memo = BTreeMap::new();
            base = u32::MAX;
            let mut last = 0;
            for &v in geps.values() {
                let (lo, hi) = self.u32_bounds(v, &mut memo);
                if hi >= len || lo > hi {
                    return len;
                }
                base = base.min(lo);
                last = last.max(hi);
            }
            last - base + 1
        };
        if new_len >= len {
            return len;
        }
        let array = self.array(new_len, elem);
        self.globals[index].ty = array;
        self.globals[index].ptr = self.ptr_in(array, 3);
        let zero = self.i32(0);
        let start = self.i32(base);
        for block in &mut self.blocks {
            let old = std::mem::take(&mut block.body);
            for id in old {
                if dead.contains(&id) {
                    continue;
                }
                if let Some(&addr) = geps.get(&id) {
                    let adjusted = if let Some(&k) = mapped.get(&addr) {
                        k
                    } else if base == 0 {
                        addr
                    } else {
                        let sub = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: elem,
                            op: Op::Bin(Bin::Sub, addr, start),
                        });
                        block.body.push(sub);
                        V::Inst(sub)
                    };
                    self.insts[id as usize].op = Op::Gep(array, global, vec![zero, adjusted]);
                }
                block.body.push(id);
            }
        }
        new_len
    }

    fn u32_bounds_children(&self, i: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut push_v = |v: V| {
            if let V::Inst(c) = v {
                out.push(c);
            }
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::And | Bin::Or, a, b) => {
                push_v(*a);
                push_v(*b);
            }
            Op::Bin(Bin::LShr | Bin::Shl, a, _) => push_v(*a),
            Op::Select(_, t_v, f_v) => {
                push_v(*t_v);
                push_v(*f_v);
            }
            Op::Phi(args) if !args.is_empty() => {
                for &(av, _) in args {
                    push_v(av);
                }
            }
            Op::Call(f, args) => {
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && matches!(
                        args.first().and_then(|&op| self.int_value(op)),
                        Some(39 | 40)
                    )
                    && args.len() >= 3
                {
                    push_v(args[1]);
                    push_v(args[2]);
                }
            }
            _ => {}
        }
        out
    }

    fn eval_u32_bounds(&self, i: u32, memo: &BTreeMap<V, (u32, u32)>) -> (u32, u32) {
        let vb = |v: V| -> (u32, u32) {
            memo.get(&v)
                .copied()
                .or_else(|| self.int_value(v).map(|k| (k as u32, k as u32)))
                .unwrap_or((0, u32::MAX))
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                let ((alo, ahi), (blo, bhi)) = (vb(*a), vb(*b));
                match (alo.checked_add(blo), ahi.checked_add(bhi)) {
                    (Some(lo), Some(hi)) => (lo, hi),
                    _ => (0, u32::MAX),
                }
            }
            Op::Bin(Bin::LShr, a, b) => {
                let (alo, ahi) = vb(*a);
                if let Some(sh) = self.int_value(*b).filter(|&x| (0..32).contains(&x)) {
                    (alo >> sh, ahi >> sh)
                } else {
                    (0, ahi)
                }
            }
            Op::Bin(Bin::Shl, a, b) => {
                let (alo, ahi) = vb(*a);
                if let Some(sh) = self.int_value(*b).filter(|&x| (0..32).contains(&x)) {
                    if sh == 0 || (ahi >> (32 - sh)) == 0 {
                        (alo << sh, ahi << sh)
                    } else {
                        (0, u32::MAX)
                    }
                } else {
                    (0, u32::MAX)
                }
            }
            Op::Bin(Bin::And, a, b) => (0, vb(*a).1.min(vb(*b).1)),
            Op::Bin(Bin::Or, a, b) => {
                let ((alo, ahi), (blo, bhi)) = (vb(*a), vb(*b));
                let m = ahi.max(bhi);
                (
                    alo.max(blo),
                    if m == 0 {
                        0
                    } else {
                        u32::MAX >> m.leading_zeros()
                    },
                )
            }
            Op::Select(_, t_v, f_v) => {
                let ((tlo, thi), (flo, fhi)) = (vb(*t_v), vb(*f_v));
                (tlo.min(flo), thi.max(fhi))
            }
            Op::Phi(args) if !args.is_empty() => {
                args.iter().fold((u32::MAX, 0u32), |(lo, hi), &(av, _)| {
                    let (alo, ahi) = vb(av);
                    (lo.min(alo), hi.max(ahi))
                })
            }
            Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                "dx.op.waveGetLaneIndex" => (0, 127),
                "dx.op.flattenedThreadIdInGroup.i32" => (0, 1023),
                "dx.op.unaryBits.i32"
                    if args.first().and_then(|&op| self.int_value(op)) == Some(31) =>
                {
                    (0, 32)
                }
                "dx.op.binary.i32" if args.len() >= 3 => {
                    match args.first().and_then(|&op| self.int_value(op)) {
                        Some(39) => {
                            let ((alo, ahi), (blo, bhi)) = (vb(args[1]), vb(args[2]));
                            (alo.max(blo), ahi.max(bhi))
                        }
                        Some(40) => {
                            let ((alo, ahi), (blo, bhi)) = (vb(args[1]), vb(args[2]));
                            (alo.min(blo), ahi.min(bhi))
                        }
                        _ => (0, u32::MAX),
                    }
                }
                _ => (0, u32::MAX),
            },
            _ => (0, u32::MAX),
        }
    }

    // Iterative postorder. A back edge sees the full range until its
    // definition is complete, so cycles can only weaken a bound.
    fn u32_bounds(&self, v: V, memo: &mut BTreeMap<V, (u32, u32)>) -> (u32, u32) {
        if let Some(k) = self.int_value(v) {
            return (k as u32, k as u32);
        }
        let V::Inst(root) = v else {
            return (0, u32::MAX);
        };
        let mut work = vec![(root, false)];
        while let Some((id, done)) = work.pop() {
            let key = V::Inst(id);
            if done {
                let range = self.eval_u32_bounds(id, memo);
                memo.insert(key, range);
            } else if let std::collections::btree_map::Entry::Vacant(slot) = memo.entry(key) {
                slot.insert((0, u32::MAX));
                work.push((id, true));
                work.extend(
                    self.u32_bounds_children(id)
                        .into_iter()
                        .map(|child| (child, false)),
                );
            }
        }
        memo[&v]
    }
}
#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Op, Rmw, Term, TypeDef, V, pred};
    use super::SLOT_SHIFTS;
    use crate::emit::shader::Shader;

    #[test]
    fn strip_dead_lds_handles_write_only_sparse_const_and_bounded_dynamic_arrays() {
        // 1. Write-only [512 x i32] -> 0 dwords
        let mut s1 = Shader::new(false);
        s1.threads = Some([64, 1, 1]);
        s1.lds_dwords = 512;
        let e = s1.entry;
        let lds = s1.lds();
        let idx = s1.m.i32(17);
        let val = s1.m.i32(0xffff_ffff);
        let ptr = s1.m.element(e, lds, idx);
        s1.m.store(e, ptr, val);
        s1.m.terminate(e, Term::Ret);
        assert_eq!(s1.m.strip_dead_lds(s1.lds_dwords), 0);
        assert!(s1.m.globals.is_empty());

        // 2. Sparse constant indices [1024] and [1154] in [1155 x i32] -> 2 dwords
        let mut s2 = Shader::new(false);
        s2.threads = Some([64, 1, 1]);
        s2.lds_dwords = 1155;
        let e2 = s2.entry;
        let lds2 = s2.lds();
        let c1024 = s2.m.i32(1024);
        let c1154 = s2.m.i32(1154);
        let c5 = s2.m.i32(5);
        let dead_k = s2.m.i32(7);
        let p_dead = s2.m.element(e2, lds2, dead_k);
        s2.m.store(e2, p_dead, c5);
        let p1024 = s2.m.element(e2, lds2, c1024);
        s2.m.store(e2, p1024, c5);
        let r1024 = s2.m.load(e2, p1024);
        let p1154 = s2.m.element(e2, lds2, c1154);
        let r1154 = s2.m.atomic(e2, Rmw::Add, p1154, r1024);
        let uav = s2.root_uav_handle(0);
        let z = s2.m.i32(0);
        let u = s2.m.undef(s2.t.i32);
        let m1 = s2.m.i8(1);
        let rf = s2.m.cast(e2, super::Cast::Bitcast, r1154, s2.t.f32);
        s2.op(
            e2,
            "bufferStore.f32",
            Attr::NoUnwind,
            s2.t.void,
            69,
            &[uav, z, u, rf, rf, rf, rf, m1],
        );
        s2.m.terminate(e2, Term::Ret);
        assert_eq!(s2.m.strip_dead_lds(s2.lds_dwords), 2);

        // 3. Interval-bounded dynamic indices 1024..=1026 in [1027 x i32] -> 3 dwords
        let mut s3 = Shader::new(false);
        s3.threads = Some([64, 1, 1]);
        s3.lds_dwords = 1027;
        let e3 = s3.entry;
        let lds3 = s3.lds();
        let lane = s3.op(e3, "waveGetLaneIndex", Attr::ReadNone, s3.t.i32, 111, &[]);
        let six = s3.m.i32(6);
        let half = s3.m.bin(e3, Bin::LShr, lane, six);
        let base1024 = s3.m.i32(1024);
        let dyn_idx = s3.m.bin(e3, Bin::Add, base1024, half);
        let p_dyn = s3.m.element(e3, lds3, dyn_idx);
        s3.m.store(e3, p_dyn, lane);
        let c1026 = s3.m.i32(1026);
        let p1026 = s3.m.element(e3, lds3, c1026);
        let loaded = s3.m.load(e3, p_dyn);
        let _ = s3.m.atomic(e3, Rmw::Add, p1026, loaded);
        s3.m.terminate(e3, Term::Ret);
        assert_eq!(s3.m.strip_dead_lds(s3.lds_dwords), 3);
    }

    #[test]
    fn u32_bounds_or_is_sound_on_non_disjoint_and_non_mask_intervals() {
        // B2 regression:
        // 1) a in 0..=4 (`(lane & 3) + 1` in 1..=4), b = 4 => `a | b` reaches `3 | 4 = 7` -> `[4 x i32]` (`404..=407`), NOT `[1 x i32]`.
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.lds_dwords = 512;
        let e = s.entry;
        let lds = s.lds();
        let lane = s.op(e, "waveGetLaneIndex", Attr::ReadNone, s.t.i32, 111, &[]);
        let c3 = s.m.i32(3);
        let c1 = s.m.i32(1);
        let c4 = s.m.i32(4);
        let c400 = s.m.i32(400);
        let masked = s.m.bin(e, Bin::And, lane, c3);
        let a = s.m.bin(e, Bin::Add, masked, c1);
        let ored = s.m.bin(e, Bin::Or, a, c4);
        let idx = s.m.bin(e, Bin::Add, ored, c400);
        let ptr = s.m.element(e, lds, idx);
        s.m.store(e, ptr, lane);
        let _ = s.m.load(e, ptr);
        s.m.terminate(e, Term::Ret);
        assert_eq!(s.m.strip_dead_lds(s.lds_dwords), 4);

        // 2) a <= 8, b <= 8 via UMin(tid, 8) | UMin(lane, 8) => hi == 15 -> 16 dwords (0..=15), NOT 9!
        let mut s2 = Shader::new(false);
        s2.threads = Some([64, 1, 1]);
        s2.lds_dwords = 512;
        let e2 = s2.entry;
        let lds2 = s2.lds();
        let tid = s2.op(
            e2,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            s2.t.i32,
            96,
            &[],
        );
        let lane2 = s2.op(e2, "waveGetLaneIndex", Attr::ReadNone, s2.t.i32, 111, &[]);
        let c8 = s2.m.i32(8);
        let a8 = s2.op(e2, "binary.i32", Attr::ReadNone, s2.t.i32, 40, &[tid, c8]);
        let b8 = s2.op(e2, "binary.i32", Attr::ReadNone, s2.t.i32, 40, &[lane2, c8]);
        let or15 = s2.m.bin(e2, Bin::Or, a8, b8);
        let p2 = s2.m.element(e2, lds2, or15);
        s2.m.store(e2, p2, tid);
        let _ = s2.m.load(e2, p2);
        s2.m.terminate(e2, Term::Ret);
        assert_eq!(s2.m.strip_dead_lds(s2.lds_dwords), 16);

        // 3) UMin(tid, 100) | 32 at offset +200 => min_lo = 232, max_hi = 327 -> 96 dwords, NOT 69!
        let mut s3 = Shader::new(false);
        s3.threads = Some([128, 1, 1]);
        s3.lds_dwords = 512;
        let e3 = s3.entry;
        let lds3 = s3.lds();
        let tid3 = s3.op(
            e3,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            s3.t.i32,
            96,
            &[],
        );
        let c100 = s3.m.i32(100);
        let c32 = s3.m.i32(32);
        let c200 = s3.m.i32(200);
        let u100 = s3.op(
            e3,
            "binary.i32",
            Attr::ReadNone,
            s3.t.i32,
            40,
            &[tid3, c100],
        );
        let or127 = s3.m.bin(e3, Bin::Or, u100, c32);
        let idx3 = s3.m.bin(e3, Bin::Add, or127, c200);
        let p3 = s3.m.element(e3, lds3, idx3);
        s3.m.store(e3, p3, tid3);
        let _ = s3.m.load(e3, p3);
        s3.m.terminate(e3, Term::Ret);
        assert_eq!(s3.m.strip_dead_lds(s3.lds_dwords), 96);
    }

    fn shift(slot: u8, shared: bool) -> (Shader, V, V, V, usize) {
        let mut s = Shader::new(false);
        let e = s.entry;
        let out = s.m.new_block();
        let h = s.root_srv_handle(slot);
        let index = s.op(e, "waveGetLaneIndex", Attr::ReadNone, s.t.i32, 111, &[]);
        let (zero, two, last) = (s.m.i32(0), s.m.i32(2), s.m.i32(1023));
        let in_heap = s.m.cmp(e, pred::SLT, index, zero);
        let slot = s.op(e, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[index, last]);
        let byte = s.m.bin(e, Bin::Shl, slot, two);
        let (u, mask, align) = (s.m.undef(s.t.i32), s.m.i8(1), s.m.i32(4));
        let ret = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
        let row = s.op(
            e,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ret,
            139,
            &[h, byte, u, mask, align],
        );
        let bias = s.m.extract(e, row, 0);
        let selected = s.m.select(e, in_heap, index, bias);
        let sink = s.m.private_global("sink", s.t.i32);
        if shared {
            s.m.store(e, sink, bias);
        }
        s.m.terminate(e, Term::Br(out));
        let phi = s.m.phi(out, s.t.i32);
        s.m.set_phi(phi, vec![(selected, e)]);
        s.m.store(out, sink, phi);
        s.m.terminate(out, Term::Ret);
        (s, slot, bias, selected, out)
    }

    #[test]
    fn heap_path_bypasses_both_clamps_and_load_and_repairs_successor_phi() {
        let (mut s, slot, bias, selected, out) = shift(SLOT_SHIFTS, false);
        assert_eq!(s.m.sink_t253_shifts(), 1);
        let m = &s.m;
        let Some(Term::CondBr(_, join, read)) = m.blocks[s.entry].term else {
            panic!()
        };
        let chain = &m.blocks[read].body;
        assert_eq!(chain.len(), 5);
        assert_eq!(V::Inst(chain[0]), slot);
        assert_eq!(V::Inst(chain[4]), bias);
        assert!(m.is_t253_raw_load(chain[3]));
        assert!(matches!(m.blocks[read].term,Some(Term::Br(b)) if b==join));
        let id = m.blocks[join].phis[0];
        assert_eq!(V::Inst(id), selected);
        assert!(
            matches!(&m.insts[id as usize].op, Op::Phi(edges) if edges[0].1==s.entry && edges[1]==(bias,read))
        );
        let successor = m.blocks[out].phis[0];
        assert!(
            matches!(&m.insts[successor as usize].op, Op::Phi(edges) if edges == &[(selected,join)])
        );
        assert_eq!(s.m.sink_t253_shifts(), 0);
    }

    #[test]
    fn other_slots_and_shared_shift_values_stay_put() {
        for (slot, shared) in [(SLOT_SHIFTS, true), (255, false)] {
            let (mut s, _, _, _, _) = shift(slot, shared);
            assert_eq!(s.m.sink_t253_shifts(), 0);
            assert_eq!(s.m.blocks.len(), 2);
        }
    }

    #[test]
    fn lds_unknown_indices_escapes_metadata_and_wrong_sizes_bail_out() {
        for case in 0..5 {
            let mut s = Shader::new(false);
            let e = s.entry;
            s.lds_dwords = 64;
            let g = s.lds();
            let z = s.m.i32(0);
            let idx = s.op(e, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[z]);
            let p = s.m.element(e, g, idx);
            s.m.store(e, p, z);
            match case {
                0 => {
                    s.m.load(e, p);
                }
                1 => {
                    s.m.md_value(p);
                }
                2 => {
                    s.m.md_value(g);
                }
                3 => {
                    let c = s.m.bool(true);
                    s.m.select(e, c, p, p);
                }
                _ => {
                    s.lds_dwords = 32;
                }
            }
            s.m.terminate(e, Term::Ret);
            let before = s.m.blocks[e].body.clone();
            assert_eq!(s.m.strip_dead_lds(s.lds_dwords), s.lds_dwords);
            assert_eq!(s.m.blocks[e].body, before);
            assert_eq!(s.m.globals.len(), 1);
        }
    }

    #[test]
    fn separate_aliasing_pointers_and_atomic_cells_survive_compaction() {
        let mut s = Shader::new(false);
        let e = s.entry;
        s.lds_dwords = 256;
        let g = s.lds();
        let (a, b) = (s.m.i32(40), s.m.i32(201));
        let write = s.m.element(e, g, a);
        let read = s.m.element(e, g, a);
        let atomic = s.m.element(e, g, b);
        s.m.store(e, write, b);
        let old = s.m.load(e, read);
        s.m.atomic(e, Rmw::Add, atomic, old);
        s.m.terminate(e, Term::Ret);
        assert_eq!(s.m.strip_dead_lds(256), 2);
        let arr = s.m.globals[0].ty;
        assert_eq!(s.m.types[arr.0 as usize], TypeDef::Array(2, s.t.i32));
        for (v, at) in [(write, 0), (read, 0), (atomic, 1)] {
            let V::Inst(i) = v else { unreachable!() };
            let Op::Gep(t, base, idx) = &s.m.insts[i as usize].op else {
                panic!()
            };
            assert_eq!((*t, *base, s.m.int_value(idx[1])), (arr, g, Some(at)));
        }
        assert_eq!(s.m.blocks[e].body.len(), 6);
        assert_eq!(s.m.strip_dead_lds(2), 2);
    }

    #[test]
    fn deleting_lds_preserves_global_ids_in_live_code_and_metadata() {
        for last in [true, false] {
            let mut s = Shader::new(false);
            let e = s.entry;
            let ty = s.t.i32;
            let z = s.m.i32(0);
            s.lds_dwords = 32;
            let _unused = s.m.private_global("unused", ty);
            let (g, dst) = if last {
                let dst = s.m.private_global("dst", ty);
                (s.lds(), dst)
            } else {
                (s.lds(), s.m.private_global("dst", ty))
            };
            let p = s.m.element(e, g, z);
            s.m.store(e, p, z);
            s.m.store(e, dst, z);
            s.m.md_value(dst);
            s.m.terminate(e, Term::Ret);
            assert_eq!(s.m.strip_dead_lds(32), 0);
            let store = s.m.blocks[e].body[0];
            assert!(matches!(
                s.m.insts[store as usize].op,
                Op::Store(V::Global(1), _)
            ));
            assert!(matches!(
                s.m.mds.last(),
                Some(super::MdDef::Value(_, V::Global(1)))
            ));
            for inst in &s.m.insts {
                super::for_each_operand(&inst.op, |v| {
                    if let V::Global(n) = v {
                        assert!((n as usize) < s.m.globals.len());
                    }
                });
            }
        }
    }
}
