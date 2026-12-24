//! Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later.
//! A structural and type verifier for [`Module`]: what the DXIL writer and
//! `dxil.dll` would reject, checked between passes so a bad rewrite is named
//! by the pass that made it ([`super::pass::Pipeline`], `LARP_VERIFY=1`, and
//! always in unit tests).
//!
//! Adapted from larp-more-better v0.6.3, GPL-3.0-or-later
//! (`crates/larp-shader/src/emit/bitcode/verify.rs`), to Tequila's IR:
//! two-operand [`Op::Bin`] (fast-math flags are the writer's, not the IR's),
//! no `half` type and no `fpext`/`fptrunc` casts, the float-only
//! `ExactAdd`/`ExactMul` forms, and Tequila's own side tables
//! (`class_products`, `class_inputs`, `whole_quad`) instead of LMB's
//! legacy-multiply site lists.
//!
//! Tequila's passes may leave unreached blocks behind (the writer omits
//! them; DCE empties them but can leave their edges): their instructions are
//! not checked, and a phi only has to name its reached predecessors. As in
//! LMB, a phi nobody reads is only type-checked, since DCE drops it.

use super::{Bin, Cast, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred, successors};

/// Why [`Module::verify`] rejected a module: the rule, and where.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Fault {
    pub(crate) block: Option<usize>,
    pub(crate) inst: Option<u32>,
    pub(crate) rule: &'static str,
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.rule)?;
        if let Some(b) = self.block {
            write!(f, " in block {b}")?;
        }
        if let Some(i) = self.inst {
            write!(f, " at %{i}")?;
        }
        Ok(())
    }
}

type Checked = Result<(), Fault>;

fn fault(block: Option<usize>, inst: Option<u32>, rule: &'static str) -> Fault {
    Fault { block, inst, rule }
}

impl Module {
    /// Checks the module (see the module doc): ranges, placement, phis,
    /// dominance of every read, operand and result types, terminators and
    /// the side tables the passes index by instruction or block.
    pub(crate) fn verify(&self) -> Checked {
        self.verify_ranges()?;
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut reachable = vec![false; n];
        for &b in &tree.order {
            reachable[b] = true;
        }
        let place = self.verify_placement(&reachable)?;
        // Reached predecessors of each block, once each.
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if !preds[s].contains(&b) {
                    preds[s].push(b);
                }
            }
        }
        // The values some reached instruction or branch reads.
        let mut read = vec![false; self.insts.len()];
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        read[x as usize] = true;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(x), ..)) = blk.term {
                read[x as usize] = true;
            }
        }
        let dominates = |a: usize, b: usize| tree.dominates(a, b);
        let available_at_end = |v: V, b: usize| match v {
            V::Inst(x) => place[x as usize].is_some_and(|(d, _)| reachable[d] && dominates(d, b)),
            _ => true,
        };
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for (k, &i) in blk.phis.iter().chain(&blk.body).enumerate() {
                let at = |rule| fault(Some(b), Some(i), rule);
                let inst = &self.insts[i as usize];
                let is_phi = matches!(inst.op, Op::Phi(_));
                if is_phi != (k < blk.phis.len()) {
                    return Err(at("phi placement"));
                }
                if let Op::Phi(inc) = &inst.op {
                    if read[i as usize] {
                        if preds[b].is_empty() {
                            return Err(at("live phi in a block without predecessors"));
                        }
                        let mut from: Vec<usize> =
                            inc.iter().map(|x| x.1).filter(|&q| reachable[q]).collect();
                        let mut want = preds[b].clone();
                        from.sort_unstable();
                        from.dedup();
                        want.sort_unstable();
                        if from != want {
                            return Err(at("phi incoming blocks differ from predecessors"));
                        }
                        if !inc
                            .iter()
                            .all(|&(v, q)| !reachable[q] || available_at_end(v, q))
                        {
                            return Err(at("phi incoming value not available at predecessor end"));
                        }
                    }
                } else {
                    let mut dominated = true;
                    for_each_operand(&inst.op, |v| {
                        dominated &= match v {
                            V::Inst(x) => match place[x as usize] {
                                Some((d, pos)) if d == b => pos < k,
                                Some((d, _)) => reachable[d] && dominates(d, b),
                                None => false,
                            },
                            _ => true,
                        };
                    });
                    if !dominated {
                        return Err(at("operand does not dominate use"));
                    }
                }
                self.verify_types(inst.ty, &inst.op).map_err(at)?;
            }
            match blk.term {
                None => return Err(fault(Some(b), None, "missing terminator")),
                Some(Term::CondBr(c, ..)) => {
                    if !available_at_end(c, b) {
                        return Err(fault(
                            Some(b),
                            None,
                            "branch condition does not dominate branch",
                        ));
                    }
                    if !self.ty_is_int(self.type_of(c), 1) {
                        return Err(fault(Some(b), None, "branch condition is not i1"));
                    }
                }
                _ => {}
            }
        }
        self.verify_side_tables()
    }

    /// The faulting instruction of `fault` as text: its result type, its
    /// operation, each operand's type and, for a call, the callee's type
    /// (what a verification panic prints beside the rule).
    pub(crate) fn describe_fault(&self, fault: &Fault) -> String {
        let Some(inst) = fault.inst.and_then(|i| self.insts.get(i as usize)) else {
            return String::new();
        };
        let ty_text = |t: Ty| {
            self.types
                .get(t.0 as usize)
                .map_or_else(|| format!("t{}", t.0), |d| format!("{d:?}"))
        };
        let mut operands = Vec::new();
        for_each_operand(&inst.op, |v| {
            let ty = match v {
                V::Global(i) => self.globals.get(i as usize).map(|g| g.ptr),
                V::Const(i) => self.consts.get(i as usize).map(|c| c.0),
                V::Inst(i) => self.insts.get(i as usize).map(|x| x.ty),
                V::Func(_) => None,
            };
            operands.push(format!(
                "{v:?}: {}",
                ty.map_or_else(|| "?".to_owned(), ty_text)
            ));
        });
        let callee = match &inst.op {
            Op::Call(f, _) => self
                .funcs
                .get(*f as usize)
                .map(|f| format!(" callee {} : {}", f.name, ty_text(f.ty)))
                .unwrap_or_default(),
            _ => String::new(),
        };
        format!(
            "{} = {:?} [{}]{callee}",
            ty_text(inst.ty),
            inst.op,
            operands.join(", ")
        )
    }

    fn verify_ranges(&self) -> Checked {
        let n = self.blocks.len();
        if n == 0 {
            return Err(fault(None, None, "no entry block"));
        }
        let value_in_range = |v: V| match v {
            V::Global(i) => (i as usize) < self.globals.len(),
            V::Func(i) => (i as usize) < self.funcs.len(),
            V::Const(i) => (i as usize) < self.consts.len(),
            V::Inst(i) => (i as usize) < self.insts.len(),
        };
        let ty_in_range = |t: Ty| (t.0 as usize) < self.types.len();
        for (b, blk) in self.blocks.iter().enumerate() {
            if successors(blk.term).iter().any(|&s| s >= n) {
                return Err(fault(Some(b), None, "branch target out of range"));
            }
            if let Some(Term::CondBr(c, ..)) = blk.term
                && !value_in_range(c)
            {
                return Err(fault(Some(b), None, "branch condition out of range"));
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                let at = |rule| fault(Some(b), Some(i), rule);
                let Some(inst) = self.insts.get(i as usize) else {
                    return Err(at("instruction id out of range"));
                };
                if !ty_in_range(inst.ty) {
                    return Err(at("result type out of range"));
                }
                let mut ok = true;
                for_each_operand(&inst.op, |v| ok &= value_in_range(v));
                if !ok {
                    return Err(at("operand out of range"));
                }
                match &inst.op {
                    Op::Phi(inc) if inc.iter().any(|&(_, q)| q >= n) => {
                        return Err(at("phi incoming block out of range"));
                    }
                    Op::Call(f, _) if *f as usize >= self.funcs.len() => {
                        return Err(at("callee out of range"));
                    }
                    Op::Gep(t, ..) if !ty_in_range(*t) => return Err(at("gep type out of range")),
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Where each instruction stands: once in the reached blocks (the writer
    /// writes those); an unreached block's copy is only recorded if it is the
    /// only one, so a reached read of it is caught as not dominated.
    fn verify_placement(&self, reachable: &[bool]) -> Result<Vec<Option<(usize, usize)>>, Fault> {
        let mut place: Vec<Option<(usize, usize)>> = vec![None; self.insts.len()];
        for (b, blk) in self
            .blocks
            .iter()
            .enumerate()
            .filter(|&(b, _)| reachable[b])
        {
            for (k, &i) in blk.phis.iter().chain(&blk.body).enumerate() {
                if place[i as usize].replace((b, k)).is_some() {
                    return Err(fault(Some(b), Some(i), "instruction placed twice"));
                }
            }
        }
        for (b, blk) in self
            .blocks
            .iter()
            .enumerate()
            .filter(|&(b, _)| !reachable[b])
        {
            for (k, &i) in blk.phis.iter().chain(&blk.body).enumerate() {
                place[i as usize].get_or_insert((b, k));
            }
        }
        Ok(place)
    }

    fn ty_def(&self, t: Ty) -> &TypeDef {
        &self.types[t.0 as usize]
    }

    fn ty_is_int(&self, t: Ty, bits: u32) -> bool {
        *self.ty_def(t) == TypeDef::Int(bits)
    }

    fn ty_int_bits(&self, t: Ty) -> Option<u32> {
        match self.ty_def(t) {
            TypeDef::Int(b) => Some(*b),
            _ => None,
        }
    }

    fn ty_float_bits(&self, t: Ty) -> Option<u32> {
        match self.ty_def(t) {
            TypeDef::Float => Some(32),
            TypeDef::Double => Some(64),
            _ => None,
        }
    }

    fn ty_scalar_bits(&self, t: Ty) -> Option<u32> {
        self.ty_int_bits(t).or_else(|| self.ty_float_bits(t))
    }

    fn ty_pointee(&self, t: Ty) -> Option<Ty> {
        match self.ty_def(t) {
            TypeDef::Ptr(p, _) => Some(*p),
            _ => None,
        }
    }

    fn verify_types(&self, ty: Ty, op: &Op) -> Result<(), &'static str> {
        let of = |v: V| self.type_of(v);
        let need = |ok: bool, rule: &'static str| if ok { Ok(()) } else { Err(rule) };
        match op {
            Op::Bin(bin, a, b) => {
                need(
                    of(*a) == ty && of(*b) == ty,
                    "binary operand types differ from result",
                )?;
                if self.ty_float_bits(ty).is_some() {
                    need(
                        matches!(
                            bin,
                            Bin::Add
                                | Bin::Sub
                                | Bin::Mul
                                | Bin::SDiv
                                | Bin::ExactAdd
                                | Bin::ExactMul
                        ),
                        "binary opcode has no float form",
                    )
                } else {
                    need(
                        self.ty_int_bits(ty).is_some(),
                        "binary result is not a scalar",
                    )
                }
            }
            Op::Cast(cast, v) => self.verify_cast(*cast, of(*v), ty),
            Op::Cmp(p, a, b) => {
                need(of(*a) == of(*b), "compare operand types differ")?;
                need(self.ty_is_int(ty, 1), "compare result is not i1")?;
                if self.ty_float_bits(of(*a)).is_some() {
                    need(
                        (pred::FALSE..=pred::TRUE).contains(p),
                        "integer predicate on floats",
                    )
                } else {
                    need(
                        self.ty_int_bits(of(*a)).is_some(),
                        "compare of a non-scalar",
                    )?;
                    need(
                        (pred::EQ..=pred::SLE).contains(p),
                        "float predicate on integers",
                    )
                }
            }
            Op::Select(c, t, f) => {
                need(self.ty_is_int(of(*c), 1), "select condition is not i1")?;
                need(
                    of(*t) == ty && of(*f) == ty,
                    "select arm types differ from result",
                )
            }
            Op::Extract(a, idx) => {
                let field = match self.ty_def(of(*a)) {
                    TypeDef::Struct(_, fields) => fields.get(*idx as usize).copied(),
                    TypeDef::Array(n, t) | TypeDef::Vector(n, t) if idx < n => Some(*t),
                    _ => None,
                };
                need(field == Some(ty), "extract index or type mismatch")
            }
            Op::Call(f, args) => {
                let TypeDef::Func(ret, params) = self.ty_def(self.funcs[*f as usize].ty) else {
                    return Err("callee is not a function");
                };
                need(*ret == ty, "call result type differs from callee return")?;
                need(
                    params.len() == args.len(),
                    "call argument count differs from callee",
                )?;
                need(
                    params.iter().zip(args).all(|(&p, &a)| of(a) == p),
                    "call argument type differs from callee",
                )
            }
            Op::Phi(inc) => need(
                inc.iter().all(|&(v, _)| of(v) == ty),
                "phi incoming type differs from result",
            ),
            Op::Gep(t, p, idx) => {
                need(
                    self.ty_pointee(of(*p)) == Some(*t),
                    "gep source pointee differs",
                )?;
                need(self.ty_pointee(ty).is_some(), "gep result is not a pointer")?;
                need(
                    idx.iter().all(|&i| self.ty_int_bits(of(i)).is_some()),
                    "gep index is not an integer",
                )?;
                let TypeDef::Ptr(_, space) = *self.ty_def(of(*p)) else {
                    return Err("gep source is not a pointer");
                };
                let indexed = self.gep_indexed(*t, idx.get(1..).unwrap_or_default())?;
                need(
                    *self.ty_def(ty) == TypeDef::Ptr(indexed, space),
                    "gep result differs from the indexed pointer",
                )
            }
            Op::Load(p) => need(
                self.ty_pointee(of(*p)) == Some(ty),
                "load type differs from pointee",
            ),
            Op::Store(p, v) => {
                need(
                    self.ty_pointee(of(*p)) == Some(of(*v)),
                    "store value differs from pointee",
                )?;
                need(*self.ty_def(ty) == TypeDef::Void, "store has a result")
            }
            Op::AtomicRmw(_, p, v) => {
                need(
                    self.ty_pointee(of(*p)) == Some(of(*v)),
                    "atomic value differs from pointee",
                )?;
                need(of(*v) == ty, "atomic result differs from value")
            }
            Op::CmpXchg(p, e, n) => {
                need(
                    self.ty_pointee(of(*p)) == Some(of(*n)) && of(*e) == of(*n),
                    "cmpxchg operand types differ",
                )?;
                let pair_ok = matches!(self.ty_def(ty), TypeDef::Struct(None, f) if f.len() == 2 && f[0] == of(*n) && self.ty_is_int(f[1], 1));
                need(pair_ok, "cmpxchg result is not {value, i1}")
            }
        }
    }

    fn gep_indexed(&self, mut t: Ty, steps: &[V]) -> Result<Ty, &'static str> {
        for &step in steps {
            t = match self.ty_def(t) {
                TypeDef::Array(_, elem) | TypeDef::Vector(_, elem) => *elem,
                TypeDef::Struct(_, fields) => {
                    let field = self.int_k(step).and_then(|(_, k)| usize::try_from(k).ok());
                    *field
                        .and_then(|k| fields.get(k))
                        .ok_or("gep struct index is not a constant field")?
                }
                _ => return Err("gep indexes into a scalar"),
            };
        }
        Ok(t)
    }

    fn verify_cast(&self, cast: Cast, from: Ty, to: Ty) -> Result<(), &'static str> {
        let (fi, ti) = (self.ty_int_bits(from), self.ty_int_bits(to));
        let (ff, tf) = (self.ty_float_bits(from), self.ty_float_bits(to));
        let ok = match cast {
            Cast::Trunc => matches!((fi, ti), (Some(a), Some(b)) if a > b),
            Cast::ZExt | Cast::SExt => matches!((fi, ti), (Some(a), Some(b)) if a < b),
            Cast::FpToUi | Cast::FpToSi => ff.is_some() && ti.is_some(),
            Cast::UiToFp | Cast::SiToFp => fi.is_some() && tf.is_some(),
            Cast::Bitcast => match (self.ty_scalar_bits(from), self.ty_scalar_bits(to)) {
                (Some(a), Some(b)) => a == b,
                _ => self.ty_pointee(from).is_some() && self.ty_pointee(to).is_some(),
            },
        };
        if ok {
            Ok(())
        } else {
            Err("cast between incompatible types")
        }
    }

    /// The side tables a pass indexes without a check of its own:
    /// `relax_class_products` reads `insts[i]` of each `class_products`
    /// entry, the strict-cone walk each `class_inputs` value, and the quad
    /// passes each `whole_quad` block.
    fn verify_side_tables(&self) -> Checked {
        let n = self.blocks.len();
        if let Some(&i) = self
            .class_products
            .iter()
            .find(|&&i| i as usize >= self.insts.len())
        {
            return Err(fault(None, Some(i), "class_products entry out of range"));
        }
        if let Some(&V::Inst(i)) = self
            .class_inputs
            .iter()
            .find(|v| matches!(v, V::Inst(i) if *i as usize >= self.insts.len()))
        {
            return Err(fault(None, Some(i), "class_inputs entry out of range"));
        }
        let mut quads: Vec<usize> = self.whole_quad.iter().copied().collect();
        quads.sort_unstable();
        if let Some(&b) = quads.iter().find(|&&b| b >= n) {
            return Err(fault(Some(b), None, "whole_quad block out of range"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Bin, Cast, Module, Op, Term, V, pred};

    fn shell() -> (Module, usize, usize) {
        let mut m = Module::default();
        let void = m.void();
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        m.function("main", fty, None, true);
        let entry = m.new_block();
        let exit = m.new_block();
        (m, entry, exit)
    }

    fn diamond() -> (Module, [usize; 4], V, V) {
        let (mut m, entry, join) = shell();
        let left = m.new_block();
        let right = m.new_block();
        let i32t = m.int(32);
        let one = m.i32(1);
        let zero = m.i32(0);
        let c = m.cmp(entry, pred::EQ, one, zero);
        let l = m.bin(left, Bin::Add, one, one);
        let phi = m.phi(join, i32t);
        m.set_phi(phi, vec![(l, left), (zero, right)]);
        m.bin(join, Bin::Add, phi, one);
        m.terminate(entry, Term::CondBr(c, left, right));
        m.terminate(left, Term::Br(join));
        m.terminate(right, Term::Br(join));
        m.terminate(join, Term::Ret);
        (m, [entry, left, right, join], l, phi)
    }

    fn rule(m: &Module) -> &'static str {
        m.verify()
            .expect_err("verify accepted a malformed module")
            .rule
    }

    fn inst(v: V) -> u32 {
        let V::Inst(i) = v else {
            panic!("not an instruction")
        };
        i
    }

    #[test]
    fn verify_accepts_well_formed_diamond() {
        let (m, ..) = diamond();
        assert_eq!(m.verify(), Ok(()));
    }

    #[test]
    fn verify_rejects_missing_terminator() {
        let (mut m, [_, _, _, join], ..) = diamond();
        m.blocks[join].term = None;
        assert_eq!(rule(&m), "missing terminator");
    }

    #[test]
    fn verify_rejects_branch_target_out_of_range() {
        let (mut m, [_, left, ..], ..) = diamond();
        m.blocks[left].term = Some(Term::Br(99));
        assert_eq!(rule(&m), "branch target out of range");
    }

    #[test]
    fn verify_rejects_use_not_dominated_by_def() {
        let (mut m, [_, _, right, _], l, _) = diamond();
        let one = m.i32(1);
        m.bin(right, Bin::Add, l, one);
        assert_eq!(rule(&m), "operand does not dominate use");
    }

    #[test]
    fn verify_rejects_use_before_def_in_one_block() {
        let (mut m, [_, left, ..], l, _) = diamond();
        let one = m.i32(1);
        let later = m.bin(left, Bin::Add, l, one);
        let body = &mut m.blocks[left].body;
        body.swap(0, 1);
        assert_eq!(inst(later), body[0]);
        assert_eq!(rule(&m), "operand does not dominate use");
    }

    #[test]
    fn verify_rejects_phi_missing_predecessor() {
        let (mut m, [_, left, ..], l, phi) = diamond();
        m.set_phi(phi, vec![(l, left)]);
        assert_eq!(rule(&m), "phi incoming blocks differ from predecessors");
    }

    #[test]
    fn verify_tolerates_unread_phi_missing_a_predecessor() {
        let (mut m, [_, left, _, join], l, phi) = diamond();
        m.set_phi(phi, vec![(l, left)]);
        m.blocks[join].body.clear();
        assert_eq!(m.verify(), Ok(()));
    }

    #[test]
    fn verify_tolerates_a_live_phi_naming_an_unreached_predecessor() {
        // DCE can leave an emptied unreached block's edge to a live phi;
        // the writer omits the block.
        let (mut m, [_, left, right, join], l, phi) = diamond();
        let dead = m.new_block();
        m.terminate(dead, Term::Br(join));
        let zero = m.i32(0);
        m.set_phi(phi, vec![(l, left), (zero, right), (zero, dead)]);
        assert_eq!(m.verify(), Ok(()));
        m.set_phi(phi, vec![(l, left), (zero, right)]);
        assert_eq!(m.verify(), Ok(()));
    }

    #[test]
    fn verify_rejects_unread_phi_with_wrong_type() {
        let (mut m, [_, left, right, join], _, phi) = diamond();
        let f = m.f32(0);
        m.set_phi(phi, vec![(f, left), (f, right)]);
        m.blocks[join].body.clear();
        assert_eq!(rule(&m), "phi incoming type differs from result");
    }

    #[test]
    fn verify_rejects_phi_value_unavailable_on_edge() {
        let (mut m, [_, left, right, _], l, phi) = diamond();
        let zero = m.i32(0);
        m.set_phi(phi, vec![(zero, left), (l, right)]);
        assert_eq!(
            rule(&m),
            "phi incoming value not available at predecessor end"
        );
    }

    #[test]
    fn verify_rejects_phi_after_body() {
        let (mut m, [_, _, _, join], ..) = diamond();
        let blk = &mut m.blocks[join];
        let p = blk.phis.pop().unwrap();
        blk.body.insert(0, p);
        assert_eq!(rule(&m), "phi placement");
    }

    #[test]
    fn verify_rejects_instruction_placed_twice() {
        let (mut m, [_, _, right, _], l, _) = diamond();
        m.blocks[right].body.push(inst(l));
        assert_eq!(rule(&m), "instruction placed twice");
    }

    #[test]
    fn verify_rejects_binary_type_mismatch() {
        let (mut m, [_, left, ..], ..) = diamond();
        let one = m.i32(1);
        let f = m.f32(0x3f80_0000);
        m.bin(left, Bin::Add, one, f);
        assert_eq!(rule(&m), "binary operand types differ from result");
    }

    #[test]
    fn verify_rejects_integer_only_opcode_on_floats() {
        let (mut m, [_, left, ..], ..) = diamond();
        let f = m.f32(0x3f80_0000);
        m.bin(left, Bin::Shl, f, f);
        assert_eq!(rule(&m), "binary opcode has no float form");
    }

    #[test]
    fn verify_accepts_exact_float_forms() {
        let (mut m, [_, left, ..], ..) = diamond();
        let f = m.f32(0x3f80_0000);
        let p = m.bin(left, Bin::ExactMul, f, f);
        m.bin(left, Bin::ExactAdd, p, f);
        assert_eq!(m.verify(), Ok(()));
    }

    #[test]
    fn verify_rejects_non_i1_branch_condition() {
        let (mut m, [entry, left, right, _], ..) = diamond();
        let one = m.i32(1);
        m.blocks[entry].term = Some(Term::CondBr(one, left, right));
        assert_eq!(rule(&m), "branch condition is not i1");
    }

    #[test]
    fn verify_rejects_non_i1_select_condition() {
        let (mut m, [_, left, ..], l, _) = diamond();
        let one = m.i32(1);
        m.select(left, one, l, one);
        assert_eq!(rule(&m), "select condition is not i1");
    }

    #[test]
    fn verify_rejects_widening_trunc() {
        let (mut m, [_, left, ..], l, _) = diamond();
        let i64t = m.int(64);
        m.cast(left, Cast::Trunc, l, i64t);
        assert_eq!(rule(&m), "cast between incompatible types");
    }

    #[test]
    fn verify_rejects_float_predicate_on_integers() {
        let (mut m, [_, left, ..], l, _) = diamond();
        let one = m.i32(1);
        m.cmp(left, pred::OLT, l, one);
        assert_eq!(rule(&m), "float predicate on integers");
    }

    #[test]
    fn verify_rejects_call_argument_mismatch() {
        let (mut m, [_, left, ..], ..) = diamond();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t]);
        let f = m.function("dx.op.probe", fty, None, false);
        let fl = m.f32(0);
        m.call(left, f, vec![fl]);
        assert_eq!(rule(&m), "call argument type differs from callee");
    }

    #[test]
    fn verify_rejects_class_product_out_of_range() {
        let (mut m, ..) = diamond();
        m.note_class_product(V::Inst(10_000));
        assert_eq!(rule(&m), "class_products entry out of range");
    }

    #[test]
    fn verify_accepts_class_product_whose_select_was_removed() {
        let (mut m, [_, left, right, _], l, phi) = diamond();
        let zero = m.i32(0);
        m.set_phi(phi, vec![(zero, left), (zero, right)]);
        m.blocks[left].body.clear();
        m.note_class_product(l);
        assert_eq!(m.verify(), Ok(()));
    }

    #[test]
    fn verify_rejects_whole_quad_block_out_of_range() {
        let (mut m, ..) = diamond();
        m.whole_quad.insert(42);
        assert_eq!(rule(&m), "whole_quad block out of range");
    }

    fn with_unreachable_block() -> (Module, usize, usize, V) {
        let (mut m, entry, exit) = shell();
        let dead = m.new_block();
        let one = m.i32(1);
        let x = m.bin(dead, Bin::Add, one, one);
        m.terminate(entry, Term::Br(exit));
        m.terminate(exit, Term::Ret);
        m.terminate(dead, Term::Br(exit));
        (m, exit, dead, x)
    }

    #[test]
    fn verify_rejects_reachable_use_of_unreachable_def() {
        let (mut m, exit, _, x) = with_unreachable_block();
        let one = m.i32(1);
        m.bin(exit, Bin::Add, x, one);
        assert_eq!(rule(&m), "operand does not dominate use");
    }

    #[test]
    fn verify_skips_dominance_inside_unreachable_blocks() {
        let (mut m, _, dead, x) = with_unreachable_block();
        let one = m.i32(1);
        let y = m.bin(dead, Bin::Add, x, one);
        m.blocks[dead].body.swap(0, 1);
        assert!(matches!(m.insts[inst(y) as usize].op, Op::Bin(..)));
        assert_eq!(m.verify(), Ok(()));
    }

    #[test]
    fn verify_rejects_live_phi_in_the_entry_block() {
        let (mut m, entry, exit) = shell();
        let i32t = m.int(32);
        let one = m.i32(1);
        let phi = m.phi(entry, i32t);
        m.bin(entry, Bin::Add, phi, one);
        m.terminate(entry, Term::Br(exit));
        m.terminate(exit, Term::Ret);
        assert_eq!(rule(&m), "live phi in a block without predecessors");
    }

    #[test]
    fn verify_accepts_an_unread_phi_in_the_entry_block() {
        let (mut m, entry, exit) = shell();
        let i32t = m.int(32);
        m.phi(entry, i32t);
        m.terminate(entry, Term::Br(exit));
        m.terminate(exit, Term::Ret);
        assert_eq!(m.verify(), Ok(()));
    }

    fn lds_element() -> (Module, u32) {
        let (mut m, entry, exit) = shell();
        let i32t = m.int(32);
        let arr = m.array(16, i32t);
        let lds = m.global("lds", arr, 3);
        let two = m.i32(2);
        let p = m.element(entry, lds, two);
        m.load(entry, p);
        m.terminate(entry, Term::Br(exit));
        m.terminate(exit, Term::Ret);
        (m, inst(p))
    }

    #[test]
    fn verify_accepts_a_gep_to_the_indexed_element() {
        let (m, _) = lds_element();
        assert_eq!(m.verify(), Ok(()));
    }

    #[test]
    fn verify_rejects_a_gep_result_in_another_address_space() {
        let (mut m, p) = lds_element();
        let i32t = m.int(32);
        m.insts[p as usize].ty = m.ptr_in(i32t, 0);
        assert_eq!(rule(&m), "gep result differs from the indexed pointer");
    }

    #[test]
    fn verify_rejects_a_gep_result_with_another_pointee() {
        let (mut m, p) = lds_element();
        let f32t = m.float();
        m.insts[p as usize].ty = m.ptr_in(f32t, 3);
        assert_eq!(rule(&m), "gep result differs from the indexed pointer");
    }
}
