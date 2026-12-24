//! [`FOLD`](super::FOLD): monotone guarded-demand simplification of `select`
//! chains and `and` guards ([`Module::simplify_guarded_uses`]).
//!
//! Ported from larp-more-better v0.6.3
//! (`crates/larp-shader/src/emit/bitcode/opt/guarded_facts.rs`),
//! GPL-3.0-or-later. Adapted to this fork's IR (two-operand `Op::Bin`), its
//! own effect classes and dominator tree, and gated on `LARP_GUARDED_FACTS`
//! ([`guarded_facts`]).
//!
//! A value's demand is two small sets of `i1` values: those known `true` and
//! those known `false` in every lane where the value is read. Using a monotone
//! lattice instead of a single-polar domain preserves facts when a `select`
//! is reached both as the false arm of another `select` and unguarded.
//!
//! Transfer, from a demand `d = (T, F)`:
//! - `select(c, t, f)`: `c` gets `d`; `t` gets `(T + conj(c), F)`; `f` gets
//!   `(T, F + disj(c))`, where `conj` splits an `and` tree into its leaves and
//!   `disj` an `or` tree. When `d` already says which way `c` goes, only that
//!   arm is read, with `d`, and `c` gets nothing known.
//! - `and(a, b)` (`i1`): `a` gets `d`, `b` gets `(T + conj(a), F)` (operands
//!   in id order).
//! - a phi: the facts whose definition strictly dominates the phi's block, on
//!   every incoming value.
//! - a pure per-lane operation that cannot trap: `d` on every operand; any
//!   other (loads, wave and quad operations, derivatives, integer division,
//!   effects): nothing.
//!
//! Every transfer only adds facts to what `d` holds, so the fixed point is
//! exact and independent of work-list order.
//!
//! Why a fact stays true from where it is learnt to where it is used: a fact
//! is only ever *used* to resolve a select whose condition is that fact (or an
//! `and`/`or` tree of facts), so its definition dominates the select being
//! resolved, which dominates every consumer down to the read the fact came
//! from. Along such a dominator chain no path re-runs the fact's definition
//! without also re-running the select, so both see the same dynamic value.

use super::super::{Bin, Const, Func, Inst, Module, Op, Term, TypeDef, V, for_each_operand};
use super::{Effect, map_operands};

/// `LARP_GUARDED_FACTS` (default on; `0`, `off` or `false` turns it off):
/// run [`Module::simplify_guarded_uses`] in the `FOLD` rounds.
pub(crate) fn guarded_facts() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::emit::lower::env_switch_on("LARP_GUARDED_FACTS"))
}

#[cfg(test)]
thread_local! {
    /// Tests force [`guarded_facts`] either way.
    pub(crate) static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

const MAX_SET: usize = 8;

/// Small sorted set of `i1` instruction ids; an insert into a full set is
/// dropped (fewer facts: still exact).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Set {
    items: [u32; MAX_SET],
    len: u8,
}

impl Set {
    const EMPTY: Self = Self {
        items: [0; MAX_SET],
        len: 0,
    };

    fn as_slice(&self) -> &[u32] {
        &self.items[..self.len as usize]
    }

    fn contains(&self, id: u32) -> bool {
        self.as_slice().binary_search(&id).is_ok()
    }

    fn insert(&mut self, id: u32) {
        if let Err(pos) = self.as_slice().binary_search(&id)
            && (self.len as usize) < MAX_SET
        {
            let len = self.len as usize;
            self.items.copy_within(pos..len, pos + 1);
            self.items[pos] = id;
            self.len += 1;
        }
    }

    /// The leaves of `v`'s tree of `bin` (`and` or `or`), at most 8 deep.
    fn leaves(insts: &[Inst], v: V, bin: Bin) -> Self {
        let mut out = Self::EMPTY;
        let mut stack = [(v, 8u8); 16];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let (cur, depth) = stack[sp];
            let V::Inst(id) = cur else { continue };
            match insts[id as usize].op {
                Op::Bin(b, x, y) if b == bin && depth > 0 && sp + 2 <= stack.len() => {
                    stack[sp] = (y, depth - 1);
                    stack[sp + 1] = (x, depth - 1);
                    sp += 2;
                }
                _ => out.insert(id),
            }
        }
        out
    }

    fn intersect(self, other: Self) -> Self {
        let mut out = Self::EMPTY;
        for &id in self.as_slice() {
            if other.contains(id) {
                out.items[out.len as usize] = id;
                out.len += 1;
            }
        }
        out
    }

    fn union(mut self, other: Self) -> Self {
        for &id in other.as_slice() {
            self.insert(id);
        }
        self
    }

    /// The facts defined in a block that strictly dominates `b`.
    fn filter_dom(self, def_block: &[usize], idom: &[usize], b: usize) -> Self {
        let mut out = Self::EMPTY;
        for &id in self.as_slice() {
            let gb = def_block[id as usize];
            if gb != usize::MAX && gb != b && Module::dominates(idom, gb, b) {
                out.items[out.len as usize] = id;
                out.len += 1;
            }
        }
        out
    }
}

/// What is known where a value is read (`Option::None` in the demand
/// table: not read at all).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Facts {
    t: Set,
    f: Set,
}

impl Facts {
    const NONE: Self = Self {
        t: Set::EMPTY,
        f: Set::EMPTY,
    };

    fn known(&self) -> bool {
        self.t.len > 0 || self.f.len > 0
    }

    fn filter_dom(self, def_block: &[usize], idom: &[usize], b: usize) -> Self {
        Self {
            t: self.t.filter_dom(def_block, idom, b),
            f: self.f.filter_dom(def_block, idom, b),
        }
    }
}

fn join(a: Option<Facts>, b: Facts) -> Facts {
    match a {
        None => b,
        Some(a) => Facts {
            t: a.t.intersect(b.t),
            f: a.f.intersect(b.f),
        },
    }
}

/// `v` is true: it is a known-true value, all of its `and` leaves are, or one
/// of its `or` leaves is.
fn implied_true(insts: &[Inst], v: V, s: &Set, depth: u8) -> bool {
    let V::Inst(id) = v else { return false };
    if s.contains(id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match insts[id as usize].op {
        Op::Bin(Bin::And, a, b) => {
            implied_true(insts, a, s, depth - 1) && implied_true(insts, b, s, depth - 1)
        }
        Op::Bin(Bin::Or, a, b) => {
            implied_true(insts, a, s, depth - 1) || implied_true(insts, b, s, depth - 1)
        }
        _ => false,
    }
}

fn is_true_i1(m: &Module, x: V) -> bool {
    match x {
        V::Const(c) => matches!(
            m.consts.get(c as usize),
            Some((t, Const::Int(k))) if matches!(m.types[t.0 as usize], TypeDef::Int(1)) && (*k & 1) != 0
        ),
        _ => false,
    }
}

/// `v` is false: one of its `and` leaves is a known-false value, all of its
/// `or` leaves are, or it is `xor(x, true)` with `x` known true.
fn implied_false(m: &Module, v: V, d: &Facts, depth: u8) -> bool {
    let V::Inst(id) = v else { return false };
    if d.f.contains(id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let inst = &m.insts[id as usize];
    match inst.op {
        Op::Bin(Bin::And, a, b) => {
            implied_false(m, a, d, depth - 1) || implied_false(m, b, d, depth - 1)
        }
        Op::Bin(Bin::Or, a, b) => {
            implied_false(m, a, d, depth - 1) && implied_false(m, b, d, depth - 1)
        }
        Op::Bin(Bin::Xor, a, b) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            (is_true_i1(m, b) && implied_true(&m.insts, a, &d.t, depth - 1))
                || (is_true_i1(m, a) && implied_true(&m.insts, b, &d.t, depth - 1))
        }
        _ => false,
    }
}

fn implied_cond(m: &Module, c: V, d: &Facts) -> Option<bool> {
    if !d.known() {
        return None;
    }
    if implied_true(&m.insts, c, &d.t, 8) {
        Some(true)
    } else if implied_false(m, c, d, 8) {
        Some(false)
    } else {
        None
    }
}

/// `c` itself first (a set that is full keeps it), then its leaves.
fn atoms(insts: &[Inst], c: V, bin: Bin) -> Set {
    let mut s = Set::EMPTY;
    if let V::Inst(id) = c {
        s.insert(id);
    }
    s.union(Set::leaves(insts, c, bin))
}

fn arm_true(insts: &[Inst], d: Facts, c: V) -> Facts {
    Facts {
        t: d.t.union(atoms(insts, c, Bin::And)),
        f: d.f,
    }
}

fn arm_false(insts: &[Inst], d: Facts, c: V) -> Facts {
    Facts {
        t: d.t,
        f: d.f.union(atoms(insts, c, Bin::Or)),
    }
}

fn is_i1_and(m: &Module, i: u32) -> Option<(V, V)> {
    let inst = &m.insts[i as usize];
    match inst.op {
        Op::Bin(Bin::And, a, b) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            Some((a, b))
        }
        _ => None,
    }
}

/// A `dx.op` call (name without its `dx.op.` prefix) that reads nothing but
/// its own lane's arguments, cannot trap and may run in lanes that do not
/// need it. Derivatives (`unary` 83..=86: DerivCoarseX/Y, DerivFineX/Y) are
/// declared `ReadNone` but read the quad's other lanes: never.
fn is_speculatable_pure_call(m: &Module, name: &str, args: &[V]) -> bool {
    let base = name.split('.').next().unwrap_or(name);
    if base == "unary" {
        return args
            .first()
            .and_then(|&op| m.int_k(op))
            .is_some_and(|(_, code)| !matches!(code, 83..=86));
    }
    matches!(
        base,
        "unaryBits"
            | "binary"
            | "binaryWithTwoOuts"
            | "tertiary"
            | "quaternary"
            | "isSpecialFloat"
            | "legacyF16ToF32"
            | "legacyF32ToF16"
            | "bitcastI16toF16"
            | "bitcastF16toI16"
            | "makeDouble"
            | "splitDouble"
            | "dot2AddHalf"
            | "dot2"
            | "dot3"
            | "dot4"
    )
}

/// Whether instruction `i`'s operands are read exactly where `i`'s result
/// is, lane by lane.
fn can_propagate(m: &Module, funcs: &[Func], effects: &[Effect], i: u32) -> bool {
    let inst = &m.insts[i as usize];
    match &inst.op {
        Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, _)
            if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_)) =>
        {
            false
        }
        Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Extract(..) | Op::Select(..) => true,
        Op::Call(f, args) => {
            if effects.get(*f as usize) != Some(&Effect::Pure) {
                return false;
            }
            let name = funcs[*f as usize].name.as_str();
            let Some(name) = name.strip_prefix("dx.op.") else {
                return false;
            };
            is_speculatable_pure_call(m, name, args)
        }
        _ => false,
    }
}

impl Module {
    /// Monotone guarded-demand simplification over `select` chains and `and`
    /// guards: an operand that is a `select` whose condition every lane that
    /// reads the operand knows is replaced by the arm it picks, and a known
    /// `i1` by its constant.
    pub(super) fn simplify_guarded_uses(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut demand: Vec<Option<Facts>> = vec![None; self.insts.len()];
        let mut in_work = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let push = |demand: &mut [Option<Facts>],
                    in_work: &mut [bool],
                    work: &mut Vec<u32>,
                    v: V,
                    d: Facts| {
            if let V::Inst(idx) = v {
                let u = idx as usize;
                if u < def_block.len() && def_block[u] != usize::MAX {
                    let merged = join(demand[u], d);
                    if Some(merged) != demand[u] {
                        demand[u] = Some(merged);
                        if !in_work[u] {
                            in_work[u] = true;
                            work.push(idx);
                        }
                    }
                }
            }
        };

        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if self.has_effect(&effects, i) {
                    push(&mut demand, &mut in_work, &mut work, V::Inst(i), Facts::NONE);
                }
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                push(&mut demand, &mut in_work, &mut work, c, Facts::NONE);
            }
        }

        while let Some(i) = work.pop() {
            in_work[i as usize] = false;
            let Some(d) = demand[i as usize] else { continue };
            if let Some((a, b)) = is_i1_and(self, i) {
                let (first, second) = if a <= b { (a, b) } else { (b, a) };
                push(&mut demand, &mut in_work, &mut work, first, d);
                let sd = arm_true(&self.insts, d, first);
                push(&mut demand, &mut in_work, &mut work, second, sd);
                continue;
            }
            match &self.insts[i as usize].op {
                &Op::Select(c, t, f) => {
                    if let Some(want) = implied_cond(self, c, &d) {
                        push(&mut demand, &mut in_work, &mut work, c, Facts::NONE);
                        push(&mut demand, &mut in_work, &mut work, if want { t } else { f }, d);
                    } else {
                        push(&mut demand, &mut in_work, &mut work, c, d);
                        let td = arm_true(&self.insts, d, c);
                        let fd = arm_false(&self.insts, d, c);
                        push(&mut demand, &mut in_work, &mut work, t, td);
                        push(&mut demand, &mut in_work, &mut work, f, fd);
                    }
                }
                Op::Phi(inc) => {
                    let pb = def_block[i as usize];
                    let prop = d.filter_dom(&def_block, &tree.idom, pb);
                    for &(v, _) in inc {
                        push(&mut demand, &mut in_work, &mut work, v, prop);
                    }
                }
                op => {
                    let prop = if can_propagate(self, &self.funcs, &effects, i) {
                        d
                    } else {
                        Facts::NONE
                    };
                    for_each_operand(op, |v| {
                        push(&mut demand, &mut in_work, &mut work, v, prop);
                    });
                }
            }
        }

        let (true_k, false_k) = (self.bool(true), self.bool(false));
        let subst = |m: &Module, mut v: V, d: &Facts| -> V {
            if !d.known() {
                return v;
            }
            while let V::Inst(s) = v
                && let Op::Select(c, t, f) = m.insts[s as usize].op
                && let Some(want) = implied_cond(m, c, d)
            {
                v = if want { t } else { f };
            }
            match implied_cond(m, v, d) {
                Some(true) => true_k,
                Some(false) => false_k,
                None => v,
            }
        };
        let mut changed = false;

        // Phis first, then bodies in reverse dominator order and reverse
        // instruction order: every consumer reads a select's operands before
        // that select is rewritten.
        for &b in &tree.order {
            for n in 0..self.blocks[b].phis.len() {
                let p = self.blocks[b].phis[n];
                let Some(d) = demand[p as usize] else { continue };
                let pd = d.filter_dom(&def_block, &tree.idom, b);
                if !pd.known() {
                    continue;
                }
                let Op::Phi(ref inc) = self.insts[p as usize].op else {
                    continue;
                };
                let mut updated: Option<Vec<(V, usize)>> = None;
                for (idx, &(v, _)) in inc.iter().enumerate() {
                    let nv = subst(self, v, &pd);
                    if nv != v {
                        updated.get_or_insert_with(|| inc.clone())[idx].0 = nv;
                    }
                }
                if let Some(buf) = updated {
                    self.insts[p as usize].op = Op::Phi(buf);
                    changed = true;
                }
            }
        }

        for &b in tree.order.iter().rev() {
            for n in (0..self.blocks[b].body.len()).rev() {
                let i = self.blocks[b].body[n];
                let Some(d) = demand[i as usize] else { continue };
                if let Some((a, b2)) = is_i1_and(self, i) {
                    let (a_first, first, second) =
                        if a <= b2 { (true, a, b2) } else { (false, b2, a) };
                    let sd = arm_true(&self.insts, d, first);
                    let nfirst = subst(self, first, &d);
                    let nsecond = subst(self, second, &sd);
                    let (na, nb) = if a_first {
                        (nfirst, nsecond)
                    } else {
                        (nsecond, nfirst)
                    };
                    if (na, nb) != (a, b2) {
                        self.insts[i as usize].op = Op::Bin(Bin::And, na, nb);
                        changed = true;
                    }
                    continue;
                }
                match self.insts[i as usize].op {
                    Op::Select(c, t, f) => {
                        if implied_cond(self, c, &d).is_some() {
                            // Every live consumer unwraps `i` directly.
                            continue;
                        }
                        let td = arm_true(&self.insts, d, c);
                        let fd = arm_false(&self.insts, d, c);
                        let nc = subst(self, c, &d);
                        let nt = subst(self, t, &td);
                        let nf = subst(self, f, &fd);
                        if (nc, nt, nf) != (c, t, f) {
                            self.insts[i as usize].op = Op::Select(nc, nt, nf);
                            changed = true;
                        }
                    }
                    _ => {
                        if !d.known() || !can_propagate(self, &self.funcs, &effects, i) {
                            continue;
                        }
                        let mut op = self.insts[i as usize].op.clone();
                        let mut inst_changed = false;
                        map_operands(&mut op, |v| {
                            let nv = subst(self, v, &d);
                            inst_changed |= nv != v;
                            nv
                        });
                        if inst_changed {
                            self.insts[i as usize].op = op;
                            changed = true;
                        }
                    }
                }
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Bin, Cast, Module, Op, Term, Ty, V, pred};
    use super::super::{DEAD, FOLD};

    fn module() -> Module {
        let mut m = Module::default();
        let void = m.void();
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        m.function("main", fty, None, true);
        m
    }

    fn dx(m: &mut Module, b: usize, name: &str, attr: Attr, ret: Ty, opcode: u32, args: &[V]) -> V {
        let i32t = m.int(32);
        let mut params = vec![i32t];
        params.extend(args.iter().map(|&a| m.type_of(a)));
        let fty = m.func_ty(ret, params);
        let f = m.function(name, fty, Some(attr), false);
        let mut all = vec![m.i32(opcode)];
        all.extend_from_slice(args);
        m.call(b, f, all)
    }

    /// Two loads of a group-shared word: values the pass cannot see through.
    fn inputs(m: &mut Module, b: usize) -> (V, V, V) {
        let i32t = m.int(32);
        let ptr = m.global("v", i32t, 3);
        let x = m.load(b, ptr);
        let y = m.load(b, ptr);
        (ptr, x, y)
    }

    fn op(m: &Module, v: V) -> Op {
        let V::Inst(i) = v else { panic!("not an instruction") };
        m.insts[i as usize].op.clone()
    }

    fn run(m: &mut Module) -> bool {
        m.simplify_guarded_uses()
    }

    #[test]
    fn nested_select_on_the_same_condition_takes_its_true_arm() {
        let mut m = module();
        let b = m.new_block();
        let (ptr, x, y) = inputs(&mut m, b);
        let zero = m.i32(0);
        let c = m.cmp(b, pred::NE, x, zero);
        let inner = m.select(b, c, x, y);
        let outer = m.select(b, c, inner, zero);
        m.store(b, ptr, outer);
        m.terminate(b, Term::Ret);
        assert!(run(&mut m));
        assert!(matches!(op(&m, outer), Op::Select(cc, t, f) if cc == c && t == x && f == zero));
        // A second run has nothing left to do.
        assert!(!run(&mut m));
    }

    #[test]
    fn and_leaves_resolve_selects_under_the_conjunction() {
        let mut m = module();
        let b = m.new_block();
        let (ptr, x, y) = inputs(&mut m, b);
        let zero = m.i32(0);
        let one = m.i32(1);
        let a = m.cmp(b, pred::NE, x, zero);
        let c = m.cmp(b, pred::NE, y, one);
        let both = m.bin(b, Bin::And, a, c);
        let on_a = m.select(b, a, x, one);
        let on_c = m.select(b, c, y, zero);
        let sum = m.bin(b, Bin::Add, on_a, on_c);
        let outer = m.select(b, both, sum, zero);
        m.store(b, ptr, outer);
        m.terminate(b, Term::Ret);
        assert!(run(&mut m));
        assert!(matches!(op(&m, sum), Op::Bin(Bin::Add, l, r) if l == x && r == y));
    }

    #[test]
    fn false_arm_learns_or_leaves_and_negations() {
        let mut m = module();
        let b = m.new_block();
        let (ptr, x, y) = inputs(&mut m, b);
        let zero = m.i32(0);
        let one = m.i32(1);
        let yes = m.bool(true);
        let a = m.cmp(b, pred::EQ, x, zero);
        let c = m.cmp(b, pred::EQ, y, zero);
        let either = m.bin(b, Bin::Or, a, c);
        // On the false arm of `either`, `a` is false.
        let on_a = m.select(b, a, one, y);
        let outer = m.select(b, either, zero, on_a);
        m.store(b, ptr, outer);
        // Under `c`, `not c` is false.
        let not_c = m.bin(b, Bin::Xor, c, yes);
        let on_not_c = m.select(b, not_c, one, x);
        let guarded = m.select(b, c, on_not_c, zero);
        m.store(b, ptr, guarded);
        m.terminate(b, Term::Ret);
        assert!(run(&mut m));
        assert!(matches!(op(&m, outer), Op::Select(cc, t, f) if cc == either && t == zero && f == y));
        assert!(matches!(op(&m, guarded), Op::Select(cc, t, f) if cc == c && t == x && f == zero));
    }

    #[test]
    fn unguarded_reads_keep_the_select() {
        let mut m = module();
        let b = m.new_block();
        let (ptr, x, y) = inputs(&mut m, b);
        let zero = m.i32(0);
        let c = m.cmp(b, pred::NE, x, zero);
        let inner = m.select(b, c, x, y);
        let outer = m.select(b, c, inner, zero);
        m.store(b, ptr, outer);
        // Also read without the guard: the join of both demands knows nothing.
        let sum = m.bin(b, Bin::Add, inner, zero);
        m.store(b, ptr, sum);
        m.terminate(b, Term::Ret);
        run(&mut m);
        assert!(matches!(op(&m, sum), Op::Bin(Bin::Add, l, _) if l == inner));
        // The guarded read still resolves through its own demand.
        assert!(matches!(op(&m, outer), Op::Select(_, t, _) if t == x));
    }

    #[test]
    fn same_select_reached_on_both_polarities_stays() {
        let mut m = module();
        let b = m.new_block();
        let (ptr, x, y) = inputs(&mut m, b);
        let zero = m.i32(0);
        let c = m.cmp(b, pred::NE, x, zero);
        let inner = m.select(b, c, x, y);
        // Read on the true arm of one select and the false arm of another.
        let t_side = m.select(b, c, inner, zero);
        let f_side = m.select(b, c, zero, inner);
        m.store(b, ptr, t_side);
        m.store(b, ptr, f_side);
        m.terminate(b, Term::Ret);
        assert!(run(&mut m));
        assert!(matches!(op(&m, t_side), Op::Select(_, t, _) if t == x));
        assert!(matches!(op(&m, f_side), Op::Select(_, _, f) if f == y));
        assert!(matches!(op(&m, inner), Op::Select(cc, t, f) if cc == c && t == x && f == y));
    }

    #[test]
    fn phi_takes_facts_dominating_its_block() {
        // entry: c = x != 0; sel = select(c, x, y); br c, left, right
        // join: p = phi [sel, left], [sel, right]; store select(c, p, 0)
        let mut m = module();
        let i32t = m.int(32);
        let entry = m.new_block();
        let left = m.new_block();
        let right = m.new_block();
        let join = m.new_block();
        let (ptr, x, y) = inputs(&mut m, entry);
        let zero = m.i32(0);
        let c = m.cmp(entry, pred::NE, x, zero);
        let sel = m.select(entry, c, x, y);
        m.terminate(entry, Term::CondBr(c, left, right));
        m.terminate(left, Term::Br(join));
        m.terminate(right, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(sel, left), (sel, right)]);
        let outer = m.select(join, c, p, zero);
        m.store(join, ptr, outer);
        m.terminate(join, Term::Ret);
        assert!(run(&mut m));
        let Op::Phi(inc) = op(&m, p) else { panic!() };
        assert!(inc.iter().all(|&(v, _)| v == x));
    }

    #[test]
    fn phi_drops_facts_defined_in_its_own_block() {
        // header: p = phi [y, entry], [s, header]; c = load != 0
        //   s = select(c, x, y); store select(c, p, 0)
        // `c` on the back edge is this iteration's; the next read of `p` is
        // guarded by the next iteration's `c`: `s` must stay.
        let mut m = module();
        let i32t = m.int(32);
        let entry = m.new_block();
        let header = m.new_block();
        let exit = m.new_block();
        let (ptr, x, y) = inputs(&mut m, entry);
        let zero = m.i32(0);
        let one = m.i32(1);
        let eight = m.i32(8);
        m.terminate(entry, Term::Br(header));
        let p = m.phi(header, i32t);
        let i = m.phi(header, i32t);
        let fresh = m.load(header, ptr);
        let c = m.cmp(header, pred::NE, fresh, zero);
        let s = m.select(header, c, x, y);
        let out = m.select(header, c, p, zero);
        m.store(header, ptr, out);
        let i_next = m.bin(header, Bin::Add, i, one);
        let more = m.cmp(header, pred::IULT, i_next, eight);
        m.terminate(header, Term::CondBr(more, header, exit));
        m.terminate(exit, Term::Ret);
        m.set_phi(p, vec![(y, entry), (s, header)]);
        m.set_phi(i, vec![(zero, entry), (i_next, header)]);
        run(&mut m);
        let Op::Phi(inc) = op(&m, p) else { panic!() };
        assert_eq!(inc[1].0, s);
    }

    #[test]
    fn loop_phi_converges_with_invariant_fact() {
        // entry: c = x != 0; br header
        // header: p = phi [y, entry], [next, header]; i = phi [0, entry], [i+1, header]
        //   s = select(c, p, x); next = s + 1; store select(c, next, 0)
        //   br (i + 1 < 8), header, exit
        let mut m = module();
        let i32t = m.int(32);
        let entry = m.new_block();
        let header = m.new_block();
        let exit = m.new_block();
        let (ptr, x, y) = inputs(&mut m, entry);
        let zero = m.i32(0);
        let one = m.i32(1);
        let eight = m.i32(8);
        let c = m.cmp(entry, pred::NE, x, zero);
        m.terminate(entry, Term::Br(header));
        let p = m.phi(header, i32t);
        let i = m.phi(header, i32t);
        let s = m.select(header, c, p, x);
        let next = m.bin(header, Bin::Add, s, one);
        let out = m.select(header, c, next, zero);
        m.store(header, ptr, out);
        let i_next = m.bin(header, Bin::Add, i, one);
        let more = m.cmp(header, pred::IULT, i_next, eight);
        m.terminate(header, Term::CondBr(more, header, exit));
        m.terminate(exit, Term::Ret);
        m.set_phi(p, vec![(y, entry), (next, header)]);
        m.set_phi(i, vec![(zero, entry), (i_next, header)]);
        assert!(run(&mut m));
        // `next` is read under `c` (loop-invariant) and by the back edge,
        // whose phi is read only by `s`'s true arm: the facts agree.
        assert!(matches!(op(&m, next), Op::Bin(Bin::Add, l, _) if l == p));
    }

    #[test]
    fn loop_branch_read_blocks_facts() {
        let mut m = module();
        let i32t = m.int(32);
        let entry = m.new_block();
        let header = m.new_block();
        let exit = m.new_block();
        let (ptr, x, y) = inputs(&mut m, entry);
        let zero = m.i32(0);
        let one = m.i32(1);
        let eight = m.i32(8);
        let c = m.cmp(entry, pred::NE, x, zero);
        m.terminate(entry, Term::Br(header));
        let p = m.phi(header, i32t);
        let s = m.select(header, c, p, x);
        let next = m.bin(header, Bin::Add, s, one);
        let out = m.select(header, c, next, zero);
        m.store(header, ptr, out);
        // The loop's own branch reads `next` in every lane.
        let more = m.cmp(header, pred::IULT, next, eight);
        m.terminate(header, Term::CondBr(more, header, exit));
        m.terminate(exit, Term::Ret);
        m.set_phi(p, vec![(y, entry), (next, header)]);
        run(&mut m);
        assert!(matches!(op(&m, next), Op::Bin(Bin::Add, l, _) if l == s));
        assert!(matches!(op(&m, s), Op::Select(cc, ..) if cc == c));
    }

    #[test]
    fn derivatives_and_loads_block_facts() {
        let mut m = module();
        let b = m.new_block();
        let (ptr, x, y) = inputs(&mut m, b);
        let f32t = m.float();
        let i32t = m.int(32);
        let zero = m.i32(0);
        let one = m.i32(1);
        let guard = m.cmp(b, pred::NE, x, zero);
        let inner = m.select(b, guard, x, y);
        let sum = m.bin(b, Bin::Add, inner, one);
        let float = m.cast(b, Cast::Bitcast, sum, f32t);
        let deriv = dx(&mut m, b, "dx.op.unary.f32", Attr::ReadNone, f32t, 83, &[float]);
        let bits = m.cast(b, Cast::Bitcast, deriv, i32t);
        let result = m.select(b, guard, bits, x);
        m.store(b, ptr, result);
        m.terminate(b, Term::Ret);
        run(&mut m);
        assert!(
            matches!(op(&m, sum), Op::Bin(Bin::Add, v, _) if v == inner),
            "a derivative reads its quad's other lanes"
        );
    }

    #[test]
    fn pure_unary_passes_facts() {
        let mut m = module();
        let b = m.new_block();
        let (ptr, x, y) = inputs(&mut m, b);
        let f32t = m.float();
        let i32t = m.int(32);
        let zero = m.i32(0);
        let guard = m.cmp(b, pred::NE, x, zero);
        let inner = m.select(b, guard, x, y);
        let float = m.cast(b, Cast::Bitcast, inner, f32t);
        // `Saturate` (7): per lane.
        let sat = dx(&mut m, b, "dx.op.unary.f32", Attr::ReadNone, f32t, 7, &[float]);
        let bits = m.cast(b, Cast::Bitcast, sat, i32t);
        let result = m.select(b, guard, bits, x);
        m.store(b, ptr, result);
        m.terminate(b, Term::Ret);
        assert!(run(&mut m));
        assert!(matches!(op(&m, float), Op::Cast(Cast::Bitcast, v) if v == x));
    }

    #[test]
    fn integer_division_does_not_speculate() {
        let mut m = module();
        let b = m.new_block();
        let (ptr, x, y) = inputs(&mut m, b);
        let zero = m.i32(0);
        let one = m.i32(1);
        let guard = m.cmp(b, pred::NE, y, zero);
        let divisor = m.select(b, guard, y, one);
        let q = m.bin(b, Bin::UDiv, x, divisor);
        let result = m.select(b, guard, q, zero);
        m.store(b, ptr, result);
        m.terminate(b, Term::Ret);
        run(&mut m);
        assert!(matches!(op(&m, q), Op::Bin(Bin::UDiv, _, d) if d == divisor));
    }

    #[test]
    fn and_guard_second_operand_learns_the_first() {
        let mut m = module();
        let b = m.new_block();
        let t = m.new_block();
        let f = m.new_block();
        let (ptr, x, y) = inputs(&mut m, b);
        let zero = m.i32(0);
        let a = m.cmp(b, pred::NE, x, zero);
        let other = m.cmp(b, pred::NE, y, zero);
        // `a & (a ? other : false)`: under `a`, the select is `other`.
        let no = m.bool(false);
        let inner = m.select(b, a, other, no);
        let both = m.bin(b, Bin::And, a, inner);
        m.terminate(b, Term::CondBr(both, t, f));
        m.store(t, ptr, x);
        m.terminate(t, Term::Ret);
        m.terminate(f, Term::Ret);
        assert!(run(&mut m));
        assert!(matches!(op(&m, both), Op::Bin(Bin::And, l, r) if l == a && r == other));
    }

    #[test]
    fn switch_off_keeps_the_module() {
        let build = || {
            let mut m = module();
            let b = m.new_block();
            let (ptr, x, y) = inputs(&mut m, b);
            let zero = m.i32(0);
            let c = m.cmp(b, pred::NE, x, zero);
            let inner = m.select(b, c, x, y);
            let outer = m.select(b, c, inner, zero);
            m.store(b, ptr, outer);
            m.terminate(b, Term::Ret);
            (m, outer, x, inner)
        };
        for on in [true, false] {
            super::FORCE.with(|f| f.set(Some(on)));
            let (mut m, outer, x, inner) = build();
            m.optimise(FOLD | DEAD);
            let Op::Select(_, t, _) = op(&m, outer) else {
                // Other folds may have rewritten the outer select away.
                continue;
            };
            if on {
                assert_eq!(t, x);
            } else {
                assert!(t == inner || t == x);
            }
        }
        super::FORCE.with(|f| f.set(None));
    }
}
