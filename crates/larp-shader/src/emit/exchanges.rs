// SPDX-License-Identifier: GPL-3.0-or-later
// Exchanges gathered into one group barrier: ported from larp-more-better v0.6.3
// (`crates/larp-shader/src/emit/exchanges.rs`, GPL-3.0-or-later), adapted to this tree's
// two-bank ping-pong exchanges (`LARP_PINGPONG_EXCHANGE`, `bitcode::Module::ping_pong_exchanges`).

//! The exchanges of a console wave64 program run as two host waves of 32 made together
//! (`LARP_EXCHANGE_GATHER`, on unless `0`, `off` or `false`). A child module of `lower`.
//!
//! An exchange: each half stores its values to its dwords of a bank, the group meets, and both
//! load the two halves' dwords. Here the banks alternate (`ping_pong_exchanges`): every
//! exchange flips the bank at its bank add (`Lower::exchange_bank_base`), following the CFG
//! with a join per block, so two exchanges one after the other on any way through the program
//! use different banks and the meeting of the one between them keeps the third from writing
//! what the first still reads. That is the cross-block free-bank liveness larp-more-better
//! follows while lowering (`xpending`, carried from IR block to IR block, with a meeting
//! before a loop's back edge where a bank is pending): the ping-pong pass derives it from the
//! CFG after lowering, so the trailing meeting of every exchange (and of every gathered one)
//! goes, at block ends and back edges as anywhere. A program whose entry block is a loop
//! header keeps every trailing meeting (the pass leaves it as it was): still exact.
//!
//! Exchanges gathered: in the straight code of an IR block every lane runs, a first-lane read
//! or a whole-wave section's reduction over every lane stores this host wave's part to an open
//! exchange at once, and the group meets and both halves load only where a value it gives is
//! first read (an instruction reads it, or a lane guard or the block's branch is told by it),
//! where its bank has no room left (a bank holds [`width`] values, at most [`WIDTH_MOST`]), or
//! at the end of the block. An exchange made where one is open is gathered into it when it
//! has room (a wave-wide branch's at the block's end, a lane mask's SCC, a prefix's total), and
//! makes the open one first otherwise. The reductions of the later sections of a block over
//! the same lanes, whose inputs are lowered already, are taken with the first section's. Each
//! host wave's part (a DXIL wave operation over its lanes) is the same wherever it is taken in
//! the straight code of a block every lane runs: the same values (SSA), the same lanes
//! running. A group barrier met after the stores (the program's own, an LDS meeting, another
//! exchange's) serves as the gathered exchange's meeting.
//!
//! Only with ping-pong banks (opt-in since VODKA v0.8.0 #2835, `LARP_PINGPONG_EXCHANGE=1`):
//! without them (unset or `0`, LDS too full, host
//! waves on their own) every exchange keeps its own two meetings, as before.

#![allow(clippy::wildcard_imports)]

use super::*;
use crate::emit::wave::{Op, Shape};

/// The most values one gathered exchange gives ([`width`]).
pub(super) const WIDTH_MOST: u32 = 16;

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`gather_on`] as `Some(on)` says, whatever the environment.
    pub(super) static TEST_GATHER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// What the last lowering on this thread gathered ([`Stats`]).
    pub(super) static STATS: std::cell::RefCell<Stats> = std::cell::RefCell::new(Stats::default());
}

/// What one lowering attempt gathered, for tests.
#[cfg(test)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Stats {
    /// Gathered exchanges made.
    pub(super) flushes: u32,
    /// The values they gave (each two dwords).
    pub(super) values: u32,
    /// Of `flushes`, those that met on their own (no group barrier since their stores).
    pub(super) own_meetings: u32,
    /// Exchanges made where one was open, gathered into it.
    pub(super) folded: u32,
    /// Gathered exchanges made after their block's exit ([`Lower::flush_late`]).
    pub(super) late: u32,
    /// First-lane reads and section values given by a gathered exchange.
    pub(super) deferred_firsts: u32,
    pub(super) deferred_sections: u32,
    /// Group barriers emitted, and those the ping-pong and coalescing passes then take out,
    /// so `barriers - dropped` is what the program waits at.
    pub(super) barriers: u32,
    pub(super) dropped: u32,
    /// Lane reads of values the same in every lane of the console wave, given as each lane's
    /// own copy with no meeting ([`Lower::exchange_ir_uniform`]).
    pub(super) uniform_reads: u32,
    /// Lane reads served from LDS snapshots (`lower::with_snapshot_lane_reads`).
    pub(super) snapshot_reads: u32,
    /// Wave reductions taken through LDS behind a loop each lane leaves on its own
    /// ([`Lower::lds_reduction`]), and loop limits taken at a loop's own exit test
    /// (`lower::guard_exits`).
    pub(super) lds_scans: u32,
    pub(super) guard_exits: u32,
}

#[cfg(test)]
pub(super) fn stat(f: impl FnOnce(&mut Stats)) {
    STATS.with(|s| f(&mut s.borrow_mut()));
}

#[cfg(test)]
pub(super) fn reset_stats() {
    STATS.with(|s| *s.borrow_mut() = Stats::default());
}

#[cfg(test)]
pub(super) fn stats() -> Stats {
    STATS.with(|s| s.borrow().clone())
}

/// `LARP_EXCHANGE_GATHER`: on unless `0`, `off` or `false`.
pub(super) fn gather_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_GATHER.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_switch_on("LARP_EXCHANGE_GATHER"))
}

/// The values a bank holds for a program whose console waves gather exchanges: enough for
/// the exchanges one IR block every lane runs may make together (two per whole-wave section,
/// two per first-lane read: an upper bound), a power of two from 2 to [`WIDTH_MOST`].
pub(super) fn width(p: &Program, all: &[bool]) -> u32 {
    let mut most = 0;
    for (b, block) in p.blocks.iter().enumerate() {
        if !all.get(b).copied().unwrap_or(false) {
            continue;
        }
        let firsts = block
            .insts
            .iter()
            .filter(|i| i.name() == "v_readfirstlane_b32")
            .count();
        let sections = if block.insts.iter().any(|i| {
            i.name().starts_with("s_or_saveexec") || i.name().starts_with("s_nand_saveexec")
        }) {
            crate::emit::wave::sections(p, b).len()
        } else {
            0
        };
        most = most.max(2 * (firsts + sections));
    }
    clamp_width(most as u32)
}

/// The most `v_readlane_b32` one IR block of `p` holds (what lane reads gathered by block
/// take, `Lower::lane_reads`).
pub(super) fn most_lane_reads(p: &Program) -> u32 {
    p.blocks
        .iter()
        .map(|blk| {
            blk.insts
                .iter()
                .filter(|i| i.name() == "v_readlane_b32")
                .count()
        })
        .max()
        .unwrap_or(0) as u32
}

/// [`width`] of `most` values: a power of two from 2 to [`WIDTH_MOST`].
pub(super) fn clamp_width(most: u32) -> u32 {
    most.clamp(2, WIDTH_MOST).next_power_of_two()
}

/// The exchanges made ahead ([`Lower::xs`]).
#[derive(Default)]
pub(super) struct Gather {
    /// The values a gathered exchange holds (its bank's pairs of dwords).
    pub(super) width: u32,
    /// The exchange being gathered ([`Lower::defer`]).
    open: Option<Open>,
    /// The values its loads will give.
    waiting: HashSet<Value>,
    /// Section values taken ahead with an earlier section's ([`Lower::batch_sections`]).
    taken: HashSet<Value>,
}

/// An exchange whose values are stored and whose loads wait until a value is needed
/// ([`Lower::defer`]).
struct Open {
    /// Its first dword in this console wave's bank (a bank add `ping_pong_exchanges` flips).
    base: V,
    /// The values stored.
    used: u32,
    /// A group barrier has been passed since the stores.
    synced: bool,
    waits: Vec<Wait>,
}

/// What an [`Open`] exchange gives, from value `k` on.
enum Wait {
    /// A first-lane read writing `w`: (has a lane, value) a half, or the value alone.
    First { w: Value, k: u32, only_lo: bool },
    /// A wave reduction of (`op`, source, mask, identity) that section values `outs` are.
    Reduction {
        key: (Op, Value, Value, u32),
        k: u32,
        outs: Vec<Value>,
    },
    /// A 64-bit float sum of (`lo`, `hi`, `mask`): section values of its low or high word.
    F64 {
        key: (Value, Value, Value),
        k: u32,
        outs: Vec<(Value, bool)>,
    },
}

impl Gather {
    pub(super) fn new(width: u32) -> Self {
        Gather {
            width,
            ..Default::default()
        }
    }

    /// Whether an exchange is open.
    pub(super) fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// Whether `n` more values fit in the open exchange.
    fn room(&self, n: usize) -> bool {
        self.open
            .as_ref()
            .is_some_and(|o| o.used as usize + n <= self.width as usize)
    }

    /// Whether the instruction `inst` reads a value an open exchange will give.
    pub(super) fn waits_for(&self, inst: &Inst) -> bool {
        self.open.is_some() && inst.reads.iter().any(|r| self.waiting.contains(&r.1))
    }

    /// Whether lanes chosen by `when` are told by a value an open exchange will give.
    pub(super) fn waits_for_bool(
        &self,
        bools: &crate::structure::Bools,
        when: Option<Bool>,
    ) -> bool {
        self.open.is_some()
            && when.is_some_and(|w| {
                bools
                    .support(w)
                    .into_iter()
                    .flat_map(Atom::values)
                    .any(|v| self.waiting.contains(&v))
            })
    }

    /// Whether the section `shape` reads a value an open exchange will give (directly, or
    /// through the lanes of its mask).
    fn shape_waits(&self, st: &Structured, shape: Shape) -> bool {
        if self.open.is_none() {
            return false;
        }
        let mask_waits = |m: Value| {
            self.waiting.contains(&m) || self.waits_for_bool(&st.bools, st.masks.get(&m).copied())
        };
        match shape {
            Shape::K(_) => false,
            Shape::Value(v) => self.waiting.contains(&v),
            Shape::Masked(src, mask, _)
            | Shape::Active(_, src, mask, _)
            | Shape::Prefix(_, src, mask, _, _) => self.waiting.contains(&src) || mask_waits(mask),
            Shape::ActiveF64(lo, hi, mask, _) => {
                self.waiting.contains(&lo) || self.waiting.contains(&hi) || mask_waits(mask)
            }
        }
    }
}

impl Lower<'_> {
    /// Whether values can be given by an exchange gathered from here on in IR block `b`
    /// ([`Self::defer`]): two host waves that exchange through ping-pong banks, a block every
    /// lane runs, its straight code (no span open, no value of scalars being evaluated), and no
    /// wave that may be gone and leave (a stripped form's).
    fn ahead(&self, b: usize) -> bool {
        self.xgather
            && self.exchange.as_ref().is_some_and(|e| !e.1)
            && self.exchange_bank_stride.is_some()
            && !self.local
            && self.mask_data == MaskData::Console
            && self.all_lanes(b)
            && self.span.is_none()
            && !self.unguarded
            && self.left.is_empty()
    }

    /// Whether `v` is lowered already, as a dword.
    fn stands(&self, v: Value) -> bool {
        matches!(self.vals.get(&v), Some(Val::I32(_)))
    }

    /// Stores `gives` (this host wave's values) to the open exchange, opening one in this
    /// console wave's bank if there is none or it has no room: the first of their slots there.
    /// The group meets and both halves load them when a value they give is needed
    /// ([`Self::flush`]).
    fn defer(&mut self, gives: &[V]) -> u32 {
        if self.xs.open.is_some() && !self.xs.room(gives.len()) {
            self.flush();
        }
        if self.xs.open.is_none() {
            let c = self.cur;
            let slot = self.exchange.as_ref().map_or(0, |e| e.0);
            let base = self.exchange_bank_base(c, slot);
            self.xs.open = Some(Open {
                base,
                used: 0,
                synced: false,
                waits: Vec::new(),
            });
        }
        let (base, first) = self
            .xs
            .open
            .as_ref()
            .map(|o| (o.base, o.used))
            .expect("opened");
        self.store_halves(base, first, gives);
        if let Some(o) = &mut self.xs.open {
            o.used += gives.len() as u32;
            o.synced = false;
        }
        first
    }

    /// Each half stores `gives` to its dwords of the slots from `first` on of the bank at `base`.
    fn store_halves(&mut self, base: V, first: u32, gives: &[V]) {
        if gives.is_empty() {
            return;
        }
        let c = self.cur;
        let cl = self.console_lane();
        let five = self.s.m.i32(5);
        let half = self.s.m.bin(c, Bin::LShr, cl, five);
        let lds = self.s.lds();
        for (k, &m) in gives.iter().enumerate() {
            let kk = self.s.m.i32(2 * (first + k as u32));
            let at = self.s.m.bin(c, Bin::Add, base, kk);
            let index = self.s.m.bin(c, Bin::Add, at, half);
            let ptr = self.s.m.element(c, lds, index);
            self.s.m.store(c, ptr, m);
        }
    }

    /// A group barrier has been passed where the lowering stands: an open exchange's stores
    /// are behind it.
    pub(super) fn met(&mut self) {
        if let Some(o) = &mut self.xs.open {
            o.synced = true;
        }
    }

    /// The open exchange made: with `extra` stored after its values (an exchange made where it
    /// is open, [`Self::gathered`]), the group meets unless it has since the stores, both
    /// halves load every slot, and the values it gives are made; what `extra` gives back. The
    /// trailing meeting is the ping-pong pass's to take out.
    pub(super) fn flush_with(&mut self, extra: &[V]) -> Vec<(V, V)> {
        self.close_span();
        let Some(open) = self.xs.open.take() else {
            return Vec::new();
        };
        let c = self.cur;
        self.store_halves(open.base, open.used, extra);
        let meets = !open.synced || !extra.is_empty();
        if meets {
            self.group_sync(c);
        }
        let lds = self.s.lds();
        let one = self.s.m.i32(1);
        let mut got = Vec::new();
        for k in 0..open.used + extra.len() as u32 {
            let kk = self.s.m.i32(2 * k);
            let first = self.s.m.bin(c, Bin::Add, open.base, kk);
            let k1 = self.s.m.bin(c, Bin::Add, first, one);
            let p0 = self.s.m.element(c, lds, first);
            let p1 = self.s.m.element(c, lds, k1);
            got.push((self.s.m.load(c, p0), self.s.m.load(c, p1)));
        }
        for wait in open.waits {
            match wait {
                Wait::First { w, k, only_lo } => {
                    let r = if only_lo {
                        got[k as usize].0
                    } else {
                        let ((lo_has, hi_has), (lo, hi)) = (got[k as usize], got[k as usize + 1]);
                        self.first_of_halves((lo_has, hi_has), (lo, hi))
                    };
                    self.vals.insert(w, Val::I32(r));
                }
                Wait::Reduction {
                    key: (op, ..),
                    k,
                    outs,
                } => {
                    let (lo, hi) = got[k as usize];
                    let joined = self.reduction_joins(op, lo, hi);
                    let v = if matches!(op, Op::AddF | Op::MinF | Op::MaxF) {
                        self.as_int(joined)
                    } else {
                        joined
                    };
                    for w in outs {
                        self.vals.insert(w, Val::I32(v));
                    }
                }
                Wait::F64 { k, outs, .. } => {
                    let (lo, hi) = self.f64_joins(got[k as usize], got[k as usize + 1]);
                    for (w, high) in outs {
                        self.vals.insert(w, Val::I32(if high { hi } else { lo }));
                    }
                }
            }
        }
        self.xs.waiting.clear();
        // (the bank is written again only after every thread read it: taken out when ping-ponged)
        let trailing = self.group_sync(c);
        if let V::Inst(id) = trailing {
            self.exchange_trailing_syncs.insert(id);
        }
        #[cfg(test)]
        stat(|s| {
            s.flushes += 1;
            s.values += open.used + extra.len() as u32;
            s.own_meetings += u32::from(meets);
        });
        got.split_off(open.used as usize)
    }

    /// An exchange of `mine` at `at` where one is gathered: made with it if it has room (what
    /// it gives back); else the gathered one is made first, and `None`, as without one.
    pub(super) fn gathered(&mut self, at: usize, mine: &[V]) -> Option<Vec<(V, V)>> {
        if !self.xgather || at != self.cur || self.xs.open.is_none() {
            return None;
        }
        if self.xs.room(mine.len()) {
            #[cfg(test)]
            stat(|s| s.folded += 1);
            return Some(self.flush_with(mine));
        }
        self.flush();
        None
    }

    /// [`Self::flush_with`] with nothing more.
    pub(super) fn flush(&mut self) {
        if self.xs.open.is_some() {
            self.flush_with(&[]);
        }
    }

    /// After the exit of IR block `b`: an exchange still open (left for the exit's own to be
    /// gathered into, which did not come) is made at the end of the block's last DXIL block,
    /// before its branch. No exchange was made since it opened (one would have made it), so
    /// that is where the end of the block would have made it.
    pub(super) fn flush_late(&mut self, b: usize) {
        if self.xs.open.is_none() {
            return;
        }
        let Some(tail) = self.tail[b] else {
            // (no block to make it in: nothing reads what it gives)
            self.xs.open = None;
            self.xs.waiting.clear();
            return;
        };
        #[cfg(test)]
        stat(|s| s.late += 1);
        let (cur, cur_ir) = (self.cur, self.cur_ir);
        self.cur = tail;
        self.cur_ir = b;
        self.flush();
        self.cur = cur;
        self.cur_ir = cur_ir;
    }

    /// The console wave's first lane in EXEC from the halves' (has a lane, value): the lower
    /// half's if it has one, else the upper half's (neither: lane 0, the lower half's value).
    pub(super) fn first_of_halves(&mut self, (lo_has, hi_has): (V, V), (lo, hi): (V, V)) -> V {
        let c = self.cur;
        let z = self.s.m.i32(0);
        let in_lo = self.s.m.cmp(c, pred::NE, lo_has, z);
        let in_hi = self.s.m.cmp(c, pred::NE, hi_has, z);
        let hi = self.s.m.select(c, in_hi, hi, lo);
        self.s.m.select(c, in_lo, lo, hi)
    }

    /// `v_readfirstlane_b32 inst` (this host wave's first lane in EXEC `mine`, whether it has
    /// one `any`, under `guard`) where the two host waves exchange, in a block every lane runs
    /// whose values can be given by a gathered exchange ([`Self::ahead`]): stored to the open
    /// exchange, and the result made when it is needed. Whether so (else it is exchanged at
    /// once).
    pub(super) fn defer_first_read(
        &mut self,
        inst: &Inst,
        mine: V,
        any: V,
        guard: Option<V>,
    ) -> bool {
        let Fields::Valu(v) = &inst.fields else {
            return false;
        };
        let Some(Operand::Scalar { code, .. }) = v.dst else {
            return false;
        };
        let Some(w) = inst.write(Reg::S(code)) else {
            return false;
        };
        // (a pixel program's helper lanes read their own: not here)
        if !self.ahead(self.cur_ir) || self.s.pixel || v.clamp || v.omod != 0 || v.sdwa.is_some() {
            return false;
        }
        // Every lane is in EXEC: the console's first lane is lane 0, which the lower half of
        // every console wave has; the lower half's value is the answer.
        let only_lo =
            guard.is_none() && super::super::shader_opt() & super::super::bitcode::opt::FIRST != 0;
        let gives = if only_lo {
            vec![mine]
        } else {
            let c = self.cur;
            let i32t = self.s.t.i32;
            vec![self.s.m.cast(c, Cast::ZExt, any, i32t), mine]
        };
        let k = self.defer(&gives);
        self.xs
            .open
            .as_mut()
            .expect("opened")
            .waits
            .push(Wait::First { w, k, only_lo });
        self.xs.waiting.insert(w);
        #[cfg(test)]
        stat(|s| s.deferred_firsts += 1);
        true
    }

    /// The input of a wave reduction in each lane: `src` where `mask` holds, `ident` elsewhere.
    fn reduction_input(&mut self, src: Value, mask: Value, ident: u32) -> Result<V, Why> {
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let x = self.i32_of(src)?;
        let id = self.s.m.i32(ident);
        Ok(self.s.m.select(c, on, x, id))
    }

    /// The DXIL wave operation of `op` over this host wave's lanes of `x` (the lane's input,
    /// [`Self::reduction_input`]), as a float for a float operation (as [`Self::shape`] takes
    /// it).
    fn host_reduction(&mut self, op: Op, x: V) -> V {
        let c = self.cur;
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let arg = if float { self.as_float(x) } else { x };
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        match op {
            Op::Or | Op::And | Op::Xor => {
                let k = self.s.m.i8(match op {
                    Op::And => 0,
                    Op::Or => 1,
                    _ => 2,
                });
                self.s
                    .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
            }
            _ => {
                let (code, unsigned) = match op {
                    Op::AddU => (0, 1),
                    Op::AddF => (0, 0),
                    Op::MinU => (2, 1),
                    Op::MaxU => (3, 1),
                    Op::MinI | Op::MinF => (2, 0),
                    _ => (3, 0),
                };
                let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                self.s.op(
                    c,
                    &format!("waveActiveOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    119,
                    &[arg, k, u],
                )
            }
        }
    }

    /// The console wave's result of a wave reduction from what the halves gave (the lower
    /// half's `lo`, the upper half's `hi`), as a float for a float operation: [`Self::shape`]'s
    /// join of the two halves.
    fn reduction_joins(&mut self, op: Op, lo: V, hi: V) -> V {
        let c = self.cur;
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let back = |l: &mut Self, v: V| if float { l.as_float(v) } else { v };
        let (lo, hi) = (back(self, lo), back(self, hi));
        match op {
            Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
            Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
            Op::And => self.s.m.bin(c, Bin::And, lo, hi),
            Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
            _ => {
                // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
                let code = match op {
                    Op::MaxF => 35,
                    Op::MinF => 36,
                    Op::MinU => 40,
                    Op::MaxU => 39,
                    Op::MinI => 38,
                    _ => 37,
                };
                let (ty, sfx) = if float {
                    (self.s.t.f32, "f32")
                } else {
                    (self.s.t.i32, "i32")
                };
                self.s.op(
                    c,
                    &format!("binary.{sfx}"),
                    Attr::ReadNone,
                    ty,
                    code,
                    &[lo, hi],
                )
            }
        }
    }

    /// Whether the wave reductions of IR block `b` go through LDS ([`scan_blocks`]).
    pub(super) fn scans(&self, b: usize) -> bool {
        !self.local && self.scan.as_ref().is_some_and(|(_, _, blocks)| blocks.get(b).copied().unwrap_or(false))
    }

    /// `LARP_F1_FAST_SCAN` safety: a host wave scan behind a group barrier
    /// ([`Self::scan_meets`]) brings back only the lanes still running. Past a loop that a
    /// lane may leave by aborting the program (a loop counter whose latch jumps back, with no
    /// limit folded into its own exit test, `lower::guard_exits`), the scan goes through LDS
    /// as before (larp-more-better v0.6.3): its dwords added now if the LDS array is not
    /// declared yet and they fit, else no LDS scan at all. Adapted from larp-more-better
    /// v0.7.0 (862f596), GPL-3.0-or-later.
    pub(super) fn scan_through_lds_past_aborting_loops(&mut self) {
        let st = self.x.st;
        let jump_latched = |h: usize| {
            (0..st.exits.len()).any(|q| {
                self.rpo[q] != usize::MAX
                    && self.rpo[h] <= self.rpo[q]
                    && matches!(st.exits[q], LaneExit::Jump(t) if t == h)
            })
        };
        let aborts = self.counters.keys().any(|&h| jump_latched(h) && !self.folds.values().any(|&(folded, _)| folded == h));
        let group = self.s.threads.map_or(0, |t| t.iter().product::<u32>());
        let lds_declared = self.s.m.declares_global("lds", 3);
        let Some((slot @ None, width, _)) = &mut self.scan else { return };
        if !aborts {
            return;
        }
        let scratch = group.next_multiple_of(*width);
        if !lds_declared && self.s.lds_dwords.saturating_add(scratch) <= 8000 {
            *slot = Some(self.s.lds_dwords);
            self.s.lds_dwords += scratch;
        } else {
            self.scan = None;
        }
    }

    /// `LARP_F1_FAST_SCAN`: a group barrier in the current block before a host wave scan
    /// there ([`lower::scan_blocks`]), unless the block met the group already: every lane of
    /// the wave is together again behind it. Adapted from larp-more-better v0.7.0 (862f596),
    /// GPL-3.0-or-later.
    pub(super) fn scan_meets(&mut self) {
        self.close_span();
        let c = self.cur;
        if self.scan_met != Some(c) {
            self.group_sync(c);
        }
    }

    /// A wave reduction (`prefix`: a prefix sum, inclusive or not) of `x` (each lane's term,
    /// `ident` in the lanes outside the mask, a dword; a float's bits) over the console wave of
    /// this thread, through LDS ([`scan_blocks`]): each thread stores its term to its own
    /// dword, the group meets, each thread loads the dwords of its console wave (`width`
    /// threads from a multiple of it; `ident` for those past the group, and for a prefix for
    /// the lanes not below it) and joins them pairwise in a balanced tree, and the group meets
    /// again before the dwords are written anew. A dword, as [`Self::shape`] gives it. Ported
    /// from larp-more-better v0.6.3 (GPL-3.0-or-later).
    pub(super) fn lds_reduction(&mut self, op: Op, x: V, prefix: Option<bool>, ident: u32) -> V {
        let (slot, width) = self.scan.as_ref().and_then(|&(slot, width, _)| Some((slot?, width))).expect("scans");
        #[cfg(test)]
        stat(|s| s.lds_scans += 1);
        self.close_span();
        let thread = self.console_thread();
        let c = self.cur;
        let lds = self.s.lds();
        let base = self.s.m.i32(slot);
        let own = self.s.m.bin(c, Bin::Add, base, thread);
        let ptr = self.s.m.element(c, lds, own);
        self.s.m.store(c, ptr, x);
        self.group_sync(c);
        let (high, low) = (self.s.m.i32(!(width - 1)), self.s.m.i32(width - 1));
        let first = self.s.m.bin(c, Bin::And, thread, high);
        let lane = self.s.m.bin(c, Bin::And, thread, low);
        let start = self.s.m.bin(c, Bin::Add, base, first);
        let group = self.s.threads.map_or(width, |t| t.iter().product());
        let id = self.s.m.i32(ident);
        let mut parts: Vec<V> = (0..width)
            .map(|k| {
                let kk = self.s.m.i32(k);
                let index = self.s.m.bin(c, Bin::Add, start, kk);
                let ptr = self.s.m.element(c, lds, index);
                let v = self.s.m.load(c, ptr);
                let v = match prefix {
                    Some(inclusive) => {
                        let keep = self.s.m.cmp(c, if inclusive { pred::IUGE } else { pred::IUGT }, lane, kk);
                        self.s.m.select(c, keep, v, id)
                    }
                    None => v,
                };
                if group % width == 0 {
                    return v;
                }
                let at = self.s.m.bin(c, Bin::Add, first, kk);
                let k_group = self.s.m.i32(group);
                let there = self.s.m.cmp(c, pred::IULT, at, k_group);
                self.s.m.select(c, there, v, id)
            })
            .collect();
        while parts.len() > 1 {
            parts = parts
                .chunks(2)
                .map(|two| match *two {
                    [lo, hi] => {
                        let r = self.reduction_joins(op, lo, hi);
                        if matches!(op, Op::AddF | Op::MinF | Op::MaxF) { self.as_int(r) } else { r }
                    }
                    [one] => one,
                    _ => unreachable!(),
                })
                .collect();
        }
        self.group_sync(c);
        parts[0]
    }

    /// This host wave's 64-bit float sum of `f64(lo, hi)` where `mask` holds (+0.0 elsewhere),
    /// as its low and high words ([`Self::active_f64_sum`]'s own part).
    fn f64_part(&mut self, lo: Value, hi: Value, mask: Value) -> Result<(V, V), Why> {
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let lo = self.i32_of(lo)?;
        let hi = self.i32_of(hi)?;
        let z = self.s.m.i32(0);
        let lo = self.s.m.select(c, on, lo, z);
        let hi = self.s.m.select(c, on, hi, z);
        self.s.flags |= flags::WAVE_OPS | flags::DOUBLES;
        let f64t = self.s.m.double();
        let arg = self
            .s
            .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo, hi]);
        let (k0, k0b) = (self.s.m.i8(0), self.s.m.i8(0));
        let sum = self.s.op(
            c,
            "waveActiveOp.f64",
            Attr::NoUnwind,
            f64t,
            119,
            &[arg, k0, k0b],
        );
        Ok(self.split_double(sum))
    }

    /// The low and high words of a double.
    fn split_double(&mut self, d: V) -> (V, V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let split_ty = self
            .s
            .m
            .named_struct("dx.types.splitdouble", vec![i32t, i32t]);
        let split = self
            .s
            .op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[d]);
        (self.s.m.extract(c, split, 0), self.s.m.extract(c, split, 1))
    }

    /// The console wave's 64-bit float sum from what the halves gave of [`Self::f64_part`]:
    /// (lower half's, upper half's) low words, then high words.
    fn f64_joins(&mut self, (lo0, lo1): (V, V), (hi0, hi1): (V, V)) -> (V, V) {
        let c = self.cur;
        let f64t = self.s.m.double();
        let d0 = self
            .s
            .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo0, hi0]);
        let d1 = self
            .s
            .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo1, hi1]);
        let total = self.s.m.bin(c, Bin::Add, d0, d1);
        self.split_double(total)
    }

    /// Before the section starting at instruction `i` of IR block `b` ending at `end`: the
    /// open exchange is made if the section reads a value it gives.
    pub(super) fn flush_for_section(&mut self, b: usize, i: usize, end: usize) {
        if !self.xs.is_open() {
            return;
        }
        let p = self.x.p;
        let guards = &self.x.st.guards[b];
        let reads = (i..end).any(|j| {
            self.xs.waits_for(&p.blocks[b].insts[j])
                || self
                    .xs
                    .waits_for_bool(&self.x.st.bools, guards.get(j).copied().flatten())
        });
        let shapes = self
            .sections
            .get(&b)
            .and_then(|s| s.get(&i))
            .is_some_and(|sec| {
                sec.shapes
                    .values()
                    .any(|&sh| self.xs.shape_waits(self.x.st, sh))
            });
        if reads || shapes {
            self.flush();
        }
    }

    /// Section value `w` of IR block `b` ([`Self::section_inst`]) whose shape is a reduction
    /// over every lane (`Shape::Active`, a 64-bit float sum) the two host waves exchange, where
    /// values can be given by a gathered exchange: this host wave's part is stored to the open
    /// exchange, and `w` is made when it is needed. Whether so (else [`Self::shape`] makes it).
    pub(super) fn defer_section(&mut self, b: usize, w: Value, shape: Shape) -> bool {
        if self.xs.taken.contains(&w) {
            // (taken ahead with an earlier section's, [`Self::batch_sections`])
            return true;
        }
        // (`scan_blocks`: taken through LDS over the whole console wave instead)
        if !self.ahead(b) || self.scans(b) || self.xs.shape_waits(self.x.st, shape) {
            return false;
        }
        match shape {
            Shape::Active(op, src, mask, ident) if op != Op::AddH => {
                let key = (op, src, mask, ident);
                let same = self.xs.open.as_mut().and_then(|o| {
                    o.waits.iter_mut().find_map(|wt| match wt {
                        Wait::Reduction { key: kk, outs, .. } if *kk == key => Some(outs),
                        _ => None,
                    })
                });
                if let Some(outs) = same {
                    outs.push(w);
                } else {
                    let Ok(x) = self.reduction_input(src, mask, ident) else {
                        return false;
                    };
                    self.s.flags |= flags::WAVE_OPS;
                    let r = self.host_reduction(op, x);
                    let give = if matches!(op, Op::AddF | Op::MinF | Op::MaxF) {
                        self.as_int(r)
                    } else {
                        r
                    };
                    let k = self.defer(&[give]);
                    self.xs
                        .open
                        .as_mut()
                        .expect("opened")
                        .waits
                        .push(Wait::Reduction {
                            key,
                            k,
                            outs: vec![w],
                        });
                }
            }
            Shape::ActiveF64(lo, hi, mask, high) => {
                let key = (lo, hi, mask);
                let same = self.xs.open.as_mut().and_then(|o| {
                    o.waits.iter_mut().find_map(|wt| match wt {
                        Wait::F64 { key: kk, outs, .. } if *kk == key => Some(outs),
                        _ => None,
                    })
                });
                if let Some(outs) = same {
                    outs.push((w, high));
                } else {
                    let Ok((r_lo, r_hi)) = self.f64_part(lo, hi, mask) else {
                        return false;
                    };
                    let k = self.defer(&[r_lo, r_hi]);
                    self.xs
                        .open
                        .as_mut()
                        .expect("opened")
                        .waits
                        .push(Wait::F64 {
                            key,
                            k,
                            outs: vec![(w, high)],
                        });
                }
            }
            _ => return false,
        }
        self.xs.waiting.insert(w);
        #[cfg(test)]
        stat(|s| s.deferred_sections += 1);
        true
    }

    /// At the whole-wave section starting at instruction `i` of IR block `b`: the reductions
    /// over every lane the sections after it in the block leave whose inputs are lowered
    /// already and whose lanes are those of a reduction of this section (the same mask) are
    /// taken now too ([`Self::defer_section`]), so that one exchange gives them with this
    /// section's even where this section's values are needed before the next section stands.
    pub(super) fn batch_sections(&mut self, b: usize, i: usize) {
        if !self.ahead(b) {
            return;
        }
        let p = self.x.p;
        let Some(found) = self.sections.get(&b) else {
            return;
        };
        let Some(this) = found.get(&i) else { return };
        let masks: HashSet<Bool> = this
            .shapes
            .values()
            .filter_map(|sh| match *sh {
                Shape::Active(_, _, mask, _) | Shape::ActiveF64(_, _, mask, _) => {
                    self.x.st.masks.get(&mask).copied()
                }
                _ => None,
            })
            .collect();
        if masks.is_empty() {
            return;
        }
        let mut starts: Vec<usize> = found.keys().copied().filter(|&s| s > i).collect();
        starts.sort_unstable();
        let mut ahead = Vec::new();
        for start in starts {
            let sec = &found[&start];
            for j in start + 1..sec.end {
                for &(_, w) in &p.blocks[b].insts[j].writes {
                    if !self.section_out.contains(&w)
                        || self.xs.taken.contains(&w)
                        || ahead.iter().any(|a: &(Value, Shape)| a.0 == w)
                    {
                        continue;
                    }
                    let (mask, ok) = match sec.shapes.get(&w) {
                        Some(&Shape::Active(op, src, mask, _)) => {
                            (mask, op != Op::AddH && self.stands(src))
                        }
                        Some(&Shape::ActiveF64(lo, hi, mask, _)) => {
                            (mask, self.stands(lo) && self.stands(hi))
                        }
                        _ => continue,
                    };
                    if ok
                        && self
                            .x
                            .st
                            .masks
                            .get(&mask)
                            .is_some_and(|m| masks.contains(m))
                    {
                        ahead.push((w, sec.shapes[&w]));
                    }
                }
            }
        }
        for (w, shape) in ahead {
            if self.defer_section(b, w, shape) {
                self.xs.taken.insert(w);
            }
        }
    }
}

/// What a console wave64 program run as two host waves keeps per host wave, which the
/// uniformity proof ([`console_wave_uniform`]) must never take as shared by the console wave.
pub(super) struct PerHalf<'a> {
    /// A waterfall loop's first-lane reads: each lane's own value.
    pub(super) waterfall: &'a [Value],
    /// The VGPRs of loops over a wave OR's own bits, alike per host wave only (`own_bits`).
    pub(super) own_alike: &'a HashSet<Value>,
    /// The wave ORs each host wave takes over its own lanes (`own_bits`).
    pub(super) own_totals: &'a HashSet<Value>,
    /// The machine offsets each host wave runs on its own (`by_hash` `local_wave_body`).
    pub(super) local_body: Option<(usize, usize)>,
}

/// The IR values every lane (0..63) of a console wave holds alike, as the translation of a
/// console wave64 program into two host waves of 32 that exchange gives them (ported from
/// larp-more-better v0.6.3's `console_wave_uniform`, GPL-3.0-or-later, and narrowed): a lane read
/// (`v_readlane_b32`) of one needs no meeting of the halves, each lane's own copy is the value.
///
/// A least fixed point, so only what a rule proves stands. Only blocks every lane runs (`all`)
/// make such values, and only by instructions with no lane guard: every lane of the console
/// wave then wrote the value (none kept an older one outside EXEC), in the same round of any
/// loop around it (a loop lanes leave at different rounds is no block every lane runs). Rules:
/// - the program's scalar inputs (not EXEC, not a lane mask): the console wave's own;
/// - a scalar operation or scalar memory load reading only such values (not EXEC, a lane mask,
///   SCC of a mask, the clock or a hardware register): both halves compute it alike, as the
///   translation already relies on for every scalar branch;
/// - a plain vector operation (no DPP, SDWA, lane or mask operand, no EXEC-, VCCZ- or
///   EXECZ-dependent source) reading only such values, its accumulator too;
/// - a first-lane or lane read (both halves are given the console lane's value), except a
///   waterfall loop's, one of a loop over own bits, and any in a body the halves run apart;
/// - a join in such a block whose ways in all come from such blocks, of such values.
///
/// Never: a value of a whole-wave section (`wave::sections`: reductions may be taken per host
/// wave), a memory load other than a scalar one (another lane, or the other half, may write the
/// place between the halves' loads), anything in a body the halves run on their own.
pub(super) fn console_wave_uniform(p: &Program, st: &Structured, all: &[bool], per_half: &PerHalf) -> HashSet<Value> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let is_exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
    let in_all = |b: usize| all.get(b).copied().unwrap_or(false);
    let n = p.blocks.len().min(st.guards.len());
    let mut same: HashSet<Value> = HashSet::new();
    for &(reg, v) in &p.inputs {
        if matches!(reg, Reg::S(c) if c != EXEC && c != EXEC + 1) && !is_mask(v) {
            same.insert(v);
        }
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    // Per block: the instructions of its whole-wave sections.
    let in_section: Vec<HashSet<usize>> = (0..n)
        .map(|b| {
            if !in_all(b) {
                return HashSet::new();
            }
            super::super::wave::sections(p, b).iter().flat_map(|(&start, sec)| start..sec.end.max(start + 1)).collect()
        })
        .collect();
    let reads_same = |inst: &Inst, same: &HashSet<Value>| -> bool {
        inst.reads.iter().all(|&(r, v)| is_exec(r) || (!is_mask(v) && same.contains(&v)))
    };
    // A vector operation's operands (not the old value of a VGPR it writes whole: with no lane
    // guard in a block every lane runs, every lane writes it) are all alike.
    let operands_same = |inst: &Inst, whole: bool, same: &HashSet<Value>| -> bool {
        let regs = crate::ir::operand_reads(p, inst);
        inst.reads
            .iter()
            .filter(|&&(r, _)| !whole || regs.contains(&r))
            .all(|&(r, v)| is_exec(r) || (!is_mask(v) && same.contains(&v)))
    };
    let shared_out = |w: Value| !is_mask(w) && !per_half.waterfall.contains(&w) && !per_half.own_totals.contains(&w);
    loop {
        let before = same.len();
        for &b in &order {
            if b >= n || !in_all(b) {
                continue;
            }
            let block = &p.blocks[b];
            if !block.preds.is_empty() && block.preds.iter().all(|&q| in_all(q)) {
                for phi in &block.phis {
                    if !is_exec(phi.reg)
                        && !is_mask(phi.value)
                        && phi.args.iter().any(|&a| a != phi.value)
                        && phi.args.iter().all(|&a| a == phi.value || same.contains(&a))
                    {
                        same.insert(phi.value);
                    }
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                if in_section[b].contains(&i)
                    || st.guards[b].get(i).copied().flatten().is_some()
                    || per_half.local_body.is_some_and(|(from, to)| (from..to).contains(&inst.machine.offset))
                {
                    continue;
                }
                let name = inst.name();
                let outs = |same: &mut HashSet<Value>| {
                    same.extend(inst.writes.iter().filter(|&&(r, w)| !is_exec(r) && shared_out(w)).map(|w| w.1));
                };
                match &inst.fields {
                    Fields::Sop { .. } => {
                        let touches_mask = inst.writes.iter().any(|&(r, w)| is_exec(r) || is_mask(w))
                            || inst.reads.iter().any(|&(r, v)| is_exec(r) || is_mask(v))
                            || reads_mask_as_data(st, inst);
                        let clock = ["getreg", "setreg", "memtime", "memrealtime", "sendmsg", "getpc", "ttrace"]
                            .iter()
                            .any(|k| name.contains(k));
                        if !touches_mask && !clock && reads_same(inst, &same) {
                            outs(&mut same);
                        }
                    }
                    Fields::Smem { .. } => {
                        if !["atomic", "store", "time", "inv", "wb"].iter().any(|k| name.contains(k))
                            && reads_same(inst, &same)
                        {
                            outs(&mut same);
                        }
                    }
                    Fields::Valu(v) => {
                        let plain = v.dpp.is_none() && v.sdwa.is_none();
                        if plain && matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") {
                            let src = match v.src.first() {
                                Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
                                _ => None,
                            };
                            if src.is_some_and(|x| per_half.own_alike.contains(&x)) {
                                continue;
                            }
                            // (a lane read's lane: a scalar of the console wave)
                            if name == "v_readlane_b32"
                                && !matches!(v.src.get(1), Some(&Operand::Scalar { code, .. })
                                    if inst.read(Reg::S(code)).is_some_and(|l| same.contains(&l))
                                ) && !matches!(v.src.get(1), Some(Operand::Const(_) | Operand::Literal(_)))
                            {
                                continue;
                            }
                            for &(r, w) in &inst.writes {
                                if matches!(r, Reg::S(_)) && !is_exec(r) && shared_out(w) {
                                    same.insert(w);
                                }
                            }
                            continue;
                        }
                        if !plain
                            || name.starts_with("v_mbcnt")
                            || name.starts_with("v_cmpx")
                            || name.starts_with("v_div_fmas")
                            || name.contains("lane")
                            || name.starts_with("v_swap")
                            || name.starts_with("v_movrel")
                        {
                            continue;
                        }
                        // (no source that is EXEC, M0, VCCZ, EXECZ, LDS direct or an attribute)
                        let lane_state = v.src.iter().any(|op| {
                            matches!(*op, Operand::Scalar { code, .. } if matches!(code, 124 | 126 | 127))
                                || matches!(*op, Operand::Const(251 | 252 | 254) | Operand::Attr { .. })
                        });
                        // (an operation that may keep part of its destination, a 16-bit one, one
                        // writing the high half, an accumulator, reads its old value too)
                        let whole = !name.contains("16") && !name.contains("mac") && v.opsel & 8 == 0;
                        if !lane_state && operands_same(inst, whole, &same) {
                            outs(&mut same);
                        }
                    }
                    _ => {}
                }
            }
        }
        if same.len() == before {
            break;
        }
    }
    same
}

impl Lower<'_> {
    /// Whether IR value `v`, read in the current IR block, is the same in all 64 lanes of the
    /// console wave ([`console_wave_uniform`], or `alike` where the program asks for it), in a
    /// block every lane runs: a lane read of it is each lane's own copy, with no LDS meeting of
    /// the two host waves.
    pub(super) fn exchange_ir_uniform(&self, v: Value) -> bool {
        self.all_lanes(self.cur_ir)
            && (self.xuniform.contains(&v) || self.alike.as_ref().is_some_and(|al| al.holds(v, self.cur_ir)))
    }
}

#[cfg(test)]
mod tests {
    use super::{Gather, Open, Stats, TEST_GATHER, WIDTH_MOST, Wait, clamp_width, stats};
    use crate::emit::bitcode::V;
    use crate::ir::Value;
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{ShaderError, io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// SOP1 `s_mov_b32 sdst, src0` (`src0` 255: a literal follows).
    const fn s_mov_b32(sdst: u32, src0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x03 << 8 | src0
    }

    /// SOP2 `op sdst, src0, src1`.
    const fn sop2(op: u32, sdst: u32, src0: u32, src1: u32) -> u32 {
        0x8000_0000 | op << 23 | sdst << 16 | src1 << 8 | src0
    }

    /// SOPC `op src0, src1`.
    const fn sopc(op: u32, src0: u32, src1: u32) -> u32 {
        0xBF00_0000 | op << 16 | src1 << 8 | src0
    }

    /// SOPP `op`, `skip` dwords from the next instruction (signed).
    const fn sopp(op: u32, skip: i16) -> u32 {
        0xBF80_0000 | op << 16 | skip as u16 as u32
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
    const fn s_load_dwordx4(dst: u32, base: u32) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | dst << 6 | base >> 1, 125 << 25]
    }

    /// VOP1 `op vdst, src0` (`src0`: 0..105 an SGPR, 256.. a VGPR; `vdst` an SGPR for
    /// `v_readfirstlane_b32`).
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }

    /// VOP2 `op vdst, src0, v<vsrc1>`.
    const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        op << 25 | vdst << 17 | vsrc1 << 9 | src0
    }

    /// VOPC `op vcc, src0, v<vsrc1>`.
    const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
    }

    /// VOP3 `op vdst, src0, src1, src2`.
    const fn vop3(op: u32, vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
        [0x35 << 26 | op << 16 | vdst, src0 | src1 << 9 | src2 << 18]
    }

    /// MUBUF `buffer_store_dword v<vdata>, off, s[srsrc:srsrc+3], 0`.
    const fn buffer_store_dword(vdata: u32, srsrc: u32) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18,
            0x80 << 24 | (srsrc >> 2 & 0x1F) << 16 | vdata << 8,
        ]
    }

    const fn v(n: u32) -> u32 {
        256 + n
    }

    const READ_FIRST: u32 = 0x02;
    const V_MOV: u32 = 0x01;
    const V_ADD_NC_U32: u32 = 0x25;
    /// `v_cmp_gt_u32`.
    const V_CMP_GT_U32: u32 = 0xC4;
    const S_SUB_U32: u32 = 0x01;
    const S_CMP_LG_U32: u32 = 0x07;
    const S_CBRANCH_SCC1: u32 = 0x05;

    /// `v2`: the lane's number in its console wave (`v_mbcnt_lo_u32_b32` and
    /// `v_mbcnt_hi_u32_b32` of every lane), which makes the program read across its halves.
    fn lane_number() -> Vec<u32> {
        let mut w = vop3(0x365, 2, 0xC1, 0x80, 0).to_vec();
        w.extend(vop3(0x366, 2, 0xC1, v(2), 0));
        w
    }

    /// A console wave64 compute program in a group of `threads`: root constants in `s0..s3`,
    /// the table of a raw buffer in `s4` (its descriptor loaded to `s[8:11]`), then `body`, then
    /// `v1` stored to the buffer. Lowered for a host of 32-lane waves, so that each console wave
    /// runs as two host waves that exchange through LDS, with gathering `on` or not: what the
    /// lowering gathered.
    fn lowered(body: &[u32], threads: u32, on: bool) -> Result<Stats, ShaderError> {
        lowered_wide(body, threads, on, &[])
    }

    /// [`lowered`] with the branches closing the IR blocks `wide` taken by the whole wave
    /// together (`structure::structure_wide`, as the translation retries them).
    fn lowered_wide(
        body: &[u32],
        threads: u32,
        on: bool,
        wide: &[usize],
    ) -> Result<Stats, ShaderError> {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(1, 8));
        words.push(S_ENDPGM);
        let root = |root, sgprs, user_data, slot| RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
            layout: vec![
                root(RootType::Constants, 4, 0, 0),
                root(RootType::Table, 1, 4, 1),
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [threads, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let wave32 = super::super::TEST_HOST_WAVE32.replace(Some(true));
        // (gathering needs the ping-pong banks, opt-in since VODKA v0.8.0 #2835)
        let ping_pong = super::super::TEST_PING_PONG.replace(Some(true));
        let gather = TEST_GATHER.replace(Some(on));
        let r = (|| {
            let p = ir::build(&native.code, native.wave64, native.vgprs)?;
            let st = if wide.is_empty() {
                structure::structure(&p)?
            } else {
                structure::structure_wide(&p, &wide.iter().copied().collect())?
            };
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
            let io = io::raise(&p, &native)?;
            super::super::lower(&super::super::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            })
        })();
        super::super::TEST_HOST_WAVE32.set(wave32);
        super::super::TEST_PING_PONG.set(ping_pong);
        TEST_GATHER.set(gather);
        let lowered = r?;
        let gathered = stats();
        assert_eq!(
            lowered.wave_size,
            Some(32),
            "two host waves of 32 per console wave"
        );
        // (what is gathered is made before every use: the DXIL validator checks dominance)
        let path = crate::emit::validator::Validator::default_path();
        match crate::emit::validator::Validator::load(path.as_deref()) {
            Ok(mut v) => v
                .validate(&mut lowered.dxil.clone())
                .expect("DXIL validation"),
            Err(e) if std::env::var_os("LARP_DXIL").is_some() => panic!("LARP_DXIL: {e}"),
            Err(_) => {}
        }
        Ok(gathered)
    }

    /// The group barriers the program waits at.
    fn waits(s: &Stats) -> u32 {
        s.barriers - s.dropped
    }

    /// Three first-lane reads of values that differ by lane, a buffer store (a side effect,
    /// across which no exchange is coalesced after lowering) between each two, and then their
    /// sum.
    fn three_reads() -> Vec<u32> {
        let mut w = lane_number();
        w.push(vop2(V_ADD_NC_U32, 3, v(0), 2)); // v3 = v0 + v2
        w.push(vop1(READ_FIRST, 12, v(2)));
        w.extend(buffer_store_dword(2, 8));
        w.push(vop1(READ_FIRST, 13, v(0)));
        w.extend(buffer_store_dword(3, 8));
        w.push(vop1(READ_FIRST, 14, v(3)));
        w.push(vop1(V_MOV, 1, 12)); // v1 = s12
        w.push(vop2(V_ADD_NC_U32, 1, 13, 1));
        w.push(vop2(V_ADD_NC_U32, 1, 14, 1));
        w
    }

    /// VOP3 `v_readlane_b32`.
    const V_READLANE: u32 = 0x360;
    /// VOPC `v_cmpx_eq_u32`.
    const V_CMPX_EQ_U32: u32 = 0xD2;

    /// [`lowered`] with the console-wave uniformity proof (`LARP_UNIFORM_ANALYSIS`) on or off.
    fn lowered_uniform(body: &[u32], threads: u32, uniform: bool) -> Result<Stats, ShaderError> {
        use crate::emit::bitcode::uniform_analysis::FORCE;
        let was = FORCE.with(|f| f.replace(Some(uniform)));
        let r = lowered(body, threads, true);
        FORCE.with(|f| f.set(was));
        r
    }

    #[test]
    fn a_lane_read_of_a_value_alike_in_every_lane_needs_no_meeting() {
        // v3 = s0 + s1 in every lane (no guard, a block every lane runs); s12 = v3 at lane s2
        let mut w = lane_number();
        w.push(vop1(V_MOV, 3, 0));
        w.push(vop2(V_ADD_NC_U32, 3, 1, 3));
        w.extend(vop3(V_READLANE, 12, v(3), 2, 0));
        w.push(vop1(V_MOV, 1, 12));
        for threads in [64, 128, 256] {
            let on = lowered_uniform(&w, threads, true).expect("lowered");
            assert_eq!(on.uniform_reads, 1, "{threads}: {on:?}");
            let off = lowered_uniform(&w, threads, false).expect("lowered");
            assert_eq!(off.uniform_reads, 0, "{threads}: {off:?}");
            assert!(waits(&on) < waits(&off), "{threads}: on {on:?}, off {off:?}");
        }
    }

    #[test]
    fn a_lane_read_of_a_value_that_differs_by_lane_still_meets() {
        // the lane number itself, and a value made from it
        for src in [2, 3] {
            let mut w = lane_number();
            w.push(vop2(V_ADD_NC_U32, 3, 0, 2)); // v3 = s0 + v2
            w.extend(vop3(V_READLANE, 12, v(src), 1, 0));
            w.push(vop1(V_MOV, 1, 12));
            let s = lowered_uniform(&w, 128, true).expect("lowered");
            assert_eq!(s.uniform_reads, 0, "v{src}: {s:?}");
        }
    }

    #[test]
    fn a_lane_read_of_a_value_some_lanes_did_not_write_still_meets() {
        // v3 = s0 everywhere, then s1 only where s0 > v0: lanes outside EXEC keep s0
        let mut w = lane_number();
        w.push(vop1(V_MOV, 3, 0));
        w.push(vopc(V_CMP_GT_U32, 0, 0)); // vcc = s0 > v0
        w.push(0xBE94_246A); // s_and_saveexec_b64 s[20:21], vcc
        w.push(vop1(V_MOV, 3, 1)); // v3 = s1 (guarded)
        w.push(sop2(0x11, 126, 126, 20)); // s_or_b64 exec, exec, s[20:21]
        w.extend(vop3(V_READLANE, 12, v(3), 2, 0));
        w.push(vop1(V_MOV, 1, 12));
        let s = lowered_uniform(&w, 128, true).expect("lowered");
        assert_eq!(s.uniform_reads, 0, "{s:?}");
    }

    #[test]
    fn a_lane_read_of_a_lane_read_is_alike_too() {
        // s12 = v2 at lane s1 (exchanged: the console lane's, alike in both halves); v3 made
        // of it is alike in every lane, and a lane read of v3 needs no meeting
        let mut w = lane_number();
        w.extend(vop3(V_READLANE, 12, v(2), 1, 0));
        w.push(vop1(V_MOV, 3, 12));
        w.push(vop2(V_ADD_NC_U32, 3, 0, 3));
        w.extend(vop3(V_READLANE, 13, v(3), 2, 0));
        w.push(vop1(V_MOV, 1, 13));
        let s = lowered_uniform(&w, 128, true).expect("lowered");
        assert_eq!(s.uniform_reads, 1, "{s:?}");
    }

    #[test]
    fn a_waterfall_lane_read_takes_its_value_from_a_snapshot() {
        // v3 = s0 + lane number (differs by lane), made in the entry block; past a scalar
        // branch, a waterfall step: s20 = first lane's lane number, EXEC = lanes of that number,
        // s21 = v3 at lane s20
        let mut w = lane_number();
        w.push(vop2(V_ADD_NC_U32, 3, 0, 2));
        w.push(sopc(S_CMP_LG_U32, 0, 0x80)); // scc = s0 != 0
        w.push(sopp(S_CBRANCH_SCC1, 1));
        w.push(vop1(V_MOV, 5, 0x80));
        w.push(vop1(READ_FIRST, 20, v(2)));
        w.push(vopc(V_CMPX_EQ_U32, 20, 2));
        w.extend(vop3(V_READLANE, 21, v(3), 20, 0));
        w.push(vop1(V_MOV, 1, 21));
        let on = super::super::with_snapshot_lane_reads(true, || lowered(&w, 64, true)).expect("lowered");
        assert_eq!(on.snapshot_reads, 1, "{on:?}");
        let off = lowered(&w, 64, true).expect("lowered");
        assert_eq!(off.snapshot_reads, 0, "{off:?}");
        // (a group of two console waves takes no snapshot)
        let two = super::super::with_snapshot_lane_reads(true, || lowered(&w, 128, true)).expect("lowered");
        assert_eq!(two.snapshot_reads, 0, "{two:?}");
    }

    #[test]
    fn first_lane_reads_of_a_block_meet_once() {
        for threads in [64, 128, 256] {
            let on = lowered(&three_reads(), threads, true).expect("gathered");
            let off = lowered(&three_reads(), threads, false).expect("one by one");
            assert_eq!(on.deferred_firsts, 3, "{threads}: {on:?}");
            assert_eq!(
                on.flushes, 1,
                "{threads}: one exchange gives all three: {on:?}"
            );
            assert!(on.values == 3 || on.values == 6, "{threads}: {on:?}");
            assert_eq!(on.late, 0);
            assert_eq!(
                off,
                Stats {
                    barriers: off.barriers,
                    dropped: off.dropped,
                    ..Stats::default()
                },
                "{threads}"
            );
            // three exchanges (the stores between keep them apart after lowering) against one
            assert_eq!(
                waits(&off) - waits(&on),
                2,
                "{threads}: on {on:?}, off {off:?}"
            );
        }
    }

    #[test]
    fn a_full_bank_is_made_and_the_next_reads_open_another() {
        // more first-lane reads than one bank holds, none read before the last: the open
        // exchange is made when it is full, and another gathers the rest
        let mut w = lane_number();
        let n = 2 * super::WIDTH_MOST + 3;
        for k in 0..n {
            w.push(vop1(READ_FIRST, 12 + k % 40, v([0, 2][k as usize % 2])));
            w.extend(buffer_store_dword(2, 8));
        }
        w.push(vop1(V_MOV, 1, 12));
        for k in 1..n.min(40) {
            w.push(vop2(V_ADD_NC_U32, 1, 12 + k, 1));
        }
        let on = lowered(&w, 128, true).expect("gathered");
        assert_eq!(on.deferred_firsts, n, "{on:?}");
        let width = super::clamp_width(2 * n);
        let per = if on.values == n { width } else { width / 2 };
        assert_eq!(on.flushes, n.div_ceil(per), "{on:?}");
        let off = lowered(&w, 128, false).expect("one by one");
        assert!(waits(&on) < waits(&off), "on {on:?}, off {off:?}");
    }

    #[test]
    fn a_group_barrier_after_the_stores_is_the_exchanges_meeting() {
        let mut w = lane_number();
        w.push(vop1(READ_FIRST, 12, v(2)));
        w.push(vop1(READ_FIRST, 13, v(0)));
        w.push(sopp(0x0A, 0)); // s_barrier
        w.push(vop1(V_MOV, 1, 12));
        w.push(vop2(V_ADD_NC_U32, 1, 13, 1));
        let on = lowered(&w, 128, true).expect("gathered");
        assert_eq!((on.flushes, on.own_meetings), (1, 0), "{on:?}");
        let off = lowered(&w, 128, false).expect("one by one");
        assert!(waits(&on) < waits(&off), "on {on:?}, off {off:?}");
    }

    #[test]
    fn a_wave_wide_branch_exchanges_its_answer_with_the_gathered_reads() {
        // s13 read first, then a branch on a lane compare taken by the whole wave: its answer
        // and s13 are exchanged together at the end of the block
        let mut w = lane_number();
        w.push(vop1(READ_FIRST, 13, v(2)));
        // (a store between keeps the two exchanges apart after lowering)
        w.extend(buffer_store_dword(2, 8));
        w.push(vopc(V_CMP_GT_U32, 0, 0)); // vcc = s0 > v0
        w.push(0xBE94_246A); // s_and_saveexec_b64 s[20:21], vcc
        w.push(sopp(0x08, 1)); // s_cbranch_execz over the next
        w.push(vop1(V_MOV, 5, 13));
        w.push(sop2(0x11, 126, 126, 20)); // s_or_b64 exec, exec, s[20:21]
        w.push(vop1(V_MOV, 1, 13));
        let on = lowered_wide(&w, 128, true, &[0]).expect("gathered");
        assert_eq!(on.deferred_firsts, 1, "{on:?}");
        assert_eq!((on.flushes, on.folded, on.late), (1, 1, 0), "{on:?}");
        let off = lowered_wide(&w, 128, false, &[0]).expect("one by one");
        assert_eq!(waits(&off) - waits(&on), 1, "on {on:?}, off {off:?}");
    }

    #[test]
    fn each_block_gathers_its_own_and_the_banks_alternate_across_blocks() {
        let mut w = lane_number();
        w.push(vop1(READ_FIRST, 12, v(2)));
        w.push(vop1(READ_FIRST, 14, v(0)));
        w.push(sopc(S_CMP_LG_U32, 0, 0x80)); // scc = s0 != 0
        w.push(sopp(S_CBRANCH_SCC1, 1));
        w.push(vop1(V_MOV, 5, 0x80));
        // the join: more reads, then all of them
        w.push(vop1(READ_FIRST, 13, v(0)));
        w.push(vop1(READ_FIRST, 15, v(2)));
        w.push(vop1(V_MOV, 1, 12));
        w.push(vop2(V_ADD_NC_U32, 1, 13, 1));
        w.push(vop2(V_ADD_NC_U32, 1, 14, 1));
        w.push(vop2(V_ADD_NC_U32, 1, 15, 1));
        let on = lowered(&w, 128, true).expect("gathered");
        // (a block's gathered exchange is made at its end: what it gives is read past it)
        assert_eq!(
            (on.deferred_firsts, on.flushes, on.late),
            (4, 2, 0),
            "{on:?}"
        );
        let off = lowered(&w, 128, false).expect("one by one");
        assert!(waits(&on) <= waits(&off), "on {on:?}, off {off:?}");
    }

    #[test]
    fn a_loop_gathers_each_trip_and_its_back_edge_needs_no_meeting() {
        let mut w = lane_number();
        w.push(vop1(V_MOV, 1, 0x80)); // v1 = 0
        w.push(s_mov_b32(20, 0x84)); // s20 = 4
        // loop:
        w.push(vop1(READ_FIRST, 12, v(2)));
        w.extend(buffer_store_dword(2, 8));
        w.push(vop1(READ_FIRST, 13, v(0)));
        w.push(vop2(V_ADD_NC_U32, 1, 12, 1));
        w.push(vop2(V_ADD_NC_U32, 1, 13, 1));
        w.push(sop2(S_SUB_U32, 20, 20, 0x81)); // s20 -= 1
        w.push(sopc(S_CMP_LG_U32, 20, 0x80));
        w.push(sopp(S_CBRANCH_SCC1, -9)); // back to the first read
        let on = lowered(&w, 128, true).expect("gathered");
        assert_eq!(
            (on.deferred_firsts, on.flushes, on.late),
            (2, 1, 0),
            "{on:?}"
        );
        let off = lowered(&w, 128, false).expect("one by one");
        // (every trailing meeting goes, the back edge's too: the banks alternate by the CFG)
        assert_eq!(waits(&off) - waits(&on), 1, "on {on:?}, off {off:?}");
    }

    /// The title's wave sum (`partial_wave_tests::TITLE_HALF_SUM`) over 32-bit integers: of
    /// `v<src>` over every lane (`s_or_saveexec_b64 s[22:23], -1`), DPP additions,
    /// `v_permlanex16_b32`, the halves of 32 lanes added through `v_readlane_b32` (lanes 32 and
    /// 0) into `s<dst>`, and EXEC back from `s[22:23]`. It clobbers `v1` and `v2`.
    fn wave_sum(src: u32, dst: u32) -> Vec<u32> {
        vec![
            0xBE96_25C1,
            0xD501_0001,
            0x0058_0080 | v(src) << 9,
            0x4A02_02E9,
            0xDE54_C101,
            0x4A02_02E9,
            0x9360_1201,
            0x4A02_02E9,
            0x0009_2401,
            0x4A02_02FA,
            0xFF09_4001,
            0xD778_0002,
            0x0201_0101,
            0x4A02_0302,
            0xD760_0000 | dst,
            0x0001_4101,
            0x4A02_0200 | dst,
            0xD760_0000 | dst,
            0x0001_0101,
            0xBEFE_0416,
        ]
    }

    #[test]
    fn later_sections_over_the_same_lanes_are_taken_with_the_first() {
        let mut w = lane_number();
        w.push(vop1(V_MOV, 7, v(0)));
        w.push(vop1(V_MOV, 8, v(2)));
        w.extend(wave_sum(7, 7));
        w.push(vop1(V_MOV, 10, 7)); // the first sum is needed here
        w.extend(buffer_store_dword(10, 8));
        w.extend(wave_sum(8, 30));
        w.push(vop2(V_ADD_NC_U32, 1, 30, 10));
        let on = lowered(&w, 128, true).expect("gathered");
        assert_eq!(on.deferred_sections, 2, "{on:?}");
        assert_eq!(
            (on.flushes, on.values),
            (1, 2),
            "the second sum came with the first: {on:?}"
        );
        let off = lowered(&w, 128, false).expect("one by one");
        assert_eq!(off.deferred_sections, 0);
        assert_eq!(waits(&off) - waits(&on), 1, "on {on:?}, off {off:?}");
    }

    fn open(used: u32) -> Open {
        Open {
            base: V::Const(0),
            used,
            synced: false,
            waits: Vec::new(),
        }
    }

    #[test]
    fn the_width_is_a_power_of_two_from_two_to_sixteen() {
        assert_eq!(clamp_width(0), 2);
        assert_eq!(clamp_width(1), 2);
        assert_eq!(clamp_width(2), 2);
        assert_eq!(clamp_width(3), 4);
        assert_eq!(clamp_width(5), 8);
        assert_eq!(clamp_width(9), 16);
        assert_eq!(clamp_width(16), WIDTH_MOST);
        assert_eq!(clamp_width(1000), WIDTH_MOST);
        for n in 0..64 {
            let w = clamp_width(n);
            assert!(
                w.is_power_of_two() && (2..=WIDTH_MOST).contains(&w),
                "{n}: {w}"
            );
            assert!(w >= n.min(WIDTH_MOST), "{n}: {w}");
        }
    }

    #[test]
    fn an_open_exchange_takes_values_while_its_bank_has_room() {
        let mut g = Gather::new(4);
        assert!(!g.is_open());
        assert!(!g.room(1), "no room without an open exchange");
        g.open = Some(open(0));
        assert!(g.room(4));
        assert!(!g.room(5));
        g.open = Some(open(3));
        assert!(g.room(1));
        assert!(
            !g.room(2),
            "a first-lane read of (has, value) needs two slots"
        );
    }

    #[test]
    fn what_an_instruction_reads_says_whether_it_waits() {
        let p = crate::ir::build(
            &[
                0x7E18_0502u32, // v_readfirstlane_b32 s12, v2
                0x7E02_020C,    // v_mov_b32 v1, s12
                0xBF81_0000,    // s_endpgm
            ]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>(),
            false,
            8,
        )
        .expect("ir::build");
        let insts = &p.blocks[0].insts;
        assert_eq!(insts[0].name(), "v_readfirstlane_b32");
        let w: Value = insts[0].writes[0].1;
        let mut g = Gather::new(4);
        // (nothing open: nothing waits)
        g.waiting.insert(w);
        assert!(!g.waits_for(&insts[1]));
        g.open = Some(open(1));
        g.open.as_mut().unwrap().waits.push(Wait::First {
            w,
            k: 0,
            only_lo: true,
        });
        assert!(
            g.waits_for(&insts[1]),
            "v_mov_b32 reads the first-lane read"
        );
        assert!(!g.waits_for(&insts[0]));
    }
}
