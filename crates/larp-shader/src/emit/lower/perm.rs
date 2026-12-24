// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from larp-more-better v0.6.3 (`crates/larp-shader/src/emit/lower/perm.rs`,
// GPL-3.0-or-later): the short constant-selector `v_perm_b32`, the run-time selector as a
// choice among four dwords, and the `v_movrels_b32` select tree.

//! `v_perm_b32` and `v_movrels_b32` for the DXIL emitter (`LARP_PERM_SHORT`, on unless `0`,
//! `off` or `false`; off, the lowering is the byte-by-byte one it was).
//!
//! For `v_perm_b32`, each result byte is a byte of `{src0, src1}` (`src1` the low dword) picked by
//! the matching selector byte of `src2`; 8-11 repeat the sign of bytes 1 and 3 of `src1`, then of
//! `src0`; 12 is `0x00`, higher `0xFF`.
//!
//! For `v_movrels_b32`, `regs[m0]` (or `0` when `M0` names no register in `regs`) lowers as a
//! `log2(regs.len())`-deep binary select tree instead of a linear chain of compares and selects.
//!
//! Each form is written once over [`Alu`]: the emitter's instructions, and in the tests a model
//! that computes the same steps on numbers, so what the tests check is what is emitted.

use super::{Attr, Bin, Lower, V, env_switch_on, pred};

/// `LARP_PERM_SHORT`: on unless `0`, `off` or `false`.
pub(super) fn short_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_switch_on("LARP_PERM_SHORT"))
}

/// The integer steps the forms are made of (32-bit; compares give a boolean `select` takes).
pub(super) trait Alu {
    type V: Copy;
    fn k(&mut self, x: u32) -> Self::V;
    /// `Shl`, `LShr`, `AShr` (shift amounts below 32), `And`, `Or`.
    fn bin(&mut self, op: Bin, a: Self::V, b: Self::V) -> Self::V;
    /// Unsigned minimum.
    fn umin(&mut self, a: Self::V, b: Self::V) -> Self::V;
    /// `pred::EQ`, `NE`, `IUGT`, `IULT`.
    fn cmp(&mut self, p: u8, a: Self::V, b: Self::V) -> Self::V;
    fn select(&mut self, c: Self::V, t: Self::V, f: Self::V) -> Self::V;
}

/// The emitter's [`Alu`]: instructions in DXIL block `c`.
struct Emit<'l, 'a> {
    l: &'l mut Lower<'a>,
    c: usize,
}

impl Alu for Emit<'_, '_> {
    type V = V;
    fn k(&mut self, x: u32) -> V {
        self.l.s.m.i32(x)
    }
    fn bin(&mut self, op: Bin, a: V, b: V) -> V {
        self.l.s.m.bin(self.c, op, a, b)
    }
    fn umin(&mut self, a: V, b: V) -> V {
        let i32t = self.l.s.t.i32;
        // UMin (dx.op 40)
        self.l
            .s
            .op(self.c, "binary.i32", Attr::ReadNone, i32t, 40, &[a, b])
    }
    fn cmp(&mut self, p: u8, a: V, b: V) -> V {
        self.l.s.m.cmp(self.c, p, a, b)
    }
    fn select(&mut self, c: V, t: V, f: V) -> V {
        self.l.s.m.select(self.c, c, t, f)
    }
}

/// What one result byte of `v_perm_b32` is, for a constant selector byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Byte {
    /// Byte `j` of `src0` (`true`) or `src1` (`false`).
    Data(bool, u32),
    /// Sign of bit 15 (`false`) or bit 31 (`true`) of `src0` (`true`) or `src1` (`false`).
    Sign(bool, bool),
    Zero,
    Ones,
}

fn byte(pick: u32) -> Byte {
    match pick {
        0..=3 => Byte::Data(false, pick),
        4..=7 => Byte::Data(true, pick - 4),
        8..=11 => Byte::Sign(pick >= 10, pick % 2 == 1),
        12 => Byte::Zero,
        _ => Byte::Ones,
    }
}

/// The parts of a constant-selector `v_perm_b32`: (source, left shift in bits, negative
/// right) moves and (source, high) sign fills, each with the result bits it gives, and the
/// `0xFF` bytes.
#[derive(Debug, Default, PartialEq, Eq)]
struct Plan {
    moves: Vec<(bool, i32, u32)>,
    signs: Vec<(bool, bool, u32)>,
    ones: u32,
}

fn plan(sel: u32) -> Plan {
    let mut p = Plan::default();
    for i in 0..4u32 {
        let at = 0xFFu32 << (8 * i);
        match byte(sel >> (8 * i) & 0xFF) {
            Byte::Data(src, j) => {
                let shift = 8 * (i as i32 - j as i32);
                match p.moves.iter_mut().find(|m| m.0 == src && m.1 == shift) {
                    Some(m) => m.2 |= at,
                    None => p.moves.push((src, shift, at)),
                }
            }
            Byte::Sign(src, high) => match p.signs.iter_mut().find(|s| s.0 == src && s.1 == high) {
                Some(s) => s.2 |= at,
                None => p.signs.push((src, high, at)),
            },
            Byte::Zero => {}
            Byte::Ones => p.ones |= at,
        }
    }
    p
}

/// `v_perm_b32` of `a` (`src0`), `b` (`src1`) with selector `sel` known at translation time:
/// result bytes coming from the same source moved by the same distance become one shift and one
/// mask (omitted when the shift already clears every other bit), sign bytes of one source
/// become one arithmetic shift and a mask (omitted for `0xFFFF_FFFF`), and `0xFF` bytes fold
/// into one constant.
pub(super) fn perm_constant<A: Alu>(alu: &mut A, a: A::V, b: A::V, sel: u32) -> A::V {
    let Plan { moves, signs, ones } = plan(sel);
    let mut parts = Vec::new();
    for (src, shift, mask) in moves {
        let x = if src { a } else { b };
        let (x, live) = match shift {
            0 => (x, u32::MAX),
            s if s > 0 => {
                let k = alu.k(s as u32);
                (alu.bin(Bin::Shl, x, k), u32::MAX << s)
            }
            s => {
                let k = alu.k((-s) as u32);
                (alu.bin(Bin::LShr, x, k), u32::MAX >> -s)
            }
        };
        parts.push(if live & !mask == 0 {
            x
        } else {
            let m = alu.k(mask);
            alu.bin(Bin::And, x, m)
        });
    }
    for (src, high, mask) in signs {
        let mut x = if src { a } else { b };
        if !high {
            let k16 = alu.k(16);
            x = alu.bin(Bin::Shl, x, k16);
        }
        let k31 = alu.k(31);
        let x = alu.bin(Bin::AShr, x, k31);
        parts.push(if mask == u32::MAX {
            x
        } else {
            let m = alu.k(mask);
            alu.bin(Bin::And, x, m)
        });
    }
    if ones != 0 || parts.is_empty() {
        parts.push(alu.k(ones));
    }
    let mut r = parts[0];
    for &p in &parts[1..] {
        r = alu.bin(Bin::Or, r, p);
    }
    r
}

/// `v_perm_b32` with a selector `sv` known only at run time. Selector bytes 0-15 index the 16
/// bytes of four dwords: `src1`, `src0`, the sign bytes (8-11) and `0xFFFF_FF00` (12 is `0x00`,
/// 13-15 `0xFF`); a byte above 15 counts as 15. Per result byte: the selector byte, an unsigned
/// minimum, a choice of dword among the four, a shift and a mask.
pub(super) fn perm_dynamic<A: Alu>(alu: &mut A, a: A::V, b: A::V, sv: A::V) -> A::V {
    // The sign bytes: bit 15 then 31 of src1, then of src0.
    let mut sx = None;
    for (i, (src, high)) in [(b, false), (b, true), (a, false), (a, true)]
        .into_iter()
        .enumerate()
    {
        let mut x = src;
        if !high {
            let k16 = alu.k(16);
            x = alu.bin(Bin::Shl, x, k16);
        }
        let k31 = alu.k(31);
        let x = alu.bin(Bin::AShr, x, k31);
        let m = alu.k(0xFF << (8 * i));
        let x = alu.bin(Bin::And, x, m);
        sx = Some(match sx {
            None => x,
            Some(s) => alu.bin(Bin::Or, s, x),
        });
    }
    let sx = sx.expect("four sign bytes");
    let fixed = alu.k(0xFFFF_FF00);
    let (ff, fifteen, seven, four, three, zero) = (
        alu.k(0xFF),
        alu.k(15),
        alu.k(7),
        alu.k(4),
        alu.k(3),
        alu.k(0),
    );
    let mut r = None;
    for i in 0..4u32 {
        let mut s = sv;
        if i > 0 {
            let at = alu.k(8 * i);
            s = alu.bin(Bin::LShr, s, at);
        }
        if i < 3 {
            s = alu.bin(Bin::And, s, ff);
        }
        let s = alu.umin(s, fifteen);
        let high = alu.cmp(pred::IUGT, s, seven);
        let odd = alu.bin(Bin::And, s, four);
        let odd = alu.cmp(pred::NE, odd, zero);
        let low_word = alu.select(odd, a, b);
        let high_word = alu.select(odd, fixed, sx);
        let word = alu.select(high, high_word, low_word);
        let n = alu.bin(Bin::And, s, three);
        let n = alu.bin(Bin::Shl, n, three);
        let x = alu.bin(Bin::LShr, word, n);
        let mut x = alu.bin(Bin::And, x, ff);
        if i > 0 {
            let at = alu.k(8 * i);
            x = alu.bin(Bin::Shl, x, at);
        }
        r = Some(match r {
            None => x,
            Some(r) => alu.bin(Bin::Or, r, x),
        });
    }
    r.expect("four bytes")
}

/// `regs[m0]`, or 0 when `M0` names no register of `regs` (`v_movrels_b32`): a tree of selects
/// on `M0`'s bits, `log2(regs.len())` deep, rather than a linear compare-and-select chain.
pub(super) fn indexed_read<A: Alu>(alu: &mut A, m0: A::V, regs: Vec<A::V>) -> A::V {
    let zero = alu.k(0);
    if regs.is_empty() {
        return zero;
    }
    let levels = regs.len().next_power_of_two().trailing_zeros();
    let (mut level, one) = (regs, alu.k(1));
    for bit in 0..levels {
        let at = alu.k(bit);
        let shifted = alu.bin(Bin::LShr, m0, at);
        let low = alu.bin(Bin::And, shifted, one);
        let set = alu.cmp(pred::NE, low, zero);
        level = level
            .chunks(2)
            .map(|pair| {
                let hi = pair.get(1).copied().unwrap_or(zero);
                alu.select(set, hi, pair[0])
            })
            .collect();
    }
    // Past the last power of two the tree covers: no register.
    let span = alu.k(1 << levels);
    let within = alu.cmp(pred::IULT, m0, span);
    alu.select(within, level[0], zero)
}

impl Lower<'_> {
    /// [`perm_constant`] in the block being lowered.
    pub(super) fn perm_constant(&mut self, a: V, b: V, sel: u32) -> V {
        let c = self.cur;
        perm_constant(&mut Emit { l: self, c }, a, b, sel)
    }

    /// [`perm_dynamic`] in the block being lowered; a selector that is a constant after all
    /// (moved through a scalar register) takes [`perm_constant`].
    pub(super) fn perm_dynamic(&mut self, a: V, b: V, sv: V) -> V {
        if let Some((_, sel)) = self.s.m.int_k(sv) {
            return self.perm_constant(a, b, sel as u32);
        }
        let c = self.cur;
        perm_dynamic(&mut Emit { l: self, c }, a, b, sv)
    }

    /// [`indexed_read`] in DXIL block `c`.
    pub(super) fn indexed_read(&mut self, c: usize, m0: V, regs: Vec<V>) -> V {
        indexed_read(&mut Emit { l: self, c }, m0, regs)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Alu, Bin, Byte, Plan, byte, indexed_read, perm_constant, perm_dynamic, plan, pred,
    };

    /// The [`Alu`] on numbers, counting the steps it takes (constants aside).
    #[derive(Default)]
    struct Model {
        steps: u32,
    }

    impl Alu for Model {
        type V = u32;
        fn k(&mut self, x: u32) -> u32 {
            x
        }
        fn bin(&mut self, op: Bin, a: u32, b: u32) -> u32 {
            self.steps += 1;
            match op {
                Bin::Shl => {
                    assert!(b < 32, "shift by {b}");
                    a << b
                }
                Bin::LShr => {
                    assert!(b < 32, "shift by {b}");
                    a >> b
                }
                Bin::AShr => {
                    assert!(b < 32, "shift by {b}");
                    ((a as i32) >> b) as u32
                }
                Bin::And => a & b,
                Bin::Or => a | b,
                other => panic!("{other:?} is not a step of these forms"),
            }
        }
        fn umin(&mut self, a: u32, b: u32) -> u32 {
            self.steps += 1;
            a.min(b)
        }
        fn cmp(&mut self, p: u8, a: u32, b: u32) -> u32 {
            self.steps += 1;
            u32::from(match p {
                pred::EQ => a == b,
                pred::NE => a != b,
                pred::IUGT => a > b,
                pred::IULT => a < b,
                other => panic!("predicate {other}"),
            })
        }
        fn select(&mut self, c: u32, t: u32, f: u32) -> u32 {
            self.steps += 1;
            assert!(c <= 1, "a select on {c}");
            if c == 1 { t } else { f }
        }
    }

    /// RDNA2's `v_perm_b32` of `src0` `a`, `src1` `b`.
    fn reference(a: u32, b: u32, sel: u32) -> u32 {
        let mut out = 0;
        for i in 0..4 {
            let s = sel >> (8 * i) & 0xFF;
            let byte = match s {
                0..=3 => b >> (8 * s) & 0xFF,
                4..=7 => a >> (8 * (s - 4)) & 0xFF,
                8..=11 => {
                    let src = if s < 10 { b } else { a };
                    let bit = if s.is_multiple_of(2) { 15 } else { 31 };
                    if src >> bit & 1 != 0 { 0xFF } else { 0 }
                }
                12 => 0,
                _ => 0xFF,
            };
            out |= byte << (8 * i);
        }
        out
    }

    /// Sources whose bytes and sign bits take every combination the selectors tell apart.
    const SOURCES: [(u32, u32); 6] = [
        (0x8142_F304, 0x1199_22FF),
        (0x0000_0000, 0xFFFF_FFFF),
        (0xFFFF_FFFF, 0x0000_0000),
        (0x7FFF_8000, 0x8000_7FFF),
        (0x0123_4567, 0x89AB_CDEF),
        (0xDEAD_BEEF, 0x0BAD_F00D),
    ];

    /// Every selector whose bytes are 0..=15 (every code a byte can mean), and a sample of
    /// bytes above.
    fn selectors() -> impl Iterator<Item = u32> {
        let nibbles =
            (0..1u32 << 16).map(|n| (0..4).fold(0, |s, i| s | (n >> (4 * i) & 0xF) << (8 * i)));
        let high = [
            0x80FF_0C03,
            0x10_20_30_40,
            0xFF_FF_FF_FF,
            0x0D0E_0F10,
            0x7F11_0610,
        ];
        nibbles.chain(high)
    }

    #[test]
    fn byte_classification_covers_all_selector_codes() {
        for j in 0..4u32 {
            assert_eq!(byte(j), Byte::Data(false, j));
            assert_eq!(byte(4 + j), Byte::Data(true, j));
        }
        assert_eq!(byte(8), Byte::Sign(false, false));
        assert_eq!(byte(9), Byte::Sign(false, true));
        assert_eq!(byte(10), Byte::Sign(true, false));
        assert_eq!(byte(11), Byte::Sign(true, true));
        assert_eq!(byte(12), Byte::Zero);
        for p in 13..=255u32 {
            assert_eq!(byte(p), Byte::Ones);
        }
    }

    #[test]
    fn a_constant_selector_is_bit_exact_for_every_selector_nibble() {
        for sel in selectors() {
            for &(a, b) in &SOURCES {
                let got = perm_constant(&mut Model::default(), a, b, sel);
                assert_eq!(
                    got,
                    reference(a, b, sel),
                    "sel {sel:#010x}, a {a:#010x}, b {b:#010x}"
                );
            }
        }
    }

    #[test]
    fn a_run_time_selector_is_bit_exact_for_every_selector_nibble() {
        for sel in selectors() {
            for &(a, b) in &SOURCES {
                let got = perm_dynamic(&mut Model::default(), a, b, sel);
                assert_eq!(
                    got,
                    reference(a, b, sel),
                    "sel {sel:#010x}, a {a:#010x}, b {b:#010x}"
                );
            }
        }
        // every byte value, in every position
        for s in 0..=255u32 {
            for i in 0..4 {
                let sel = 0x0C0C_0C0C & !(0xFF << (8 * i)) | s << (8 * i);
                for &(a, b) in &SOURCES {
                    assert_eq!(
                        perm_dynamic(&mut Model::default(), a, b, sel),
                        reference(a, b, sel),
                        "sel {sel:#010x}"
                    );
                }
            }
        }
    }

    #[test]
    fn bytes_of_one_source_moved_alike_merge_into_one_shift_and_mask() {
        // the identity of either source: no step at all
        assert_eq!(
            plan(0x0706_0504),
            Plan {
                moves: vec![(true, 0, u32::MAX)],
                ..Plan::default()
            }
        );
        let mut m = Model::default();
        assert_eq!(
            perm_constant(&mut m, 0x1234_5678, 0, 0x0706_0504),
            0x1234_5678
        );
        assert_eq!(m.steps, 0);
        // a funnel shift by a byte: two shifts and an OR, no masks (the shifts clear the rest)
        let mut m = Model::default();
        let (a, b) = (0x8142_F304, 0x1199_22FF);
        assert_eq!(
            perm_constant(&mut m, a, b, 0x0407_0605),
            reference(a, b, 0x0407_0605)
        );
        let mut m = Model::default();
        assert_eq!(
            perm_constant(&mut m, a, b, 0x0605_0403),
            reference(a, b, 0x0605_0403)
        );
        assert_eq!(m.steps, 3, "src0 << 8, src1 >> 24, or");
        // zero-extending a halfword: one mask
        let mut m = Model::default();
        assert_eq!(perm_constant(&mut m, a, b, 0x0C0C_0100), b & 0xFFFF);
        assert_eq!(m.steps, 1);
        // a sign fill of a whole dword: one shift pair, no mask
        let mut m = Model::default();
        assert_eq!(
            perm_constant(&mut m, a, b, 0x0B0B_0B0B),
            reference(a, b, 0x0B0B_0B0B)
        );
        assert_eq!(m.steps, 1, "src0 >> 31 (arithmetic)");
        // all zeros or all ones: a constant
        let mut m = Model::default();
        assert_eq!(perm_constant(&mut m, a, b, 0x0C0C_0C0C), 0);
        assert_eq!(perm_constant(&mut m, a, b, 0x0D0E_0FFF), u32::MAX);
        assert_eq!(m.steps, 0);
        // never more steps than the byte-by-byte form's minimum of three per byte
        for sel in selectors().step_by(97) {
            let mut m = Model::default();
            perm_constant(&mut m, a, b, sel);
            assert!(m.steps <= 4 * 3 + 3, "sel {sel:#010x}: {} steps", m.steps);
        }
    }

    /// The linear chain this replaces: `regs[m0]`, 0 past the end.
    fn chain(m0: u32, regs: &[u32]) -> u32 {
        regs.get(m0 as usize).copied().unwrap_or(0)
    }

    #[test]
    fn the_select_tree_reads_the_register_m0_names_and_zero_past_the_end() {
        for n in 0..=70usize {
            let regs: Vec<u32> = (0..n as u32).map(|r| 0x1000 + 7 * r + 1).collect();
            let m0s = (0..=2 * n as u32 + 3).chain([
                n.next_power_of_two() as u32,
                255,
                256,
                0x8000_0000,
                u32::MAX,
            ]);
            for m0 in m0s {
                let mut m = Model::default();
                let got = indexed_read(&mut m, m0, regs.clone());
                assert_eq!(got, chain(m0, &regs), "{n} registers, m0 = {m0:#x}");
            }
        }
    }

    #[test]
    fn the_select_tree_is_log_deep() {
        for n in [1usize, 2, 3, 8, 13, 64, 100, 255] {
            let regs: Vec<u32> = (0..n as u32).collect();
            let mut m = Model::default();
            indexed_read(&mut m, 3, regs);
            let levels = n.next_power_of_two().trailing_zeros();
            // per level: shift, and, compare, then one select per pair; and the bound check
            let selects: u32 = (0..levels).map(|l| (n as u32).div_ceil(1 << (l + 1))).sum();
            assert_eq!(m.steps, 3 * levels + selects + 2, "{n} registers");
            // the linear chain takes a compare and a select per register (and is n deep)
            assert!(
                n < 32 || m.steps < 2 * n as u32,
                "{n} registers: {} steps",
                m.steps
            );
        }
        assert_eq!(indexed_read(&mut Model::default(), 0, Vec::new()), 0);
    }

    mod lowered {
        use crate::native::{
            ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo,
            UsedResource,
        };
        use crate::{io, ir, resource, structure};

        const S_ENDPGM: u32 = 0xBF81_0000;

        const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
            0x7E00_0000 | vdst << 17 | op << 9 | src0
        }

        const fn vop3(op: u32, vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
            [0x35 << 26 | op << 16 | vdst, src0 | src1 << 9 | src2 << 18]
        }

        const V_PERM_B32: u32 = 0x344;

        /// A wave32 compute program of one thread: root constants in `s0..s3` moved to
        /// `v1..v4`, `body`, then `v0` stored to a raw buffer (its descriptor loaded to
        /// `s[8:11]`). Lowered (and validated where `dxil.dll` is found): the DXIL
        /// operations it calls.
        fn lowered(body: &[u32], vgprs: u16) -> Vec<String> {
            let mut words = vec![0xBE85_0380, 0xF408_0202, 0xFA00_0000]; // s_mov_b32 s5, 0; s_load_dwordx4 s[8:11], s[4:5]
            for i in 0..4 {
                words.push(vop1(0x01, i + 1, i));
            }
            words.extend_from_slice(body);
            words.extend([0xE070_0000, 0x8002_0000]); // buffer_store_dword v0, off, s[8:11]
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
                wave64: false,
                vgprs,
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
                    threads: [1, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))
                .expect("resource::track");
            let io = io::raise(&p, &native).expect("io::raise");
            let l = super::super::super::lower(&super::super::super::Parts {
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
            .expect("lower");
            let path = crate::emit::validator::Validator::default_path();
            match crate::emit::validator::Validator::load(path.as_deref()) {
                Ok(mut v) => v.validate(&mut l.dxil.clone()).expect("DXIL validation"),
                Err(e) if std::env::var_os("LARP_DXIL").is_some() => panic!("LARP_DXIL: {e}"),
                Err(_) => {}
            }
            super::super::super::int_image_load_tests::dxil_names(&l.dxil)
        }

        #[test]
        fn perm_b32_lowers_for_literal_register_and_run_time_selectors() {
            for sel in [
                0x0706_0504u32,
                0x0405_0607,
                0x0A0A_0504,
                0x0B09_080C,
                0x0C0D_0E0F,
                0x80FF_0C03,
            ] {
                // a literal selector
                let mut w = vop3(V_PERM_B32, 0, 256 + 1, 256 + 2, 0xFF).to_vec();
                w.push(sel);
                let ops = lowered(&w, 8);
                assert!(
                    !ops.iter().any(|o| o.starts_with("dx.op.binary")),
                    "{sel:#x}: {ops:?}"
                );
                // moved through a scalar register: the constant form still
                let mut w = vec![0xBE8C_03FF, sel]; // s_mov_b32 s12, sel
                w.extend(vop3(V_PERM_B32, 0, 256 + 1, 256 + 2, 12));
                let ops = lowered(&w, 8);
                assert!(
                    !ops.iter().any(|o| o.starts_with("dx.op.binary")),
                    "{sel:#x}: {ops:?}"
                );
            }
            // a selector known at run time: an unsigned minimum per byte (with `LARP_PERM_SHORT`)
            let ops = lowered(&vop3(V_PERM_B32, 0, 256 + 1, 256 + 2, 256 + 3), 8);
            assert_eq!(
                ops.iter().any(|o| o.starts_with("dx.op.binary.i32")),
                super::super::short_on(),
                "{ops:?}"
            );
        }

        #[test]
        fn movrels_lowers_as_a_select_tree() {
            for vgprs in [6u16, 10, 20, 130] {
                let last = u32::from(vgprs) - 1;
                let mut w = vec![
                    vop1(0x01, last, 0xFF), // v<last> = 7777
                    7777,
                    0xBEFC_0301,            // s_mov_b32 m0, s1
                    vop1(0x43, 0, 256 + 1), // v_movrels_b32 v0, v1
                ];
                w.push(vop1(0x01, 5, 256 + 1)); // v5 = v1
                lowered(&w, vgprs);
            }
        }
    }
}
