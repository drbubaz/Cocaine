//! Wave32 per-lane tile-list allocation patch for wave64 compute shaders.
//!
//! On 32-lane hosts, the two halves of a 64-lane console wave can reach a
//! shared tile-list allocation on different loop passes. A half without the
//! elected lane then takes slots reserved by another pass or wave, overwriting
//! earlier tiles. When a program matches the exact two-allocation pattern
//! (`buffer_atomic_add` `glc` at byte offsets 0 and 32 on the same buffer),
//! this rewrites both allocations so each active lane adds 1 and uses its own
//! atomic return value as its slot:
//!
//! ```text
//! v_cmpx_*                         ->  s_nop 0            (every active lane allocates)
//! s_bcnt1_i32_b64 s<count>, exec   ->  s_mov_b32 s<count>, 1
//! v_mbcnt_lo_u32_b32 v<lo>, ...    ->  v_mov_b32 v<lo>, 0
//! v_readfirstlane_b32 s<base>, v<r>->  s_mov_b32 s<base>, 0
//! v_mbcnt_hi_u32_b32 v<hi>, ...    ->  v_mov_b32 v<hi>, v<r>
//! ```
//!
//! The slot (`s<base> + v<hi>`) is then the lane's own atomic return value, so
//! every lane still gets a unique slot whichever host wave half it runs in.
//! Every rewritten instruction keeps its byte size (multi-dword encodings are
//! padded with `s_nop 0`), so no branch offset or later instruction moves.
//!
//! Anything that does not match exactly (another stage, wave32 code, a third
//! allocation, another buffer or offset, a clobbered result register, code
//! that does not decode) is left untouched.
//!
//! GPL-3.0-or-later adaptation of larp-more-better v0.6.1 `tile_alloc.rs`
//! (Wave32 tile-list allocation patch), ported to Tequila's `gfx10` decoder.
//! Gated by `LARP_TILE_BALANCE_CLAMP` (on unless `0`, `off` or `false`): the
//! switch is part of `crate::SWITCHES`, and so of the shader cache's key, which
//! a switch of this patch's own would not be.

use crate::HwStage;
use crate::gfx10::{Fields, Instruction, Operand};

/// Environment switch that turns the patch off (`0`, `off` or `false`).
const SWITCH: &str = "LARP_TILE_BALANCE_CLAMP";

const S_NOP: u32 = 0xBF80_0000;

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the patch forced on or off (tests on this thread only).
#[cfg(test)]
pub(crate) fn with_patch<R>(on: bool, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&FORCED, Some(on), f)
}

/// An on-by-default switch value: off for `0`, `off` or `false`.
fn switch_value(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        Some(s) => !(s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false")),
        None => true,
    }
}

/// Whether the patch is enabled (on by default).
fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_value(std::env::var(SWITCH).ok().as_deref()))
}

/// Applies the tile-list allocation patch when running for a 32-lane host.
/// Returns `true` if `code` was patched.
#[allow(dead_code)] // wired by the coordinator into `NativeProgram::patched_code`
pub(crate) fn patch_on(stage: HwStage, wave64: bool, code: &mut [u8]) -> bool {
    enabled() && crate::emit::host_uses_wave32() && patch_code(stage, wave64, code)
}

/// One matched allocation site and the instruction indices to rewrite.
struct Match {
    cmpx_idx: usize,
    bcnt_idx: usize,
    count_s: u8,
    res_v: u8,
    lo_idx: usize,
    lo_v: u8,
    rfl_idx: usize,
    base_s: u8,
    hi_idx: usize,
    hi_v: u8,
}

/// Checks `code` for the exact two-allocation wave64 compute pattern and
/// rewrites both allocations in place. Returns `true` if patched; otherwise
/// `code` is unchanged.
pub(crate) fn patch_code(stage: HwStage, wave64: bool, code: &mut [u8]) -> bool {
    if stage != HwStage::Cs || !wave64 {
        return false;
    }
    let Ok(insts) = crate::gfx10::decode(code) else {
        return false;
    };

    let mut atomics = Vec::new();
    for (idx, inst) in insts.iter().enumerate() {
        if inst.name() == Some("buffer_atomic_add")
            && let Fields::Buffer {
                data: Some(Operand::Vector { reg, dwords: 1 }),
                rsrc,
                offset,
                cache,
                ..
            } = inst.fields(wave64)
            && cache.glc
        {
            atomics.push((idx, reg, rsrc, offset));
        }
    }

    let [(idx0, res0, rsrc0, off0), (idx1, res1, rsrc1, off1)] = atomics[..] else {
        return false;
    };
    if rsrc0 != rsrc1 || !matches!((off0, off1), (0, 32) | (32, 0)) {
        return false;
    }

    let Some(m0) = match_site(&insts, wave64, idx0, res0) else {
        return false;
    };
    let Some(m1) = match_site(&insts, wave64, idx1, res1) else {
        return false;
    };
    // The two sites must not share an instruction (a rewrite of one would
    // then change what the other matched).
    let indices = |m: &Match| [m.cmpx_idx, m.bcnt_idx, m.lo_idx, m.rfl_idx, m.hi_idx];
    if indices(&m0).iter().any(|i| indices(&m1).contains(i)) {
        return false;
    }
    // Every rewrite must stay inside the code (the decoder guarantees it;
    // checked again so a malformed input can never panic here).
    let in_code = |m: &Match| {
        indices(m)
            .iter()
            .all(|&i| insts[i].offset + 4 * insts[i].words.len() <= code.len())
    };
    if !in_code(&m0) || !in_code(&m1) {
        return false;
    }

    apply_match(code, &insts, &m0);
    apply_match(code, &insts, &m1);
    true
}

fn is_skipped_preamble(inst: &Instruction) -> bool {
    inst.name()
        .is_some_and(|n| n == "s_nop" || n.starts_with("s_waitcnt"))
}

fn match_site(insts: &[Instruction], wave64: bool, add_idx: usize, res_v: u8) -> Option<Match> {
    // Four instructions before the atomic add, skipping s_nop and s_waitcnt*.
    let mut prev = [0usize; 4];
    let mut found = 0;
    let mut scan = add_idx;
    while scan > 0 && found < 4 {
        scan -= 1;
        if is_skipped_preamble(&insts[scan]) {
            continue;
        }
        prev[found] = scan;
        found += 1;
    }
    if found < 4 {
        return None;
    }
    let [mov_idx, bcnt_idx, branch_idx, cmpx_idx] = prev;

    // 1. v_mov_b32 v<result>, s<count>
    let count_s = match (insts[mov_idx].name(), insts[mov_idx].fields(wave64)) {
        (Some("v_mov_b32"), Fields::Valu(v))
            if v.sdwa.is_none()
                && v.dpp.is_none()
                && v.dst == Some(Operand::Vector { reg: res_v, dwords: 1 })
                && v.src.len() == 1 =>
        {
            match v.src[0] {
                Operand::Scalar { code, dwords: 1 } if code <= 105 => code,
                _ => return None,
            }
        }
        _ => return None,
    };

    // 2. s_bcnt1_i32_b64 s<count>, ...
    match (insts[bcnt_idx].name(), insts[bcnt_idx].fields(wave64)) {
        (
            Some("s_bcnt1_i32_b64"),
            Fields::Sop {
                dst: Some(Operand::Scalar { code, dwords: 1 }),
                ..
            },
        ) if code == count_s => {}
        _ => return None,
    }

    // 3. s_cbranch_execz
    if insts[branch_idx].name() != Some("s_cbranch_execz") {
        return None;
    }

    // 4. v_cmpx_*
    if !insts[cmpx_idx]
        .name()
        .is_some_and(|n| n.starts_with("v_cmpx_"))
    {
        return None;
    }

    // Within 10 instructions after the add: v_mbcnt_lo, v_readfirstlane_b32,
    // v_mbcnt_hi, v_add_nc_u32 with matching registers.
    let end = (add_idx + 11).min(insts.len());
    let mut lo: Option<(usize, u8)> = None;
    let mut rfl: Option<(usize, u8)> = None;
    let mut hi: Option<(usize, u8)> = None;
    let mut add_slot = false;

    for (i, inst) in insts.iter().enumerate().take(end).skip(add_idx + 1) {
        let name = inst.name().unwrap_or("");
        let Some((_, lo_v)) = lo else {
            if name == "v_mbcnt_lo_u32_b32"
                && let Fields::Valu(v) = inst.fields(wave64)
                && let Some(Operand::Vector { reg, dwords: 1 }) = v.dst
            {
                lo = Some((i, reg));
            }
            continue;
        };
        let Some((_, base_s)) = rfl else {
            if name == "v_readfirstlane_b32"
                && let Fields::Valu(v) = inst.fields(wave64)
                && let Some(Operand::Scalar { code, dwords: 1 }) = v.dst
                && code <= 105
                && v.src.first() == Some(&Operand::Vector { reg: res_v, dwords: 1 })
            {
                rfl = Some((i, code));
            }
            continue;
        };
        let Some((_, hi_v)) = hi else {
            if name == "v_mbcnt_hi_u32_b32"
                && let Fields::Valu(v) = inst.fields(wave64)
                && let Some(Operand::Vector { reg, dwords: 1 }) = v.dst
                && v.src.contains(&Operand::Vector { reg: lo_v, dwords: 1 })
            {
                hi = Some((i, reg));
            }
            continue;
        };
        if name == "v_add_nc_u32"
            && let Fields::Valu(v) = inst.fields(wave64)
            && v.src.contains(&Operand::Scalar { code: base_s, dwords: 1 })
            && v.src.contains(&Operand::Vector { reg: hi_v, dwords: 1 })
        {
            add_slot = true;
            break;
        }
    }

    let (lo_idx, lo_v) = lo?;
    let (rfl_idx, base_s) = rfl?;
    let (hi_idx, hi_v) = hi?;
    if !add_slot {
        return None;
    }

    // Nothing between the atomic add and v_mbcnt_hi writes `res_v`.
    if insts[add_idx + 1..hi_idx]
        .iter()
        .any(|inst| writes_vgpr(inst, wave64, res_v))
    {
        return None;
    }

    Some(Match {
        cmpx_idx,
        bcnt_idx,
        count_s,
        res_v,
        lo_idx,
        lo_v,
        rfl_idx,
        base_s,
        hi_idx,
        hi_v,
    })
}

fn overlaps_vgpr(op: Option<Operand>, target: u8) -> bool {
    matches!(
        op,
        Some(Operand::Vector { reg, dwords })
            if reg <= target && u16::from(target) < u16::from(reg) + u16::from(dwords)
    )
}

fn writes_vgpr(inst: &Instruction, wave64: bool, target: u8) -> bool {
    let name = inst.name().unwrap_or("");
    match inst.fields(wave64) {
        Fields::Valu(v) => overlaps_vgpr(v.dst, target),
        Fields::Vintrp { dst, .. } => overlaps_vgpr(Some(dst), target),
        Fields::Ds { dst, .. } => overlaps_vgpr(dst, target),
        Fields::Flat { dst, .. } => overlaps_vgpr(dst, target),
        Fields::Buffer { data, cache, .. } => {
            (name.contains("_load_") || (name.contains("_atomic_") && cache.glc))
                && overlaps_vgpr(data, target)
        }
        Fields::Image { data, cache, .. } => {
            (name.starts_with("image_load")
                || name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name.starts_with("image_get_")
                || (name.contains("_atomic_") && cache.glc))
                && overlaps_vgpr(Some(data), target)
        }
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } | Fields::Exp { .. } => false,
    }
}

/// Overwrites `inst` with the one-dword `word`, padding the rest of its
/// encoding with `s_nop 0` so its size is unchanged.
fn write_patched(code: &mut [u8], inst: &Instruction, word: u32) {
    let at = inst.offset;
    code[at..at + 4].copy_from_slice(&word.to_le_bytes());
    for i in 1..inst.words.len() {
        code[at + 4 * i..at + 4 * i + 4].copy_from_slice(&S_NOP.to_le_bytes());
    }
}

fn apply_match(code: &mut [u8], insts: &[Instruction], m: &Match) {
    // v_cmpx_* -> s_nop 0
    write_patched(code, &insts[m.cmpx_idx], S_NOP);
    // s_bcnt1_i32_b64 -> s_mov_b32 s<count>, 1
    write_patched(code, &insts[m.bcnt_idx], 0xBE80_0381 | (u32::from(m.count_s) << 16));
    // v_mbcnt_lo -> v_mov_b32 v<lo>, 0
    write_patched(code, &insts[m.lo_idx], 0x7E00_0280 | (u32::from(m.lo_v) << 17));
    // v_readfirstlane_b32 -> s_mov_b32 s<base>, 0
    write_patched(code, &insts[m.rfl_idx], 0xBE80_0380 | (u32::from(m.base_s) << 16));
    // v_mbcnt_hi -> v_mov_b32 v<hi>, v<result>
    write_patched(
        code,
        &insts[m.hi_idx],
        0x7E00_0300 | (u32::from(m.hi_v) << 17) | u32::from(m.res_v),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_words(out: &mut Vec<u8>, words: &[u32]) {
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    fn v_cmpx_ne_u32(src0_sgpr: u8, vsrc1: u8) -> u32 {
        // VOPC opcode 0xD5 (v_cmpx_ne_u32)
        (0x3E << 25) | (0xD5 << 17) | (u32::from(vsrc1) << 9) | u32::from(src0_sgpr)
    }

    fn s_cbranch_execz(rel_dwords: i16) -> u32 {
        (0x17F << 23) | (0x008 << 16) | u32::from(rel_dwords as u16)
    }

    fn s_bcnt1_i32_b64_exec(sdst: u8) -> u32 {
        // SOP1 opcode 0x010 (s_bcnt1_i32_b64), src0 = exec_lo (126)
        (0x17D << 23) | (u32::from(sdst) << 16) | (0x010 << 8) | 126
    }

    fn v_mov_b32_sgpr(vdst: u8, sgpr: u8) -> u32 {
        (0x3F << 25) | (u32::from(vdst) << 17) | (0x001 << 9) | u32::from(sgpr)
    }

    fn buffer_atomic_add_glc(vdata: u8, vaddr: u8, rsrc_sgpr_base: u8, offset: u16) -> [u32; 2] {
        // MUBUF opcode 0x032 (buffer_atomic_add), glc=1 (bit 14), offen=1 (bit 12)
        let w0 = (0x38 << 26) | (0x032 << 18) | (1 << 14) | (1 << 12) | u32::from(offset & 0xFFF);
        // soffset = 0 inline const (128), srsrc = rsrc_sgpr_base / 4
        let w1 = (128 << 24)
            | (u32::from(rsrc_sgpr_base >> 2) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        [w0, w1]
    }

    fn vop3_2src(opcode: u16, vdst: u8, src0: u16, src1: u16) -> [u32; 2] {
        let w0 = (0x35 << 26) | (u32::from(opcode) << 16) | u32::from(vdst);
        let w1 = (u32::from(src1) << 9) | u32::from(src0);
        [w0, w1]
    }

    fn v_readfirstlane_b32(sdst: u8, vsrc: u8) -> u32 {
        (0x3F << 25) | (u32::from(sdst) << 17) | (0x002 << 9) | (256 + u32::from(vsrc))
    }

    fn v_add_nc_u32_vop2(vdst: u8, ssrc0: u8, vsrc1: u8) -> u32 {
        // VOP2 opcode 0x25 (v_add_nc_u32)
        (0x25 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(ssrc0)
    }

    const S_WAITCNT_0: u32 = (0x17F << 23) | (0x00C << 16);
    const S_ENDPGM: u32 = (0x17F << 23) | (0x001 << 16);

    #[derive(Clone, Copy)]
    struct AllocRegs {
        count_s: u8,
        res_v: u8,
        lo_v: u8,
        base_s: u8,
        hi_v: u8,
        slot_v: u8,
    }

    fn append_alloc_block(out: &mut Vec<u8>, offset: u16, r: AllocRegs) {
        // v_cmpx_ne_u32 s2, v0 -> s_cbranch_execz +11 -> s_bcnt1 -> s_waitcnt -> v_mov -> buffer_atomic_add
        push_words(out, &[v_cmpx_ne_u32(2, 0)]);
        push_words(out, &[s_cbranch_execz(11)]);
        push_words(out, &[s_bcnt1_i32_b64_exec(r.count_s)]);
        push_words(out, &[S_WAITCNT_0]);
        push_words(out, &[v_mov_b32_sgpr(r.res_v, r.count_s)]);
        push_words(out, &buffer_atomic_add_glc(r.res_v, 1, 8, offset));
        push_words(out, &[S_WAITCNT_0]);
        push_words(out, &vop3_2src(0x365, r.lo_v, 126, 128)); // v_mbcnt_lo_u32_b32
        push_words(out, &[v_readfirstlane_b32(r.base_s, r.res_v)]);
        push_words(out, &vop3_2src(0x366, r.hi_v, 127, 256 + u16::from(r.lo_v))); // v_mbcnt_hi_u32_b32
        push_words(out, &[v_add_nc_u32_vop2(r.slot_v, r.base_s, r.hi_v)]);
    }

    const SITE_0: AllocRegs = AllocRegs { count_s: 10, res_v: 4, lo_v: 5, base_s: 11, hi_v: 6, slot_v: 7 };
    const SITE_1: AllocRegs = AllocRegs { count_s: 12, res_v: 14, lo_v: 15, base_s: 13, hi_v: 16, slot_v: 17 };

    fn build_sample_program() -> Vec<u8> {
        let mut code = Vec::new();
        append_alloc_block(&mut code, 0, SITE_0);
        append_alloc_block(&mut code, 32, SITE_1);
        push_words(&mut code, &[S_ENDPGM]);
        code
    }

    #[test]
    fn patches_matching_wave64_compute_program() {
        let mut code = build_sample_program();
        assert!(patch_code(HwStage::Cs, true, &mut code));

        let insts = crate::gfx10::decode(&code).expect("patched code decodes");
        let names_and_fields: Vec<(&str, Fields)> = insts
            .iter()
            .map(|i| (i.name().unwrap_or(""), i.fields(true)))
            .collect();

        for gone in ["s_bcnt1_i32_b64", "v_mbcnt_lo_u32_b32", "v_readfirstlane_b32", "v_mbcnt_hi_u32_b32"] {
            assert!(!names_and_fields.iter().any(|(n, _)| *n == gone), "{gone}");
        }
        assert!(!names_and_fields.iter().any(|(n, _)| n.starts_with("v_cmpx_")));
        // Both atomics stay where they were.
        assert_eq!(names_and_fields.iter().filter(|(n, _)| *n == "buffer_atomic_add").count(), 2);

        let has_sop = |dst_s: u8, val: u8| {
            names_and_fields.iter().any(|(n, f)| {
                *n == "s_mov_b32"
                    && matches!(
                        f,
                        Fields::Sop { dst: Some(Operand::Scalar { code, dwords: 1 }), src, .. }
                            if *code == dst_s && src.as_slice() == [Operand::Const(128 + val)]
                    )
            })
        };
        assert!(has_sop(10, 1));
        assert!(has_sop(11, 0));
        assert!(has_sop(12, 1));
        assert!(has_sop(13, 0));

        let has_vmov = |dst_v: u8, src: Operand| {
            names_and_fields.iter().any(|(n, f)| {
                *n == "v_mov_b32"
                    && matches!(
                        f,
                        Fields::Valu(v)
                            if v.dst == Some(Operand::Vector { reg: dst_v, dwords: 1 }) && v.src == [src]
                    )
            })
        };
        assert!(has_vmov(5, Operand::Const(128)));
        assert!(has_vmov(15, Operand::Const(128)));
        assert!(has_vmov(6, Operand::Vector { reg: 4, dwords: 1 }));
        assert!(has_vmov(16, Operand::Vector { reg: 14, dwords: 1 }));
    }

    #[test]
    fn patch_preserves_size_and_every_instruction_boundary() {
        let before = build_sample_program();
        let mut after = before.clone();
        assert!(patch_code(HwStage::Cs, true, &mut after));
        assert_eq!(before.len(), after.len());
        let old = crate::gfx10::decode(&before).unwrap();
        let new = crate::gfx10::decode(&after).unwrap();
        // Every original instruction boundary is still one, every patched
        // dword decodes, and nothing else changed byte for byte.
        for inst in &old {
            assert!(new.iter().any(|n| n.offset == inst.offset), "boundary {:#x}", inst.offset);
        }
        for inst in &new {
            assert!(inst.name().is_some(), "undecodable word at {:#x}", inst.offset);
        }
        let touched: Vec<usize> = old
            .iter()
            .filter(|i| {
                let end = i.offset + 4 * i.words.len();
                before[i.offset..end] != after[i.offset..end]
            })
            .map(|i| i.offset)
            .collect();
        // Five instructions per site.
        assert_eq!(touched.len(), 10, "{touched:x?}");
        // Patching twice changes nothing more (the pattern is gone).
        let mut again = after.clone();
        assert!(!patch_code(HwStage::Cs, true, &mut again));
        assert_eq!(again, after);
    }

    #[test]
    fn skips_non_matching_programs() {
        let base = build_sample_program();

        // Wrong stage or wave32.
        for (stage, wave64) in [(HwStage::Ps, true), (HwStage::Vs, true), (HwStage::Cs, false)] {
            let mut code = base.clone();
            assert!(!patch_code(stage, wave64, &mut code));
            assert_eq!(code, base);
        }

        // Wrong offset (16 instead of 32).
        let mut wrong_off = Vec::new();
        append_alloc_block(&mut wrong_off, 0, SITE_0);
        append_alloc_block(&mut wrong_off, 16, SITE_1);
        push_words(&mut wrong_off, &[S_ENDPGM]);
        let orig = wrong_off.clone();
        assert!(!patch_code(HwStage::Cs, true, &mut wrong_off));
        assert_eq!(wrong_off, orig);

        // A single allocation, or three.
        let mut one = Vec::new();
        append_alloc_block(&mut one, 0, SITE_0);
        push_words(&mut one, &[S_ENDPGM]);
        let orig = one.clone();
        assert!(!patch_code(HwStage::Cs, true, &mut one));
        assert_eq!(one, orig);
        let mut three = Vec::new();
        append_alloc_block(&mut three, 0, SITE_0);
        append_alloc_block(&mut three, 32, SITE_1);
        append_alloc_block(&mut three, 32, AllocRegs { count_s: 20, res_v: 24, lo_v: 25, base_s: 21, hi_v: 26, slot_v: 27 });
        push_words(&mut three, &[S_ENDPGM]);
        let orig = three.clone();
        assert!(!patch_code(HwStage::Cs, true, &mut three));
        assert_eq!(three, orig);

        // Different rsrc on second allocation.
        let mut diff_rsrc = Vec::new();
        append_alloc_block(&mut diff_rsrc, 0, SITE_0);
        push_words(&mut diff_rsrc, &[v_cmpx_ne_u32(2, 0), s_cbranch_execz(11)]);
        push_words(&mut diff_rsrc, &[s_bcnt1_i32_b64_exec(12), S_WAITCNT_0, v_mov_b32_sgpr(14, 12)]);
        push_words(&mut diff_rsrc, &buffer_atomic_add_glc(14, 1, 12, 32));
        push_words(&mut diff_rsrc, &[S_WAITCNT_0]);
        push_words(&mut diff_rsrc, &vop3_2src(0x365, 15, 126, 128));
        push_words(&mut diff_rsrc, &[v_readfirstlane_b32(13, 14)]);
        push_words(&mut diff_rsrc, &vop3_2src(0x366, 16, 127, 256 + 15));
        push_words(&mut diff_rsrc, &[v_add_nc_u32_vop2(17, 13, 16), S_ENDPGM]);
        let orig = diff_rsrc.clone();
        assert!(!patch_code(HwStage::Cs, true, &mut diff_rsrc));
        assert_eq!(diff_rsrc, orig);

        // Clobbering v<result> between buffer_atomic_add and v_mbcnt_hi (lo_v == res_v).
        let mut clobber = Vec::new();
        append_alloc_block(&mut clobber, 0, AllocRegs { lo_v: 4, ..SITE_0 });
        append_alloc_block(&mut clobber, 32, SITE_1);
        push_words(&mut clobber, &[S_ENDPGM]);
        let orig = clobber.clone();
        assert!(!patch_code(HwStage::Cs, true, &mut clobber));
        assert_eq!(clobber, orig);
    }

    #[test]
    fn malformed_code_is_left_alone() {
        for code in [Vec::new(), vec![0xff], vec![0xff, 0xff, 0xff, 0xff, 0x01]] {
            let mut c = code.clone();
            assert!(!patch_code(HwStage::Cs, true, &mut c));
            assert_eq!(c, code);
        }
        // A truncated program (the last dword of the second site cut off).
        let mut cut = build_sample_program();
        cut.truncate(cut.len() - 6);
        let orig = cut.clone();
        assert!(!patch_code(HwStage::Cs, true, &mut cut));
        assert_eq!(cut, orig);
    }

    #[test]
    fn switch_gates_the_host_patch() {
        assert!(switch_value(None));
        assert!(switch_value(Some("1")));
        for off in ["0", "off", "OFF", "false", " False "] {
            assert!(!switch_value(Some(off)), "{off}");
        }
        let base = build_sample_program();
        let mut code = base.clone();
        assert!(!with_patch(false, || patch_on(HwStage::Cs, true, &mut code)));
        assert_eq!(code, base);
    }
}
