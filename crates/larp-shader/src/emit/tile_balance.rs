//! `CS_ShadowTileBalanceRTCost` (`7b2c3c1db2298f44`) with its tile loop
//! bounded as the console's array bounds it (`LARP_TILE_BALANCE_CLAMP`, on
//! unless `0`, `off` or `false`).
//!
//! The program (wave64, 8 x 6 threads, no LDS) first fills a 12-entry
//! register array, `v11..v22`, with slices 1 to 12 of a 3D texture, then reads
//! a range `(lo, hi)` from slice 0 and loops `for i in lo..=hi` reading entry
//! `i` (`v_movrels_b32` at 0x14e4). On the PC some lanes read ranges past 11 and
//! run to the compute loop cap; clamping `hi` to `min(hi, 11)` before the loop
//! entry test keeps every valid range (`hi <= 11`) bit-identical and limits
//! out-of-range lanes to at most 12 iterations:
//!
//! ```text
//! 0x114c  v_cmp_gt_u32 vcc, v28, v29   ->  v_min_u32 v29, 11, v29
//! 0x116c  v_mov_b32 v42, v32           ->  v_cmp_gt_u32 vcc, v28, v29
//! ```
//!
//! At `0x116c`, `v42` already holds `0` from `v32` at `0x112c` and is unmodified
//! between `0x114c` and `0x116c`; `vcc` and `v29` are unused between them and
//! `vcc` is first read by `s_or_b64` at `0x1170`. Both rewritten words are
//! single-dword VOP encodings, so no instruction moves.
//!
//! The rewrite fires only for that exact program: compute stage, wave64, the
//! exact code size, both expected machine words in place, and the container's
//! BLAKE3 prefix. Anything else is left byte-identical.
//!
//! GPL-3.0-or-later adaptation of larp-more-better v0.6.1 `emit/tile_balance.rs`,
//! ported to Tequila's `HwStage` / `NativeProgram` / `gfx10` types.

use crate::native::{HwStage, NativeProgram};

/// First 16 hex digits of the container's BLAKE3 hash (`7b2c3c1db2298f44`).
const PROGRAM: &str = "7b2c3c1db2298f44";
/// Console GFX10 code size in bytes.
const CODE_BYTES: usize = 11_648;
/// Loop entry test `v_cmp_gt_u32 vcc, v28, v29` (`lo > hi`).
const ENTRY_TEST: usize = 0x114c;
const ENTRY_TEST_WORD: u32 = 0x7d88_3b1c;
/// `v_mov_b32 v42, v32` (writes the `0` that `v42` already holds).
const SPARE: usize = 0x116c;
const SPARE_WORD: u32 = 0x7e54_0320;
/// `v_min_u32 v29, 11, v29` (VOP2 0x13, inline constant 11 = 128 + 11 as src0).
const CLAMP_WORD: u32 = 0x263a_3a8b;
/// Last valid index of the 12-entry `v11..v22` register array.
pub(crate) const LAST_INDEX: u32 = 11;
const _: () = assert!(CLAMP_WORD & 0x1ff == 128 + LAST_INDEX);
const _: () = assert!(ENTRY_TEST < SPARE && SPARE + 4 <= CODE_BYTES);

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `LARP_TILE_BALANCE_CLAMP` forced on or off for unit tests.
#[cfg(test)]
pub(crate) fn with_clamp<R>(on: bool, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&FORCED, Some(on), f)
}

/// `LARP_TILE_BALANCE_CLAMP`: on unless set to `0`, `off` or `false`.
fn clamp_on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::lower::env_switch_on("LARP_TILE_BALANCE_CLAMP"))
}

/// The little-endian word at byte `at`, if the code holds one there.
fn word(code: &[u8], at: usize) -> Option<u32> {
    let bytes = code.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

/// Whether `native` is the program's code (stage, wave size, size and both
/// machine words), before the container hash is checked.
fn code_matches(native: &NativeProgram) -> bool {
    native.stage == HwStage::Cs
        && native.wave64
        && native.code.len() == CODE_BYTES
        && word(&native.code, ENTRY_TEST) == Some(ENTRY_TEST_WORD)
        && word(&native.code, SPARE) == Some(SPARE_WORD)
}

/// Bounds `CS_ShadowTileBalanceRTCost`'s tile loop when enabled and `container`
/// matches `7b2c3c1db2298f44` with the expected machine-code words. Returns
/// `true` if the code was rewritten.
#[allow(dead_code)] // wired by the coordinator into `emit::native_program`
pub(crate) fn apply(container: &[u8], native: &mut NativeProgram) -> bool {
    let found = clamp_on()
        && code_matches(native)
        && blake3::hash(container).to_hex()[..16] == *PROGRAM;
    if found {
        clamp(&mut native.code);
    }
    found
}

/// Applies the two-word clamp rewrite to verified `CS_ShadowTileBalanceRTCost`
/// code. Code of any other size is left untouched.
pub(crate) fn clamp(code: &mut [u8]) {
    if code.len() != CODE_BYTES {
        return;
    }
    code[ENTRY_TEST..ENTRY_TEST + 4].copy_from_slice(&CLAMP_WORD.to_le_bytes());
    code[SPARE..SPARE + 4].copy_from_slice(&ENTRY_TEST_WORD.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx10;
    use crate::native::{ComputeIo, StageIo};

    fn names_at(code: &[u8]) -> (Option<&'static str>, Option<&'static str>) {
        let insts = gfx10::decode(code).unwrap();
        let at = |offset| insts.iter().find(|i| i.offset == offset).and_then(gfx10::Instruction::name);
        (at(ENTRY_TEST), at(SPARE))
    }

    /// `s_nop` filler ending in `s_endpgm`, with the two words in place.
    fn program() -> NativeProgram {
        let mut code: Vec<u8> = (0..CODE_BYTES / 4)
            .flat_map(|i| if i == CODE_BYTES / 4 - 1 { 0xbf81_0000u32 } else { 0xbf80_0000 }.to_le_bytes())
            .collect();
        code[ENTRY_TEST..ENTRY_TEST + 4].copy_from_slice(&ENTRY_TEST_WORD.to_le_bytes());
        code[SPARE..SPARE + 4].copy_from_slice(&SPARE_WORD.to_le_bytes());
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 80,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [8, 6, 1] }),
            code,
        }
    }

    #[test]
    fn only_the_program_is_bounded() {
        let mut native = program();
        let code = native.code.clone();
        assert!(code_matches(&native));
        assert!(!with_clamp(true, || apply(b"another container", &mut native)));
        assert_eq!(native.code, code);
        clamp(&mut native.code);
        assert_eq!(names_at(&native.code), (Some("v_min_u32"), Some("v_cmp_gt_u32")));
        assert_eq!(native.code[SPARE..SPARE + 4], code[ENTRY_TEST..ENTRY_TEST + 4]);
        // Nothing else moved: same size, every other byte identical.
        assert_eq!(native.code.len(), code.len());
        for (at, (a, b)) in native.code.iter().zip(&code).enumerate() {
            if !(ENTRY_TEST..ENTRY_TEST + 4).contains(&at) && !(SPARE..SPARE + 4).contains(&at) {
                assert_eq!(a, b, "byte {at:#x}");
            }
        }
    }

    #[test]
    fn clamp_encodes_valid_gfx10_and_keeps_every_boundary() {
        let before = program().code;
        let mut after = before.clone();
        clamp(&mut after);
        let old = gfx10::decode(&before).unwrap();
        let new = gfx10::decode(&after).unwrap();
        assert_eq!(
            old.iter().map(|i| (i.offset, i.words.len())).collect::<Vec<_>>(),
            new.iter().map(|i| (i.offset, i.words.len())).collect::<Vec<_>>()
        );
        let min = new.iter().find(|i| i.offset == ENTRY_TEST).unwrap();
        assert_eq!(min.words, [CLAMP_WORD]);
        assert_eq!(min.words[0] & 0x1ff, 128 + LAST_INDEX);
    }

    #[test]
    fn other_programs_are_never_touched() {
        // Wrong stage, wave size, size or words: the hash is never needed.
        let mut ps = program();
        ps.stage = HwStage::Ps;
        let mut w32 = program();
        w32.wave64 = false;
        let mut short = program();
        short.code.truncate(CODE_BYTES - 4);
        let mut other_word = program();
        other_word.code[SPARE] ^= 1;
        for mut native in [ps, w32, short, other_word] {
            let code = native.code.clone();
            assert!(!code_matches(&native));
            assert!(!with_clamp(true, || apply(b"any", &mut native)));
            assert_eq!(native.code, code);
        }
        // `clamp` leaves code of any other size alone, and `word` never reads
        // past the end.
        let mut tiny = vec![1u8, 2, 3];
        clamp(&mut tiny);
        assert_eq!(tiny, [1, 2, 3]);
        assert_eq!(word(&tiny, 0), None);
        assert_eq!(word(&tiny, usize::MAX), None);
    }

    #[test]
    fn switch_off_leaves_the_program() {
        let mut native = program();
        let code = native.code.clone();
        assert!(!with_clamp(false, || apply(b"another container", &mut native)));
        assert_eq!(native.code, code);
    }
}
