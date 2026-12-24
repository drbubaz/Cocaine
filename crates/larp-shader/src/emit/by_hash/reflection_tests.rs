//! Ultra GI reflection rules, adapted from MarkPorohnja's VODKA #902 tests.
//! Exercise the same compiled tables as lowering and cache lookup, without game files.
use super::{Feed, LDS_BYTES, code_rules_for, feed_code, lds_bytes, lds_rule};
use crate::native::ComputeIo;

const OPAQUE: u64 = 0x425f_4f8e_ab8c_7578; // 71883e40620a567a
const ALPHA: u64 = 0x4a91_3b36_d8c4_f41d; // 34992f2b65a789a5
const TR1_OPAQUE_STATS: u64 = 0x7e3c_ed6b_269c_dc97; // 0ffd3b911e35e7d0
const TR1_OPAQUE: u64 = 0x1b47_fc62_14f0_1eab; // 6547aeeef562cc81
const TR1_WATER: u64 = 0x9182_a516_b505_e2ab; // cdaa46da629ca631
const STD: u64 = 0x5760_82ff_a6c8_171c; // 63381c3250b287fa
const FULL: u64 = 0x0af3_8db4_05c5_9ec3; // ff6fdf23ce0b9048
const WATER: u64 = 0x50dd_1599_dd20_8467; // 9a33a94e28209a2f

fn length(fnv: u64) -> usize {
    match fnv {
        OPAQUE | TR1_OPAQUE_STATS => 8512,
        ALPHA => 9728,
        TR1_OPAQUE => 7168,
        TR1_WATER => 6272,
        STD => 5504,
        FULL => 14336,
        WATER => 78528,
        _ => unreachable!(),
    }
}

#[test]
fn reflection_rules_match_only_the_stored_code_and_key_their_lds() {
    let header = ComputeIo {
        rsrc2: 3 << 15,
        threads: [8, 8, 1],
    };
    for &(len, fnv, bytes) in LDS_BYTES {
        assert!(code_rules_for(len, fnv).any(|r| r.every_host));
        assert!(bytes != 0 && bytes.is_multiple_of(512) && bytes <= 32 * 1024);
        assert_eq!(
            LDS_BYTES
                .iter()
                .filter(|e| (e.0, e.1) == (len, fnv))
                .count(),
            1
        );
    }
    for (fnv, count, allocation) in [
        (OPAQUE, 10, Some(4608)),
        (ALPHA, 15, Some(4608)),
        (TR1_OPAQUE_STATS, 10, Some(4608)),
        (TR1_OPAQUE, 10, Some(4608)),
        (TR1_WATER, 12, Some(4608)),
        (STD, 11, None),
        (FULL, 11, None),
        (WATER, if super::water_taps_enabled() { 7 } else { 5 }, None),
    ] {
        let len = length(fnv);
        assert_eq!(lds_rule(len, fnv), allocation);
        let mut occupied = vec![false; len];
        let mut expected = Feed(blake3::Hasher::new());
        assert_eq!(code_rules_for(len, fnv).count(), count);
        // The head and the UV-bias / water-setup blocks have unused words padded with s_nop.
        // Every other replacement must fit exactly, without erasing the next instruction.
        for r in code_rules_for(len, fnv) {
            assert!(r.every_host);
            assert_eq!((r.from % 4, r.to % 4), (0, 0));
            let padding = match (fnv, r.from) {
                (STD | FULL, 0) => 3,
                (STD | FULL, 0x98) => 3,
                (WATER, 0x88) => 16,
                (WATER, 0x11e8c) => 1,
                _ => 0,
            };
            assert_eq!(r.to, r.from + 4 * (r.words.len() + padding));
            assert!(!occupied[r.from..r.to].contains(&true));
            occupied[r.from..r.to].fill(true);
            for v in [
                1,
                len as u64,
                fnv,
                r.from as u64,
                r.to as u64,
                r.words.len() as u64,
            ] {
                expected.u64(v);
            }
            for &word in r.words {
                expected.u32(word);
            }
            expected.bool(true);
        }
        if let Some(bytes) = allocation {
            expected.u64(10);
            expected.u32(bytes);
        }
        let mut actual = Feed(blake3::Hasher::new());
        assert!(feed_code(&mut actual, len, fnv));
        assert_eq!(actual.0.finalize(), expected.0.finalize());
        for (n, hash) in [(len + 4, fnv), (len, fnv ^ 1)] {
            let mut empty = Feed(blake3::Hasher::new());
            assert!(!feed_code(&mut empty, n, hash));
            assert_eq!(empty.0.finalize(), blake3::hash(&[]));
        }
        let mut unrelated = vec![0; len];
        assert_eq!(lds_bytes(&unrelated, &header), 1536);
        super::replace_code(&mut unrelated);
        assert_eq!(unrelated, vec![0; len]);
    }
}

fn resolve_words(fnv: u64) -> Vec<u32> {
    code_rules_for(length(fnv), fnv)
        .flat_map(|r| r.words.iter().copied())
        .collect()
}

#[test]
fn the_cache_has_sixteen_entries_a_column() {
    for (fnv, at) in [
        (
            OPAQUE,
            &[
                0x2a8, 0x3a8, 0x478, 0x668, 0x7e8, 0x868, 0x938, 0xa08, 0xad8, 0xba4,
            ][..],
        ),
        (
            ALPHA,
            &[
                0x2d0, 0x39c, 0x470, 0x8c8, 0xa48, 0xab0, 0xb6c, 0xbd0, 0xc98, 0xd00, 0xdd8,
                0x1008, 0x1020, 0x12b8, 0x12d0,
            ][..],
        ),
        (
            TR1_OPAQUE_STATS,
            &[
                0x230, 0x330, 0x400, 0x5a0, 0x710, 0x770, 0x840, 0x910, 0x9e0, 0xab0,
            ][..],
        ),
        (
            TR1_OPAQUE,
            &[
                0x220, 0x320, 0x3f0, 0x594, 0x700, 0x760, 0x830, 0x900, 0x9d0, 0xaa0,
            ][..],
        ),
        (
            TR1_WATER,
            &[
                0x210, 0x2b4, 0x388, 0x688, 0x838, 0x8a0, 0x978, 0xa50, 0xad0, 0xb38, 0xc10,
                0xce8,
            ][..],
        ),
    ] {
        assert!(
            code_rules_for(length(fnv), fnv)
                .map(|r| r.from)
                .eq(at.iter().copied())
        );
    }
    // 71883e40620a567a: the fill's (x, y) and entry, the position's store and the
    // test of three passes, then the reads (the pixel's own entry, a column's, and
    // the five positions).
    assert_eq!(
        text(&resolve_words(OPAQUE)),
        [
            "v_and_b32 v11, 15, v7",
            "v_lshrrev_b32 v12, 4, v7",
            "v_lshl_add_u32 v11, v11, 4, v12",
            "ds_write_b32 v19, v12 offset:3332",
            "v_cmpx_le_u32 exec, lit(0x00000080), v7",
            "v_lshl_add_u32 v6, v12, 4, v11",
            "v_add_lshl_u32 v39, s12, v12, 4",
            "ds_read_b32 v43, v43 offset:3332",
            "ds_read_b32 v43, v43 offset:3332",
            "ds_read_b32 v43, v43 offset:3332",
            "ds_read_b32 v43, v43 offset:3332",
            "ds_read_b32 v42, v42 offset:3332",
        ]
    );
    // 34992f2b65a789a5: the same, with its nine `<< 3` of an x.
    assert_eq!(
        text(&resolve_words(ALPHA)),
        [
            "v_and_b32 v14, 15, v6",
            "v_lshrrev_b32 v15, 4, v6",
            "v_lshl_add_u32 v14, v14, 4, v15",
            "ds_write_b32 v21, v15 offset:3332",
            "v_cmpx_le_u32 exec, lit(0x00000080), v6",
            "v_lshl_add_u32 v9, v7, 4, v8",
            "v_add_lshl_u32 v27, v27, v7, 4",
            "ds_read_b32 v30, v30 offset:3332",
            "v_lshl_add_u32 v30, v27, 4, v8",
            "ds_read_b32 v30, v30 offset:3332",
            "v_add_lshl_u32 v28, v28, v7, 4",
            "ds_read_b32 v30, v30 offset:3332",
            "v_lshlrev_b32 v26, 4, v23",
            "v_lshlrev_b32 v25, 4, v24",
            "v_lshlrev_b32 v31, 4, v31",
            "ds_read_b32 v27, v27 offset:3332",
            "v_lshlrev_b32 v31, 4, v31",
            "ds_read_b32 v27, v27 offset:3332",
        ]
    );
    // 0ffd3b911e35e7d0: CS_TemporalResolve1_Opaque_FrameStatistics.
    assert_eq!(
        text(&resolve_words(TR1_OPAQUE_STATS)),
        [
            "v_and_b32 v11, 15, v1",
            "v_lshrrev_b32 v12, 4, v1",
            "v_lshl_add_u32 v11, v11, 4, v12",
            "ds_write_b32 v19, v12 offset:3332",
            "v_cmpx_le_u32 exec, lit(0x00000080), v1",
            "v_lshl_add_u32 v1, v12, 4, v13",
            "v_add_lshl_u32 v25, s7, v12, 4",
            "ds_read_b32 v30, v30 offset:3332",
            "ds_read_b32 v30, v30 offset:3332",
            "ds_read_b32 v30, v30 offset:3332",
            "ds_read_b32 v30, v30 offset:3332",
            "ds_read_b32 v32, v32 offset:3332",
        ]
    );
    // 6547aeeef562cc81: CS_TemporalResolve1_Opaque.
    assert_eq!(
        text(&resolve_words(TR1_OPAQUE)),
        [
            "v_and_b32 v11, 15, v8",
            "v_lshrrev_b32 v12, 4, v8",
            "v_lshl_add_u32 v11, v11, 4, v12",
            "ds_write_b32 v19, v12 offset:3332",
            "v_cmpx_le_u32 exec, lit(0x00000080), v8",
            "v_lshl_add_u32 v8, v6, 4, v7",
            "v_add_lshl_u32 v29, s7, v6, 4",
            "ds_read_b32 v33, v33 offset:3332",
            "ds_read_b32 v33, v33 offset:3332",
            "ds_read_b32 v33, v33 offset:3332",
            "ds_read_b32 v33, v33 offset:3332",
            "ds_read_b32 v32, v32 offset:3332",
        ]
    );
    // cdaa46da629ca631: CS_TemporalResolve1_Water (2x unrolled X column loop, 6 position reads).
    assert_eq!(
        text(&resolve_words(TR1_WATER)),
        [
            "v_and_b32 v12, 15, v9",
            "v_lshrrev_b32 v13, 4, v9",
            "v_lshl_add_u32 v12, v12, 4, v13",
            "ds_write_b32 v19, v13 offset:3332",
            "v_cmpx_le_u32 exec, lit(0x00000080), v9",
            "v_lshl_add_u32 v6, v8, 4, v9",
            "v_add_lshl_u32 v29, s7, v8, 4",
            "ds_read_b32 v33, v33 offset:3332",
            "ds_read_b32 v33, v33 offset:3332",
            "ds_read_b32 v32, v32 offset:3332",
            "v_add_lshl_u32 v29, s7, v8, 4",
            "ds_read_b32 v33, v33 offset:3332",
            "ds_read_b32 v33, v33 offset:3332",
            "ds_read_b32 v32, v32 offset:3332",
        ]
    );
}

/// The positions start behind the colours of entries 0..255 (three dwords each from
/// byte 260, which the rules leave where they are) and end inside the program's LDS.
#[test]
fn the_cache_fits_its_lds() {
    for (fnv, expected_count) in [
        (OPAQUE, 6),
        (ALPHA, 6),
        (TR1_OPAQUE_STATS, 6),
        (TR1_OPAQUE, 6),
        (TR1_WATER, 7),
    ] {
        let offsets: Vec<u32> = text(&resolve_words(fnv))
            .iter()
            .filter(|t| t.starts_with("ds_"))
            .map(|t| t.rsplit("offset:").next().unwrap().parse().unwrap())
            .collect();
        let positions = offsets[0];
        assert_eq!(
            offsets.len(),
            expected_count,
            "{fnv}: position store + reads count"
        );
        assert!(
            offsets.iter().all(|&o| o == positions),
            "{fnv}: {offsets:?}"
        );
        assert!(
            positions.is_multiple_of(4) && positions >= 260 + 12 * 256,
            "{fnv}: positions at {positions}"
        );
        assert!(
            positions + 4 * 256 <= lds_rule(length(fnv), fnv).unwrap(),
            "{fnv}: {} bytes of LDS",
            lds_rule(length(fnv), fnv).unwrap()
        );
    }
}

/// The rules of the tiles: where each starts, and its instructions ([`text_at`]).
fn tile_rules(fnv: u64) -> Vec<(usize, Vec<String>)> {
    code_rules_for(length(fnv), fnv)
        .filter(|r| matches!(r.from, 0x0 | 0x64 | 0xf0 | 0x29c | 0x2a8 | 0x14dc | 0x376c))
        .map(|r| (r.from, text_at(r.from, r.words)))
        .collect()
}

/// The rules of a spatial filter's full-res gather4 UV bias and store gating.
fn filter_rule(fnv: u64, from: usize) -> &'static super::Code {
    code_rules_for(length(fnv), fnv)
        .find(|r| r.from == from)
        .unwrap()
}

/// `words` in SP3 syntax (both programs are of 64-lane waves).
fn text(words: &[u32]) -> Vec<String> {
    text_at(0, words)
}

/// `words`, which start at `at` in their program, in SP3 syntax, with a branch as its
/// name and its target's place in the program (`s_branch 0xc0`): a branch's word holds
/// the distance in words from the instruction after it.
fn text_at(at: usize, words: &[u32]) -> Vec<String> {
    const S_NOP: u32 = 0xBF80_0000;
    let own = |w: u32| matches!(w >> 16, 0xBF81 | 0xBF82 | 0xBF84 | 0xBF85 | 0xBF87);
    // None of these rules' words is an instruction's second: each is decoded alone.
    let plain: Vec<u32> = words
        .iter()
        .map(|&w| if own(w) { S_NOP } else { w })
        .collect();
    let mut bytes: Vec<u8> = plain.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend(0xBF81_0000u32.to_le_bytes()); // s_endpgm, so the decoder ends there
    let insts = crate::gfx10::decode(&bytes).unwrap();
    let mut out: Vec<String> = insts[..insts.len() - 1]
        .iter()
        .map(|i| i.text(true))
        .collect();
    // A word of the decoder's own text for each word that is an instruction of its own;
    // a two-word instruction (the stores' rules have them) is one line, and none of
    // those rules has a branch.
    if words.iter().any(|&w| own(w)) {
        assert_eq!(
            out.len(),
            words.len(),
            "a branch among instructions of two words"
        );
        for (k, &w) in words.iter().enumerate().filter(|(_, w)| own(**w)) {
            let to = (at + 4 * k + 4).wrapping_add_signed(4 * isize::from(w as u16 as i16));
            out[k] = match w >> 16 {
                0xBF81 => "s_endpgm".to_owned(),
                0xBF82 => format!("s_branch {to:#x}"),
                0xBF84 => format!("s_cbranch_scc0 {to:#x}"),
                0xBF85 => format!("s_cbranch_scc1 {to:#x}"),
                0xBF87 => format!("s_cbranch_vccnz {to:#x}"),
                _ => unreachable!(),
            };
        }
    }
    out
}

#[test]
fn the_stores_shift_by_s90() {
    for (fnv, inv_x, inv_y, gather_at, v15_at, skip_at, store4_at, store4_lbl, v15_src, v8_reg, v23_reg) in [
        (STD, "s58", "s59", 0x254, 0x13ac, 0x13bc, 0x14a4, "0x1488", "v7", "v8", "v23"),
        (FULL, "s70", "s71", 0x260, 0x363c, 0x364c, 0x3734, "0x3718", "v10", "v11", "v19"),
    ] {
        assert_eq!(text(filter_rule(fnv, 0xcc).words), ["s_sub_i32 s90, 2, s6"]);
        assert_eq!(
            text(filter_rule(fnv, 0x98).words),
            [
                format!("s_sub_i32 s97, {inv_x}, lit(0x00800000)"),
                format!("s_sub_i32 s98, {inv_y}, lit(0x00800000)"),
                "s_cmp_eq_u32 s6, 2".to_owned(),
                "s_cselect_b32 s97, s97, 0".to_owned(),
                "s_cselect_b32 s98, s98, 0".to_owned(),
            ]
        );
        assert_eq!(
            text(filter_rule(fnv, gather_at).words),
            [
                format!("v_fma_f32 v2, {inv_x}, v7, s97"),
                format!("v_fma_f32 v3, {inv_y}, v8, s98"),
                "s_mov_b32 s3, 0".to_owned(),
                "image_gather4_lz v[2:5], v[2:3], s[8:15], s[0:3] dmask:0x2 dim:SQ_RSRC_IMG_2D"
                    .to_owned(),
            ]
        );
        assert_eq!(
            text(filter_rule(fnv, v15_at).words),
            [
                format!("v_cmp_ne_u32 vcc, 0, {v15_src}"),
                "v_cndmask_b32 v10, 1.0, -1.0, vcc".to_owned(),
                format!("v_mul_legacy_f32 v15, {v23_reg}, v10"),
            ]
        );
        assert_eq!(
            text_at(skip_at, filter_rule(fnv, skip_at).words),
            [
                "s_cmp_eq_u32 s90, 0".to_owned(),
                format!("s_cbranch_scc1 {store4_lbl}"),
                format!("v_and_b32 {v8_reg}, 4, v2"),
                "s_mov_b64 s[0:1], exec".to_owned(),
                "v_cmpx_ne_u32 exec, 0, v2".to_owned(),
                format!("v_cmpx_eq_u32 exec, 0, {v8_reg}"),
            ]
        );
        assert_eq!(
            text(filter_rule(fnv, store4_at).words),
            ["v_lshlrev_b32 v3, s90, v1", "v_lshlrev_b32 v2, s90, v0"]
        );
    }
}

/// With `s90` = 1 (half resolution: `s6` is 1) `s97`/`s98` are 0, the branch falls through to
/// all four stores at `(2*x + i, 2*y + j)`. With `s90` = 0 (full resolution: `s6` is 2),
/// `s97`/`s98` bias the gather4 UV by `+0.5 / size` (placing `w` = `v5` cleanly on `(x, y)`),
/// the branch skips the three neighbour stores, and Store 4 writes strictly to `(x, y)`.
#[test]
fn a_texel_is_stored_at_its_pixels() {
    for (fnv, inv_x, inv_y, skip_at, store4_at) in [
        (STD, "s58", "s59", 0x13bc, 0x14a4),
        (FULL, "s70", "s71", 0x364c, 0x3734),
    ] {
        let bias = text(filter_rule(fnv, 0x98).words);
        let mk_s90 = text(filter_rule(fnv, 0xcc).words);
        let skip = text_at(skip_at, filter_rule(fnv, skip_at).words);
        let store4 = text(filter_rule(fnv, store4_at).words);
        for (w, h) in [(1920u32, 1080u32), (2656, 1104), (3840, 2160)] {
            for s6 in [1u32, 2] {
                let mut lane = Lane::default();
                let inv_w = 1.0f32 / (w as f32 / (3 - s6) as f32);
                let inv_h = 1.0f32 / (h as f32 / (3 - s6) as f32);
                lane.r.insert("s6".to_owned(), s6);
                lane.r.insert(inv_x.to_owned(), inv_w.to_bits());
                lane.r.insert(inv_y.to_owned(), inv_h.to_bits());
                for inst in bias.iter().chain(&mk_s90) {
                    lane.run(inst);
                }
                let s90 = lane.get("s90");
                assert_eq!(s90, 2 - s6);
                let bx = f32::from_bits(lane.get("s97"));
                let by = f32::from_bits(lane.get("s98"));
                if s6 == 1 {
                    assert_eq!((bx, by), (0.0, 0.0));
                } else {
                    assert_eq!((bx, by), (0.5 * inv_w, 0.5 * inv_h));
                    // Verify gather4 texel coord lands at x + 0.5 for corner and edge pixels.
                    for x in [0u32, 1, w / 2, w - 1] {
                        let u = inv_w.mul_add(x as f32 + 0.5, bx);
                        let t = (u as f64) * (w as f64) - 0.5;
                        assert_eq!(t.floor() as u32, x, "w={w} x={x} t={t}");
                    }
                }
                lane.run(&skip[0]); // s_cmp_eq_u32 s90, 0
                assert_eq!(lane.scc, s6 == 2, "full-res must skip neighbour stores 1..3");
                for (x, y) in [(0u32, 0u32), (1, 0), (257, 129), (1327, 551), (w - 1, h - 1)] {
                    lane.r.insert("v0".to_owned(), x);
                    lane.r.insert("v1".to_owned(), y);
                    for inst in &store4 {
                        lane.run(inst);
                    }
                    let got = (lane.get("v2"), lane.get("v3"));
                    let want = if s6 == 1 { (2 * x, 2 * y) } else { (x, y) };
                    assert_eq!(got, want, "{fnv}: s6={s6} ({x}, {y})");
                }
            }
        }
    }
}

/// The tiles' rules, as instructions: the head that keeps what a pass needs, the tile
/// and the passes with what follows a pass, the group in the tile and the corner in
/// texels, and the program's two ends.
#[test]
fn a_group_is_a_tile_and_four_passes() {
    for (fnv, table, early, last) in [(STD, 64, 0x29c, 0x14dc), (FULL, 76, 0x2a8, 0x376c)] {
        let rules = tile_rules(fnv);
        let at: Vec<usize> = rules.iter().map(|r| r.0).collect();
        assert_eq!(at, [0x0, 0x64, 0xf0, early, last], "{fnv}");
        assert_eq!(
            rules[0].1,
            [
                format!("s_mov_b32 s{table}, s5").as_str(),
                "s_mov_b32 s5, 0",
                format!("s_mov_b32 s{}, 0", table + 1).as_str(),
                "s_mov_b32 s96, s4",
                "s_mov_b64 s[94:95], exec",
                "s_mov_b32 s92, s10",
                "s_mov_b32 s91, 0",
            ],
            "{fnv}"
        );
        assert_eq!(
            rules[1].1,
            [
                "s_mul_i32 s93, s6, s6",
                "s_mov_b32 s9, s92",
                "s_branch 0x98",
                "s_add_i32 s91, s91, 1",
                "s_cmp_lt_u32 s91, s93",
                "s_cbranch_scc0 0x94",
                "s_mov_b64 exec, s[94:95]",
                "v_and_b32 v0, 7, v0",
                "v_and_b32 v1, 7, v1",
                "s_mov_b32 s4, s96",
                "s_mov_b32 s5, 0",
                "s_branch 0x28",
                "s_endpgm",
            ],
            "{fnv}"
        );
        // The program's end is the word at 0x94 and what follows a pass starts at 0x70.
        assert_eq!(rules[1].0 + 4 * 12, 0x94, "{fnv}");
        assert_eq!(rules[1].0 + 4 * 3, 0x70, "{fnv}");
        assert_eq!(
            rules[2].1,
            [
                "s_mov_b32 s0, s91",
                "s_add_i32 s6, s6, -1",
                "s_lshl_b32 s3, s3, s6",
                "s_lshl_b32 s2, s2, s6"
            ],
            "{fnv}"
        );
        assert_eq!(rules[3].1, ["s_branch 0x70"], "{fnv}");
        assert_eq!(rules[4].1, ["s_branch 0x70"], "{fnv}");
    }
}

/// The registers of a wave as a pass's scalar code and one thread's `v0`, `v1`, `v3` see
/// them, and the few instructions of the rules and of the title's code after them.
#[derive(Default)]
struct Lane {
    r: std::collections::HashMap<String, u32>,
    scc: bool,
}

impl Lane {
    fn get(&self, op: &str) -> u32 {
        if let Some(hex) = op.strip_prefix("lit(0x").and_then(|s| s.strip_suffix(')')) {
            return u32::from_str_radix(hex, 16).unwrap();
        }
        match op.parse::<i64>() {
            Ok(n) => n as u32,
            Err(_) => *self
                .r
                .get(op)
                .unwrap_or_else(|| panic!("{op} read before it is written")),
        }
    }

    fn run(&mut self, text: &str) {
        let (name, ops) = text.split_once(' ').unwrap();
        let ops: Vec<&str> = ops.split(", ").collect();
        if name == "s_mov_b64" {
            // The masks: nothing of a lane's own.
            return;
        }
        let (a, b) = (
            ops.get(1).map(|o| self.get(o)),
            ops.get(2).map(|o| self.get(o)),
        );
        let value = match name {
            "s_mov_b32" => a.unwrap(),
            "v_cvt_u32_f32" => f32::from_bits(a.unwrap()) as u32,
            "s_mul_i32" => a.unwrap().wrapping_mul(b.unwrap()),
            "s_add_i32" | "v_add_nc_u32" => a.unwrap().wrapping_add(b.unwrap()),
            "s_sub_i32" => a.unwrap().wrapping_sub(b.unwrap()),
            "s_lshr_b32" => a.unwrap() >> b.unwrap(),
            "s_lshl_b32" => a.unwrap() << b.unwrap(),
            "s_and_b32" | "v_and_b32" => a.unwrap() & b.unwrap(),
            "s_cselect_b32" => if self.scc { a.unwrap() } else { b.unwrap() },
            // dst = b << a, dst = b >> a
            "v_lshlrev_b32" => b.unwrap() << a.unwrap(),
            "v_lshrrev_b32" => b.unwrap() >> a.unwrap(),
            "s_cmp_lt_u32" => {
                self.scc = self.get(ops[0]) < a.unwrap();
                return;
            }
            "s_cmp_eq_u32" => {
                self.scc = self.get(ops[0]) == a.unwrap();
                return;
            }
            _ => panic!("instruction {text}"),
        };
        self.r.insert(ops[0].to_owned(), value);
    }
}

fn water_rule(from: usize) -> &'static super::Code {
    code_rules_for(length(WATER), WATER)
        .find(|r| r.from == from)
        .unwrap()
}

#[test]
fn water_history_halves_only_the_half_resolution_candidates() {
    let rule = water_rule(0x11e8c);
    assert_eq!(rule.to, 0x11ea8);
    let insts = text_at(rule.from, rule.words);
    assert_eq!(
        insts,
        [
            "s_and_b64 vcc, exec, s[6:7]",
            "v_cvt_u32_f32 v14, v14",
            "v_cvt_u32_f32 v15, v15",
            "s_cbranch_vccnz 0x11f48",
            "v_lshrrev_b32 v14, 1, v14",
            "v_lshrrev_b32 v15, 1, v15",
        ]
    );
    // The width comparison is uniform. For any active lane the full
    // resolution branch takes the converted pair directly to 0x11f48.
    // Otherwise the reconstruction at 0x11ea8 needs the old texel pair.
    for (cx, cy) in [(1u32, 1u32), (1280, 719), (3838, 2158), (16382, 16382)] {
        for x in cx - 1..=cx + 1 {
            for y in cy - 1..=cy + 1 {
                let mut lane = Lane::default();
                lane.r.insert("v14".to_owned(), (x as f32).to_bits());
                lane.r.insert("v15".to_owned(), (y as f32).to_bits());
                for inst in &insts[1..3] {
                    lane.run(inst);
                }
                assert_eq!((lane.get("v14"), lane.get("v15")), (x, y));
                for inst in &insts[4..] {
                    lane.run(inst);
                }
                let old = |p: u32| (0.5 * p as f32) as u32;
                assert_eq!((lane.get("v14"), lane.get("v15")), (old(x), old(y)));
            }
        }
    }
}

#[test]
fn water_depth_and_normal_tap_inputs_at_adjacent_tiles() {
    // PoolBoyVI #1285 (f9b352b3) documents the original loop head and
    // offset pairs. Re-encode just those inputs around the production
    // rules. This characterizes addresses, not which samples contribute.
    const TABLE: usize = 0x131e0;
    let mut code = vec![0u8; length(WATER)];
    code[0x1d8..0x1dc].copy_from_slice(&0x8F02_814Au32.to_le_bytes());
    for (i, word) in [0u32, 0, 1, 0, 0, 1, 1, 1].into_iter().enumerate() {
        let at = TABLE + 4 * i;
        code[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    // Exercise the unmodified tap loop regardless of the process switch.
    let rules = super::code_rules_with(length(WATER), WATER, || false);
    super::apply_code_rules(&mut code, rules);
    let word = |at: usize| u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
    let head = text(water_rule(0x88).words);
    let coords = text(&[word(0x1d0), word(0x1d4), word(0x1d8)]);
    assert_eq!(coords[2], "s_lshl_b32 s2, s74, 1");

    // Last and first columns across x = 32, at the bottom of the tiles.
    // Supply trace texels directly, independently of the store test's
    // group-to-texel arithmetic. At full resolution the left lane's +1
    // taps reach the next tile even though its only store is at x = 31.
    for (scale, group, (x, y), (px, py)) in [
        (1u32, 0, (15, 23), (30, 46)),
        (1, 1, (16, 23), (32, 46)),
        (2, 3, (31, 47), (31, 47)),
        (2, 6, (32, 47), (32, 47)),
    ] {
        let mut lane = Lane::default();
        for (reg, value) in [
            ("s75", scale),
            ("s16", scale * scale),
            ("s10", group),
            ("v10", x),
            ("v11", y),
        ] {
            lane.r.insert(reg.to_owned(), value);
        }
        for inst in head.iter().chain(&coords[..2]) {
            lane.run(inst);
        }
        assert_eq!((lane.get("v10"), lane.get("v11")), (x, y));
        assert_eq!((lane.get("v0"), lane.get("v1")), (px, py));
        for pass in 0..4 {
            lane.r.insert("s74".to_owned(), pass);
            lane.run(&coords[2]);
            let index = lane.get("s2");
            assert_eq!(index, 2 * pass);
            // s0 + v0 and s1 + v1 at 0x210 and 0x214.
            let at = TABLE + 4 * index as usize;
            let tap = (word(at) + lane.get("v0"), word(at + 4) + lane.get("v1"));
            assert_eq!(
                tap,
                (px + pass % 2, py + pass / 2),
                "scale {scale}, texel ({x}, {y}), pass {pass}"
            );
        }
    }
}

#[test]
fn water_taps_are_keyed_only_for_the_resolve() {
    let digest = |len, fnv, on| {
        let mut feed = Feed(blake3::Hasher::new());
        let rules = super::code_rules_with(len, fnv, || false).chain(super::water_tap_rules(
            len,
            fnv,
            || on,
        ));
        super::feed_replacements(&mut feed, rules);
        feed.0.finalize()
    };
    let len = length(WATER);
    assert_ne!(digest(len, WATER, true), digest(len, WATER, false));
    for (n, key) in [(len + 4, WATER), (len, WATER ^ 1), (length(FULL), FULL)] {
        assert_eq!(digest(n, key, true), digest(n, key, false));
    }
    let mut actual = Feed(blake3::Hasher::new());
    assert!(feed_code(&mut actual, len, WATER));
    let on = std::env::var("LARP_WATER_TAPS").ok().as_deref() == Some("1");
    assert_eq!(actual.0.finalize(), digest(len, WATER, on));
}

#[test]
fn water_tap_trial_preserves_half_resolution_and_all_four_iterations() {
    let mut code = vec![0u8; length(WATER)];
    code[0x114..0x118].copy_from_slice(&0x7E00_0000u32.to_le_bytes());
    code[0x1d8..0x1dc].copy_from_slice(&0x8F02_814Au32.to_le_bytes());
    super::apply_code_rules(
        &mut code,
        super::code_rules_with(length(WATER), WATER, || false),
    );
    let base = code.clone();
    super::apply_code_rules(
        &mut code,
        super::water_tap_rules(length(WATER), WATER, || true),
    );
    let mut expected = base;
    expected[0x114..0x118].copy_from_slice(&0x8F59_8160u32.to_le_bytes());
    expected[0x1d8..0x1dc].copy_from_slice(&0x9302_594Au32.to_le_bytes());
    assert_eq!(code, expected);
    let at = |off: usize| u32::from_le_bytes(code[off..off + 4].try_into().unwrap());
    let setup = text(&[at(0x114)]);
    let index = text(&[at(0x1d8)]);
    assert_eq!(setup, ["s_lshl_b32 s89, s96, 1"]);
    assert_eq!(index, ["s_mul_i32 s2, s74, s89"]);
    for scale in [1u32, 2] {
        let mut lane = Lane::default();
        lane.r.insert("s75".into(), scale);
        lane.r.insert("s16".into(), scale * scale);
        lane.r.insert("s10".into(), 0);
        for instr in text(water_rule(0x88).words).iter().chain(&setup) {
            lane.run(instr);
        }
        for pass in 0..4 {
            lane.r.insert("s74".into(), pass);
            lane.run(&index[0]);
            assert_eq!(lane.get("s74"), pass);
            assert_eq!(lane.get("s2"), if scale == 1 { pass * 2 } else { 0 });
        }
    }
}

#[test]
fn water_writes_each_pixel_once_at_both_resolutions() {
    let head = text(water_rule(0x88).words);
    let shifts = text(water_rule(0x1d0).words);
    // The packed path must land on the same instruction as the unpacked
    // path's fallthrough. Check the store and the branch target separately
    // because the image instruction has two words.
    let packed = water_rule(0x12f7c);
    assert_eq!(text_at(packed.from, packed.words), ["s_branch 0x12f8c"]);
    let tail = water_rule(0x12f8c);
    assert_eq!((tail.from, tail.to), (0x12f8c, 0x12fa4));
    assert_eq!(&tail.words[..2], &[0x4A0C_0081, 0x87EA_087E]);
    let compare = text(&tail.words[2..3]);
    assert_eq!(compare, ["s_cmp_eq_u32 s96, 0"]);
    assert_eq!(&tail.words[3..5], &[0xF020_1F08, 0x0000_0D00]);
    assert_eq!(
        text_at(tail.to - 4, &tail.words[5..]),
        ["s_cbranch_scc1 0x131d4"]
    );

    for scale in [1u32, 2] {
        let groups = scale * scale;
        let mut pixels = std::collections::HashSet::new();
        for group in 0..groups * 2 {
            for thread in 0..64 {
                let mut lane = Lane::default();
                for (name, value) in [("s75", scale), ("s16", groups), ("s10", group)] {
                    lane.r.insert(name.to_owned(), value);
                }
                for inst in &head {
                    lane.run(inst);
                }
                let tile = lane.get("s6");
                let quarter = lane.get("s17");
                assert_eq!((tile, quarter), (group / groups, group % groups));
                // Adjacent 16x16 output tiles. The title adds the quarter's
                // 8x8 origin and the lane's coordinates before the shifts.
                let x = tile * scale * 8 + quarter % scale * 8 + thread % 8;
                let y = quarter / scale * 8 + thread / 8;
                lane.r.insert("v10".to_owned(), x);
                lane.r.insert("v11".to_owned(), y);
                for inst in &shifts {
                    lane.run(inst);
                }
                assert_eq!((lane.get("v10"), lane.get("v11")), (x, y));
                let base = (lane.get("v0"), lane.get("v1"));
                assert_eq!(base, (x * 2 / scale, y * 2 / scale));
                lane.run(&compare[0]);
                let side = if lane.scc { 1 } else { 2 };
                assert_eq!(side, 2 / scale);
                for dy in 0..side {
                    for dx in 0..side {
                        let pixel = (base.0 + dx, base.1 + dy);
                        assert!(
                            pixel.0 < 32 && pixel.1 < 16 && pixels.insert(pixel),
                            "{pixel:?}"
                        );
                    }
                }
            }
        }
        assert_eq!(pixels.len(), 32 * 16);
    }
}

/// A group of the title's dispatch filters its tile, the one the list names at the
/// group's number: at half resolution in one pass, the 8 x 8 texels at the list's
/// corner; at full resolution in four, the 16 x 16 texels at twice it, each once.
#[test]
fn a_group_filters_its_tile() {
    // The title's code between the rules and the texel, SpatialFilter_Std's 0x100-0x124
    // without the conversion at 0x120 (SpatialFilter's is the same): `v3` is 1 at full
    // resolution and 0 at half (0xe0-0xe8), `s3, s2` the tile's corner from the list
    // (0xd4, 0xdc).
    let title = text(&[
        0xD516_0003,
        0x0000_0103,
        0x8701_0600,
        0x8F01_8301,
        0x3406_0683,
        0x8101_0301,
        0x4A00_0001,
        0x4A06_0602,
        0x4A02_0303,
    ]);
    assert_eq!(
        title,
        [
            "v_lshrrev_b32 v3, v3, s0",
            "s_and_b32 s1, s0, s6",
            "s_lshl_b32 s1, s1, 3",
            "v_lshlrev_b32 v3, 3, v3",
            "s_add_i32 s1, s1, s3",
            "v_add_nc_u32 v0, s1, v0",
            "v_add_nc_u32 v3, s2, v3",
            "v_add_nc_u32 v1, v3, v1",
        ]
    );
    for fnv in [STD, FULL] {
        let rules = tile_rules(fnv);
        let (head, tile, corner) = (&rules[0].1, &rules[1].1, &rules[2].1);
        for (s6, group, (x, y)) in [
            (1u32, 7u32, (40u32, 16u32)),
            (2, 7, (40, 16)),
            (2, 0, (0, 0)),
            (2, 11_453, (1320, 544)),
        ] {
            let mut texels = Vec::new();
            for thread in 0..64u32 {
                let mut lane = Lane::default();
                for (reg, value) in [
                    ("s4", 0x1000),
                    ("s5", 0x2000),
                    ("s10", group),
                    ("v0", thread & 7),
                    ("v1", thread >> 3),
                ] {
                    lane.r.insert(reg.to_owned(), value);
                }
                head.iter().for_each(|t| lane.run(t));
                let mut passes = 0;
                loop {
                    // 0x28-0x60, the title's: `s6`.
                    lane.r.insert("s6".to_owned(), s6);
                    lane.run(&tile[0]);
                    lane.run(&tile[1]);
                    assert_eq!(tile[2], "s_branch 0x98");
                    // 0xc0-0xec, the title's: the list's entry at `s9`, and `v3`.
                    assert_eq!(
                        lane.get("s9"),
                        group,
                        "{fnv}: the list's entry is the group's"
                    );
                    for (reg, value) in [("s3", x), ("s2", y), ("v3", s6 - 1)] {
                        lane.r.insert(reg.to_owned(), value);
                    }
                    corner.iter().chain(&title).for_each(|t| lane.run(t));
                    texels.push((lane.get("v0"), lane.get("v1")));
                    passes += 1;
                    assert!(passes <= 4, "filter did not terminate");
                    // The body loads over `s4`, `s5` and the group's number.
                    for reg in ["s4", "s5", "s10"] {
                        lane.r.insert(reg.to_owned(), 0xDEAD_BEEF);
                    }
                    // The program's end: 0x70.
                    lane.run(&tile[3]);
                    lane.run(&tile[4]);
                    assert_eq!(tile[5], "s_cbranch_scc0 0x94");
                    if !lane.scc {
                        assert_eq!(tile[12], "s_endpgm");
                        break;
                    }
                    tile[6..11].iter().for_each(|t| lane.run(t));
                    assert_eq!(tile[11], "s_branch 0x28");
                    assert_eq!(
                        (lane.get("v0"), lane.get("v1")),
                        (thread & 7, thread >> 3),
                        "{fnv}: the thread again"
                    );
                    assert_eq!(
                        (lane.get("s4"), lane.get("s5")),
                        (0x1000, 0),
                        "{fnv}: the head's"
                    );
                }
                assert_eq!(passes, s6 * s6, "{fnv}: passes");
            }
            let side = 8 * s6;
            let (x0, y0) = (x << (s6 - 1), y << (s6 - 1));
            let mut want: Vec<(u32, u32)> = (0..side)
                .flat_map(|j| (0..side).map(move |i| (x0 + i, y0 + j)))
                .collect();
            want.sort_unstable();
            texels.sort_unstable();
            assert_eq!(
                texels, want,
                "{fnv}: s6 {s6}, group {group}, corner ({x}, {y})"
            );
        }
    }
}
