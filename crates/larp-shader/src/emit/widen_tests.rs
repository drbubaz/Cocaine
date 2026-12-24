//! The wave-wide retry ([`super::widen`]) of SCC of a mask operation joined with a scalar test
//! behind a per-lane skip (`lower.rs`: "SCC of a mask operation ... joined with a scalar
//! test"), in thread groups of one console wave and of several, with and without a group
//! barrier in the skipped region.

use super::{HostShader, ShaderError};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x03 << 8 | src0
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
const fn s_load_dwordx4(dst: u32, base: u32) -> [u32; 2] {
    [0x3D << 26 | 0x02 << 18 | dst << 6 | (base >> 1), 125 << 25]
}

/// The per-lane skip around a mask operation whose SCC ("some lane is left") is read after the
/// join, as the compiler writes it: `v_cmp_eq_u32 vcc, 0, v0` (lane 0), `s_and_saveexec` into
/// `s[20..]` (its SCC, no lane, is what the skip brings), `s_cbranch_execz` over the region,
/// in the region `s_and` of VCC and EXEC into `s[22..]` (its SCC: some lane), then
/// `s_cselect_b32 s23, 1, 0` after the join, EXEC restored, and `v0 = s23`. `barrier`: an
/// `s_barrier` in the region after the `s_and`.
fn scc_after_skip(wave64: bool, barrier: bool) -> Vec<u32> {
    let (saveexec, and, or) = if wave64 { (0x24, 0x0F, 0x11) } else { (0x3C, 0x0E, 0x10) };
    let mut body = vec![
        // v_cmp_eq_u32 vcc, 0, v0
        0x7C00_0000 | 0xC2 << 17 | 128,
        // s_and_saveexec s20, vcc
        0xBE80_0000 | 20 << 16 | saveexec << 8 | VCC_LO,
        // s_cbranch_execz over the region
        0xBF80_0000 | 8 << 16 | (1 + u32::from(barrier)),
        // s_and s22, vcc, exec
        0x8000_0000 | and << 23 | 22 << 16 | EXEC_LO << 8 | VCC_LO,
    ];
    if barrier {
        body.push(S_BARRIER);
    }
    body.extend([
        // s_cselect_b32 s23, 1, 0
        0x8000_0000 | 0x0A << 23 | 23 << 16 | 128 << 8 | 129,
        // s_or exec, exec, s20
        0x8000_0000 | or << 23 | EXEC_LO << 16 | 20 << 8 | EXEC_LO,
        // v_mov_b32 v0, s23
        0x7E00_0000 | 0x001 << 9 | 23,
    ]);
    body
}

/// A console compute program in a group of `threads` (a wave64 one with `wave64`) with a raw
/// buffer view in its table (`s4`, `s0..s3` root constants): `s[8:11]` holds the view, then
/// `body` runs and every lane stores `v0` at byte 0. Translated as [`super::emit`] does, its
/// retries included.
fn emitted(body: &[u32], threads: u32, wave64: bool) -> Result<HostShader, ShaderError> {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.extend_from_slice(body);
    // buffer_store_dword v0, off, s[8:11], 0
    words.extend([0x38 << 26 | 0x1C << 18, 0x80 << 24 | (8 >> 2) << 16]);
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 8,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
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
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [threads, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
    let shader = super::emit(&c, &native, &p, &st, &io, &res)?;
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    Ok(shader)
}

/// The test program is the case the retry is for: SCC of a mask operation
/// ([`structure::Structured::scc_some`]) joined behind the per-lane skip.
#[test]
fn the_test_program_joins_an_scc_of_a_mask_operation() {
    let body = scc_after_skip(false, false);
    let p = {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(&body);
        words.push(S_ENDPGM);
        words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()
    };
    let p = ir::build(&p, false, 8).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    assert!(!st.scc_some.is_empty(), "no SCC of a mask operation in the test program");
}

/// In a group of one console wave the retry takes the skip wave-wide and the program
/// translates, a barrier in the region or not (the whole group is the wave, which enters or
/// does not).
#[test]
fn an_scc_join_in_a_group_of_one_wave_is_taken_wave_wide() {
    for (threads, wave64) in [(32, false), (64, true)] {
        for barrier in [false, true] {
            let r = emitted(&scc_after_skip(wave64, barrier), threads, wave64);
            assert!(r.is_ok(), "{threads} threads, wave64 {wave64}, barrier {barrier}: {:?}", r.err());
        }
    }
}

/// In a group of several console waves without a barrier in the region each wave takes the
/// skip on its own, as on the console: still taken wave-wide, as before.
#[test]
fn an_scc_join_in_a_group_of_several_waves_without_a_barrier_is_taken_wave_wide() {
    for (threads, wave64) in [(128, false), (128, true)] {
        let r = emitted(&scc_after_skip(wave64, false), threads, wave64);
        assert!(r.is_ok(), "{threads} threads, wave64 {wave64}: {:?}", r.err());
    }
}

/// A barrier after the join, outside the region, in a group of several console waves: every
/// wave reaches it whichever way it went, so the skip is still taken wave-wide.
#[test]
fn an_scc_join_before_a_group_barrier_in_several_waves_is_taken_wave_wide() {
    for (threads, wave64) in [(128, false), (128, true)] {
        let mut body = scc_after_skip(wave64, false);
        body.push(S_BARRIER);
        let r = emitted(&body, threads, wave64);
        assert!(r.is_ok(), "{threads} threads, wave64 {wave64}: {:?}", r.err());
    }
}

/// With an `s_barrier` in the region, in a group of several console waves: a wave with no lane
/// in the region would not reach the barrier the others wait at. Not taken wave-wide; the
/// per-lane form cannot read the SCC either, so the program is refused, not translated into a
/// group barrier only some waves reach.
#[test]
fn an_scc_join_around_a_group_barrier_in_several_waves_is_refused_not_widened() {
    for (threads, wave64) in [(64, false), (128, false), (128, true)] {
        let r = emitted(&scc_after_skip(wave64, true), threads, wave64);
        match r {
            Err(ShaderError::Unsupported { .. }) => {}
            other => panic!("{threads} threads, wave64 {wave64}: {:?}", other.map(|_| "translated")),
        }
    }
}

/// The constant-cost classifier uses lane pairs (reversible via `LARP_PAIRED_SHADOWS=0`);
/// the screen-space trace needs the full tile on Wave32 and has the guarded read of LDS[0]
/// (VODKA #468).
#[test]
fn local_shadow_tiles_keep_lane_pairs_with_the_trace_lds_guard() {
    use super::by_hash::Rule;
    let whole: &[(u64, Rule)] = include!("by_hash/whole.rs");
    let idle: &[u64] = include!("by_hash/idle_lds_reads.rs");
    for (hash, rule, guard) in [
        (0x2620_6188_6907_2a85, Rule::LanePairs, false),
        (0xeb9a_057a_81d1_8c42, Rule::WaveWide, true),
    ] {
        let found = whole.iter().find(|e| e.0 == hash).map(|e| e.1);
        assert_eq!(found, Some(rule), "{hash:016x}");
        assert_eq!(idle.contains(&hash), guard, "{hash:016x}");
    }
}

#[test]
fn reflection_passes_keep_their_wave_rules_and_idle_read_guards() {
    use super::by_hash::Rule;
    let whole: &[(u64, Rule)] = include!("by_hash/whole.rs");
    let idle: &[u64] = include!("by_hash/idle_lds_reads.rs");
    for (hash, rule) in [
        // Both exact WaveWideMade retries fail the scalar escape check in widen_loop.
        // A successful translation can hide this by selecting a later fallback.
        (0x7168_dd78_1ca7_efb9, Rule::WaveWide),        // Opaque SSR
        (0xd2b1_69b8_2f67_ec5b, Rule::WaveWide),        // Alpha
        (0xb795_3a05_b189_dfc1, Rule::WaveWideMade),    // DeferredFallbacksAlpha_SkyProbe
        (0x2cc4_c197_ee29_e291, Rule::ConsoleBranches), // Tiling_Generate_Opaque
    ] {
        let matches: Vec<_> = whole.iter().filter(|e| e.0 == hash).map(|e| e.1).collect();
        assert_eq!(matches, [rule], "{hash:016x}");
    }
    for hash in [0x7168_dd78_1ca7_efb9, 0xd2b1_69b8_2f67_ec5b, 0x3499_2f2b_65a7_89a5, 0x6735_3810_417f_6c19] {
        assert_eq!(idle.iter().filter(|&&v| v == hash).count(), 1, "{hash:016x}");
    }
}

/// The offline Wave32 sweep lowered peak SSA on the three resolves, the SSR prepass
/// and two mesh shaders. Exercise the overrides in a fresh process since the translator
/// caches them on first use. Alpha's prepass and the paired cascades keep their defaults.
#[test]
fn ada_profiles_preserve_the_alpha_prepass_and_cascade_profiles() {
    use super::by_hash::{OptProfile, opt_profile_of};
    const PRESET: &str = "bb85ae39b74872a7=RematOnly,4be59685cba35bdf=RematOnly,\
                          a6478bc7f3711c07=RematOnly,7168dd781ca7efb9=RematOnly,\
                          df4b2c7798c14c90=NoFixedRemat,89a622617919c92a=NoFixedRemat";
    if std::env::var("LARP_SHADER_PROFILES").as_deref() == Ok(PRESET) {
        for hash in [
            0xbb85_ae39_b748_72a7, 0x4be5_9685_cba3_5bdf, 0xa647_8bc7_f371_1c07, 0x7168_dd78_1ca7_efb9,
        ] {
            assert_eq!(opt_profile_of(hash), OptProfile::RematOnly, "{hash:016x}");
        }
        for hash in [0xdf4b_2c77_98c1_4c90, 0x89a6_2261_7919_c92a] {
            assert_eq!(opt_profile_of(hash), OptProfile::NoFixedRemat, "{hash:016x}");
        }
        assert_eq!(opt_profile_of(0xd2b1_69b8_2f67_ec5b), OptProfile::Auto);
        assert_eq!(opt_profile_of(0x922e_1d0e_e1e1_9a85), OptProfile::BalancedRemat);
        assert_eq!(opt_profile_of(0xbe6c_e5d8_49d5_1127), OptProfile::BalancedSinkRemat);
        return;
    }
    let (_, module) = module_path!().split_once("::").unwrap();
    let test = format!("{module}::ada_profiles_preserve_the_alpha_prepass_and_cascade_profiles");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &test])
        .env("LARP_SHADER_PROFILES", PRESET)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{stdout} {}", String::from_utf8_lossy(&output.stderr)
    );
}

/// WaveWideMade may serve a first-lane read from a scalar expression. A tile's lane ID
/// still needs the real first lane, which can be in the other half of a split wave64.
#[test]
fn made_does_not_treat_a_lane_id_as_a_scalar() {
    for (src, expected) in [(0u32, 1), (256, 0)] {
        let body = [
            0x7E02_0200 | src, // v_mov_b32 v1, s0 or v0 (thread ID)
            0x7E28_0501,       // v_readfirstlane_b32 s20, v1
            0x7E00_0214,       // v_mov_b32 v0, s20
        ];
        let code: Vec<_> = body.into_iter().chain([S_ENDPGM]).flat_map(u32::to_le_bytes).collect();
        let p = ir::build(&code, true, 8).expect("wave64 IR");
        let st = structure::structure(&p).expect("structure");
        let all = super::lower::all_lane_blocks(&st).expect("all-lane blocks");
        let made = super::made::find(&p, &st, &all);
        assert_eq!(made.reads.len(), expected, "source {src}");
        crate::with_translation_setting(&super::lower::TEST_HOST_WAVE32, Some(true), || {
            super::lower::with_made(|| emitted(&body, 64, true)).expect("split wave64");
        });
    }
}

/// A scalar assigned behind EXECZ can be read by lanes that skipped the assignment.
/// Only a whole-wave branch gives both halves the same scalar at the join.
#[test]
fn made_requires_the_wave_to_agree_on_a_scalar_after_a_skip() {
    let words = [
        s_mov_b32(20, 128), // s20 = 0
        0x7D88_0000,        // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,        // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0001,        // s_cbranch_execz over the assignment
        s_mov_b32(20, 129), // s20 = 1
        0xBEFE_040C,        // s_mov_b64 exec, s[12:13]
        0x7E00_0214,        // v_mov_b32 v0, s20
        S_ENDPGM,
    ];
    let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let p = ir::build(&code, true, 8).expect("wave64 IR");
    let per_lane = structure::structure(&p).expect("per-lane skip");
    let wide = structure::structure_wide(&p, &[0].into_iter().collect()).expect("whole-wave skip");
    assert_eq!(super::lower::scalar_escapes(&p, &per_lane), Some(vec![(16, 20)]));
    assert_eq!(super::lower::scalar_escapes(&p, &wide), Some(vec![]));
}
