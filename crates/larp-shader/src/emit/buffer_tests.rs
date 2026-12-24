//! Synthetic Wave64 compute programs adapted from LarpCity #6131. These exercise
//! translation on a simulated Wave32 host without dispatching a divergent shader.

use super::{HostShader, lane_pairs, lower, paired_or_refused, validator::Validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{Container, ShaderError, io, ir, resource, structure, with_translation_setting};

const EMPTY: Container<'static> = Container {
    digest: [0; 16],
    version: (0, 0),
    size: 0,
    parts: Vec::new(),
    raw: &[],
};

/// One console wave. Load the output UAV from the table in s4, pass s0..s3
/// to the body in v1..v4, and store the result in v0 at byte zero.
fn compute(body: &[u32], lds_bytes: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        125 << 25,
    ];
    for i in 0..4 {
        words.push(0x7E00_0200 | (i + 1) << 17 | i); // v_mov_b32 v(i+1), s(i)
    }
    words.extend_from_slice(body);
    words.extend([
        0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
        0x8002_0000,
        0xBF81_0000, // s_endpgm
    ]);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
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
            rsrc2: 5 << 1 | lds_bytes.div_ceil(512) << 15,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn validate(shader: &HostShader) {
    match Validator::load(Validator::default_path().as_deref()) {
        Ok(mut v) => v
            .validate(&mut shader.dxil.clone())
            .expect("DXIL validation"),
        Err(e) if std::env::var_os("LARP_DXIL").is_some() => panic!("LARP_DXIL: {e}"),
        Err(_) => {}
    }
}

fn paired(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let (shader, wave) = lane_pairs(&EMPTY, native, p).expect("lane pairs");
    assert_eq!(wave, Some(32));
    assert_eq!(shader.lds_meetings, [0, 0]);
    shader
}

/// Check the hazard in the original lowering independently of the emitter's
/// choice. Only the loop cases should switch to the paired form.
fn check_selection(body: &[u32], lds_bytes: u32, loop_barrier: bool) -> HostShader {
    let native = compute(body, lds_bytes);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("IO");
    with_translation_setting(&lower::TEST_HOST_WAVE32, Some(true), || {
        let split = lower::lower(&lower::Parts {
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
        .expect("split lowering");
        assert_eq!(split.loop_barriers, loop_barrier);
        assert_eq!(split.wave_size, Some(32));
        if lds_bytes != 0 {
            assert!(split.lds_meetings[0] > 0, "{:?}", split.lds_meetings);
        }
        let emitted = super::emit(&EMPTY, &native, &p, &st, &io, &res).expect("emit");
        if loop_barrier {
            assert_ne!(emitted.dxil, split.dxil);
            assert_eq!(emitted, paired(&native, &p));
        } else {
            assert_eq!(emitted.dxil, split.dxil);
            assert_eq!(emitted.lds_meetings, split.lds_meetings);
        }
        validate(&emitted);
        emitted
    })
}

/// Save EXEC and jump past the head on the first iteration. On subsequent
/// iterations s[12:13] excludes lanes that have already left.
const HEAD: [u32; 4] = [
    0xBE8E_047E, // s_mov_b64 s[14:15], exec
    0xBE8C_047E, // s_mov_b64 s[12:13], exec
    0xBF82_0001, // s_branch past the head
    0x87FE_0C00, // s_and_b64 exec, s[0:1], s[12:13]
];

/// Slot ring in ae0deeafe219c15c. Each lane leaves when its read is
/// smaller than the value returned by its atomic add.
#[test]
fn group_memory_in_a_divergent_loop_takes_lane_pairs() {
    let mut body = vec![0x7E0A_0280]; // v_mov_b32 v5, 0
    body.extend(HEAD);
    body.extend([
        0xD8D8_0014,
        0x0600_0005, // ds_read_b32 v6, v5 offset:20
        0xD880_0040,
        0x0700_0005,                             // ds_add_rtn_u32 v7, v5, v0 offset:64
        0xBF8C_C07F,                             // s_waitcnt lgkmcnt(0)
        0x7C00_0000 | 0xC1 << 17 | 7 << 9 | 262, // v_cmp_lt_u32 vcc, v6, v7
        0xBE80_246A,                             // s_and_saveexec_b64 s[0:1], vcc
        0x8A8C_7E0C,                             // s_andn2_b64 s[12:13], s[12:13], exec
        0xBF85_FFF6,                             // s_cbranch_scc1 head
        0xBEFE_040E,                             // s_mov_b64 exec, s[14:15]
    ]);
    check_selection(&body, 68, true);
}

const LANE_NUMBER: [u32; 4] = [
    0xD765_0005,
    126 | 128 << 9, // v_mbcnt_lo_u32_b32 v5, exec_lo, 0
    0xD766_0005,
    127 | 261 << 9, // v_mbcnt_hi_u32_b32 v5, exec_hi, v5
];

fn straight_line() -> Vec<u32> {
    let mut body = LANE_NUMBER.to_vec();
    body.extend([
        0x340C_0A82, // v_lshlrev_b32 v6, 2, v5
        0xD834_0000,
        0x0000_0506, // ds_write_b32 v6, v5
        0xD8D8_0000,
        0x0900_0006, // ds_read_b32 v9, v6
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ]);
    body
}

#[test]
fn straight_line_group_memory_keeps_two_host_waves() {
    check_selection(&straight_line(), 256, false);
}

/// The lowest remaining lane leaves each round. The two halves run 32
/// and 64 rounds respectively. The optional barrier has its own block.
fn rank_loop(barrier: bool) -> Vec<u32> {
    let mut body = HEAD.to_vec();
    if barrier {
        body.extend([0xBF8A_0000, 0xBF82_0000]); // s_barrier, s_branch +0
    }
    body.extend([
        0xD765_0008,
        126 | 128 << 9, // v_mbcnt_lo_u32_b32 v8, exec_lo, 0
        0xD766_0008,
        127 | 264 << 9,                          // v_mbcnt_hi_u32_b32 v8, exec_hi, v8
        0x7C00_0000 | 0xC2 << 17 | 8 << 9 | 128, // v_cmp_eq_u32 vcc, 0, v8
        0xBE80_246A,                             // s_and_saveexec_b64 s[0:1], vcc
        0x8A8C_7E0C,                             // s_andn2_b64 s[12:13], s[12:13], exec
        if barrier { 0xBF85_FFF5 } else { 0xBF85_FFF7 }, // s_cbranch_scc1 head
        0xBEFE_040E,                             // s_mov_b64 exec, s[14:15]
    ]);
    body
}

#[test]
fn lane_count_in_a_divergent_loop_takes_lane_pairs() {
    check_selection(&rank_loop(false), 0, true);
}

#[test]
fn explicit_barrier_in_a_divergent_loop_takes_lane_pairs() {
    let native = compute(&rank_loop(true), 0);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let st = structure::structure(&p).expect("structure");
    let barrier = p
        .blocks
        .iter()
        .position(|b| b.insts.iter().any(|i| i.name() == "s_barrier"))
        .expect("explicit barrier");
    assert!(!lower::own_loop_tests(&st).unwrap()[barrier]);
    assert!(lower::own_loop_blocks(&st).unwrap()[barrier]);

    // The EXEC join is in the barrier block. The first split lowering cannot
    // exchange that mask there. Exercise the emitter's retries, whose local
    // lane count still leaves the explicit barrier inside the loop.
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("IO");
    with_translation_setting(&lower::TEST_HOST_WAVE32, Some(true), || {
        let emitted = super::emit(&EMPTY, &native, &p, &st, &io, &res).expect("emit");
        assert_eq!(emitted, paired(&native, &p));
        validate(&emitted);
    });
}

#[test]
fn refused_pairing_fails_on_wave32_but_preserves_the_wave64_retry() {
    // Supply distinguishable shaders to the selection policy. A real pairing
    // refusal need not depend on a particular unsupported instruction.
    let split = check_selection(&straight_line(), 256, false);
    let native = compute(&rank_loop(false), 0);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let pairs = paired(&native, &p);
    let hash = 0x0123_4567_89ab_cdef;
    for host32 in [true, false] {
        let choose = |attempt| paired_or_refused(Ok(split.clone()), attempt, hash, host32);
        assert_eq!(choose(None), Ok(split.clone()));
        assert_eq!(
            choose(Some(Ok((pairs.clone(), Some(32))))),
            Ok(pairs.clone())
        );
        let refusal = |what| (Err(ShaderError::Unsupported { offset: 0, what }), what);
        for (attempted, reason) in [
            refusal("lane pairs: a write to memory other than the thread group's"),
            refusal("a per-lane descriptor written where some lanes may keep the old one"),
            (Ok((pairs.clone(), Some(64))), "64-lane waves"),
        ] {
            let result = choose(Some(attempted));
            if !host32 {
                assert_eq!(result, Ok(split.clone()));
                continue;
            }
            let Err(ShaderError::Unsupported { what, .. }) = result else {
                panic!("expected Wave32 refusal for {reason}");
            };
            for detail in ["0123456789abcdef", "loop", "32-lane", reason] {
                assert!(what.contains(detail), "{detail:?} missing from {what:?}");
            }
        }
    }
}

/// Both of the upstream readback programs must translate. The DXIL checks
/// here cover their masked LDS accesses, not device memory ordering.
#[test]
fn paired_masked_peer_exchanges_keep_group_memory() {
    for peer in [
        &[0x3A10_0AA0][..],          // n ^ 32, on the same host thread
        &[0x4A10_0A81, 0x3610_10BF], // (n + 1) & 63, on another thread
    ] {
        let mut body = LANE_NUMBER.to_vec();
        body.extend([
            0x340C_0A82, // v6 = n * 4
            0x4A0E_0B02, // v7 = n + v2
        ]);
        body.extend_from_slice(peer);
        body.extend([
            0x4A14_1102,                             // v10 = peer + v2
            0x3410_1082,                             // v8 = peer * 4
            0x7C00_0000 | 0xC1 << 17 | 1 << 9 | 261, // v_cmp_lt_u32 vcc, v5, v1
            0xBE8C_246A,                             // s_and_saveexec_b64 s[12:13], vcc
            0xD834_0000,
            0x0000_0706, // ds_write_b32 v6, v7
            0xD8D8_0000,
            0x0900_0008,                              // ds_read_b32 v9, v8
            0xBF8C_C07F,                              // s_waitcnt lgkmcnt(0)
            0xBEFE_040C,                              // s_mov_b64 exec, s[12:13]
            0x7C00_0000 | 0xC5 << 17 | 10 << 9 | 265, // v_cmp_ne_u32 vcc, v9, v10
            0xBE90_106A,                              // s_bcnt1_i32_b64 s16, vcc
            0x7E00_0210,                              // v_mov_b32 v0, s16
        ]);
        let native = compute(&body, 256);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
        let shader = paired(&native, &p);
        let names = lower::int_image_load_tests::dxil_names(&shader.dxil);
        assert!(names.iter().any(|n| n == "lds"), "{names:?}");
        validate(&shader);
    }
}

/// Two returning LDS counter atomics in straight-line code (as in CS_Visibility,
/// 369cbe906ea72764, which assigns emitter sort-key prefixes and sorted-buffer base
/// offsets on separate LDS dwords). Two 32-lane host waves race independently at each
/// atomic and can interleave in different orders, so the single console wave must pair.
#[test]
fn multiple_returning_lds_counter_atomics_take_lane_pairs() {
    let body = [
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x4A0C_0181, // v_add_nc_u32 v6, 1, v0
        0xD880_0008,
        0x0700_0005, // ds_add_rtn_u32 v7, v5, v0 offset:8
        0xD880_000C,
        0x0800_0605, // ds_add_rtn_u32 v8, v5, v6 offset:12
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A00_1107, // v_add_nc_u32 v0, v7, v8
    ];
    let native = compute(&body, 64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("IO");
    with_translation_setting(&lower::TEST_HOST_WAVE32, Some(true), || {
        let split = lower::lower(&lower::Parts {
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
        .expect("split lowering");
        assert!(!split.loop_barriers);
        assert!(split.split_lds_atomics);
        assert!(split.lds_meetings[0] > 0, "{:?}", split.lds_meetings);
        let emitted = super::emit(&EMPTY, &native, &p, &st, &io, &res).expect("emit");
        assert_ne!(emitted.dxil, split.dxil);
        assert_eq!(emitted, paired(&native, &p));
        validate(&emitted);
    });
    with_translation_setting(&lower::TEST_HOST_WAVE32, Some(false), || {
        let wave64 = lower::lower(&lower::Parts {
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
        .expect("wave64 lowering");
        assert!(!wave64.split_lds_atomics);
        assert_eq!(wave64.wave_size, Some(64));
    });
}

#[test]
fn single_returning_lds_counter_atomic_keeps_two_host_waves() {
    let body = [
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xD880_0008,
        0x0700_0005, // ds_add_rtn_u32 v7, v5, v0 offset:8
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E00_0307, // v_mov_b32 v0, v7
    ];
    check_selection(&body, 64, false);
}

/// The CS_SortRayTiles black sky squares (`by_hash::SORT_RAY_TILES`, a1bf269d5b19f025 and
/// b1317a69b11072be): a loop each lane leaves on its own, with its iteration limit, and the
/// wave reductions behind it. Adapted from larp-more-better v0.6.3's `lane_loop_exit_tests`
/// (GPL-3.0-or-later).
mod lane_loop_exit_tests {
    use super::super::{lower, HostShader};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{ShaderError, io, ir, resource, structure};

    const V_MOV_V3_S5: u32 = 0x7E06_0205;
    const S_MOV_S5_ZERO: u32 = 0xBE85_0380;
    const S_LOAD_DWORDX4_S8_S4: [u32; 2] = [0xF408_0202, 125 << 25];
    const V_MOV_V2_S0: u32 = 0x7E04_0200;
    const S_MOV_B32_S14_EXEC: u32 = 0xBE8E_037E;
    const V_MOV_V5_ZERO: u32 = 0x7E0A_0280;
    const V_CMP_LT_U32_VCC_V5_V0: u32 = 0x7D82_0105;
    const S_AND_B32_EXEC_EXEC_VCC: u32 = 0x877E_6A7E;
    const S_CBRANCH_EXECZ_PAST_THE_LOOP: u32 = 0xBF88_0002;
    const V_ADD_V5_ONE: u32 = 0x4A0A_0A81;
    const S_BRANCH_BACK_TO_THE_TEST: u32 = 0xBF82_FFFB;
    const S_MOV_B32_EXEC_S14: u32 = 0xBEFE_030E;
    const V_LSHL_V1_V3_BY_9: u32 = 0x3402_0689;
    const V_LSHL_V4_V0_BY_2: u32 = 0x3408_0082;
    const DS_WRITE_B32_V1_V2: [u32; 2] = [0xD834_0000, 0x0000_0201];
    const DS_READ_B32_V0_V4: [u32; 2] = [0xD8D8_0000, 0x0000_0004];
    const S_WAITCNT_LGKMCNT_0: u32 = 0xBF8C_C07F;
    const BUFFER_STORE_DWORD_V0_S8: [u32; 2] = [0xE070_0000, 0x8002_0000];
    const S_ENDPGM: u32 = 0xBF81_0000;

    fn program(body: &[u32]) -> NativeProgram {
        let mut words = vec![V_MOV_V3_S5, S_MOV_S5_ZERO];
        words.extend(S_LOAD_DWORDX4_S8_S4);
        words.push(V_MOV_V2_S0);
        words.extend(body);
        words.extend(BUFFER_STORE_DWORD_V0_S8);
        words.push(S_ENDPGM);
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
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
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 7 | 1 << 15, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    fn jump_latched_loop() -> Vec<u32> {
        vec![
            S_MOV_B32_S14_EXEC,
            V_MOV_V5_ZERO,
            V_CMP_LT_U32_VCC_V5_V0,
            S_AND_B32_EXEC_EXEC_VCC,
            S_CBRANCH_EXECZ_PAST_THE_LOOP,
            V_ADD_V5_ONE,
            S_BRANCH_BACK_TO_THE_TEST,
            S_MOV_B32_EXEC_S14,
        ]
    }

    fn group_indexed_lds() -> Vec<u32> {
        let mut body = vec![V_LSHL_V1_V3_BY_9, V_LSHL_V4_V0_BY_2];
        body.extend(DS_WRITE_B32_V1_V2);
        body.extend(DS_READ_B32_V0_V4);
        body.push(S_WAITCNT_LGKMCNT_0);
        body
    }

    fn block_with(p: &ir::Program, name: &str) -> usize {
        p.blocks.iter().position(|b| b.insts.iter().any(|i| i.name() == name)).unwrap_or_else(|| panic!("no {name}"))
    }

    fn rpo(p: &ir::Program) -> Vec<usize> {
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (n, b) in ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
            rpo[b] = n;
        }
        rpo
    }

    #[test]
    fn a_jump_latched_lane_loop_takes_its_limit_at_its_own_exit_test() {
        let native = program(&jump_latched_loop());
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
        let st = structure::structure(&p).expect("structure");
        let (test, latch, out) =
            (block_with(&p, "s_cbranch_execz"), block_with(&p, "v_add_nc_u32"), block_with(&p, "buffer_store_dword"));
        let rpo = rpo(&p);
        let header = (0..p.blocks.len())
            .find(|&h| p.blocks[h].preds.contains(&latch) && rpo[h] <= rpo[latch])
            .expect("header");
        let folds = lower::guard_exits(&st, &rpo, &[header]);
        assert_eq!(folds.len(), 1, "{folds:?}");
        let (&at, &(h, leave)) = folds.iter().next().expect("fold");
        assert_eq!((at, h, leave), (test, header, out));
    }

    struct LaneLoop {
        st: structure::Structured,
        rpo: Vec<usize>,
        header: usize,
        test: usize,
        latch: usize,
        out: usize,
    }

    fn lane_loop() -> LaneLoop {
        let native = program(&jump_latched_loop());
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
        let st = structure::structure(&p).expect("structure");
        let (test, latch, out) =
            (block_with(&p, "s_cbranch_execz"), block_with(&p, "v_add_nc_u32"), block_with(&p, "buffer_store_dword"));
        let rpo: Vec<usize> = rpo(&p).into_iter().map(|n| if n == usize::MAX { n } else { 2 * n + 2 }).collect();
        let header = (0..p.blocks.len())
            .find(|&h| p.blocks[h].preds.contains(&latch) && rpo[h] <= rpo[latch])
            .expect("header");
        assert!(matches!(st.exits[latch], structure::LaneExit::Jump(t) if t == header));
        LaneLoop { st, rpo, header, test, latch, out }
    }

    fn add_block(l: &mut LaneLoop, exit: structure::LaneExit, rpo: usize) -> usize {
        l.st.exits.push(exit);
        l.rpo.push(rpo);
        l.st.exits.len() - 1
    }

    fn retarget(exit: &mut structure::LaneExit, from: usize, to: usize) {
        match exit {
            structure::LaneExit::Jump(t) if *t == from => *t = to,
            structure::LaneExit::Branch { taken, not_taken, .. } => {
                for t in [taken, not_taken] {
                    if *t == from {
                        *t = to;
                    }
                }
            }
            _ => {}
        }
    }

    fn loop_with_a_body_block(second_exit: bool) -> (LaneLoop, usize) {
        let mut l = lane_loop();
        let structure::LaneExit::Branch { taken, not_taken, .. } = l.st.exits[l.test] else { panic!("test exit") };
        let inside = if taken == l.out { not_taken } else { taken };
        let exit = if second_exit {
            structure::LaneExit::Branch { when: structure::Bool::TRUE, taken: inside, not_taken: l.out }
        } else {
            structure::LaneExit::Jump(inside)
        };
        let at = l.rpo[inside] - 1;
        let body = add_block(&mut l, exit, at);
        retarget(&mut l.st.exits[l.test], inside, body);
        (l, body)
    }

    fn loop_with_a_new_header(bypass: bool) -> (LaneLoop, usize) {
        let mut l = lane_loop();
        let old = l.header;
        let exit = if bypass {
            structure::LaneExit::Branch { when: structure::Bool::TRUE, taken: old, not_taken: l.latch }
        } else {
            structure::LaneExit::Jump(old)
        };
        let at = l.rpo[old] - 1;
        let header = add_block(&mut l, exit, at);
        for b in (0..header).filter(|&b| b != l.latch && l.rpo[b] != usize::MAX) {
            retarget(&mut l.st.exits[b], old, header);
        }
        l.st.exits[l.latch] = structure::LaneExit::Jump(header);
        l.header = header;
        (l, header)
    }

    #[test]
    fn a_loop_with_a_second_exit_keeps_its_latch_guard() {
        let (plain, _) = loop_with_a_body_block(false);
        let folds = lower::guard_exits(&plain.st, &plain.rpo, &[plain.header]);
        assert_eq!(folds.get(&plain.test), Some(&(plain.header, plain.out)), "{folds:?}");
        let (two_exits, body) = loop_with_a_body_block(true);
        assert!(matches!(two_exits.st.exits[two_exits.latch], structure::LaneExit::Jump(t) if t == two_exits.header));
        assert!(matches!(two_exits.st.exits[body], structure::LaneExit::Branch { not_taken, .. } if not_taken == two_exits.out));
        assert!(lower::guard_exits(&two_exits.st, &two_exits.rpo, &[two_exits.header]).is_empty());
    }

    #[test]
    fn a_loop_whose_latch_is_reachable_around_its_test_keeps_its_latch_guard() {
        let (through_test, _) = loop_with_a_new_header(false);
        let folds = lower::guard_exits(&through_test.st, &through_test.rpo, &[through_test.header]);
        assert_eq!(folds.get(&through_test.test), Some(&(through_test.header, through_test.out)), "{folds:?}");
        let (around_test, header) = loop_with_a_new_header(true);
        assert_ne!(header, around_test.test);
        assert!(matches!(around_test.st.exits[around_test.latch], structure::LaneExit::Jump(t) if t == header));
        assert!(lower::guard_exits(&around_test.st, &around_test.rpo, &[header]).is_empty());
    }

    #[test]
    fn a_loop_latched_by_a_branch_keeps_its_latch_guard() {
        let l = lane_loop();
        let mut branch_latched = l.st.clone();
        branch_latched.exits[l.latch] =
            structure::LaneExit::Branch { taken: l.header, not_taken: l.out, when: structure::Bool::TRUE };
        assert!(lower::guard_exits(&branch_latched, &l.rpo, &[l.header]).is_empty());
    }

    #[test]
    fn a_loop_ending_the_program_inside_keeps_its_latch_guard() {
        let mut l = lane_loop();
        let structure::LaneExit::Branch { taken, not_taken, .. } = l.st.exits[l.test] else { panic!("test exit") };
        let inside = if taken == l.out { not_taken } else { taken };
        let at = l.rpo[inside] - 1;
        let body = add_block(&mut l, structure::LaneExit::Branch { when: structure::Bool::TRUE, taken: inside, not_taken: 0 }, at);
        let end = add_block(&mut l, structure::LaneExit::End, at + 1);
        l.st.exits[body] = structure::LaneExit::Branch { when: structure::Bool::TRUE, taken: inside, not_taken: end };
        retarget(&mut l.st.exits[l.test], inside, body);
        assert!(lower::guard_exits(&l.st, &l.rpo, &[l.header]).is_empty());
    }

    #[test]
    fn group_indexed_lds_addresses_are_found_and_thread_indexed_ones_are_not() {
        let native = program(&group_indexed_lds());
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
        let io = io::raise(&p, &native).expect("IO");
        let derived = lower::group_derived(&p, &io);
        let address = |name: &str| {
            let inst = p.blocks.iter().flat_map(|b| &b.insts).find(|i| i.name() == name).expect(name);
            let crate::gfx10::Fields::Ds { addr: Some(crate::gfx10::Operand::Vector { reg, .. }), .. } = &inst.fields else {
                panic!("{name} address")
            };
            inst.read(ir::Reg::V(*reg)).expect("address value")
        };
        assert!(derived.contains(&address("ds_write_b32")));
        assert!(!derived.contains(&address("ds_read_b32")));
    }

    #[test]
    fn the_blocks_after_a_lane_loop_are_behind_it_and_the_loop_is_not() {
        let native = program(&jump_latched_loop());
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
        let st = structure::structure(&p).expect("structure");
        let after = lower::after_own_loops(&st).expect("after own loops");
        let inside = lower::own_loop_blocks(&st).expect("own loop blocks");
        assert!(after[block_with(&p, "buffer_store_dword")]);
        assert!(!after[block_with(&p, "v_add_nc_u32")] && inside[block_with(&p, "v_add_nc_u32")]);
        assert!(!after[0]);
    }

    #[test]
    fn no_wave_reduction_behind_a_lane_loop_takes_no_lds_scan() {
        // (the loop alone: nothing to scan, so nothing changes for such a program)
        let native = program(&jump_latched_loop());
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
        let st = structure::structure(&p).expect("structure");
        let every = vec![true; st.exits.len()];
        assert!(lower::scan_blocks(&p, &st, &every, false).is_none());
    }

    // ---- end to end: a console wave64 program on a host of 32-lane waves ----

    /// The title's wave sum (`partial_wave_tests::TITLE_HALF_SUM`, b22a16a178976e1b) with its
    /// `v_add_f16` made `v_add_nc_u32`: a 32-bit sum of `v7` over every lane (`Op::AddU`),
    /// the sum in `s7`.
    const WAVE_SUM: [u32; 20] = [
        0xBE84_25C1,
        0xD501_0001,
        0x0012_0E80,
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
        0xD760_0007,
        0x0001_4101,
        0x4A02_0207,
        0xD760_0007,
        0x0001_0101,
        0xBEFE_0404,
    ];

    /// [`jump_latched_loop`] for a wave of 64: each lane counts `v5` up to its thread number.
    const LANE_LOOP64: [u32; 8] = [
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        V_MOV_V5_ZERO,
        V_CMP_LT_U32_VCC_V5_V0,
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        S_CBRANCH_EXECZ_PAST_THE_LOOP,
        V_ADD_V5_ONE,
        S_BRANCH_BACK_TO_THE_TEST,
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
    ];

    /// A console wave64 program of 64 threads storing `v1`, translated as on a host of
    /// 32-lane waves (two host halves exchanging through LDS).
    fn translated64(body: &[u32]) -> Result<HostShader, ShaderError> {
        let mut words = vec![S_MOV_S5_ZERO];
        words.extend(S_LOAD_DWORDX4_S8_S4);
        words.extend_from_slice(body);
        words.extend([0xE070_0000, 0x8002_0100]); // buffer_store_dword v1, off, s[8:11], 0
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
            layout: program(&[]).layout,
            used: program(&[]).used,
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [64, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let was = lower::TEST_HOST_WAVE32.replace(Some(true));
        let r = (|| {
            let p = ir::build(&native.code, native.wave64, native.vgprs)?;
            let st = structure::structure(&p)?;
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
            let io = io::raise(&p, &native)?;
            let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
            super::super::emit(&c, &native, &p, &st, &io, &res)
        })();
        lower::TEST_HOST_WAVE32.set(was);
        r
    }

    fn ops(dxil: &[u8]) -> Vec<String> {
        let mut names: Vec<String> =
            lower::int_image_load_tests::dxil_names(dxil).into_iter().filter(|n| n.starts_with("dx.op.")).collect();
        names.sort();
        names.dedup();
        names
    }

    /// The DXIL operations of the translation, and what its lowering gathered.
    fn summed(lane_loop: bool, sum: bool) -> (Vec<String>, (u32, u32)) {
        let mut body = Vec::new();
        if lane_loop {
            body.extend(LANE_LOOP64);
        } else {
            body.push(V_MOV_V5_ZERO);
        }
        body.push(0x7E0E_0305); // v_mov_b32 v7, v5
        if sum {
            body.extend(WAVE_SUM);
            body.push(0x7E02_0207); // v_mov_b32 v1, s7
        } else {
            body.push(0x7E02_0305); // v_mov_b32 v1, v5
        }
        let shader = translated64(&body).expect("translates");
        (ops(&shader.dxil), lower::scan_stats())
    }

    #[test]
    fn a_wave_sum_behind_a_lane_loop_goes_through_lds_between_barriers() {
        let (found, stats) = summed(true, true);
        assert!(
            !found.iter().any(|o| o.starts_with("dx.op.waveActiveOp") || o.starts_with("dx.op.wavePrefixOp")),
            "{found:?}"
        );
        assert!(found.iter().any(|o| o.starts_with("dx.op.barrier")), "{found:?}");
        assert!(stats.0 > 0, "{stats:?}");
        // the loop's limit is taken at its exit test: a lane it stops runs on to the barriers
        assert_eq!(stats.1, 1, "{stats:?}");
    }

    #[test]
    fn a_wave_sum_with_no_lane_loop_before_it_keeps_the_hosts_wave_operation() {
        // zero regression: only behind a loop each lane leaves on its own
        let (found, stats) = summed(false, true);
        assert!(found.iter().any(|o| o.starts_with("dx.op.waveActiveOp")), "{found:?}");
        assert_eq!(stats, (0, 0));
    }

    #[test]
    fn a_lane_loop_with_no_wave_sum_behind_it_keeps_its_back_edge_limit() {
        // zero regression: `LARP_GUARD_EXITS` unset folds only where the scan needs it
        // (or by hash), so another program's loop limit still leaves from its back edge
        let (_, stats) = summed(true, false);
        assert_eq!(stats, (0, 0));
    }

    #[test]
    fn a_loop_latch_loop_exit_folds_keeps_that_fold_alone() {
        // `LARP_LOOP_EXIT=1` folds this loop's limit into the branch into its latch (the exit
        // test here): `guard_exits` then leaves it be, so no loop is counted twice
        let native = program(&jump_latched_loop());
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
        let st = structure::structure(&p).expect("structure");
        let latch = block_with(&p, "v_add_nc_u32");
        let rpo = rpo(&p);
        let header = (0..p.blocks.len())
            .find(|&h| p.blocks[h].preds.contains(&latch) && rpo[h] <= rpo[latch])
            .expect("header");
        assert_eq!(lower::guard_exits(&st, &rpo, &[header]).len(), 1);
        let (beside, latched) = lower::guard_exits_with_loop_exit(&p, &st, &rpo, &[header]);
        assert_eq!(latched, 1);
        assert!(beside.is_empty(), "{beside:?}");
    }

    #[test]
    fn guard_exits_switch_values() {
        use lower::GuardExits;
        assert_eq!(GuardExits::parse(None), GuardExits::Scoped);
        assert_eq!(GuardExits::parse(Some("")), GuardExits::Scoped);
        for off in ["0", "off", "FALSE", " no "] {
            assert_eq!(GuardExits::parse(Some(off)), GuardExits::Off, "{off}");
        }
        for all in ["all", "ALL", "1", "on", "true"] {
            assert_eq!(GuardExits::parse(Some(all)), GuardExits::All, "{all}");
        }
        assert!(!GuardExits::Off.applies(true));
        assert!(GuardExits::Scoped.applies(true) && !GuardExits::Scoped.applies(false));
        assert!(GuardExits::All.applies(false));
    }
}
