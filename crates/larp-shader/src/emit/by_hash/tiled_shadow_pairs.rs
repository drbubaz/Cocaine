// The entries of `by_hash::TILED_SHADOW_PAIRS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
// Ported from larp-more-better v0.6.3 (GPL-3.0-or-later).
// Tiled shadow-render compute programs that use two console lanes per host thread
// (`Rule::LanePairs`, `whole.rs`) to avoid 16x16 shadow stair-stepping.
&[
    0x65de_113e_23fa_4fdd, // CS_ShadowRenderTiledMisc
    0x466e_c41d_3f9d_24c0, // CS_ShadowRenderTiledMiscPPPC
    0x56f3_bf2d_9388_e5a7, // CS_ShadowRenderTiledMiscCBPPPC
    0x31d7_0320_7b51_549a, // CS_ShadowRenderTiledMiscAlpha
    0x240c_b516_c1af_0bc3, // CS_ShadowRenderTiledMiscHair
    0x1d44_a723_bdeb_bf27, // CS_ShadowRenderTiledMiscHairAlpha
    0xb4b0_4272_3270_7598, // CS_ShadowRenderTiledMiscHairPPPC
    0xabd7_a221_0689_8c66, // CS_ShadowRenderTiledMiscHairAlphaPPPC
    0xab54_55fc_6abb_804f, // CS_ShadowRenderTiledCascadesAlpha
    0xd7db_5773_1ada_919b, // CS_ShadowRenderTiledCascadesAlphaPPPC
    0x804b_342c_b4b9_d1e9, // CS_ShadowRenderTiledMiscCB
]
