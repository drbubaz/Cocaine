// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later.
// The entries of by_hash::CUBE_ARRAYS. Only matching program keys include this data.
// PandaChanMan#1221 (GPL-3.0). Container ID and byte offset of the far lamp
// profile image_sample_lz. The third coordinate is face + 8 * profile.
// Not yet consumed by lower.rs: VODKA v0.8.1's `array_kind` (lower.rs 394-400 and its
// dimension-5 sites, with `cube_direction(.., array)` for the slice) is not ported, so these
// entries only key the cache and the far profile still reads an empty 2D-array view (no
// light from distant lamps; near lamps are unaffected).
&[
    // PSPointLight, PSCapsuleLight: on surfaces
    (0x55e5_2a40_b5d7_9b20, 0x1600),
    (0xa885_ba5d_98ce_46bf, 0x1720),
    // PSPointLightAtmosphericVolumetric, PSCapsuleLightAtmosphericVolumetric: in mist
    (0x5d43_8990_2b7a_1230, 0x1844),
    (0x84d6_9062_8d0f_4d29, 0x195c),
    // PSPointLightUnderwaterVolumetric, PSCapsuleLightUnderwaterVolumetric
    (0x3418_d12b_aef0_2f3c, 0x08cc),
    (0x9ef4_880c_6edb_2123, 0x0adc),
]
