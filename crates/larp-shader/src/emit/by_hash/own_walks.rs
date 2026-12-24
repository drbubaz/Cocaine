// The entries of `by_hash::OWN_WALKS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
&[
    // CS_IrradianceCache_ShadeVerify: a lane is a ray of a world-space probe, and shades the point
    // it hit. The four light loops at 0x71a8, 0xc0b0, 0xf778 and 0x130a0 test the lane's own bit;
    // the six at 0xa410, 0xb118, 0xdaf8, 0xe7f8, 0x11640 and 0x12328 (volumes) do not and stay.
    0x5a51_983c_7d66_607b,
]
