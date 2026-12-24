// Adapted from larp-more-better v0.6.3, GPL-3.0-or-later.
// The entries of `sites::TABLE`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
//
// Completeness (wave 5K, the glasses/elevator stall hunt): `LARP_SITES_DERIVE=1 tequila
// translate --list <game>/shaders.rpf` over the whole GTA VI corpus (26,503 containers, 26,084
// programs) finds a node test (`image_bvh64_intersect_ray` / `image_bvh_intersect_ray`) in
// exactly these 64 programs and in no other: no program walks a BVH in software for want of
// an entry. 58 are substituted as host ray queries; the other six, which `host_bindings`
// refuses (the five `shadowmask:CS_TraceShadowRays_*` with a heap-selected structure, and
// `GpuParticleCollision:CS_CollisionRaytraced` with own-lane reads), and every one of the
// 64 besides, ship a hardware-RT replacement (`shaders/replace/<hash>.compute.views`; see
// `builtin_parameters_and_host_bindings`). None of them is a glass, mirror or transparency
// pass. A new entry belongs here only for a program that scan reports unlisted.
&[
    include!("table/f607780aa8e502d0.rs"),
    include!("table/0873f80dd84a3c5c.rs"),
    include!("table/32ed072b9f845048.rs"),
    include!("table/559d9f0184e15fe3.rs"),
    include!("table/36f04a4ed0ad1d9b.rs"),
    include!("table/3592426e3e9142d8.rs"),
    include!("table/b58eb3ca6ee46427.rs"),
    include!("table/f22a76fcb967ee59.rs"),
    include!("table/7ec122fc9eedf367.rs"),
    include!("table/ffd9788ba9fec033.rs"),
    include!("table/693d1d787d4a22eb.rs"),
    include!("table/6d7fe7745ab9c6d8.rs"),
    include!("table/a1b20bc47e3c9597.rs"),
    include!("table/e8c962358d862e3f.rs"),
    include!("table/afeea48bbb9913ad.rs"),
    include!("table/17829ac71aab4e8d.rs"),
    include!("table/1250dc0656b3c091.rs"),
    include!("table/fb515ca95d694c18.rs"),
    include!("table/9ac4b1d124bf5473.rs"),
    include!("table/41d9434155880e8a.rs"),
    include!("table/002e93a6cc2aa355.rs"),
    include!("table/0e64f14fae060d04.rs"),
    include!("table/96ccb14ef981fd85.rs"),
    include!("table/07c93bfb77fecebb.rs"),
    include!("table/4e816e1ef600ddcf.rs"),
    include!("table/c44697c4f620d86e.rs"),
    include!("table/be1e7049f0bd75d0.rs"),
    include!("table/f76abe011ea678b3.rs"),
    include!("table/0f9382de73901605.rs"),
    include!("table/d5f6125b52723fc9.rs"),
    include!("table/ca91c1392fd098a4.rs"),
    include!("table/534b3645dd344ab2.rs"),
    include!("table/813783478ebb80e6.rs"),
    include!("table/a41f0b553a07e79d.rs"),
    include!("table/22f3f0f74693bff9.rs"),
    include!("table/221925bf9ed4e06e.rs"),
    include!("table/5f13c9550dc4ab39.rs"),
    include!("table/51ada146938b49a2.rs"),
    include!("table/b0f711280e298008.rs"),
    include!("table/aeb93e0888250bd3.rs"),
    include!("table/a74a0746279f960d.rs"),
    include!("table/3d121c93c7f9a057.rs"),
    include!("table/645f920002a6a43f.rs"),
    include!("table/47c46db387f30d7e.rs"),
    include!("table/0fa0a1fcb90a8d21.rs"),
    include!("table/08e50a381bf0a55d.rs"),
    include!("table/381ef16494cc782d.rs"),
    include!("table/8e5d070d8d4793ea.rs"),
    include!("table/43ce3255529b200a.rs"),
    include!("table/e9c39e7efe3c508d.rs"),
    include!("table/c2d3fdeffa839418.rs"),
    include!("table/9ad3577822ed8af2.rs"),
    include!("table/d50c03da6d935d87.rs"),
    include!("table/881646f629ed5b13.rs"),
    include!("table/b1e1f8b58b12a8bb.rs"),
    include!("table/a96bb7e19625fc8d.rs"),
    include!("table/9701445db7a7e2f9.rs"),
    include!("table/f656e96a62bb116b.rs"),
    include!("table/dbdbf36298727135.rs"),
    include!("table/3adb6fc86da11a5b.rs"),
    include!("table/306e8053bb5c7b83.rs"),
    include!("table/02737aba304c298a.rs"),
    include!("table/be59cd593738e557.rs"),
    include!("table/caf96a3229145fa6.rs"),
]
