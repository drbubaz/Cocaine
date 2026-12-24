// trace_shadow_rays.hlsli: the trace of the light shadow passes' CS_TraceShadowRays programs, shared by
// the replacements of _Full (07c93bfb77fecebb), _Eighth (96ccb14ef981fd85), _Quarter (0e64f14fae060d04),
// _Half (002e93a6cc2aa355) and FullAdaptive (dbdbf36298727135). Each program runs it twice per trace, on two
// copies of it: on the structure the light record's view-heap slot names, and on the pass's fixed view when
// that slot is 0 (dbdb has two traces, so four copies).
//
// What is shared and why it may be:
// - the walk is a host ray query with the console walk's flags and mask, the same in all twelve copies (the
//   readings' site tables: flags 0x14, mask 0xD5, the opaque test live, a commit ends the walk), and its
//   stop, the literal cap 0xFFFF in all twelve (shadow_rays_trace_at);
// - the candidate body is 07c9's translated code (its unmatched path, console 0x33E8-0x4220; the matched
//   path 0x257C-0x33E0 is the same code, cdiff 633 of 640 instructions, apart from the reject and the dead
//   test below). The 32-bit programs' bodies are the same loads, constants and samples (signature
//   comparison 0.877 with 07c9's; 0e64 and 002e are 96cc's code). Where they differ, the host takes what
//   this text does:
//   - 96cc and 0e64 read the UV buffer's second-stream stride (0e64 also its base) from the first lane
//     outside a waterfall loop (96cc 0x34B8, 0e64 0x346C/0x3470); 07c9's code, used here, reads each
//     lane's own;
//   - the 32-bit forms branch on the owner match for the whole wave (96cc 0x2A68-0x2A6C) and read the
//     instance's fields at scalar addresses: on the console every lane in a body is at one instance (the
//     top level is walked wave-coherently); on the host each lane has its own candidate, and the match,
//     the reject and the instance's fields are the lane's own;
//   - the console's waterfall loops over per-lane descriptors are the lane's own descriptor, indexed per
//     lane (NonUniformResourceIndex).
//
// The names are the decompile's numbers of 07c9's translation, its descriptor-heap
// arrays put back as ResourceDescriptorHeap (README "Descriptors").

// One Wave32 group publishes one atlas entry per tile. The lane that chose
// the entry also wrote the tile table. Read its register directly instead of
// relying on other lanes seeing an unsynchronised groupshared store.
uint shadow_rays_tile_entry(uint entry, uint leader)
{
    // An earlier return can leave a tile without its writer. Never read an
    // inactive lane. Values below 256 tell the store path to skip the atlas.
    bool live = (WaveActiveBallot(true).x & (1u << leader)) != 0u;
    uint value = WaveReadLaneAt(entry, live ? leader : WaveGetLaneIndex());
    return live ? value : 0u;
}

struct BindlessCBV_1_1_1
{
    float4 _m0[4096];
};

// A table's constant view, by its dword of the table's list (t252): with the top bit set its constants lie in
// the heap view (the raw view of the title's graphics heap as the card reads it in place, at the view heap
// slot after the null slot that ends the title's slots) at the offset in its low 28 bits times 16; otherwise
// the dword is the slot of a raw view that begins at them. Row `row` of them (16 bytes).
static const uint HEAP_VIEW_SLOT = 606783u;
float4 table_cbv(uint e, uint row)
{
    bool placed = (e >> 31u) != 0u;
    ByteAddressBuffer b = ResourceDescriptorHeap[min(placed ? HEAP_VIEW_SLOT : e, 999999u)];
    return asfloat(b.Load4((placed ? (e << 4u) : 0u) + (row << 4u)));
}
// The bytes (0, 4, 8 or 12) by which the raw view at each host view heap slot begins before the
// console's view (larp_shader::emit::SLOT_SHIFTS, t253 space1): added to every byte offset through a
// view from the heap, except where the sum passes 2^32, as the translation does.
ByteAddressBuffer view_shifts : register(t253, space1);
uint shadow_rays_view_shift(uint slot) { return view_shifts.Load<uint>(min(slot, 2097151u) * 4); }
uint shadow_rays_shift_off(uint s, uint off) { uint b = off + s; return b < s ? off : b; }
uint shifted(uint slot, uint off) { return shadow_rays_shift_off(shadow_rays_view_shift(slot), off); }
// Whether view heap slot `slot` (a light record's) shows a host ray-tracing structure: one of the title's
// slots whose shift is the structure mark (larp_shader::emit::SHIFT_STRUCTURE), which the layer writes with
// the slot's structure view and only then. Any other slot is not traced (the ray misses): a texture, buffer
// or null view read as a structure is undefined, and on AMD RDNA 2 the walk took its bytes as a node
// address and page-faulted or hung the GPU at the world's first frames.
static const uint TITLE_LIMIT = 606782u;
static const uint SHIFT_STRUCTURE = 0x80u;
bool shows_structure(uint slot) { return slot < TITLE_LIMIT && view_shifts.Load<uint>(slot * 4) == SHIFT_STRUCTURE; }
ByteAddressBuffer heap_srv_raw(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
RWByteAddressBuffer heap_uav_raw(uint i) { RWByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4> heap_tex2d(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4> heap_tex2darray(uint i) { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }
Buffer<float4> heap_buf(uint i) { Buffer<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float> heap_rwtex2d_float(uint i) { RWTexture2D<float> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float4> heap_rwtex2d(uint i) { RWTexture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
RWBuffer<float> heap_rwbuf_float(uint i) { RWBuffer<float> r = ResourceDescriptorHeap[i]; return r; }

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

// What the pass gives every candidate of one lane's ray (the program's registers, set before the walk).
struct ShadowRaysPass
{
    uint records;     // heap slot of the records R (slot 0 +0x280), clamped as the translation clamps it
    uint palette;     // heap slot of the palette of alpha test 2 (slot 0 +0x1C0)
    uint key52;       // owner key ((record +0x24 << 5) & 0xFFE00000) | (record +0x6C & 0x1FFFFF): 07c9 s52
    uint key53;       // (record +0x6C bit 23 ? 0x80000000 : 0) | bfe(record +0x8C, 3, 21): 07c9 s53
    float lod_scale;  // the LOD's factor of t: 07c9 v26
    float3 zero_term; // the vector whose length enters the LOD times 0 (07c9 v19 v20 v21, the origin)
};

// And what the walk's stop leaves (shadow_rays_trace_at): `count`, the candidate loop's passes (the 32-bit
// programs' count register, which X tests > 0xFFFE: 96cc v38, 0e64 v36, 002e v31, dbdb v34 / v35), and `cap`,
// all ones where the loop stopped at the cap, else 0 (07c9 v53, which X tests == -1).
struct ShadowRaysHit
{
    bool hit;
    float t;
    float i;
    float j;
    uint contribution;
    uint geometry;
    uint primitive;
    uint kind;
    uint count;
    uint cap;
};

// All three vertices use the same stream format. Keep the signed 16-bit
// conversion, divide, clamp and scale in the original order.
float2 shadow_rays_unpack_uv(uint packed, float scale)
{
    int2 sn = int2(asint(packed << 16u), asint(packed)) >> 16;
    precise float2 uv = float2(sn) / 32767.0f;
    precise float2 scaled = scale * max(uv, -1.0f);
    return scaled;
}

// A UV stream's byte offsets of the triangle's three vertices. Indices are 16-bit, the stride <= 60 and the
// base < 2^25, both dword aligned: the translation's clamp of these offsets cannot fire, so it is folded.
uint3 shadow_rays_uv_offsets(uint format, uint3 indices)
{
    return ((format >> 7u) & 33554428u) + indices * ((format >> 3u) & 60u);
}

// The barycentric sums in the original order.
float2 shadow_rays_uv_mix(float2 a, float2 b, float2 c, float3 weights)
{
    precise float2 ab = weights.x * a + weights.y * b;
    precise float2 uv = weights.z * c + ab;
    return uv;
}

// Vector loads and cached view shifts by ZerefDragnee1l (larpcity/larp #3765), via recompdev/tequila
// 94e3ef88. The four adaptive or reduced-rate callers also use Hoernchen's pre-branch ballots
// (larpcity/larp #3958) so DXC cannot split the allocation mask across the two branch arms.
// Every load through a heap view adds the view's shift with shadow_rays_shift_off, as the translation does.
// The candidate body (07c9 C 0x2450, J 0x4224): 0xFFFFFFFF commits the candidate, 0 rejects it. `kind` is the
// hit kind the walk holds at its entry and `bound` the t the matched path compares with (below). The
// candidate's attributes are read from the query `q` as each test needs them: rejected owners and solid
// materials need no primitive index or barycentrics.
template <typename Q>
uint shadow_rays_body_at(inout Q q, ShadowRaysPass p, SamplerState s0, uint kind, float bound,
                         ByteAddressBuffer records, uint records_shift, float lodBias)
{
    uint _10174 = q.CandidateInstanceContributionToHitGroupIndex(); // instance +52 (0x2484)
    uint _10176 = 16383u & _10174;
    uint _10280 = ((16777215u & _10174) >> 20u) & 15u;
    uint _10331 = 16777215u & q.CandidateInstanceID(); // instance +48 & 0xFFFFFF (0x2518)
    uint _10336 = (((_10331 >> 7u) & 131071u) << 4u) | _10280;
    // The owner match (0x2510-0x2574).
    bool _10339 = (p.key53 & 2147483647u) == _10336;
    bool _10340 = p.key52 == (((_10331 & 127u) << 21u) | _10336);
    // Matched, with record +0x6C bit 23 (s53 bit 31): reject (0x2580-0x258C). Matched otherwise, the
    // console also requires (hit kind v37 != 0xFE or !(v28 < t)) (0x259C-0x25BC). The hit kind is written in
    // the walk only at a commit, after which the lane leaves it, so the test reads the hit kind the walk is
    // entered with: 0 in the four programs above (v37 is 0 at E), where the test always passes
    // (kind zero). A program whose walk is entered with an earlier trace's hit kind passes it here.
    if ((_10339 || _10340) && (((p.key53 >> 31u) != 0u) || ((kind == 254u) && (bound < q.CandidateTriangleRayT()))))
    {
        return 0u;
    }
    // A DXR BLAS has at most 2^24 geometries. Even adding the 14-bit contribution, the 116-byte record and
    // its last field fit below 2^31 - 64, dword aligned: the translation's clamp of the record's offsets
    // cannot fire, so it is folded. Record traffic waits for the owner rejection.
    uint record = (q.CandidateGeometryIndex() + _10176) * 116u;
    uint flags = records.Load(shadow_rays_shift_off(records_shift, record));
    if ((flags & 245760u) != 0u)
        return 0u;
    float _r84 = asfloat(records.Load(shadow_rays_shift_off(records_shift, record + 84u)));
    if (!(0.0f < _r84))
        return 0xffffffffu;

    uint _11798 = q.CandidatePrimitiveIndex(); // triangle +52 / +56 by the pointer's kind (0x3538): CandidatePrimitiveIndex
    uint2 _r12_16 = records.Load2(shadow_rays_shift_off(records_shift, record + 12u));
    uint _11832 = min(min(((_r12_16.x << 5u) >> 5u), 606782u), 999999u);
    ByteAddressBuffer buf_11832 = ResourceDescriptorHeap[NonUniformResourceIndex(_11832)];
    uint shift_11832 = shadow_rays_view_shift(_11832);
    uint2 _11842 = buf_11832.Load2(shift_11832);
    uint _11849 = ((_11842.x << 4u) & 2097136u) | 12u;
    uint _11857 = buf_11832.Load(shadow_rays_shift_off(shift_11832, min((_11798 << 2u) + _11849, 2147483584u)));
    uint _11862 = 12u + (32752u & (_11857 >> 17u));
    uint2 _11869 = buf_11832.Load2(shadow_rays_shift_off(shift_11832, _11862));
    uint _11882 = (_11849 + (_11842.y << 2u)) + ((((_11869.x << 2u) & 65536u) | (65535u & _11869.y)) << 1u);
    // Three 7-bit offsets name halfwords. Clamp the aligned addresses
    // independently and select each half from the original byte offset.
    uint3 offsets = _11882 + (uint3(_11857 << 1u, _11857 >> 6u, _11857 >> 13u) & 254u);
    uint3 aligned = min(offsets & 0x7ffffffcu, 2147483584u);
    uint3 words = uint3(buf_11832.Load(shadow_rays_shift_off(shift_11832, aligned.x)),
                        buf_11832.Load(shadow_rays_shift_off(shift_11832, aligned.y)),
                        buf_11832.Load(shadow_rays_shift_off(shift_11832, aligned.z)));
    uint3 indices = (words >> ((offsets & 2u) << 3u)) & 65535u;
    if ((records.Load(shadow_rays_shift_off(records_shift, record + 4u)) & 64u) != 0u)
        indices = indices.zyx;
    float2 bary = q.CandidateTriangleBarycentrics();
    precise float _11805 = 1.0f - bary.x;
    precise float _11829 = _11805 - bary.y;
    float3 weights = float3(_11829, bary);
    uint _11938 = min(min(((_r12_16.y << 5u) >> 5u), 606782u), 999999u);
    ByteAddressBuffer buf_11938 = ResourceDescriptorHeap[NonUniformResourceIndex(_11938)];
    uint shift_11938 = shadow_rays_view_shift(_11938);
    uint stream1 = buf_11938.Load(shadow_rays_shift_off(shift_11938, 12u));
    bool firstFloat = (stream1 & 15u) == 2u;
    float scale = 0.0f;
    if (!firstFloat)
        scale = asfloat(buf_11938.Load(shadow_rays_shift_off(shift_11938, 124u)));
    uint3 at1 = shadow_rays_uv_offsets(stream1, indices);
    float2 a1, b1, c1;
    if (firstFloat)
    {
        a1 = asfloat(buf_11938.Load2(shadow_rays_shift_off(shift_11938, at1.x)));
        b1 = asfloat(buf_11938.Load2(shadow_rays_shift_off(shift_11938, at1.y)));
        c1 = asfloat(buf_11938.Load2(shadow_rays_shift_off(shift_11938, at1.z)));
    }
    else
    {
        a1 = shadow_rays_unpack_uv(buf_11938.Load(shadow_rays_shift_off(shift_11938, at1.x)), scale);
        b1 = shadow_rays_unpack_uv(buf_11938.Load(shadow_rays_shift_off(shift_11938, at1.y)), scale);
        c1 = shadow_rays_unpack_uv(buf_11938.Load(shadow_rays_shift_off(shift_11938, at1.z)), scale);
    }
    float2 uv = shadow_rays_uv_mix(a1, b1, c1, weights);
    float _12130 = uv.x, _12133 = uv.y;

    precise float _12135 = 0.0f + p.lod_scale;
    float4 _12153 = asfloat(records.Load4(shadow_rays_shift_off(records_shift, record + 68u)));
    float _12157 = _12153.w;
    uint _12165 = records.Load(shadow_rays_shift_off(records_shift, record + 52u));
    precise float _12174 = _12135 * q.CandidateTriangleRayT();
    precise float _12175 = _12174 + lodBias;
    precise float _12176 = _12153.x * _12130;
    precise float _12177 = _12176 + _12153.z;
    uint _12178 = _12165 << 5u;
    precise float _12179 = _12153.y * _12133;
    precise float _12180 = _12179 + _12157;
    // The texture's size and levels (console 0x2D60-0x2E80, a waterfall loop over the lanes'
    // descriptors): the lane's own texture, indexed per lane.
    Texture2D<float4> alpha = heap_tex2d(NonUniformResourceIndex(min(_12178 >> 5u, TITLE_LIMIT)));
    uint levels;
    uint2 size = spvTextureSize(alpha, 0u, levels);
    // The packed descriptor has 16-bit dimensions minus one. Its
    // mip shift is bits 12..15 of 0x90000fac (zero), independent of levels.
    uint2 extent = ((size - 1u) & 65535u) + 1u;
    precise float _12253 = _12175 + _12175;
    float minExtent = float(min(extent.x, extent.y));
    // Both extents are in [1, 65536], so the signed-zero case is unreachable.
    precise float _12266 = 7.0f + log2(_12253);
    float _12271 = ((asuint(_12266) & 2147483647u) == 0u) ? 0.0f : max(0.0f, _12266);
    precise float _12273 = (-1.0f) + log2(minExtent);
    precise float _12274 = (-5.0f) + _12273;
    float _12279 = ((asuint(_12274) & 2147483647u) == 0u) ? 0.0f : max(0.0f, _12274);
    uint _12282 = asuint(_12271) | asuint(_12279);
    float _12286 = ((_12282 & 2147483647u) == 0u) ? asfloat(_12282) : min(_12271, _12279);
    float opacity = alpha.SampleLevel(s0, float2(_12177, _12180), _12286).w;
    if (!(opacity >= _r84))
        return 0u;
    if ((flags & (1u << 18u)) == 0u)
        return 0xffffffffu;

    // The palette and the second stream are needed only after the first alpha test passes.
    uint _12310 = buf_11938.Load(shadow_rays_shift_off(shift_11938, 4u));
    uint stream2 = buf_11938.Load(shadow_rays_shift_off(shift_11938, 16u));
    ByteAddressBuffer palette = heap_srv_raw(p.palette);
    uint palette_shift = shadow_rays_view_shift(p.palette);
    uint _12364 = records.Load(shadow_rays_shift_off(records_shift, record + 56u));
    uint colorAddr = ((_12310 >> 7u) & 33554428u) + indices.x * ((_12310 >> 3u) & 60u);
    uint color = buf_11938.Load(shadow_rays_shift_off(shift_11938, colorAddr));
    precise float _12368 = 0.0039215688593685626983642578125f * float((color >> 8u) & 255u);
    precise float _12369 = 63.0f * _12368;
    uint _12371 = uint(_12369) << 4u;
    uint _12372 = _12364 + _12371;
    // The record's palette offset is unbounded: keep the translation's clamps.
    uint _12376 = min((656u + _12372), 2147483584u) >> 2u;
    float3 _12386 = asfloat(palette.Load3(shadow_rays_shift_off(palette_shift, _12376 * 4u)));
    uint _12392 = min((528u + _12372), 2147483584u) >> 2u;
    float3 _12402 = asfloat(palette.Load3(shadow_rays_shift_off(palette_shift, _12392 * 4u)));
    float _12404 = _12402.y;
    if (firstFloat && (stream2 & 15u) != 2u)
        scale = asfloat(buf_11938.Load(shadow_rays_shift_off(shift_11938, 124u)));
    uint3 at2 = shadow_rays_uv_offsets(stream2, indices);
    float2 a2, b2, c2;
    if ((stream2 & 15u) == 2u)
    {
        a2 = asfloat(buf_11938.Load2(shadow_rays_shift_off(shift_11938, at2.x)));
        b2 = asfloat(buf_11938.Load2(shadow_rays_shift_off(shift_11938, at2.y)));
        c2 = asfloat(buf_11938.Load2(shadow_rays_shift_off(shift_11938, at2.z)));
    }
    else
    {
        a2 = shadow_rays_unpack_uv(buf_11938.Load(shadow_rays_shift_off(shift_11938, at2.x)), scale);
        b2 = shadow_rays_unpack_uv(buf_11938.Load(shadow_rays_shift_off(shift_11938, at2.y)), scale);
        c2 = shadow_rays_unpack_uv(buf_11938.Load(shadow_rays_shift_off(shift_11938, at2.z)), scale);
    }
    float2 uv2 = shadow_rays_uv_mix(a2, b2, c2, weights);
    float _12579 = uv2.x, _12565 = uv2.y;
    precise float _12580 = _12402.x * _12579;
    precise float _12581 = _12386.x * _12579;
    precise float _12582 = _12404 * _12565;
    precise float _12583 = _12582 + _12580;
    precise float _12584 = _12386.y * _12565;
    precise float _12585 = _12584 + _12581;
    precise float _12586 = _12402.z + _12583;
    precise float _12587 = _12386.z + _12585;
    uint slot = palette.Load(shadow_rays_shift_off(palette_shift, (min(1936u + _12372, 2147483584u) >> 2u) * 4u));
    Texture2D<float4> overlay = heap_tex2d(NonUniformResourceIndex(min(slot & 0x7ffffffu, TITLE_LIMIT)));
    return 0.125f <= overlay.SampleLevel(s0, float2(_12586, _12587), _12286).w ? 0xffffffffu : 0u;
}

// No hit: what X reads after a walk that commits nothing (t is t max, I, J and the pointers 0), and a count of
// 0 below the cap.
ShadowRaysHit shadow_rays_miss(float tmax)
{
    ShadowRaysHit h;
    h.hit = false;
    h.t = tmax;
    h.i = 0.0f;
    h.j = 0.0f;
    h.contribution = 0u;
    h.geometry = 0u;
    h.primitive = 0u;
    h.kind = 0u;
    h.count = 0u;
    h.cap = 0u;
    return h;
}

// One copy's walk (07c9 heap copy: E 0x1E08, W [0x1E00, 0x4398), X 0x4398; the fixed copy the same at
// +0x2A00) as a host ray query on `scene`.
// - Flags 0x14: ACCEPT_FIRST_HIT_AND_END_SEARCH (a commit, opaque or from the body, takes the lane out of
//   the walk, 0x4388-0x4390) and CULL_BACK_FACING_TRIANGLES (cull multiplier 1, 0x232C; the instance's
//   flags enter as D3D12 uses them). No opacity flag: the opaque test is live (triangle +48 bit 0 and the
//   instance's flags, 0x2400-0x2444), so the host decides from the geometry's and the instance's flags,
//   and only non-opaque candidates reach the body. Mask 0xD5 (instance +48 & 0xD5000000, 0x21B4).
// - The host can skip procedural primitives because larp-gpu rt::describe accepts only triangles.
// - The ray: [t min, t max) on the console (0x23D0, 0x23E0), [t min, t max] on the host; a candidate at
//   exactly t max may differ. D3D12 takes no t min below 0: the host traces
//   [max(t min, 0), t max], so a candidate in [t min, 0) is not found. A ray with a NaN, or with no
//   range left, is not traced; the console's walk finds nothing in an empty range either.
// - The root load (header +48) is the constant 1: the root skip of the 32-bit form is never taken.
// - The stop: every walk of the five programs counts its passes and leaves at a count of 0xFFFF, a literal in
//   the code, and X counts a capped lane as a hit. 07c9 counts the wave's passes (s19 += 1, then
//   `s_cmpk_gt_u32 s19, 0xfffe` before the pass's node test: 0x1FC4/0x1FCC, fixed 0x49C4/0x49CC; the lanes
//   still in the walk get v53 = -1 and leave it), and X tests v53 == -1 (0x43A0, 0x6DA0). The 32-bit forms
//   count each lane's node visits (+1 at each top- and bottom-level pass) and end the lane after the pass
//   when !(0xFFFF > count) (`v_cmp_gt_u32 0xffff, count`: 96cc v38 0x4794, fixed 0x722C; 0e64 v36 0x4744,
//   0x71E4; 002e v31 0x468C, 0x712C; dbdb trace 1 v34 0x4824, v35 0x7374, trace 2 v34 0xCC34, v35 0xF754),
//   and X tests count > 0xFFFE (96cc 0x7334, 0x76E4; 0e64 0x72EC, 0x769C; 002e 0x7234, 0x75E4; dbdb 0x74A4,
//   0x788C, 0xF854, 0xFB7C). A capped lane has nothing committed (a commit ends the walk first), so X reads
//   the committed pointers as 0: the console's hit path then reads the structure's header through them, which
//   the host has not; the host gives what the query holds, the miss's values (t max; I, J, contribution,
//   geometry, primitive and kind 0). Here the candidate loop counts its passes from 0, one per candidate,
//   and before a candidate's body ends the query at count > 0xFFFE (the same test as 0xFFFF > count failing),
//   with `count` and `cap` (all ones) in the result. A pass of the console's walk is a node visit and a pass
//   of the candidate loop is a candidate, and a ray has at most as many candidates as node visits (07c9: as
//   the wave has passes): so the host's stop never ends a ray the console would not have ended, and it may
//   let one go on that the console would have ended.
// - The LDS stack and the walk's registers are gone with the walk.
// - `kind` and `bound`: the hit kind the walk is entered with and the matched path's bound (shadow_rays_body_at).
ShadowRaysHit shadow_rays_trace_at(RaytracingAccelerationStructure scene, float3 origin, float tmin, float3 direction,
                                   float tmax, ShadowRaysPass p, SamplerState s0, uint kind, float bound)
{
    ShadowRaysHit h = shadow_rays_miss(tmax);
    float t0 = max(tmin, 0.0f);
    if (!(t0 < tmax) || isnan(tmin) || any(isnan(origin)) || any(isnan(direction)))
    {
        return h;
    }
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_BACK_FACING_TRIANGLES | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    RayDesc ray = { origin, t0, direction, tmax };
    q.TraceRayInline(scene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_BACK_FACING_TRIANGLES, 0xD5u, ray);
    // Misses and opaque hits never need a record view. Resolve its slot and
    // byte shift once per walk, keeping per-candidate texture indices divergent.
    if (q.Proceed())
    {
        ByteAddressBuffer records = heap_srv_raw(p.records);
        uint records_shift = shadow_rays_view_shift(p.records);
        // This term is zero for finite lengths. Keep its exact NaN/Inf behavior.
        precise float xy = p.zero_term.x * p.zero_term.x + p.zero_term.y * p.zero_term.y;
        precise float len2 = p.zero_term.z * p.zero_term.z + xy;
        precise float lodBias = sqrt(len2) * 0.0f + 0.0f;
        do
        {
            // The stop (above): a capped lane leaves with nothing committed.
            h.count += 1u;
            if (h.count > 65534u)
            {
                h.cap = 4294967295u;
                q.Abort();
                break;
            }
            // A non-opaque candidate: the body (C 0x2450 to J 0x4224).
            // J (0x4224): v65 == -1 commits; the commit ends the lane's walk.
            if (shadow_rays_body_at(q, p, s0, kind, bound, records, records_shift, lodBias) == 4294967295u)
            {
                q.CommitNonOpaqueTriangleHit();
                q.Abort();
                break; // No further Proceed on the aborted query.
            }
        } while (q.Proceed());
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        h.hit = true;
        h.t = q.CommittedRayT();
        float2 b = q.CommittedTriangleBarycentrics();
        h.i = b.x;
        h.j = b.y;
        h.contribution = q.CommittedInstanceContributionToHitGroupIndex();
        h.geometry = q.CommittedGeometryIndex();
        h.primitive = q.CommittedPrimitiveIndex();
        h.kind = q.CommittedTriangleFrontFace() ? 254u : 255u;
    }
    return h;
}

// A walk entered with hit kind 0 (the four programs above).
ShadowRaysHit shadow_rays_trace(RaytracingAccelerationStructure scene, float3 origin, float tmin, float3 direction,
                                float tmax, ShadowRaysPass p, SamplerState s0)
{
    return shadow_rays_trace_at(scene, origin, tmin, direction, tmax, p, s0, 0u, 0.0f);
}
