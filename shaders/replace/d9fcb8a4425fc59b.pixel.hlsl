// d9fcb8a4425fc59b, pixel: PS_DeferredTexturedStdNC (terrain / ground-cover G-buffer fill).
// Paired with mesh shader df4b2c7798c14c90 (MS_VS_TransformTerrainNormalTint), ~25 draws/frame.
// Console program: 399 RDNA instructions, 31 VGPRs.
//
// Interface: the translation's, with its promoted bindings kept by the sidecars beside this file
// (`shader_replace::apply` drops promotions for a replacement unless sidecars name them again):
// - b0 space0: user data, 20 dwords. Dword 14 = slot 4 Constants dword 1 (material byte offset),
//   dword 17 = USER_ZERO (Other(266), always 0), dword 18 = packed raw-view shifts
//   (Other(267), `.srvs` `shift 18`). Dword 9 (slot 1 table) is listed, not read.
//   Every read other than dword 17 adds dword 17 to its row: NVIDIA returns stale root
//   constants read at a row the code names in pixel programs of mesh pipelines
//   (`larp_shader::emit::USER_ZERO`).
// - b128 space1 = slot 2 entry 0 (material constants), b129 space1 = slot 1 entry 10 (`.cbvs`).
// - t128..t131 space1 root SRVs (`.srvs`): t128 = slot 0 entry 55 (frame constants: 0x5e8 fade,
//   0x5f0 frame index, 0x620 spec-AA bias), t129 = slot 0 entry 50 (0xc alpha cutoff, 0x274 alpha
//   scale), t130 = slot 0 entry 79 (0x0 flags, 0x18 blend override), t131 = slot 1 entry 4
//   (0x44 jitter delta). Raw shift of t<128+k> in bits 2k..2k+1 of dword 18.
// - t0 space2: slot 0 entry 86, raw table SRV (`.tsrvs`): the material's three texture indices.
//   Its raw shift is bits 30..31 of dword 18.
// - Samplers: the title's sampler heap descriptors 82 (0x520) and 67 (0x430), as the console's
//   `s_load_dwordx4 s[16:17]` reads them (the translation's promoted s15/s0 space2 are dropped
//   for any replacement).
// - Signatures: ISG1 / OSG1 identical to the translation (registers 0..7 + SV_Barycentrics;
//   SV_Target0 xyzw, SV_Target1 xyzw written xyz, SV_Target2 xy).
//
// Semantics are the translation's, op for op (same constants, same operation order, same
// mul_legacy zero guards, rsqrt(max(x, FLT_MIN)), saturating frac, f16 attribute unpacking,
// console kill-a-quad-with-no-live-lane structure, quad-lane-0 coarse derivatives). Changes,
// none of which alters a written pixel:
// - Coarse derivatives: three QuadReadLaneAt (lanes 0, 1, 2) and two subtractions per
//   component instead of DerivFineX/Y + QuadReadLaneAt(0) pairs (9 quad reads instead of
//   6 derivatives + 7 quad reads); lane1 - lane0 and lane2 - lane0 are the same fp32 differences.
// - Outputs of discarded lanes are not computed (the translation selects quad-lane-0 values
//   for them; a discarded lane writes nothing): one discard, then the stores.
// - The albedo level-of-detail query (image_get_lod / CalculateLOD, a texture instruction) only
//   chooses between the dithered (lod <= 0) and the cutoff alpha test. Both tests are evaluated
//   (the cutoff dword is a uniform root-view load) and the query runs only in waves where a live
//   lane's two tests disagree; elsewhere either answer is the same. Opaque ground (alpha >= 0.5,
//   cutoff <= alpha) never queries. It also runs after the combined kill, not before it.
//
// Audit of 02ff12078399abd9 (PS_TexturedDeferred, paired with mesh 56a84ca73fca9a9c, assigned
// with this one): 31,296-byte console program, 5,565 RDNA instructions, 95 texture samples,
// 30 v_cmpx_eq_u32 waterfall loops over per-lane descriptors, 67 execz branches, an image_store
// and 11 promoted table SRVs with packed shifts; translation 76 KB of DXIL. Not hand-replaced:
// it cannot be re-derived with complete confidence in one pass, and a partial translation is
// not shipped (see the commit message for the numbers).

// The quad-uniform early-outs below are wave-sensitive control flow around implicit-LOD
// sampling; every lane of a quad takes the same path, so the gradients are defined.
#pragma dxc diagnostic ignored "-Winline-asm"

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[5];
};

cbuffer MatCb : register(b128, space1)   // slot 2 entry 0
{
    uint4 mat_cb[17];
};

cbuffer ViewCb : register(b129, space1)  // slot 1 entry 10
{
    uint4 view_cb[13];
};

ByteAddressBuffer frame_buf : register(t128, space1); // slot 0 entry 55
ByteAddressBuffer cut_buf   : register(t129, space1); // slot 0 entry 50
ByteAddressBuffer flag_buf  : register(t130, space1); // slot 0 entry 79
ByteAddressBuffer jit_buf   : register(t131, space1); // slot 1 entry 4
ByteAddressBuffer tex_ids   : register(t0, space2);   // slot 0 entry 86

static const uint RAW_MAX_OFFSET = 2147483584u;
static const uint TITLE_INDEX_MASK = 0x07ffffffu;
static const uint SIGN = 0x80000000u;
static const float FLT_MIN_N = asfloat(0x00800000u);

// v_fract_f32: never 1.0.
float sat_frac(float x)
{
    float r = frac(x);
    return (r >= 1.0f) ? asfloat(0x3f7fffffu) : r;
}

// v_mul_legacy_f32 of a value and a reciprocal: 0 * anything is 0. Used for the octahedral
// encoding's sign tests, whose result cannot reach an output through a NaN (the encoded value is
// then NaN either way).
float mul_legacy_rcp(float x, float r)
{
    return (x == 0.0f) ? 0.0f : x * r;
}

// a * b by an FMad with a -0.0 addend: the same single rounding (and sign of zero) as the
// multiply, but opaque to dxc, which otherwise reassociates `fast` multiply chains into another
// order than the translation's. (`precise` would also do it, but dxc spreads it to every
// operation above and to the branch conditions before it, and a precise FMad is not fused.)
float mul_kept(float a, float b)
{
    return mad(a, b, -0.0f);
}

// IEEE `x >= 0` / `x <= 0` on the bits (false for NaN), immune to fast-math predicate rewrites.
bool ge_zero_bits(float x)
{
    const uint b = asuint(x);
    return or(b <= 0x7f800000u, b == SIGN);
}

bool le_zero_bits(float x)
{
    const uint b = asuint(x);
    return or(b == 0u, and(b >= SIGN, b <= 0xff800000u));
}

// IEEE `x == 0` (either zero; false for NaN) on the bits.
bool is_zero_bits(float x)
{
    return (asuint(x) << 1u) == 0u;
}

// Whether any non-helper lane of the 2x2 quad is live.
bool quad_any_live(bool live)
{
    uint v = (uint)and(live, !IsHelperLane()); // no short-circuit branch
    v |= QuadReadAcrossX(v);
    v |= QuadReadAcrossY(v);
    return v != 0u;
}

struct PSInput
{
    linear float         clip0  : SV_ClipDistance0; // reg 0 x
    noperspective float4 pos    : SV_Position;      // reg 1
    nointerpolation uint4 pk    : TEXCOORD0;        // reg 2: packed halves
    linear float4        tan_u  : TEXCOORD1;        // reg 3
    linear float4        tan_v  : TEXCOORD2;        // reg 4
    linear float2        prev   : TEXCOORD4;        // reg 5 xy
    linear float2        uv     : TEXCOORD5;        // reg 5 zw
    linear float3        view   : TEXCOORD6;        // reg 6 xyz
    linear float         prev_w : TEXCOORD7;        // reg 6 w
    nointerpolation uint front  : SV_IsFrontFace;   // reg 7 x
    linear float3        bary   : SV_Barycentrics;
};

struct PSOutput
{
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float2 rt2 : SV_Target2;
};

PSOutput main(PSInput i)
{
    PSOutput o; // a discarded lane writes nothing; SV_Target1.w is not written (as translated)

    const uint zero   = ud[4].y;            // dword 17
    const uint shifts = ud[4u + zero].z;    // dword 18
    const uint mat    = ud[3u + zero].z;    // dword 14
    const uint sh128  = (shifts & 3u) << 2u;
    const uint sh129  = shifts & 12u;
    const uint sh130  = (shifts >> 2u) & 12u;
    const uint sh_ids = (shifts >> 28u) & 12u;

    // Previous-frame position: the reciprocal and its mul_legacy zero guards are not `fast`, as
    // translated (a zero w gives an infinite reciprocal the guard must see). Computed here, before
    // any branch, so `precise` reaches nothing but these attributes.
    precise float rw = 1.0f / i.prev_w;
    precise float pvx = is_zero_bits(i.prev.x) ? 0.0f : i.prev.x * rw;
    precise float pvy = is_zero_bits(i.prev.y) ? 0.0f : i.prev.y * rw;

    // Dithered fade (interleaved gradient noise) and the first test: alpha from the flat
    // attribute's high half, squared.
    const uint frame = frame_buf.Load(1520u + sh128);
    const float fseed = (float)((frame + 9u) & 63u);
    const float ny0 = mad(asfloat(0x40b2d2d8u), fseed, i.pos.y);
    const float nx0 = mad(asfloat(0x40b2d2d8u), fseed, i.pos.x);
    const float ign = sat_frac(asfloat(0x4253ee82u)
        * sat_frac(mad(asfloat(0x3d897143u), nx0, asfloat(0x3bbf4590u) * ny0)));
    const float a0 = f16tof32(i.pk.y >> 16u);
    // ign > a0 * a0, ordered (a NaN alpha kills nothing, as translated), on the bits: both sides
    // are non-negative (ign is a fraction, possibly -0; a square), where float order is integer
    // order, and every NaN pattern compares above a fraction's.
    const bool kill0 = (asuint(ign) & 0x7fffffffu) > asuint(a0 * a0);

    // Neither fade needs neighbour data. Test their intersection once before texture ID reads.
    // Distance fade (uniform branch).
    float fade = 1.0f;
    [branch]
    if (mat_cb[12].z != 0u)
    {
        const float2 fd = asfloat(frame_buf.Load2(1512u + sh128));
        fade = saturate(fd.y * (i.pos.w - fd.x));
    }
    const bool live1 = !or(ign > fade, kill0);

    [branch]
    if (!quad_any_live(live1))
    {
        discard;
        return o;
    }

    // Octahedral vertex normal from the packed halves of pk.z.
    const float ox = mad(f16tof32(i.pk.z), 2.0f, -1.0f);
    const float oy = mad(f16tof32(i.pk.z >> 16u), 2.0f, -1.0f);
    const float oz = (1.0f - abs(ox)) - abs(oy);
    const uint sb = asuint(saturate(-oz));
    const float vny = asfloat((0.0f <= oy) ? (sb ^ SIGN) : sb) + oy;
    const float vnx = asfloat((0.0f <= ox) ? (sb ^ SIGN) : sb) + ox;
    const float vr = rsqrt(max(mad(oz, oz, mad(vnx, vnx, vny * vny)), FLT_MIN_N));
    const float vNy = vny * vr;
    const float vNx = vnx * vr;
    const float vNz = vr * oz;

    // Material texture indices (raw table SRV, each offset clamped as the translation does).
    const uint ids_lim = RAW_MAX_OFFSET - sh_ids;
    const uint id_alb  = tex_ids.Load(min(mat, ids_lim) + sh_ids);
    const uint id_spec = tex_ids.Load(min(mat + 4u, ids_lim) + sh_ids);
    const uint id_nrm  = tex_ids.Load(min(mat + 8u, ids_lim) + sh_ids);

    // The material is draw-uniform. Keep heap reads uniform across surviving
    // quads on RDNA 2 and keep malformed IDs out of the host's reserved slots.
    Texture2D<float4> tex_alb  = ResourceDescriptorHeap[min(WaveReadLaneFirst(id_alb & TITLE_INDEX_MASK), TITLE_LIMIT)];
    Texture2D<float4> tex_spec = ResourceDescriptorHeap[min(WaveReadLaneFirst(id_spec & TITLE_INDEX_MASK), TITLE_LIMIT)];
    Texture2D<float4> tex_nrm  = ResourceDescriptorHeap[min(WaveReadLaneFirst(id_nrm & TITLE_INDEX_MASK), TITLE_LIMIT)];
    SamplerState samp_alb = SamplerDescriptorHeap[82];
    SamplerState samp_mat = SamplerDescriptorHeap[67];

    const uint face_sign = i.front != 0u ? 0u : SIGN;
    const float blend_ovr = asfloat(flag_buf.Load(24u + sh130));
    const float sx = asfloat(asuint(i.tan_u.x) ^ face_sign);
    const float sy = asfloat(asuint(i.tan_u.y) ^ face_sign);
    const float sz = asfloat(asuint(i.tan_u.z) ^ face_sign);

    // Tangent-space normal map (BC5-style xy, z = fast sqrt bit trick of the console code).
    const float2 nm = tex_nrm.Sample(samp_mat, i.uv).xy;
    // Tangent frame: bitangent = sign * cross(tan_v, tan_u), scaled by the normal strength. Made after
    // the combined kill and the normal map's sample is issued, so its six values are not live across
    // the kill or the sample's wait (the attributes are read where they are used).
    const float cz = mad(i.tan_u.y, i.tan_v.x, -(i.tan_u.x * i.tan_v.y));
    const float cx = mad(i.tan_u.z, i.tan_v.y, -(i.tan_u.y * i.tan_v.z));
    const float cy = mad(i.tan_u.x, i.tan_v.z, -(i.tan_u.z * i.tan_v.x));
    const float bsign = f16tof32(i.pk.w >> 16u);
    const float nstr = asfloat(mat_cb[2].w);
    const float tx = nstr * i.tan_v.x;
    const float ty = nstr * i.tan_v.y;
    const float tz = nstr * i.tan_v.z;
    // Kept products: dxc would reassociate (nstr * (bsign * c)) * tny into
    // ((nstr * bsign) * tny) * c.
    const float bx = mul_kept(nstr, mul_kept(bsign, cx));
    const float by = mul_kept(nstr, mul_kept(bsign, cy));
    const float bz = mul_kept(nstr, mul_kept(bsign, cz));
    const float tny = mad(nm.y, 2.0f, -1.0f);
    const float tnx = mad(nm.x, 2.0f, -1.0f);
    const float tnz2 = max(asfloat(0x38d1b717u), mad(-tnx, tnx, mad(-tny, tny, 1.0f)));
    const float tnz = asfloat((asint(tnz2) >> 1) + 532487669);
    const float mnx = mad(tnz, sx, mad(tx, tnx, bx * tny));
    const float mny = mad(tnz, sy, mad(ty, tnx, by * tny));
    const float mnz = mad(tnz, sz, mad(tz, tnx, bz * tny));

    const float3 spec = tex_spec.Sample(samp_mat, i.uv).xyz;
    const float4 alb = tex_alb.Sample(samp_alb, i.uv);

    const uint flags = flag_buf.Load(sh130);
    const bool tint_tex = (flags & 1u) == 1u;

    const float3 vofs = asfloat(view_cb[12].xyz);
    const float vz = vofs.z + i.view.z;
    const float vy = vofs.y + i.view.y;
    const float vx = vofs.x + i.view.x;

    const float blend = asfloat(select(ge_zero_bits(blend_ovr), asuint(blend_ovr), mat_cb[11].x));
    const float bw = saturate(i.tan_u.w + blend);

    // Blend the mapped normal toward the vertex normal, renormalize.
    const float fny = mad(bw, vNy - mny, mny);
    const float fnx = mad(bw, vNx - mnx, mnx);
    const float fnz = mad(bw, vNz - mnz, mnz);
    const uint tint_on = mat_cb[11].w;
    const float rough_base = saturate(i.tan_v.w + spec.y);
    const float fr = rsqrt(max(mad(fnz, fnz, mad(fnx, fnx, fny * fny)), FLT_MIN_N));
    const float Nx = fnx * fr;
    const float Ny = fny * fr;
    const float Nz = fnz * fr;

    // Fresnel-style roughness boost from the view direction.
    const float vr2 = rsqrt(max(mad(vz, vz, mad(vx, vx, vy * vy)), FLT_MIN_N));
    // Kept products: Ny * (vy * vr2) would become (vy * Ny) * vr2.
    const float Vy = mul_kept(vy, vr2);
    const float Vx = mul_kept(vx, vr2);
    const float Vz = mul_kept(vz, vr2);
    const float ndv = mad(-Nz, Vz, mad(Nx, -Vx, -(Ny * Vy)));
    const float f1 = saturate(1.0f - ndv);
    const float f2 = f1 * f1;
    const float f4 = f2 * f2;
    const float f10 = (f4 * f4) * f2;
    const float rough = mad(f10, mad(asfloat(mat_cb[16].x) + 1.0f, rough_base, -rough_base), rough_base);

    // Albedo vertex tint.
    const float tint_lo_r = f16tof32(i.pk.x);
    const float tint_lo_g = f16tof32(i.pk.x >> 16u);
    const float tint_lo_b = f16tof32(i.pk.y);
    float3 col;
    [branch]
    if (or(tint_on == 0u, !tint_tex))
    {
        const float ta = asfloat(tint_on);
        col.x = mad(ta, tint_lo_r - 1.0f, 1.0f) * alb.x;
        col.y = mad(ta, tint_lo_g - 1.0f, 1.0f) * alb.y;
        col.z = mad(ta, tint_lo_b - 1.0f, 1.0f) * alb.z;
    }
    else
    {
        const float ta = spec.z;
        const float luma = mad(asfloat(0x3d93a92au), alb.z,
            mad(asfloat(0x3e59999au), alb.x, asfloat(0x3f372474u) * alb.y));
        const float k = saturate((16.0f * asfloat(tint_on)) * luma);
        col.y = mad(mad(k, tint_lo_g, -alb.y), ta, alb.y);
        col.x = mad(mad(k, tint_lo_r, -alb.x), ta, alb.x);
        col.z = mad(mad(k, tint_lo_b, -alb.z), ta, alb.z);
    }

    // Only motion output consumes jitter. Keep it out of the material samples.
    const uint sh131 = (shifts >> 4u) & 12u;
    const float2 jit = asfloat(jit_buf.Load2(68u + sh131));

    // Final alpha test: dithered (2x) when magnified, plain cutoff otherwise.
    const float alpha = saturate((asfloat(mat_cb[11].z) * alb.w) * asfloat(cut_buf.Load(628u + sh129)));
    const float cutoff = asfloat(cut_buf.Load(12u + sh129));
    // The console picks the test by the albedo's level of detail (image_get_lod, sampler 82):
    // `0 >= lod`. Where both tests agree the level does not matter, so the query (a texture
    // instruction) runs only in a wave where some live lane's tests disagree (a helper's vote
    // only costs a query). The branch is wave-uniform, so every quad is whole and the query's
    // implicit derivatives are the translation's.
    const bool keep_mag = !(ign > alpha * 2.0f);
    const bool keep_min = !(cutoff > alpha);
    bool keep = keep_mag;
    [branch]
    if (WaveActiveAnyTrue(and(live1, keep_mag != keep_min)))
    {
        // `0 >= lod` ordered, as translated: a NaN level takes the cutoff test.
        keep = select(le_zero_bits(tex_alb.CalculateLevelOfDetail(samp_alb, i.uv)), keep_mag, keep_min);
    }
    const bool live2 = and(live1, keep);

    // Specular anti-aliasing from the quad's coarse normal derivatives (lane 0 relative), on
    // every lane of the quad: killed lanes and helpers feed their neighbours.
    const float3 N = float3(Nx, Ny, Nz);
    const float3 q0 = QuadReadLaneAt(N, 0u);
    const float3 dNdx = QuadReadLaneAt(N, 1u) - q0;
    const float3 dNdy = QuadReadLaneAt(N, 2u) - q0;

    if (!live2)
    {
        discard;
    }

    const float var_x = mad(dNdx.z, dNdx.z, mad(dNdx.x, dNdx.x, dNdx.y * dNdx.y));
    const float var_y = mad(dNdy.z, dNdy.z, mad(dNdy.x, dNdy.x, dNdy.y * dNdy.y));
    const float aa_bias = asfloat(frame_buf.Load(1568u + sh128));
    const float spec_aa = sqrt(min(asfloat(0x3e3851ecu),
        (asfloat(0x3e22f983u) * (var_y + var_x)) * (aa_bias + 1.0f)));

    // Octahedral normal encoding.
    const float il1 = 1.0f / ((abs(Ny) + abs(Nx)) + abs(Nz));
    const float eny = mul_legacy_rcp(Ny, il1);
    const float enx = mul_legacy_rcp(Nx, il1);
    const uint eb = asuint(saturate(mul_legacy_rcp(Nz, -il1)));
    const float encx = mad(mad(Nx, il1, asfloat((0.0f <= enx) ? eb : (eb ^ SIGN))), 0.5f, 0.5f);
    const float ency = mad(mad(Ny, il1, asfloat((0.0f <= eny) ? eb : (eb ^ SIGN))), 0.5f, 0.5f);

    // rough + spec_aa as an FMad by a 1.0 dxc cannot see (USER_ZERO is 0): the same single
    // rounding as the translation's fadd, and dxc cannot turn 1 - (a + b) into (1 - a) - b.
    const float one = asfloat(0x3f800000u | zero);
    o.rt0 = float4(col, saturate(1.0f - mad(spec_aa, one, rough)));
    o.rt1.xyz = float3(encx, ency, 1.0f - spec.x);
    o.rt2 = float2(jit.x * 0.5f + (pvx - i.pos.x), jit.y * 0.5f + (pvy - i.pos.y));
    return o;
}
