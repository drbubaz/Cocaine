// 7c1419b5888b6d38, compute: CS_Gather_Classified_4_255b235d_Wrapped (one of 32 programs of one source;
// indirect dispatch over tiles of its class, [numthreads(8, 4, 1)]).
//
// Interface (promoted bindings via .cbvs/.srvs/.tsrvs/.tuavs sidecars; 62/64 root DWORDs):
// - b0 space0 (8 dwords: ud[1].z packed 2-bit raw SRV shifts for t128..t133, ud[1].w Other(260) group base).
// - b128..b132 space1 (native root CBVs: cbMedium, cbShadow, cbAtmo, cbCam, cbFrame).
// - t128..t133 space1 (native root SRVs: sceneData, skyData, exposureData, lightData, cameraData, shadowData).
// - t0..t30 space2 (31 1-DWORD descriptor-table SRVs); u0..u9 space2 (10 bundled table UAVs).
// - samplers s0..s6 space0 (s6 comparison sampler).
//
// Exact arithmetic (zero/signed-zero/NaN/Inf-preserving, original bounds kept):
// - All 5 CBVs, 6 raw SRVs, 31 typed/buffer SRVs, and 10 UAVs are promoted out of t252/t253/ResourceDescriptorHeap.
// - Native root CBVs turn 86 rawBufferLoad+clamp ops into hardware constant-cache loads and keep
//   unrolled shadow cascade selection on direct constant operands with zero live ShadowCascades VGPRs.
// - WaveReadLaneFirst preserves wave-uniform datapath (UR) lowering for shifts, tile fetch, and raw SRV loads.
// - Removed dead groupshared/barriers, shrunk _75 LUT to 33 dwords, kept exact 32-bit div3 and 3x3 texel select.
// - Hoisted all 7 remaining loop-invariant raw SRV reads into Ada URs via WaveReadLaneFirst (0 rawBufferLoad in loop);
//   coalesced exposureData[0,8], guarded t_992/t_1152 on p_6148 != 0 and t_2848+log2/exp2 on p_6376 != 0.
// - Removed dead _1647 and provably-zero _1634 loop phis, moved loop-exit check above froxel fetch,
//   pipelined post-march RMW UAV loads, and simplified provably bit-exact v_mul_lit/v_mul_nz/max forms.
// - Ada Round 3: overlapped raw SRV/tile/camera/sky setup bursts (sunk nounwind WaveReadLaneFirst barriers),
//   coalesced cameraData+48..60 and exposureData[0..8], hoisted skyData[148/160] + detail lut75 (0 loop
//   rawBufferLoad / 0 loop UMin), moved sun-shadow ahead of 5x3D/height/cloud/detail + overlapped t_640
//   start/end with t_1600, packed px coords & _1632 flag, dropped uniform shadow/slice phis, replaced
//   Henyey-Greenstein 1/exp2(log2*1.5) with rsqrt^3 and 4th-root with sqrt(sqrt), overlapped Burst 1/2/3
//   texture fetches, and simplified provably exact med3/b_2650/k_3863/v_mul_legacy forms.

static const uint codeWords[33] = {
    0u, 2u, 1u, 3u, 0u, 0u, 0u, 1056964608u,
    0u, 0u, 0u, 1056964608u, 0u, 0u, 0u, 1056964608u,
    1056964608u, 1056964608u, 0u, 1056964608u, 0u, 1056964608u, 0u, 1056964608u,
    1056964608u, 1056964608u, 1056964608u, 1056964608u, 0u, 0u, 0u, 3212902400u,
    3214868480u
};

uint lut75(uint idx)
{
    return codeWords[min(idx, 32u)];
}

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };      // ud[1].z raw SRV shifts, .w Other(260)
cbuffer CbMedium : register(b128, space1) { uint4 cbMedium[186]; }; // tbl0 entry 101 (off 3232)
cbuffer CbShadow : register(b129, space1) { uint4 cbShadow[36]; };  // tbl1 entry 19  (off 608)
cbuffer CbAtmo   : register(b130, space1) { uint4 cbAtmo[15]; };    // tbl0 entry 99  (off 3168)
cbuffer CbCam    : register(b131, space1) { uint4 cbCam[30]; };     // tbl1 entry 20  (off 640)
cbuffer CbFrame  : register(b132, space1) { uint4 cbFrame[1]; };    // tbl0 entry 100 (off 3200)

ByteAddressBuffer sceneData    : register(t128, space1); // tbl0 entry 9  (off 288)
ByteAddressBuffer skyData      : register(t129, space1); // tbl0 entry 8  (off 256)
ByteAddressBuffer exposureData : register(t130, space1); // tbl0 entry 6  (off 192)
ByteAddressBuffer lightData    : register(t131, space1); // tbl0 entry 11 (off 352)
ByteAddressBuffer cameraData   : register(t132, space1); // tbl1 entry 2  (off 64)
ByteAddressBuffer shadowData   : register(t133, space1); // tbl1 entry 0  (off 0)

Texture3D<float4>      t_768    : register(t0,  space2); // tbl0 entry 24
Texture2D<float4>      t_640    : register(t1,  space2); // tbl0 entry 20 (shadow cmp)
Texture2D<float4>      t_1344   : register(t2,  space2); // tbl0 entry 42
Texture3D<float4>      t_1376   : register(t3,  space2); // tbl0 entry 43
Texture2D<float4>      t_1600   : register(t4,  space2); // tbl0 entry 50
Texture2D<float4>      t_t1_160 : register(t5,  space2); // tbl1 entry 5
Texture2D<float4>      t_1088   : register(t6,  space2); // tbl0 entry 34
Texture2D<float4>      t_800    : register(t7,  space2); // tbl0 entry 25
Texture2DArray<float4> t_992    : register(t8,  space2); // tbl0 entry 31
Texture2D<float4>      t_1024   : register(t9,  space2); // tbl0 entry 32
Texture3D<float4>      t_1120   : register(t10, space2); // tbl0 entry 35
Texture3D<float4>      t_1280   : register(t11, space2); // tbl0 entry 40 (vol1)
Texture3D<float4>      t_1696   : register(t12, space2); // tbl0 entry 53
Texture2D<float4>      t_2048   : register(t13, space2); // tbl0 entry 64
Texture2D<float4>      t_2112   : register(t14, space2); // tbl0 entry 66
Texture2D<float4>      t_2144   : register(t15, space2); // tbl0 entry 67
Texture3D<float4>      t_2528   : register(t16, space2); // tbl0 entry 79
Texture3D<float4>      t_2560   : register(t17, space2); // tbl0 entry 80 (vol2)
Texture3D<float4>      t_2656   : register(t18, space2); // tbl0 entry 83 (vol4)
Texture3D<float4>      t_2784   : register(t19, space2); // tbl0 entry 87 (vol0)
Texture1D<float4>      t_2848   : register(t20, space2); // tbl0 entry 89
Texture3D<float4>      t_2944   : register(t21, space2); // tbl0 entry 92 (vol3)
Texture2D<float4>      t_608    : register(t22, space2); // tbl0 entry 19
Texture2D<uint4>       t_2272   : register(t23, space2); // tbl0 entry 71 (tex2du)
Texture2DArray<float4> t_2400   : register(t24, space2); // tbl0 entry 75
Buffer<float4>         t_t1_32  : register(t25, space2); // tbl1 entry 1 (tiles)
Texture2D<float4>      t_t1_128 : register(t26, space2); // tbl1 entry 4
Texture2D<float4>      t_t1_192 : register(t27, space2); // tbl1 entry 6
Texture2D<float4>      t_t1_256 : register(t28, space2); // tbl1 entry 8
Texture2D<float4>      t_2880   : register(t29, space2); // tbl0 entry 90
Texture2DArray<float4> t_1152   : register(t30, space2); // tbl0 entry 36

RWTexture3D<float4> rw_t1_352 : register(u0, space2); // tbl1 entry 11
RWTexture3D<float4> rw_t1_384 : register(u1, space2); // tbl1 entry 12
RWTexture2D<float4> rw_t1_288 : register(u2, space2); // tbl1 entry 9
RWTexture2D<float4> rw_t1_320 : register(u3, space2); // tbl1 entry 10
RWTexture2D<float4> rw_t1_416 : register(u4, space2); // tbl1 entry 13
RWTexture2D<float4> rw_t1_448 : register(u5, space2); // tbl1 entry 14
RWTexture2D<float4> rw_t1_480 : register(u6, space2); // tbl1 entry 15
RWTexture2D<float4> rw_t1_512 : register(u7, space2); // tbl1 entry 16
RWTexture2D<float4> rw_t1_544 : register(u8, space2); // tbl1 entry 17
RWTexture2D<float4> rw_t1_576 : register(u9, space2); // tbl1 entry 18

SamplerState samp0 : register(s0, space0);
SamplerState samp1 : register(s1, space0);
SamplerState samp2 : register(s2, space0);
SamplerState samp3 : register(s3, space0);
SamplerState samp4 : register(s4, space0);
SamplerState samp5 : register(s5, space0);
SamplerComparisonState samp6 : register(s6, space0);

// Exact AMD/console scalar ops matching the translation.
float max_zero(float x) { return x > 0.0f ? x : 0.0f; }

float v_max(float a, float b)
{
    uint ia = asuint(a);
    uint ib = asuint(b);
    return (((ia | ib) & 2147483647u) == 0u) ? asfloat(ia & ib) : max(a, b);
}

float v_min(float a, float b)
{
    uint ia = asuint(a);
    uint ib = asuint(b);
    return (((ia | ib) & 2147483647u) == 0u) ? asfloat(ia | ib) : min(a, b);
}

float v_mul_legacy(float a, float b)
{
    return ((a == 0.0f) || (b == 0.0f)) ? 0.0f : (a * b);
}

float v_mul_lit(float x, float k)
{
    return (x == 0.0f) ? 0.0f : (k * x);
}

float v_mul_nz(float x, float nz_finite)
{
    return (x == 0.0f) ? 0.0f : (x * nz_finite);
}

float fix_inf_abs(float x)
{
    uint bits = asuint(x);
    return ((bits & 2147483647u) == 2139095040u) ? asfloat(2139095040u) : x;
}

// Exact unsigned divide by 3 for n <= 43690 (tile pixel coords are <= 2047).
uint div3_small(uint n)
{
    return (n * 43691u) >> 17u;
}

float shadow_edge(float3 p, bool has_z_edge)
{
    // abs() and max_zero() never return -0.0f, so plain max() is bit-exact here.
    float mxy = max(abs(p.x), abs(p.y));
    if (!has_z_edge)
    {
        return mxy;
    }
    // max_zero returns +0 or a positive value. The positive scale preserves +0.
    float ez = 5.000000476837158203125f * max_zero((-0.4000000059604644775390625f) + abs((-0.5f) + p.z));
    return max(ez, mxy);
}

// Unrolled exact firstbitlow cascade selection on native constant buffer cbShadow[9..16].
// Zero VGPRs held live across shadow loops; constant-bank operands fuse directly into FFMA.
void pick_shadow_cascade(
    float3 q,
    float edge_limit,
    bool k88_one,
    bool has_z_edge,
    out uint cid,
    out float3 coord,
    out float edge)
{
    if (k88_one)
    {
        float3 p0 = mad(asfloat(cbShadow[9u].xyz), q, asfloat(cbShadow[13u].xyz));
        float e0 = shadow_edge(p0, has_z_edge);
        if (edge_limit > e0)
        {
            cid = 0u;
            coord = p0;
            edge = e0;
            return;
        }
    }
    float3 p1 = mad(asfloat(cbShadow[10u].xyz), q, asfloat(cbShadow[14u].xyz));
    float e1 = shadow_edge(p1, has_z_edge);
    if (edge_limit > e1)
    {
        cid = 1u;
        coord = p1;
        edge = e1;
        return;
    }
    float3 p2 = mad(asfloat(cbShadow[11u].xyz), q, asfloat(cbShadow[15u].xyz));
    float e2 = shadow_edge(p2, has_z_edge);
    if (edge_limit > e2)
    {
        cid = 2u;
        coord = p2;
        edge = e2;
        return;
    }
    float3 p3 = mad(asfloat(cbShadow[12u].xyz), q, asfloat(cbShadow[16u].xyz));
    cid = 3u;
    coord = p3;
    edge = shadow_edge(p3, has_z_edge);
}

void pick_shadow_cascade_noedge(
    float3 q,
    float edge_limit,
    bool k88_one,
    bool has_z_edge,
    out uint cid,
    out float3 coord)
{
    if (k88_one)
    {
        float3 p0 = mad(asfloat(cbShadow[9u].xyz), q, asfloat(cbShadow[13u].xyz));
        if (edge_limit > shadow_edge(p0, has_z_edge))
        {
            cid = 0u;
            coord = p0;
            return;
        }
    }
    float3 p1 = mad(asfloat(cbShadow[10u].xyz), q, asfloat(cbShadow[14u].xyz));
    if (edge_limit > shadow_edge(p1, has_z_edge))
    {
        cid = 1u;
        coord = p1;
        return;
    }
    float3 p2 = mad(asfloat(cbShadow[11u].xyz), q, asfloat(cbShadow[15u].xyz));
    if (edge_limit > shadow_edge(p2, has_z_edge))
    {
        cid = 2u;
        coord = p2;
        return;
    }
    cid = 3u;
    coord = mad(asfloat(cbShadow[12u].xyz), q, asfloat(cbShadow[16u].xyz));
}

static uint3 gl_WorkGroupID;
static uint3 gl_LocalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
};

void comp_main()
{
    uint biasBits = WaveReadLaneFirst(ud[1u].z);
    uint groupBase = WaveReadLaneFirst(ud[1u].w);
    uint sceneBias  = (biasBits << 2u) & 12u;
    uint skyBias    = biasBits & 12u;
    uint expBias    = (biasBits >> 2u) & 12u;
    uint lightBias  = (biasBits >> 4u) & 12u;
    uint camBias    = (biasBits >> 6u) & 12u;
    uint shadowBias = (biasBits >> 8u) & 12u;

    float2 _229 = asfloat(cbMedium[27u].xy);
    uint _242 = cbMedium[150u].w;
    float2 _253 = asfloat(cbMedium[151u].xy);

    // Issue all independent dispatch-uniform setup loads back-to-back before WaveReadLaneFirst barriers.
    uint2 raw_t0_288_900_raw = sceneData.Load2(900u + sceneBias);
    uint _387_raw = asuint(t_t1_32.Load(min((((asuint(_253.x) * asuint(_253.y)) << 2u) + (gl_WorkGroupID.x + groupBase)), 134217727u)).x);
    float4 rt1_16_raw = asfloat(cameraData.Load4(16u + camBias));
    float4 rt1_32_raw = asfloat(cameraData.Load4(32u + camBias));
    float4 rt1_48_raw = asfloat(cameraData.Load4(48u + camBias));
    float2 rt1_68_raw = asfloat(cameraData.Load2(68u + camBias));
    float4 rt0_592_raw = asfloat(skyData.Load4(592u + skyBias));
    uint3 exp012_raw = exposureData.Load3(expBias);

    // Sink WaveReadLaneFirst(_387_raw) just before pixel-coord derivation and 3x3 cell loads.
    uint _387 = WaveReadLaneFirst(_387_raw);
    uint _396 = (((_387 >> 8u) & 255u) << 2u) + gl_LocalInvocationID.y;
    uint _397 = ((_387 << 3u) & 2040u) + gl_LocalInvocationID.x;
    uint px_packed = _397 | (_396 << 16u);
    uint _398 = _396 << 1u;
    uint _404 = _397 << 1u;

    uint _418 = div3_small(_397);
    uint _419 = div3_small(_396);
    uint _421 = (_418 << 1u) + _418;
    uint _423 = (_419 << 1u) + _419;
    uint _424 = 1u + _421;
    uint _429 = 2u + _421;
    uint _430 = 1u + _423;
    uint _431 = 2u + _423;

    float2 _425 = t_t1_160.Load(int3(uint2(_421, _423), 0u)).xy;
    float2 _432 = t_t1_160.Load(int3(uint2(_424, _423), 0u)).xy;
    float2 _436 = t_t1_160.Load(int3(uint2(_429, _423), 0u)).xy;
    float2 _440 = t_t1_160.Load(int3(uint2(_421, _430), 0u)).xy;
    float2 _444 = t_t1_160.Load(int3(uint2(_424, _430), 0u)).xy;
    float2 _460 = t_t1_160.Load(int3(uint2(_429, _430), 0u)).xy;
    float2 _456 = t_t1_160.Load(int3(uint2(_421, _431), 0u)).xy;
    float2 _464 = t_t1_160.Load(int3(uint2(_424, _431), 0u)).xy;
    float2 _470 = t_t1_160.Load(int3(uint2(_429, _431), 0u)).xy;

    // Select the pixel's own texel (_399.xy) from the 3x3 cell already loaded (9 loads instead of 10).
    uint cdx = _397 - _421;
    uint cdy = _396 - _423;
    float2 _399 = (cdy == 0u)
        ? ((cdx == 0u) ? _425 : ((cdx == 1u) ? _432 : _436))
        : ((cdy == 1u)
            ? ((cdx == 0u) ? _440 : ((cdx == 1u) ? _444 : _460))
            : ((cdx == 0u) ? _456 : ((cdx == 1u) ? _464 : _470)));

    float _402 = _399.y;
    uint _448 = uint(_399.x);
    bool _450 = 2u == _448;
    bool _451 = 3u == _448;
    uint _455 = (_450 || _451) ? (1u | _398) : _398;
    uint _468 = _451 ? _404 : (((1u == _448) || _450) ? (1u | _404) : _404);

    float _482 = 0.5f + float(_455);
    float _500 = 0.5f + float(_468);
    float _501 = _229.y * _482;
    float _518 = _229.x * _500;

    float cell_max = max_zero(_425.y);
    cell_max = max(cell_max, _432.y);
    cell_max = max(cell_max, _436.y);
    cell_max = max(cell_max, _440.y);
    cell_max = max(cell_max, _444.y);
    cell_max = max(cell_max, _460.y);
    cell_max = max(cell_max, _456.y);
    cell_max = max(cell_max, _464.y);
    cell_max = max(cell_max, _470.y);
    bool _576 = _402 == cell_max;

    // Resolve WaveReadLaneFirst values after the 3x3 cell loads have already returned.
    uint2 raw_t0_288_900 = WaveReadLaneFirst(raw_t0_288_900_raw);
    uint _378 = raw_t0_288_900.x + 4294967295u;
    uint _381 = raw_t0_288_900.y + 4294967295u;
    float4 rt1_16 = WaveReadLaneFirst(rt1_16_raw);
    float4 rt1_32 = WaveReadLaneFirst(rt1_32_raw);
    float rt1_48 = WaveReadLaneFirst(rt1_48_raw.x);
    float rt1_56 = WaveReadLaneFirst(rt1_48_raw.z);
    float2 rt1_68 = WaveReadLaneFirst(rt1_68_raw);

    float _519 = rt1_68.y * _501;
    float _520 = rt1_68.x * _518;
    uint _521 = uint(_519);
    float _522 = mad(_518, 2.0f, -1.0f);
    uint _525 = uint(_520);
    uint _526 = _521 >> 4u;
    float _553 = mad(_501, -2.0f, 1.0f);

    float _577 = mad(rt1_16.x, _522, mad(_553, rt1_16.y, rt1_16.z));
    float _578 = mad(rt1_16.w, _522, mad(_553, rt1_32.x, rt1_32.y));
    float _579 = mad(rt1_32.z, _522, mad(_553, rt1_32.w, rt1_48));

    uint _675;
    if (0u != (t_2272.Load(int3(uint2((_378 < _525) ? _378 : _525, (_381 < _526) ? _381 : _526), 0u)).x & (1u << (_521 & 15u))))
    {
        float4 _599 = t_t1_128.GatherRed(samp0, float2(_518, _501));
        float _613 = v_min(_599.x, _599.y);
        float _620 = v_min(_613, _599.z);
        float _627 = v_min(_620, _599.w);
        if (0.0f < _627)
        {
            float2 rt1_8 = asfloat(cameraData.Load2(8u + camBias));
            float _662 = (rt1_8.y + 1.0f) - _627;
            float _663 = 1.0f / _662;
            _675 = asuint(max_zero(v_mul_legacy(rt1_8.x, _663)));
        }
        else
        {
            _675 = 0u;
        }
    }
    else
    {
        _675 = 0u;
    }

    float4 rt0_592 = WaveReadLaneFirst(rt0_592_raw);
    float _748 = rt0_592.x;
    float _757 = rt0_592.y;
    float _766 = rt0_592.z;
    float _775 = rt0_592.w;
    // Resolve exposureData[0..8] into Ada URs ONCE before branching (0 VGPRs held live across loop).
    uint3 exp012 = WaveReadLaneFirst(exp012_raw);

    float _696 = _578 * _578;
    bool _697 = _578 == 0.0f;
    float _700 = mad(_579, _579, mad(_577, _577, _696));
    float _704 = _700 * 4.0f;
    bool _705 = 0.0f == _700;

    float3 _736 = asfloat(cbCam[12u].xyz);
    float _737 = _736.x;
    float _738 = _736.y;
    float _739 = _736.z;

    float3 _801 = asfloat(cbMedium[62u].xyz);
    float _802 = _801.x;
    float _804 = _801.z;
    float3 _819 = asfloat(cbMedium[145u].yzw);
    uint _821 = asuint(_819.x);
    float _822 = _819.y;
    float _823 = _819.z;

    float _824 = 0.0f - _737;
    float _851 = 0.0f - _738;
    float _854 = 0.0f - _739;

    float _828 = ((-0.0f) - _738) - _775;
    float _830 = ((-0.0f) - _737) - _766;
    float _832 = _822 + ((-0.0f) - _739);
    float _833 = _801.y + _822;
    float _841 = _832 * _832;
    float _861 = mad(_832, _579, mad(_830, _577, (_828 == 0.0f || _697) ? 0.0f : (_828 * _578))) * 2.0f;
    // Fused as in the translation: the last bits of squares of the planet's size move the end of a grazing ray.
    float _862 = mad(_832, _832, mad(_828, _828, _830 * _830)) - (_833 * _833);
    float _868 = (-0.0f) - v_mul_legacy(_862, _704);
    float _869 = mad(_861, _861, _868);
    bool _873 = _705 ? false : (!(0.0f > _869));
    float _879 = _700 + _700;
    uint _880 = asuint(_879);
    float _883 = 1.0f / asfloat(_873 ? _880 : 3212836864u);
    float _887 = asfloat(_873 ? asuint(sqrt(_869)) : 3212836864u);
    float _894 = asfloat(_873 ? asuint(((-0.0f) - _861) - _887) : asuint(_841));
    float _895 = asfloat(_873 ? asuint(_883) : asuint(_869));
    uint _902 = _873 ? asuint(v_mul_legacy(_894, _895)) : 3212836864u;
    float _903 = asfloat(_873 ? asuint(_887 - _861) : 3212836864u);
    uint _909 = _873 ? asuint(v_mul_legacy(_903, _895)) : 3212836864u;

    float4 _955 = asfloat(cbAtmo[2u]);
    float _956 = _955.x;

    float _960 = v_mul_lit(_854, 0.001000000047497451305389404296875f) - _955.w;
    float _961 = v_mul_lit(_824, 0.001000000047497451305389404296875f) - _955.y;
    float _962 = v_mul_lit(_851, 0.001000000047497451305389404296875f) - _955.z;
    float _964 = _956 + _960;
    float _984 = mad(_964, _579, mad(_961, _577, (_962 == 0.0f || _697) ? 0.0f : (_962 * _578))) * 2.0f;
    float _985 = mad(_964, _964, mad(_962, _962, _961 * _961)) - (_956 * _956);
    float _989 = v_mul_legacy(_985, _704);
    uint _990 = asuint(_989);
    float _992 = mad(_984, _984, (-0.0f) - _989);
    bool _996 = _705 ? false : (!(0.0f > _992));
    float _1003 = 1.0f / asfloat(_996 ? _880 : 3296329728u);
    float _1007 = asfloat(_996 ? asuint(sqrt(_992)) : _990);
    uint _1010 = _996 ? asuint(((-0.0f) - _984) - _1007) : asuint(_992);
    float _1014 = asfloat(_996 ? asuint(_1007 - _984) : _990);
    float _1015 = asfloat(_996 ? asuint(_1003) : 3296329728u);
    uint _1022 = _996 ? asuint(v_mul_legacy(_1014, _1015)) : _990;
    float _1023 = asfloat(_1010);
    uint _1034 = _996 ? asuint(1000.0f * asfloat(_1022)) : 3296329728u;
    uint _1038 = _996 ? asuint(1000.0f * asfloat(_996 ? asuint(v_mul_legacy(_1023, _1015)) : asuint(_962))) : 3296329728u;
    float _1039 = asfloat(_1038);
    float _1041 = asfloat(_1034);
    bool _1044 = (0.0f < _1039) ? (!(0.0f < _1041)) : true;
    uint _1089;
    uint _1090;
    if (_1044)
    {
        _1089 = _1022;
        _1090 = _1038;
    }
    else
    {
        bool _1070 = rt1_56 < _402;
        float _1076 = v_min(_402, _1039);
        _1089 = _1070 ? asuint(v_min(_1076, _1041)) : _1022;
        _1090 = (!_1070) ? 1u : 0u;
    }
    bool _1092 = 0u != (_1044 ? 1u : _1090);
    float _1093 = asfloat(_902);
    float _1094 = asfloat(_909);
    uint _1103 = _1092 ? asuint(v_max(_1093, _1094)) : _1010;
    uint _1118 = _1092 ? (((0.0f < _1094) || (0.0f < _1093)) ? asuint(v_min(_402, asfloat(_1103))) : 0u) : _1089;

    float2 _1145 = asfloat(cbFrame[0u].zw);
    float2 _1180 = asfloat(cbMedium[128u].zw);
    float _1181 = _1180.x;
    float _1183 = _1180.y;
    float _1191 = v_min(_1181, asfloat(_1118));
    uint _1193 = uint(int(asfloat(cbMedium[75u].x)));
    uint _1232 = _1193 & 1073741823u;
    // _397/_396 are packed in px_packed across the march loop to free 3 VGPRs (_397,_396,_418,_419 -> 1).
    float _1249 = t_t1_192.Load(int3(uint2(uint(v_mul_legacy(_1145.x, _518)), uint(v_mul_legacy(_1145.y, _501))), 0u)).x;
    // Integer conversion can only produce +0 for zero, so a positive scale needs no zero fixup.
    float _1250 = float(int(lut75(_1232)));
    float _1260 = frac((0.25f * _1250) + t_2400.Load(int4(uint3(63u & _468, 63u & _455, 0u), 0u)).x);
    float _1262 = (_1260 >= 1.0f) ? 0.999999940395355224609375f : _1260;

    uint _1283;
    uint _1284;
    if ((_242 & 512u) == 0u)
    {
        _1283 = 4294967295u;
        _1284 = 0u;
    }
    else
    {
        uint _1279 = asuint(t_t1_256.Load(int3(uint2(px_packed & 65535u, px_packed >> 16u), 0u)).x);
        _1283 = _1279;
        _1284 = uint(4294967295u != _1279);
    }

    float _1285 = asfloat(_675);
    bool _1286 = _1285 <= _1191;
    float2 _1310 = asfloat(cbMedium[65u].zw);
    float _1311 = _1310.x;
    float _1312 = _1310.y;
    bool _1313 = _1311 < 1.0f;

    uint _7926;
    uint _7927;
    uint _7928;
    uint _7929;
    uint _7930;
    uint _7931;
    uint _7932;
    uint _7933;
    uint _7934;
    uint _7935;
    uint _7936;
    uint _7937;
    uint _7938;
    uint _7939;
    uint _7940;
    uint _7941;
    uint _7942;
    uint _7943;
    uint _7944;
    uint _7945;
    uint _7946;
    bool _9036;

    // Shared slice-write parameters (hoisted uniformly as URs; eliminates have_slice_params VGPR).
    float p_7825 = 0.0f;
    float p_7835 = 0.0f;
    bool p_7852 = false;
    uint last_slice = 0u;
    if (_576)
    {
        p_7825 = v_mul_lit(_748, 68.0f);
        p_7835 = 1.0f / WaveReadLaneFirst(asfloat(skyData.Load(576u + skyBias)));
        p_7852 = p_7825 == 0.0f;
    }

    if (_1286 ? (!_1313) : true)
    {
        _7926 = 0u;
        _7927 = 0u;
        _7928 = 0u;
        _7929 = 0u;
        _7930 = 0u;
        _7931 = 0u;
        _7932 = 0u;
        _7933 = 0u;
        _7934 = 0u;
        _7935 = _675;
        _7936 = 1065353216u;
        _7937 = 1065353216u;
        _7938 = 1065353216u;
        _7939 = 0u;
        _7940 = 0u;
        _7941 = 1065353216u;
        _7942 = 1065353216u;
        _7943 = _675;
        _7944 = 1065353216u;
        _7945 = 0u;
        _7946 = 0u;
        _9036 = true;
    }
    else
    {
        // Note: inside this branch _1286 && _1313 is guaranteed true.
        float _1316 = rsqrt(_700);
        float _1333 = v_mul_legacy(_1316, _578);
        float _1337 = v_mul_legacy(_1316, _577);
        float _1341 = v_mul_legacy(_1316, _579);

        float2 _1364 = asfloat(cbMedium[71u].xy);
        float3 _1382 = asfloat(cbMedium[73u].xyz);
        float _1383 = _1382.x;
        float _1384 = _1382.y;
        float _1385 = _1382.z;
        float3 _1399 = asfloat(cbMedium[153u].xyz);
        float _1400 = _1399.x;
        float _1401 = _1399.y;
        float _1402 = _1399.z;
        float _1409 = mad(_1385, _1341, mad(_1383, _1337, v_mul_legacy(_1384, _1333)));
        float _1419 = clamp(_1409, -1.0f, 1.0f);
        float _1420 = abs(_1419);
        float _1427 = _1419 + _1419;
        float _1430 = sqrt(1.0f - _1420);
        float _1431 = mad(_1419, _1419, 1.0f);
        float _1432 = mad(_1420, mad(_1420, mad(_1420, -0.0187292993068695068359375f, 0.074261002242565155029296875f), -0.212114393711090087890625f), 1.570728778839111328125f);
        uint _1437 = asuint(mad((-0.0f) - _1430, _1432, 3.1415927410125732421875f));
        uint _1439 = asuint(_1430 * _1432);
        bool _1444 = 0.0f < _1419;

        float4 _1464 = asfloat(cbMedium[160u]);
        float _1465 = _1464.x;
        float _1466 = _1464.y;
        float _1467 = _1464.z;
        float _1468 = _1464.w;
        float _1490 = asfloat(cbAtmo[6u].w);
        float _1491 = asfloat((!(_1420 >= 0.0f)) ? _1437 : _1439);
        // Issue t_1088 early so it overlaps with the raw SRV burst below.
        float3 _1500 = t_1088.SampleLevel(samp0, float2(asfloat(_1444 ? 1054867456u : 1058013184u), saturate(_1491 * 2.86478900909423828125f)), 0.0f).xyz;

        // Overlap all remaining loop-invariant raw SRV reads before any WaveReadLaneFirst barrier.
        uint raw_sky_1012_r = skyData.Load(1012u + skyBias);
        float2 raw_sky_1024_r = asfloat(skyData.Load2(1024u + skyBias));
        float3 raw_sky_1996_r = asfloat(skyData.Load3(1996u + skyBias));
        float raw_light_240_r = asfloat(lightData.Load(240u + lightBias));
        float3 raw_light_144_r = asfloat(lightData.Load3(144u + lightBias));
        float raw_scene_1224_r = asfloat(sceneData.Load(1224u + sceneBias));
        float raw_scene_1756_r = asfloat(sceneData.Load(1756u + sceneBias));
        float2 raw_sky_148_r = asfloat(skyData.Load2(148u + skyBias));
        float2 raw_sky_160_r = asfloat(skyData.Load2(160u + skyBias));

        bool k_3863 = cbShadow[3u].w == 0u;
        float3 raw_sun_r = 0.0f.xxx;
        uint raw_k88_r = 0u;
        if (!k_3863)
        {
            raw_sun_r = asfloat(shadowData.Load3(272u + shadowBias));
            raw_k88_r = sceneData.Load(1324u + sceneBias);
        }

        float _1507 = _1465 * _1465;
        float _1510 = _1490 * _1490;
        float _1511 = 1.0f + _1507;
        float _1512 = 1.0f + _1510;
        float _1513 = 1.0f - _1507;
        float _1514 = (-0.0f) - _1427;
        float _1517 = 2.0f + _1510;
        float _1518 = 1.0f - _1510;
        float _1524 = v_mul_lit(_1518, 0.119366206228733062744140625f);
        float _1530 = (-0.52359879016876220703125f) + asfloat((!((-0.0f) >= _1419)) ? _1437 : _1439);
        float _1536 = 1.0f / _1517;
        float _1541 = saturate(_1530 * 1.90985929965972900390625f);
        float _1551 = v_mul_legacy(_1524, _1536);
        // Henyey-Greenstein d^(-1.5) via rsqrt(d)^3 (1 SFU vs log2+exp2+fdiv = 3 SFUs, max rel err 7e-7).
        float hg_r0 = rsqrt(mad(_1465, _1514, _1511));
        float _1552 = (hg_r0 * hg_r0) * hg_r0;
        float _1557 = v_mul_legacy(_1551, _1431);
        float hg_r1 = rsqrt(mad(_1514, _1490, _1512));
        float _1559 = (hg_r1 * hg_r1) * hg_r1;
        float _1562 = _1431 * 0.0596831031143665313720703125f;
        float _1567 = v_mul_legacy(_1513, _1552);
        float _1571 = _1567 * 0.079577468335628509521484375f;
        float _1576 = v_mul_legacy(_1557, _1559);
        float _1581 = v_mul_legacy(_1466, _1571);
        float _1582 = _1444 ? _1364.x : _1364.y;
        float _1587 = v_mul_legacy(_1582, _1500.z);
        float _1591 = v_mul_legacy(_1582, _1500.y);
        float _1595 = v_mul_legacy(_1582, _1500.x);

        // Hoist unconditional march-loop dispatch-uniform constants, handles, and reciprocals.
        float inv_802 = 1.0f / _802;
        float inv_1312 = 1.0f / _1312;
        float inv_k130 = 1.0f / asfloat(cbMedium[138u].z);
        float2 k_6944_6945 = asfloat(cbMedium[141u].zw);
        float k_7083_h = (k_6944_6945.x == (-1.0f)) ? 0.0f : (1.0f / (1.0f - k_6944_6945.y));
        float p_1744 = asfloat(cbAtmo[5u].x) - _956;
        bool p_1744_ge = p_1744 >= 0.0500000007450580596923828125f;

        // Hoist detail-noise _75 LUT entries (dispatch-uniform; eliminates all 6 UMin clamps in loop).
        uint det_lut_base = cbMedium[31u].z * 3u;
        float det_lut0 = asfloat(lut75((det_lut_base + 4u) & 1073741823u));
        float det_lut1 = asfloat(lut75((det_lut_base + 5u) & 1073741823u));
        float det_lut2 = asfloat(lut75((det_lut_base + 6u) & 1073741823u));
        float det_lut3 = asfloat(lut75((det_lut_base + 7u) & 1073741823u));
        float det_lut4 = asfloat(lut75((det_lut_base + 8u) & 1073741823u));
        float det_lut5 = asfloat(lut75((det_lut_base + 9u) & 1073741823u));

        // Direct uniform shadow constants (zero VGPR phis across loop).
        float k_3999_u = asfloat(cbShadow[23u].z);
        float k_4118 = 0.5f - (k_3999_u + k_3999_u);
        bool k_4116 = cbShadow[28u].y != 0u;
        bool k88_one = false;

        // Hoist sun-shadow loop-invariant per-lane step curve (only computed when !k_3863).
        float s_step_slope = 0.0f;
        float s_step_base = 0.0f;
        if (!k_3863)
        {
            float3 sun_raw = WaveReadLaneFirst(raw_sun_r);
            float sun_x = (-0.0f) - sun_raw.x;
            float sun_y = (-0.0f) - sun_raw.y;
            float sun_z = (-0.0f) - sun_raw.z;
            float cos_sun = mad(_1341, sun_z, mad(_1337, sun_x, v_mul_legacy(_1333, sun_y)));
            float ang = (-0.0f) - mad(mad(cos_sun * cos_sun, -0.698131024837493896484375f, -0.872663974761962890625f), cos_sun, 1.57079637050628662109375f);
            float ang_n = saturate(ang * 0.3183098733425140380859375f + 1.0f);
            float k_4016 = asfloat(cbMedium[178u].y) + (-2.0f);
            s_step_slope = mad((-0.0f) - ang_n, k_4016, -1.0f);
            s_step_base = mad(ang_n, k_4016, 2.0f);
            k88_one = WaveReadLaneFirst(raw_k88_r) == 1065353216u;
        }

        // Resolve remaining WaveReadLaneFirst values into Ada UR registers (0 rawBufferLoad in loop).
        float p_6462 = 1.0f / float(WaveReadLaneFirst(raw_sky_1012_r));
        float k_11 = WaveReadLaneFirst(raw_scene_1756_r);
        float inv_2472 = 1.0f / (1.0000000116860974230803549289703e-07f + asfloat(cbMedium[167u].w));
        float p_2893 = asfloat(cbMedium[171u].xy).x;
        float p_3029 = fix_inf_abs(1.0f / ((-0.0f) - p_2893));

        float2 rt0_256_1024 = WaveReadLaneFirst(raw_sky_1024_r);
        float3 rt0_256_1996 = WaveReadLaneFirst(raw_sky_1996_r);
        float p_6131 = rt0_256_1024.x;
        float k_114 = rt0_256_1024.y;
        float p_6175 = rt0_256_1996.z;
        float p_6437 = asfloat(exp012.x);
        float p_6148 = asfloat(exp012.z);
        float p_6148_sh = p_6148 * 0.886227548122406005859375f;
        float p_6376 = WaveReadLaneFirst(raw_light_240_r);
        float3 k_6587_raw = asfloat(cbMedium[69u].xyz);
        float3 k_6587_p = float3(
            v_mul_legacy(p_6376, k_6587_raw.x),
            v_mul_legacy(p_6376, k_6587_raw.y),
            v_mul_legacy(p_6376, k_6587_raw.z));
        float3 rt0_352_144 = WaveReadLaneFirst(raw_light_144_r);
        float p_7186 = WaveReadLaneFirst(raw_scene_1224_r);
        bool p_7243 = (asuint(p_7186) & 2147483647u) > 2139095040u;
        bool p_7186_pos = p_7186 > 0.0f;
        float2 rt0_148_u = WaveReadLaneFirst(raw_sky_148_r);
        float2 rt0_160_u = WaveReadLaneFirst(raw_sky_160_r);
        float3 k_3129_u = asfloat(cbMedium[52u].xyz);
        float k_3129_max = v_max(v_max(k_3129_u.x, k_3129_u.y), k_3129_u.z);

        uint _1599;
        uint _1603;
        uint _1605;
        uint _1607;
        uint _1609;
        uint _1611;
        uint _1613;
        uint _1615;
        uint _1623;
        uint _1626;
        uint _1628;
        uint _1630;
        uint _1646;
        uint _1617;
        uint _1619;
        uint _1621;
        bool b_1635 = false;
        uint _1637;
        uint _1639;
        uint _1641;
        uint _1643;
        bool _9038;

        // Note: redundant float counter _1600 eliminated; float(_1599) is bit-exact for 0..10000.
        // Pack 1-bit _1632 flag into bit 31 of _1598 (counter is 0..10000, uses bits 0..13) to drop 1 loop phi.
        uint _1598_packed = 0u;
        uint _1602 = 0u;
        uint _1604 = 0u;
        uint _1606 = 0u;
        uint _1610 = 0u;
        uint _1612 = 0u;
        uint _1614 = 0u;
        uint _1616 = 0u;
        uint _1618 = 0u;
        uint _1620 = 0u;
        uint _1622 = _675;
        uint _1624 = 1065353216u;
        uint _1627 = 1065353216u;
        uint _1629 = 1065353216u;
        uint _1631 = _675;
        uint _1636 = 1065353216u;
        uint _1638 = 1065353216u;
        uint _1640 = 1065353216u;
        uint _1642 = _821;
        uint _1644 = 1036831949u;

        for (;;)
        {
            float _1649 = asfloat(_1631);
            float _1650 = _1191 - _1649;
            float _1660 = max(0.00999999977648258209228515625f, _1650);
            float _1668 = min(asfloat(_1644), _1660);
            uint _1669 = asuint(_1668);
            float _1670 = mad(_1668, _1262, _1649);
            float _1677 = v_min(_1670, _1191);

            // Compute sun shadow FIRST (before 5x 3D volume / height / cloud / detail blocks) so none
            // of those ~23 VGPRs stay live across the inner shadow cascade raymarch loop.
            float3 _6081 = 1.0f.xxx;
            bool sun_is_3268 = false;
            if (!k_3863)
            {
                if (_1467 > _1670)
                {
                    float s_1678 = mad(_1677, _578, 0.0f - _738);
                    float s_1679 = mad(_1677, _577, 0.0f - _737);
                    float s_1680 = mad(_1677, _579, 0.0f - _739);
                    float s_3620 = _737 + s_1679;
                    float s_3621 = _738 + s_1678;
                    float s_3622 = _739 + s_1680;
                    float3 r0 = asfloat(cbShadow[0u].xyz);
                    float3 r1 = asfloat(cbShadow[1u].xyz);
                    float3 r2 = asfloat(cbShadow[2u].xyz);
                    float3 q_base = float3(
                        mad(r2.x, s_3622, mad(r1.x, s_3621, v_mul_legacy(r0.x, s_3620))),
                        mad(r2.y, s_3622, mad(r1.y, s_3621, v_mul_legacy(r0.y, s_3620))),
                        mad(r2.z, s_3622, mad(r1.z, s_3621, v_mul_legacy(r0.z, s_3620))));
                    float _4087 = (-16.0f) + _1649;
                    float _4142 = max(1.0f, round(mad(s_step_slope, saturate(_4087 * 0.071428574621677398681640625f), s_step_base)));

                    uint c_base_id;
                    float3 c_base_p;
                    float c_base_edge;
                    pick_shadow_cascade(q_base, k_4118, k88_one, k_4116, c_base_id, c_base_p, c_base_edge);
                    float _4500 = c_base_p.z;
                    float _4504 = 0.5f + c_base_p.x;
                    float _4508 = ((0.5f + float(int(c_base_id))) + c_base_p.y) * 0.25f;

                    if (1.0f < _4142)
                    {
                        float _4558 = 1.0f / _4142;
                        float _4561 = _737 + mad(_1649, _577, 0.0f - _737);
                        float _4563 = _738 + mad(_1649, _578, 0.0f - _738);
                        float _4582 = _739 + mad(_1649, _579, 0.0f - _739);
                        float3 q0 = float3(
                            mad(r2.x, _4582, mad(r1.x, _4563, v_mul_legacy(r0.x, _4561))),
                            mad(r2.y, _4582, mad(r1.y, _4563, v_mul_legacy(r0.y, _4561))),
                            mad(r2.z, _4582, mad(r1.z, _4563, v_mul_legacy(r0.z, _4561))));
                        float _4554 = _1668 + _1649;
                        float _4564 = _737 + mad(_4554, _577, 0.0f - _737);
                        float _4565 = _738 + mad(_4554, _578, 0.0f - _738);
                        float _4583 = _739 + mad(_4554, _579, 0.0f - _739);
                        float3 q1 = float3(
                            mad(r2.x, _4583, mad(r1.x, _4565, v_mul_legacy(r0.x, _4564))),
                            mad(r2.y, _4583, mad(r1.y, _4565, v_mul_legacy(r0.y, _4564))),
                            mad(r2.z, _4583, mad(r1.z, _4565, v_mul_legacy(r0.z, _4564))));
                        float3 dq = q1 - q0;
                        float _4588 = _1262 * _4558;
                        float _4629 = ((-1.0f) + _1262) + _4142;
                        float _4638 = v_mul_legacy(_4629, _4558);
                        float3 qs = mad(_4588, dq, q0);
                        float3 qe = mad(_4638, dq, q0);

                        uint cid_s;
                        float3 ps;
                        float es;
                        pick_shadow_cascade(qs, k_4118, k88_one, k_4116, cid_s, ps, es);
                        float _5303 = ps.z;
                        if ((!(1.0f < _5303)) && (!(0.0f > _5303)) && (abs(es) <= 0.5f))
                        {
                            // The 4096 guarded iterations test next_f = 2..4097 exactly.
                            // A larger bound (including +Inf) always times out before any store.
                            float _5408 = (-1.0f) + _4142;
                            if (_5408 > 4097.0f)
                            {
                                _9038 = false;
                                break;
                            }
                            // Only a valid start needs the end cascade.
                            uint cid_e;
                            float3 pe;
                            pick_shadow_cascade_noedge(qe, k_4118, k88_one, k_4116, cid_e, pe);

                            float _5016 = (0.5f + float(int(cid_s))) + ps.y;
                            float _5020 = 0.5f + ps.x;
                            float _5035 = _5016 * 0.25f;
                            float _5328 = (0.5f + float(int(cid_e))) + pe.y;
                            float _5331 = 0.5f + pe.x;
                            float _5334 = _5328 * 0.25f;

                            // Overlap t_1600 with both start and end t_640 fetches (frees _5331/_5334/pe.z
                            // before the cascade-crossing loop executes!).
                            float t1600_d = t_1600.SampleLevel(samp5, float2(_4504, _4508), 0.0f).x;
                            float sh_start = t_640.SampleCmpLevelZero(samp6, float2(_5020, _5035), _5303);
                            float sh_end = t_640.SampleCmpLevelZero(samp6, float2(_5331, _5334), pe.z);
                            float3 _5393 = 1.0f.xxx;
                            if (t1600_d < _4500)
                            {
                                _5393 = t_1344.SampleLevel(samp0, float2(_4504, _4508), 0.0f).xyz;
                            }
                            float shadow_sum = sh_start + sh_end;
                            if (1.0f < _5408)
                            {
                                // Bounded above by 4097, so the reciprocal is normal and nonzero.
                                float inv_5408 = 1.0f / _5408;
                                float step_f = 1.0f;
                                if (cid_s == cid_e)
                                {
                                    float du = _5331 - _5020;
                                    float dv_raw = _5328 - _5016;
                                    float dv = dv_raw * 0.25f;
                                    float dz = pe.z - _5303;
                                    for (;;)
                                    {
                                        float t = step_f * inv_5408;
                                        float next_f = 1.0f + step_f;
                                        shadow_sum = t_640.SampleCmpLevelZero(samp6, float2(mad(t, du, _5020), mad(dv, t, _5035)), mad(t, dz, _5303)) + shadow_sum;
                                        if (next_f >= _5408)
                                        {
                                            break;
                                        }
                                        step_f = next_f;
                                    }
                                }
                                else
                                {
                                    // 1 < _4142 <= 4098 guarantees _4558 is strictly positive, finite, and nonzero.
                                    float span_t = (_4629 - _1262) * _4558;
                                    float3 step_q = dq * span_t;
                                    for (;;)
                                    {
                                        float t = step_f * inv_5408;
                                        float3 qi = mad(t, step_q, qs);
                                        uint ci;
                                        float3 pi;
                                        pick_shadow_cascade_noedge(qi, k_4118, k88_one, k_4116, ci, pi);
                                        float next_f = 1.0f + step_f;
                                        float v_raw = (0.5f + float(int(ci))) + pi.y;
                                        shadow_sum = t_640.SampleCmpLevelZero(samp6, float2(0.5f + pi.x, v_raw * 0.25f), pi.z) + shadow_sum;
                                        if (next_f >= _5408)
                                        {
                                            break;
                                        }
                                        step_f = next_f;
                                    }
                                }
                            }
                            float _5921 = shadow_sum * _4558;
                            _6081 = _5921 * _5393;
                        }
                        else
                        {
                            sun_is_3268 = true;
                        }
                    }
                    else
                    {
                        if ((!(0.0f > _4500)) && (!(1.0f < _4500)) && (abs(c_base_edge) <= 0.5f))
                        {
                            float2 _5994 = t_2144.SampleLevel(samp5, float2(_4504, _4508), 0.0f).xy;
                            if (_4500 <= _5994.y)
                            {
                                float t1600_d = t_1600.SampleLevel(samp5, float2(_4504, _4508), 0.0f).x;
                                float _6058 = 1.0f;
                                if (_4500 >= _5994.x)
                                {
                                    _6058 = t_640.SampleCmpLevelZero(samp6, float2(_4504, _4508), _4500);
                                }
                                float3 _6037 = 1.0f.xxx;
                                if (t1600_d < _4500)
                                {
                                    _6037 = t_1344.SampleLevel(samp0, float2(_4504, _4508), 0.0f).xyz;
                                }
                                _6081 = _6058 * _6037;
                            }
                            else
                            {
                                _6081 = 0.0f.xxx;
                            }
                        }
                        else
                        {
                            sun_is_3268 = true;
                        }
                    }
                }
                else
                {
                    sun_is_3268 = true;
                }
            }

            float _1678 = mad(_1677, _578, 0.0f - _738);
            float _1679 = mad(_1677, _577, 0.0f - _737);
            float _1680 = mad(_1677, _579, 0.0f - _739);
            float _1681 = _1678 - _775;
            float _1682 = _1679 - _766;
            float _1683 = _822 + _1680;
            float _1686 = _1678 * 0.001000000047497451305389404296875f;
            float _1690 = _1679 * 0.001000000047497451305389404296875f;
            float _1695 = mad(0.001000000047497451305389404296875f, _1680, _956);
            float _1705 = sqrt(mad(_1683, _1683, mad(_1682, _1682, _1681 * _1681)));
            float _1707 = sqrt(mad(_1695, _1695, mad(_1690, _1690, _1686 * _1686)));
            float _1708 = _1705 - _822;
            float _1715 = saturate(v_mul_legacy(_1708 - _802, _804));

            float _1855 = sqrt(v_mul_legacy(_1183, _1677));
            float3 uvw = float3(_518, _501, _1855);
            float2 k_2698 = asfloat(cbMedium[132u].zw);
            float p_2686 = asfloat(cbMedium[63u].x);
            float _2667 = saturate(v_mul_legacy((-0.0f) - _1708, inv_802) + 1.0f);
            float _2714 = mad(k_2698.y, _2667, _1678);
            float _2715 = mad(k_2698.x, _2667, _1679);

            // Burst 1: overlap all 5 3D volume fetches with independent cloud-map fetch t_1024.
            float3 _1866 = t_2784.SampleLevel(samp1, uvw, 0.0f).xyz;
            float3 _1872 = t_1280.SampleLevel(samp1, uvw, 0.0f).xyz;
            float3 _1881 = t_2560.SampleLevel(samp1, uvw, 0.0f).xyz;
            float3 _1887 = t_2944.SampleLevel(samp1, uvw, 0.0f).xyz;
            float3 _1893 = t_2656.SampleLevel(samp1, uvw, 0.0f).xyz;
            float _2722 = t_1024.SampleLevel(samp2, float2(mad(_2715, p_2686, 0.5f), mad(_2714, p_2686, 0.5f)), 0.0f).x;

            float _1856;
            float _1861;
            float _1878;
            if ((0.0500000007450580596923828125f + _956) >= _1707)
            {
                float _1718 = _1707 - _956;
                float _1720 = 1.0f / _1707;
                float _1746 = min(_1718, 0.0500000007450580596923828125f);
                float _1765 = _956 + (p_1744_ge
                    ? min(p_1744, max(0.0500000007450580596923828125f, _1718))
                    : ((((asuint(_1718) & 2147483647u) > 2139095040u) || ((asuint(p_1744) & 2147483647u) > 2139095040u))
                        ? min(_1746, p_1744)
                        : max(_1746, min(max(_1718, 0.0500000007450580596923828125f), p_1744))));
                float s_scale = v_mul_legacy(_1765, _1720);
                _1878 = v_mul_legacy(_1695, s_scale);
                _1861 = v_mul_legacy(_1690, s_scale);
                _1856 = v_mul_legacy(_1686, s_scale);
            }
            else
            {
                _1878 = _1695;
                _1861 = _1690;
                _1856 = _1686;
            }

            float _1879 = mad(_1385, _1878, mad(_1383, _1861, v_mul_legacy(_1384, _1856)));
            float _1898 = (-0.0f) - _1879;
            float _1899 = mad(_1898, _1384, _1856);
            float _1900 = mad(_1898, _1383, _1861);
            float _1901 = mad(_1898, _1385, _1878);
            float _1968 = (0.0f < _1879) ? 1.0f : 0.0f;
            float _1979 = max(_1968, saturate((1.0f - _956) + sqrt(mad(_1901, _1901, mad(_1900, _1900, _1899 * _1899)))));

            float3 k_1935 = asfloat(cbAtmo[11u].yzw);
            float3 k_1963 = asfloat(cbAtmo[14u].xyz);
            float _1984 = saturate(v_mul_legacy(k_1963.x, _1677));
            float _1991 = v_mul_legacy(k_1935.z, k_1935.y - _1984);

            // Split flattened _2019 dual-fdiv into exact single-fdiv branches.
            float _2093;
            if (k_1935.y > _1984)
            {
                float _2035 = 1.0f / (_1991 + _1984);
                _2093 = v_mul_legacy(v_mul_legacy(k_1935.y, _1984), _2035);
            }
            else
            {
                float _2045 = 1.00000095367431640625f - _1984;
                float _2056 = _2045 - _1991;
                float _2069 = 1.0f / _2056;
                _2093 = mad(v_mul_legacy(1.0f - k_1935.y, (-1.0f) + _1984), _2069, 1.0f);
            }

            float _2105 = mad((k_1935.x - 1.0f), saturate(_2093), 1.0f) * 9.9999997473787516355514526367188e-05f;
            float2 p_1948 = asfloat(cbAtmo[12u].xy);
            float4 p_2158 = asfloat(cbMedium[162u]);
            float _2163 = mad(p_1948.y - p_1948.x, saturate(mad(_1705, k_1963.y, k_1963.z)), p_1948.x);
            float _2164 = v_mul_legacy(_1872.x, _1576) + v_mul_legacy(_1866.x, _1562);
            float _2165 = v_mul_legacy(_1872.y, _1576) + v_mul_legacy(_1866.y, _1562);
            float _2166 = v_mul_legacy(_1872.z, _1576) + v_mul_legacy(_1866.z, _1562);
            float _2171 = v_mul_legacy(_2105, _2163);
            float _2172 = mad(_2164, _1979, _1893.x);
            float _2173 = mad(_2165, _1979, _1893.y);
            float _2174 = mad(_2166, _1979, _1893.z);
            float _2179 = v_mul_legacy(_2171, _1881.y);
            float _2184 = v_mul_legacy(_2171, _1881.x);
            float _2189 = v_mul_legacy(_2171, _1881.z);
            float _2195 = v_mul_legacy(p_2158.y, _2173);
            float _2200 = v_mul_legacy(p_2158.z, _2174);
            float _2205 = v_mul_legacy(p_2158.x, _2172);
            float _2220 = v_max(v_max(_2184, _2179), _2189);
            float _2224 = v_mul_legacy(_2195, _2171);
            float _2228 = v_mul_legacy(_2200, _2171);
            float _2232 = v_mul_legacy(_2205, _2171);
            float _2236 = v_mul_legacy(_2171, _1887.z);
            float _2241 = v_mul_legacy(_2171, _1887.y);
            float _2246 = v_mul_legacy(_2171, _1887.x);

            float _2646;
            float _2647;
            float _2648;
            float _2649;
            bool b_2650;
            float _2651;
            float _2652;
            float _2653;
            float _2654;
            float _2655;
            float _2656;
            float _2657;
            float _2658;
            if (k_11 > _1680)
            {
                float _2275 = asfloat(cbMedium[123u].w);
                float2 p_2286 = asfloat(cbMedium[164u].xy);
                float _2295 = v_mul_legacy(_2275, saturate(mad(_1677, p_2286.x, p_2286.y)));
                float _2402 = 0.0f;
                float _2373 = 0.0f;
                if (0.0f < _2295)
                {
                    float3 _2322 = asfloat(cbMedium[127u].xyz);
                    float _2335 = asfloat(cbMedium[165u].z);
                    float2 _2354 = t_768.SampleLevel(samp2, float3(mad(_2335, _1679, _2322.x), mad(_2335, _1678, _2322.y), mad(_2335, _1680, _2322.z)), 0.0f).xy;
                    _2402 = v_mul_legacy((-0.5f) + _2354.x, _2295);
                    _2373 = v_mul_legacy((-0.5f) + _2354.y, _2295);
                }
                float _2403 = _2402 + _1679;
                float _2405 = _2373 + _1678;
                float _2406 = _2402 + _1680;
                float2 p_2429 = asfloat(cbMedium[33u].xy);
                float2 p_2442 = asfloat(cbMedium[34u].xy);
                float p_2470 = 1.0f - p_2442.y;
                float p_2474 = (-0.0f) - p_2429.y;
                float3 _2479 = t_800.SampleLevel(samp3, float2(mad(p_2429.x, _2403, p_2442.x), mad(_2405, p_2474, p_2470)), 0.0f).xyz;
                float _2482 = _2479.y;
                float _2483 = _2479.z;
                float _2486 = _2482 - asfloat(cbMedium[179u].x);
                float _2494 = saturate(v_mul_legacy(_2479.x - _2406, inv_2472));
                b_2650 = !(_1680 < _2486);
                float _2503 = v_mul_legacy(_2494, _2483);
                b_1635 = (rt1_56 < _1649) && (0.0f < _2482) && (_2406 < _2482);
                if (0.0f < _2503)
                {
                    float3 _2531 = asfloat(cbMedium[39u].xyz);
                    float2 p_2545 = asfloat(cbMedium[45u].xy);
                    float3 _2561 = asfloat(cbMedium[51u].xyz);
                    float3 _2578 = asfloat(cbMedium[57u].xyz);
                    float _2586 = v_mul_legacy(_2561.x, _2503);
                    float _2591 = v_mul_legacy(_2561.y, _2503);
                    float _2596 = v_mul_legacy(_2561.z, _2503);
                    float _2618 = v_max(v_max(_2586, _2591), _2596);
                    _2646 = mad(_2578.z, _2503, _2236);
                    _2647 = mad(_2578.y, _2503, _2241);
                    _2648 = mad(_2578.x, _2503, _2246);
                    _2649 = _2596;
                    _2651 = _2591;
                    _2652 = _2586;
                    _2653 = v_mul_legacy(_2531.z, _2618);
                    _2654 = v_mul_legacy(_2531.x, _2618);
                    _2655 = v_mul_legacy(_2531.y, _2618);
                    _2656 = v_mul_legacy(p_2545.y, _2618);
                    _2657 = v_mul_legacy(p_2545.x, _2618);
                    _2658 = _2618;
                }
                else
                {
                    _2646 = _2236;
                    _2647 = _2241;
                    _2648 = _2246;
                    _2649 = 0.0f;
                    _2651 = 0.0f;
                    _2652 = 0.0f;
                    _2653 = 0.0f;
                    _2654 = 0.0f;
                    _2655 = 0.0f;
                    _2656 = 0.0f;
                    _2657 = 0.0f;
                    _2658 = 0.0f;
                }
            }
            else
            {
                b_1635 = false;
                _2646 = _2236;
                _2647 = _2241;
                _2648 = _2246;
                _2649 = 0.0f;
                b_2650 = true;
                _2651 = 0.0f;
                _2652 = 0.0f;
                _2653 = 0.0f;
                _2654 = 0.0f;
                _2655 = 0.0f;
                _2656 = 0.0f;
                _2657 = 0.0f;
                _2658 = 0.0f;
            }

            float2 p_2863 = asfloat(cbMedium[46u].xy);
            float _3063 = 0.0f;
            float _3064 = p_2863.y;
            float _3065 = p_2863.x;
            if ((0.0f < _2722) || (0.0f > _2722))
            {
                float3 _2761 = asfloat(cbMedium[133u].xyz);
                float _2778 = _2761.x + _2715;
                float _2779 = _2761.y + _2714;
                float _2780 = _2761.z + _1680;
                float _2796 = (-0.0500000007450580596923828125f) + asfloat(cbMedium[131u].w);
                float _2807 = asfloat(cbMedium[169u].w);
                float _2815 = saturate(((-0.0f) - (_1715 - _2796)) * 20.0f + 1.0f);
                float _2820 = v_mul_legacy(_2815, _2722);
                float _2821 = (-0.75f) + t_1376.SampleLevel(samp4, float3(_2778 * 0.00200000009499490261077880859375f, _2779 * 0.00200000009499490261077880859375f, _2780 * 0.001000000047497451305389404296875f), 0.0f).x;
                float _2839 = max_zero(mad(_2820, _2807, (-0.0f) - saturate(_2821 * 4.0f)));
                float _2868 = v_mul_legacy(_2807, _2820);
                _3063 = _2839;

                // _2868 > 0 can only occur when _2722 != 0 (otherwise _2840 is 0).
                if ((0.0f < _2868) && (!(p_2893 <= 0.0f)))
                {
                    float _2946 = mad(rt0_148_u.x, _1679, rt0_160_u.x);
                    float _2947 = mad(rt0_148_u.y, _1678, rt0_160_u.y);
                    float _2961 = (-0.5f) + max(abs((-0.5f) + _2946), abs((-0.5f) + _2947));
                    float _2966 = saturate(_2961 * -4.0f);
                    if (0.0f < _2966)
                    {
                        float _2986 = _1680 - t_2880.SampleLevel(samp5, float2(_2946, _2947), 0.0f).x;
                        if (0.0f < _2986)
                        {
                            float _2996 = v_mul_legacy(_2966, _2868);
                            float _3035 = saturate(v_mul_legacy(p_3029, _2986 - p_2893));
                            float _3044 = mad(_2966 * -0.25f, _3035, 1.25f);
                            float p_2892_y = asfloat(cbMedium[171u].y);
                            _3063 = mad(p_2892_y, v_mul_legacy(_2996, _3035), _2839);
                            _3064 = v_mul_legacy(p_2863.y, _3044);
                            _3065 = v_mul_legacy(p_2863.x, _3044);
                        }
                    }
                }
            }

            float3 k_3112 = asfloat(cbMedium[40u].xyz);
            float3 k_3146 = asfloat(cbMedium[58u].xyz);
            float k_3183_bias = asfloat(cbMedium[165u].x);
            float k_3183_scale = asfloat(cbMedium[164u].w);
            float k_3099 = asfloat(cbMedium[32u].w);
            float2 p_2139 = asfloat(cbMedium[72u].xy);
            float _3183 = saturate(mad(_1677, k_3183_scale, k_3183_bias));
            float _3185 = mad(k_3129_u.x, _3063, _2652);
            float _3188 = mad(k_3129_u.y, _3063, _2651);
            float _3191 = mad(k_3129_u.z, _3063, _2649);
            // _3063 >= +0.0f always, so max(k*s) == max(k)*s (bit-exact, kills 2 v_mul_legacy + 2 v_max).
            float _3207 = v_mul_legacy(k_3129_max, _3063);
            float _3209 = mad(k_3146.x, _3063, _2648);
            float _3212 = mad(k_3146.y, _3063, _2647);
            float _3215 = mad(k_3146.z, _3063, _2646);
            float _3218 = _3207 + _2658;
            float _3226 = mad(k_3112.y, _3207, _2655);
            float _3229 = mad(k_3112.z, _3207, _2653);
            float _3233 = mad(_3207, _3065, _2657);
            float _3237 = mad(_3207, _3064, _2656);
            float _3240 = mad(k_3112.x, v_mul_legacy(_3183, _3207), _2654);
            float _3242 = mad(p_2139.y, _3218, v_mul_legacy(p_2139.x, _2220));
            float _3248 = v_mul_legacy(k_3099, _3218);
            float _3250 = _3218 + _2220;

            float _3268;
            float _3292;
            float _3298;
            float _3304;
            float _3308;
            float _3312;
            float _3397;
            float _6620;
            if (0.0f < _3250)
            {
                float _3255 = 1.0f / _3250;
                _3268 = v_mul_legacy(_3255, _3250);
                _3292 = v_mul_legacy(_3255, _3240);
                _3298 = v_mul_legacy(_3255, _3226);
                _3304 = v_mul_legacy(_3255, _3229);
                _3308 = v_mul_legacy(_3255, _3233);
                _3312 = v_mul_legacy(_3255, _3237);
                _3397 = v_mul_legacy(_3255, _3248);
                _6620 = v_mul_legacy(_3255, _3242);
            }
            else
            {
                _3268 = 1.0f;
                _3292 = _3240;
                _3298 = _3226;
                _3304 = _3229;
                _3308 = _3233;
                _3312 = _3237;
                _3397 = _3248;
                _6620 = _3242;
            }

            // Finish exact deferred _3268 fill for sun-shadow fallback paths.
            if (sun_is_3268)
            {
                _6081 = _3268.xxx;
            }

            float2 p_3088 = asfloat(cbMedium[31u].xy);
            float _3306 = saturate(mad(p_3088.x, _1649, p_3088.y));
            float _3614 = _3215;
            float _3615 = _3212;
            float _3616 = _3209;
            float _3617 = _3191;
            float _3618 = _3188;
            float _3619 = _3185;
            if (1.0f > _3306)
            {
                bool skip_det = ((0.0f < _3308) || (0.0f > _3308)) ? (!((0.0f < _3312) || (0.0f > _3312))) : true;
                if (!skip_det)
                {
                    float _3318 = 1.0f / _3312;
                    float2 _3342 = asfloat(cbMedium[30u].zw);
                    float _3358 = asfloat(cbMedium[31u].w);
                    float3 _3371 = asfloat(cbMedium[32u].xyz);
                    float _3378 = v_mul_legacy(_3342.x, _1679);
                    float _3382 = v_mul_legacy(_3342.x, _1678);
                    float _3388 = v_mul_legacy(_3342.y, _1680);
                    float _3402 = v_mul_legacy(_3371.x, _3397);
                    float _3415 = v_mul_legacy(_3371.y, _3397);
                    float _3425 = v_mul_legacy(_3371.z, _3397);
                    float _3410 = _3358 + (-1.0f);
                    float _3444 = (-0.0f) - v_mul_legacy(_3410, _3402);
                    float _3484 = (-0.0f) - v_mul_legacy(_3410, _3415);
                    float _3496 = (-0.0f) - v_mul_legacy(_3410, _3425);
                    float _3481 = (-0.0f) - v_mul_legacy(_3358, _3402);
                    float _3493 = (-0.0f) - v_mul_legacy(_3358, _3415);
                    float _3504 = (-0.0f) - v_mul_legacy(_3358, _3425);
                    float _3556 = t_1376.SampleLevel(samp4, float3(mad(det_lut0, _3397, mad(_3378, 4.0f, _3481)), mad(det_lut1, _3397, mad(_3382, 4.0f, _3493)), mad(det_lut2, _3397, mad(_3388, 4.0f, _3504))), 0.0f).x;
                    float _3561 = t_1376.SampleLevel(samp4, float3(mad(det_lut3, _3397, mad(_3378, 4.0f, _3444)), mad(det_lut4, _3397, mad(_3382, 4.0f, _3484)), mad(det_lut5, _3397, mad(_3388, 4.0f, _3496))), 0.0f).x - _3556;
                    float _3568 = saturate(v_mul_legacy(mad(_3358, _3561, _3556 - _3308), _3318));
                    float _3571 = _3568 * _3568;
                    float _3573 = mad(-2.0f, _3568, 3.0f);
                    float _3582 = mad(mad((-0.0f) - _3571, _3573, 1.0f), _3306, v_mul_legacy(_3571, _3573));
                    _3614 = v_mul_legacy(_3582, _3215);
                    _3615 = v_mul_legacy(_3582, _3212);
                    _3616 = v_mul_legacy(_3582, _3209);
                    _3617 = v_mul_legacy(_3582, _3191);
                    _3618 = v_mul_legacy(_3582, _3188);
                    _3619 = v_mul_legacy(_3582, _3185);
                }
            }

            float _3620 = _737 + _1679;
            float _3621 = _738 + _1678;
            float _3622 = _739 + _1680;
            float4 k_3655 = asfloat(cbShadow[33u]);
            float4 k_3675 = asfloat(cbShadow[34u]);
            float4 k_3696 = asfloat(cbShadow[35u]);
            float _3720 = k_3655.w + mad(k_3655.z, _3622, mad(k_3655.y, _3621, v_mul_legacy(k_3655.x, _3620)));
            float _3721 = k_3675.w + mad(k_3675.z, _3622, mad(k_3675.y, _3621, v_mul_legacy(k_3675.x, _3620)));
            float _3722 = k_3696.w + mad(k_3696.z, _3622, mad(k_3696.y, _3621, v_mul_legacy(k_3696.x, _3620)));
            float _3723 = mad(_3720, 2.0f, -1.0f);
            float _3725 = mad(_3721, 2.0f, -1.0f);
            float _3772 = 1.0f;
            float3 _3773_xyz = 0.0f.xxx;
            bool in_csh = !((abs(_3723) > 1.0f) || (abs(_3725) > 1.0f));
            if (in_csh)
            {
                // Issue t_2048 and retire _3723/_3725 immediately into scalar _3772 (-1 VGPR).
                _3773_xyz = t_2048.SampleLevel(samp0, float2(_3720, _3721), 1.0f).xyz;
                float _3764 = (-0.89999997615814208984375f) + max(abs(_3723), abs(_3725));
                _3772 = saturate(_3764 * 10.0f);
            }

            // Compute HG rsqrt^3 BEFORE Burst 2A (retires _3617.._3619 and _6620 -> single scalar _6678: -3 VGPRs!).
            float2 k_6602 = asfloat(cbMedium[148u].zw);
            float k_6614 = asfloat(cbMedium[161u].z);
            float4 p_2158_w = asfloat(cbMedium[162u]);
            float _6615 = mad(k_6602.x, v_max(v_max(_3619, _3618), _3617), -1.0f);
            float _6619 = saturate(_6615 * -2.0f);
            float _6625 = v_mul_legacy(_6619, _6620);
            float _6628 = mad((-0.0f) - _6625, _6625, 1.0f);
            // Henyey-Greenstein d^(-1.5) via rsqrt(d)^3 (1 SFU vs log2+exp2+fdiv = 3 SFUs).
            float hg_r2 = rsqrt(mad(_1514, _6625, mad(_6625, _6625, 1.0f)));
            float _6635 = (hg_r2 * hg_r2) * hg_r2;
            float _6662 = v_mul_legacy(_6628, _6635);
            float _6678 = _6662 * 0.079577468335628509521484375f;

            // Burst 2A: overlap t_992 + t_1152 with t_2048 already in flight (only 9 fetch floats live).
            float3 _6226 = 0.0f.xxx;
            float3 _6232 = 0.0f.xxx;
            if (p_6148 != 0.0f)
            {
                float _6221 = mad(p_6175, _3620, rt0_256_1996.x);
                float _6222 = mad(p_6175, _3621, rt0_256_1996.y);
                _6226 = t_992.SampleLevel(samp0, float3(_6221, _6222, 0.0f), 0.0f).xyz;
                _6232 = t_1152.SampleLevel(samp0, float3(_6221, _6222, 0.0f), 0.0f).xyz;
            }

            // Compute _7041 (frees _3620.._3622 -> 1 scalar) and cloud-shadow fade ALU while Burst 2A returns.
            float4 k_6877 = asfloat(cbMedium[140u]);
            float _7041 = mad(k_6877.w - k_6877.z, saturate(mad(sqrt(mad(_3622, _3622, mad(_3620, _3620, _3621 * _3621))), k_6877.x, k_6877.y)), k_6877.z);
            float _3784 = max_zero(mad(_3773_xyz.y, _3722, (-0.0f) - _3773_xyz.x));
            float _3792 = v_min(_3773_xyz.z, _3784);
            float2 k_3819 = asfloat(cbMedium[68u].yz);
            float2 k_3833 = asfloat(cbMedium[185u].zw);
            float _3860 = saturate(exp2(_3792 * -1.44269502162933349609375f) + k_3819.x);
            float _3862 = saturate(mad(_1649, k_3833.x, k_3833.y));
            float _3870 = v_mul_legacy(_3862, _3268);
            float _3873 = mad(k_3819.y - _3860, _3772, _3860);
            float _6260 = k_3863 ? _3870 : mad(_1468, _6081.z - _3870, _3870);
            float _6400 = k_3863 ? _3870 : mad(_1468, _6081.y - _3870, _3870);
            float _6401 = k_3863 ? _3870 : mad(_1468, _6081.x - _3870, _3870);

            // Consume t_992 + t_1152 immediately (frees _6226/_6232 -> 3 floats; folds 6 v_mul_legacy -> 3 fmuls).
            float _6336 = 0.0f;
            float _6382 = 0.0f;
            float _6383 = 0.0f;
            if (p_6148 != 0.0f)
            {
                float k_6291 = asfloat(cbMedium[134u].w);
                float _6303 = saturate(v_mul_legacy(k_6291, _1680));
                _6336 = p_6148_sh * mad(_6226.y - _6232.y, _6303, _6232.y);
                _6382 = p_6148_sh * mad(_6226.x - _6232.x, _6303, _6232.x);
                _6383 = p_6148_sh * mad(_6226.z - _6232.z, _6303, _6232.z);
            }

            // Burst 2B: overlap t_2528 + t_1088 (only 6 fetch floats live), consume immediately to retire
            // _6336.._6383, _6259, _6477, _6696, _3292, _3298, _3304, _1715 before Burst 2C.
            float _6223 = log2(mad(k_114, _1670, 1.0f));
            float _6259 = v_mul_legacy(p_6131, _6223);
            float3 _6477 = 0.0f.xxx;
            if (1.0f > _6259)
            {
                _6477 = t_2528.SampleLevel(samp0, float3(_518, _501, max_zero(_6259 - p_6462)), 0.0f).xyz;
            }
            float3 _6696 = 0.0f.xxx;
            if (0.0f < _3292)
            {
                _6696 = t_1088.SampleLevel(samp0, float2(_3298 * 0.3125f, _1541), 0.0f).xyz;
            }

            float _6380 = v_mul_legacy(_6336, _3268);
            float _6390 = v_mul_legacy(_6382, _3268);
            float _6395 = v_mul_legacy(_6383, _3268);
            float _6399 = sqrt(mad(_6395, _6395, mad(_6390, _6390, _6380 * _6380)));

            float _6541;
            float _6542;
            float _6543;
            if (1.0f > _6259)
            {
                float p_6506 = (-0.0f) - p_6437;
                float _6475 = saturate(((-0.949999988079071044921875f) + _6259) * 19.999996185302734375f);
                float _6497 = max_zero(_6477.z * 0.886227548122406005859375f);
                float _6501 = max_zero(_6477.y * 0.886227548122406005859375f);
                float _6505 = max_zero(_6477.x * 0.886227548122406005859375f);
                float _6523 = mad(mad(p_6506, _6497, _6383), _6475, v_mul_legacy(p_6437, _6497));
                float _6524 = mad(mad(p_6506, _6501, _6336), _6475, v_mul_legacy(p_6437, _6501));
                float _6525 = mad(mad(p_6506, _6505, _6382), _6475, v_mul_legacy(p_6437, _6505));
                _6541 = v_mul_legacy(_6524, _3268);
                _6542 = v_mul_legacy(_6525, _3268);
                _6543 = v_mul_legacy(_6523, _3268);
            }
            else
            {
                _6541 = _6380;
                _6542 = _6390;
                _6543 = _6395;
            }

            float _6718 = 0.0f;
            float _6719 = 0.0f;
            float _6720 = 0.0f;
            if (0.0f < _3292)
            {
                _6718 = v_mul_legacy(_6696.z, _3292);
                _6719 = v_mul_legacy(_6696.x, _3292);
                _6720 = v_mul_legacy(_6696.y, _3292);
            }

            float _6971_in = _6719;
            float _6973_in = _6720;
            float _6975_in = _6718;
            if (0.0f < _3304)
            {
                float _6749 = saturate(_1715 * 1.25f);
                _6971_in = mad(v_mul_legacy(_1595, _3304), _6749, _6719);
                _6973_in = mad(v_mul_legacy(_1591, _3304), _6749, _6720);
                _6975_in = mad(v_mul_legacy(_1587, _3304), _6749, _6718);
            }

            float _6965 = saturate((_3873 + (-0.5f)) * 2.0f);
            float _6971 = mad(_6965, _6971_in, _6678);
            float _6973 = mad(_6965, _6973_in, _6678);
            float _6975 = mad(_6965, _6975_in, _6678);

            // Burst 2C: overlap t_2848 + t_2112 (only 6 fetch floats live), run falloff ALU while returning.
            float3 _6267 = 0.0f.xxx;
            if (p_6376 != 0.0f)
            {
                // x^(1/4) via sqrt(sqrt(x)): removes fmul and improves precision (max rel err 1.2e-7).
                _6267 = t_2848.SampleLevel(samp0, sqrt(sqrt(_1680 * 0.00012500000593718141317367553710938f)), 0.0f).xyz;
            }
            float4 k_6856 = asfloat(cbMedium[139u]);
            float _6894 = k_6602.y + (1.0f + log2(v_mul_legacy(_1680, inv_k130)));
            float3 _6902 = t_2112.SampleLevel(samp3, float2(mad(k_6856.z, _1679, k_6856.x), mad(k_6856.w, _1678, k_6856.y)), max_zero(_6894)).xyz;

            float3 k_6921 = asfloat(cbMedium[137u].yzw);
            float _6999 = log2(saturate(1.0f - mad(k_6921.y, _1680, k_6921.x)));
            float _7036 = exp2(v_mul_legacy(k_6921.z, _6999));
            float _7117 = 1.0f;
            if (k_6944_6945.x != (-1.0f))
            {
                float2 k_6941_xy = asfloat(cbMedium[141u].xy);
                float _7075 = _1678 - k_6941_xy.y;
                float _7076 = _1679 - k_6941_xy.x;
                float _7091 = saturate(v_mul_legacy(mad(k_6944_6945.x, sqrt(mad(_7076, _7076, _7075 * _7075)), (-0.0f) - k_6944_6945.y), k_7083_h));
                _7117 = mad(_7091 * _7091, mad(-2.0f, _7091, 3.0f), 9.9999997473787516355514526367188e-05f);
            }
            float _6981 = mad(0.5f, 1.0f - _3873, _3873);
            float _6996 = v_mul_legacy(v_mul_legacy(_6981, _1581), _6399);

            float _7010 = 0.0f;
            float _7015 = 0.0f;
            float _7025 = 0.0f;
            if (p_6376 != 0.0f)
            {
                float _6985 = v_mul_legacy(v_mul_legacy(k_6587_p.x, _3873), _6267.x);
                float _6800 = v_mul_legacy(v_mul_legacy(k_6587_p.y, _3873), _6267.y);
                float _7008 = v_mul_legacy(v_mul_legacy(k_6587_p.z, _3873), _6267.z);
                _7010 = v_mul_legacy(_6985, _6971);
                _7015 = v_mul_legacy(_6800, _6973);
                _7025 = v_mul_legacy(_7008, _6975);
            }
            float _7115 = _7010 + v_mul_legacy(rt0_352_144.x, _6996);
            float _7151 = _7015 + v_mul_legacy(rt0_352_144.y, _6996);
            float _7152 = _7025 + v_mul_legacy(rt0_352_144.z, _6996);

            float3 k_6826 = asfloat(cbMedium[136u].xyz);
            float3 k_6959 = asfloat(cbMedium[180u].yzw);
            float _7066 = v_mul_legacy(v_mul_legacy(_7036, mad(k_6826.x, _6902.x, k_6959.x)), _7041);
            float _7070 = v_mul_legacy(v_mul_legacy(_7036, mad(k_6826.y, _6902.y, k_6959.y)), _7041);
            float _7074 = v_mul_legacy(v_mul_legacy(_7036, mad(k_6826.z, _6902.z, k_6959.z)), _7041);
            float _7122 = v_mul_legacy(_7070, _7117);
            float _7127 = v_mul_legacy(_7066, _7117);
            float _7131 = v_mul_legacy(_7074, _7117);

            float _7141 = saturate((-0.25f + _3873) * 1.33333337306976318359375f);
            float _7192 = v_mul_legacy(v_mul_legacy(_2232, _6401), _7141);
            float _7199 = v_mul_legacy(v_mul_legacy(_2224, _6400), _7141);
            float _7207 = v_mul_legacy(v_mul_legacy(_2228, _6260), _7141);
            float _7245, _7254, _7263;
            if (p_7186_pos)
            {
                _7245 = min(p_7186, max(0.0f, _7192));
                _7254 = min(p_7186, max(0.0f, _7199));
                _7263 = min(p_7186, max(0.0f, _7207));
            }
            else
            {
                float _7235 = min(_7192, 0.0f);
                _7245 = (((asuint(_7192) & 2147483647u) > 2139095040u) || p_7243) ? min(_7235, p_7186) : max(_7235, min(max(_7192, 0.0f), p_7186));
                float _7246 = min(_7199, 0.0f);
                _7254 = (((asuint(_7199) & 2147483647u) > 2139095040u) || p_7243) ? min(_7246, p_7186) : max(_7246, min(max(_7199, 0.0f), p_7186));
                float _7255 = min(_7207, 0.0f);
                _7263 = (((asuint(_7207) & 2147483647u) > 2139095040u) || p_7243) ? min(_7255, p_7186) : max(_7255, min(max(_7207, 0.0f), p_7186));
            }

            // Branchless boolean factor for b_2650 (0.0f/1.0f) and uniform k_3863 (_7142 == 1.0f when !k_3863):
            // eliminates 10x v_mul_legacy with zero extra inner divergent branches.
            float _6647 = v_mul_legacy(k_6614, _6542);
            float _6652 = v_mul_legacy(k_6614, _6541);
            float _6657 = v_mul_legacy(k_6614, _6543);
            float _6663 = v_mul_legacy(p_2158_w.w, _6652);
            float _6668 = v_mul_legacy(p_2158_w.w, _6657);
            float _6672 = v_mul_legacy(p_2158_w.w, _6647);
            float s7127 = k_3863 ? v_mul_legacy(_7127, _3268) : _7127;
            float s7122 = k_3863 ? v_mul_legacy(_7122, _3268) : _7122;
            float s7131 = k_3863 ? v_mul_legacy(_7131, _3268) : _7131;
            float s7245 = k_3863 ? v_mul_legacy(_7245, _3268) : _7245;
            float s7254 = k_3863 ? v_mul_legacy(_7254, _3268) : _7254;
            float s7263 = k_3863 ? v_mul_legacy(_7263, _3268) : _7263;
            float _7177 = s7122 + _6663;
            float _7195 = s7127 + _6672;
            float _7203 = s7131 + _6668;
            float _7280 = b_2650 ? mad(1.0f, s7245, mad(mad(_7115, _6401, s7127) + _6647, _3619, v_mul_legacy(_7195, _2184))) : 0.0f;
            float _7282 = b_2650 ? mad(1.0f, s7254, mad(mad(_7151, _6400, s7122) + _6652, _3618, v_mul_legacy(_7177, _2179))) : 0.0f;
            float _7283 = b_2650 ? mad(1.0f, s7263, mad(mad(_7152, _6260, s7131) + _6657, _3617, v_mul_legacy(_7203, _2189))) : 0.0f;

            float _7271 = _1668 + _1649;
            _1609 = asuint(_7271);
            // Consume _6541..6543 and _2184/_2179/_2189 early so all 6 die before Beer-Lambert and slice writes.
            if (!(_7271 > _1249))
            {
                float _7298 = max(max(_3619 + _2184, _3618 + _2179), _3617 + _2189);
                _1611 = asuint(max(asfloat(_1610), _7298));
            }
            else
            {
                _1611 = _1610;
            }

            // Hoist the 3 reciprocals above the _7265 branch (cuts 6 fdivs -> 3 fdivs per step).
            float _7309 = max(9.9999999747524270787835121154785e-07f, _3616);
            float _7317 = max(9.9999999747524270787835121154785e-07f, _3615);
            float _7325 = max(9.9999999747524270787835121154785e-07f, _3614);
            float inv_7309 = 1.0f / _7309;
            float inv_7317 = 1.0f / _7317;
            float inv_7325 = 1.0f / _7325;

            uint _1598 = _1598_packed & 2147483647u;
            uint _1632 = _1598_packed >> 31u;
            float _7265 = asfloat(_1283);
            uint _1633;
            if ((_1649 < _7265) ? (!(_7265 < _7271)) : true)
            {
                _1617 = _1616;
                _1619 = _1618;
                _1621 = _1620;
                _1633 = _1632;
                _1637 = _1636;
                _1639 = _1638;
                _1641 = _1640;
            }
            else
            {
                // Strictly finite negative nonzero _7332 (_1649 < _7265 < _7271): exp2(a*b) is bit-exact.
                float _7332 = (_7265 - _1649) * -1.44269502162933349609375f;
                float _7348 = exp2(_7332 * _3616);
                float _7349 = exp2(_7332 * _3615);
                float _7350 = exp2(_7332 * _3614);
                float _7357 = v_mul_legacy(1.0f - _7348, _7280);
                float _7370 = v_mul_legacy(1.0f - _7349, _7282);
                float _7380 = v_mul_legacy(1.0f - _7350, _7283);
                float _7358 = asfloat(_1624);
                float _7398 = asfloat(_1627);
                float _7386 = asfloat(_1629);
                _1617 = asuint(mad(v_mul_nz(_7380, inv_7325), _7386, asfloat(_1606)));
                _1619 = asuint(mad(v_mul_nz(_7370, inv_7317), _7398, asfloat(_1604)));
                _1621 = asuint(mad(v_mul_nz(_7357, inv_7309), _7358, asfloat(_1602)));
                _1633 = 1u;
                _1637 = asuint(_7350 * _7386);
                _1639 = asuint(_7348 * _7358);
                _1641 = asuint(_7349 * _7398);
            }

            // _1668 is strictly positive finite >= 0.01f (bounded by finite max distance _1191): exp2(a*b) is exact.
            float _7416 = _1668 * -1.44269502162933349609375f;
            float _7432 = exp2(_7416 * _3616);
            float _7434 = exp2(_7416 * _3615);
            float _7433 = exp2(_7416 * _3614);
            float _7443 = v_mul_legacy(1.0f - _7432, _7280);
            float _7454 = v_mul_legacy(1.0f - _7434, _7282);
            float _7448 = v_mul_legacy(1.0f - _7433, _7283);
            float _7459 = v_mul_nz(_7443, inv_7309);
            float _7468 = v_mul_nz(_7454, inv_7317);
            float _7474 = v_mul_nz(_7448, inv_7325);
            float _7476 = asfloat(_1624);
            float _7484 = asfloat(_1627);
            float _7508 = asfloat(_1629);
            float _7478 = mad(_7459, _7476, asfloat(_1602));
            float _7486 = mad(_7468, _7484, asfloat(_1604));
            float _7510 = mad(_7474, _7508, asfloat(_1606));
            float _7483 = v_mul_legacy(_7432, _7476);
            float _7530 = v_mul_legacy(_7434, _7484);
            float _7538 = v_mul_legacy(_7433, _7508);
            _1603 = asuint(_7478);
            _1605 = asuint(_7486);
            _1607 = asuint(_7510);
            _1626 = asuint(_7483);
            _1628 = asuint(_7530);
            _1630 = asuint(_7538);

            float _7501 = max(max(_7459, _7468), _7474);
            float _7525 = max(9.9999999600419720025001879548654e-13f, _7501);
            float _7507 = _7483 * _7483;
            _1615 = asuint(mad(_7525, _1649, asfloat(_1614)));
            _1613 = asuint(_7525 + asfloat(_1612));
            _1623 = asuint(mad(_7507 * _7507, _1649 - asfloat(_1622), asfloat(_1622)));

            if (_576)
            {
                float _7850 = log2(mad(saturate(v_mul_legacy(_7271, p_7835)), _757, 1.0f));
                uint _7860 = last_slice;
                uint _7861 = uint(int((p_7852 || (_7850 == 0.0f)) ? 0.0f : (p_7825 * _7850)));
                last_slice = _7861;
                if (int(_7860) < int(_7861))
                {
                    uint _418_l = div3_small(px_packed & 65535u);
                    uint _419_l = div3_small(px_packed >> 16u);
                    uint _7865 = _7860;
                    for (;;)
                    {
                        rw_t1_384[uint3(_418_l, _419_l, _7865)] = float4(_7478, _7486, _7510, 0.0f);
                        rw_t1_352[uint3(_418_l, _419_l, _7865)] = float4(_7483, _7530, _7538, 1.0f);
                        _7865 = 1u + _7865;
                        if (_7865 == _7861)
                        {
                            break;
                        }
                    }
                }
            }

            _1599 = _1598 + 1u;
            bool _7921 = (_7271 > _1191) ? false : (b_1635 ? false : (!(int(_1599) > int(9999u))));
            if ((_1311 >= _7483) ? ((_1311 >= _7530) ? ((_1311 >= _7538) ? false : _7921) : _7921) : _7921)
            {
                // Froxel step-size fetch runs only when another march step will follow.
                float _7516 = saturate(v_mul_legacy(_7271, inv_1312));
                uint _7798;
                if (1.0f > _7516)
                {
                    float4 k_7587 = asfloat(cbMedium[154u]);
                    uint4 k_7608_u = cbMedium[155u];
                    float k_7615 = asfloat(k_7608_u.w);
                    float k_7634 = float(k_7608_u.y);
                    float k_7635 = float(k_7608_u.x);
                    float k_7636 = float(k_7608_u.z);
                    float k_7663 = (-1.0f) + k_7636;
                    uint k_7665_i = uint(int(v_min((-1.0f) + k_7634, floor(v_mul_legacy(k_7634, _501)))));
                    uint k_7667_i = uint(int(v_min((-1.0f) + k_7635, floor(v_mul_legacy(k_7635, _518)))));
                    float k_7558 = _1402 + (-1.0f);
                    float k_7680 = _1401 + (-1.0f);
                    float k_7625 = asfloat(cbMedium[156u].z);
                    float k_7759 = (-0.0f) - asfloat(cbMedium[157u].x);
                    float _7673 = v_mul_legacy(k_7587.w, log2(mad(k_7587.z, _7271, 1.0f)));
                    uint _7727 = uint(int(min(k_7663, floor(v_mul_legacy(k_7636, _7673)))));
                    // Burst 3: issue t_1120 and t_1696 back-to-back before the exp2 ALU runs.
                    float t1120_x = t_1120.SampleLevel(samp0, float3(_518, _501, _7673), 0.0f).x;
                    float t1696_x = t_1696.Load(int4(uint3(k_7667_i, k_7665_i, _7727), 0u)).x;
                    float _7701 = asfloat(_1642);
                    float _7728 = 1.0f - max(max(_7483, _7530), _7538);
                    float _7741 = v_mul_legacy(k_7625, float(int(_7727)));
                    float _7749 = (-1.0f) + exp2(v_mul_legacy(k_7587.x, _7271));
                    float _7756 = (-1.0f) + exp2(v_mul_legacy(k_7615, _7741));
                    float _7757 = mad(saturate(v_mul_legacy(k_7587.y, _7749)), mad(mad(_7516, k_7680, 1.0f), _1400, -0.100000001490116119384765625f), 0.100000001490116119384765625f);
                    float _7760 = mad(_7756, k_7759, _7271);
                    float _7768 = saturate(mad((-0.0f) - saturate(1.0f - _7701), _7516, t1120_x));
                    float _7769 = mad(0.100000001490116119384765625f, _7728, 1.0f);
                    float _7770 = mad(k_7558, _7768, 1.0f);
                    float _7778 = t1696_x - max_zero(_7760);
                    _1643 = asuint(max_zero(_7701 - _7768));
                    _7798 = asuint(v_min(v_mul_legacy(_7770, _7757), v_mul_legacy(_7769, _7778)));
                }
                else
                {
                    _1643 = _1642;
                    _7798 = _1669;
                }
                _1646 = asuint(max(0.100000001490116119384765625f, asfloat(_7798)));
                _1598_packed = _1599 | (_1633 << 31u);
                _1602 = _1603;
                _1604 = _1605;
                _1606 = _1607;
                _1610 = _1611;
                _1612 = _1613;
                _1614 = _1615;
                _1616 = _1617;
                _1618 = _1619;
                _1620 = _1621;
                _1622 = _1623;
                _1624 = _1626;
                _1627 = _1628;
                _1629 = _1630;
                _1631 = _1609;
                _1636 = _1637;
                _1638 = _1639;
                _1640 = _1641;
                _1642 = _1643;
                _1644 = _1646;
                continue;
            }
            else
            {
                _7939 = _1633;
                _9038 = true;
                break;
            }
        }

        if (_9038)
        {
            _7926 = _1603;
            _7927 = _1605;
            _7928 = _1607;
            _7929 = _1611;
            _7930 = _1613;
            _7931 = _1615;
            _7932 = _1617;
            _7933 = _1619;
            _7934 = _1621;
            _7935 = _1623;
            _7936 = _1626;
            _7937 = _1628;
            _7938 = _1630;
            _7940 = b_1635 ? 1065353216u : 0u;
            _7941 = _1637;
            _7942 = _1639;
            _7943 = _1609;
            _7944 = _1641;
            _7945 = asuint(float(_1599));
            _7946 = _1609;
            _9036 = true;
        }
        else
        {
            _7926 = 0u;
            _7927 = 0u;
            _7928 = 0u;
            _7929 = 0u;
            _7930 = 0u;
            _7931 = 0u;
            _7932 = 0u;
            _7933 = 0u;
            _7934 = 0u;
            _7935 = 0u;
            _7936 = 0u;
            _7937 = 0u;
            _7938 = 0u;
            _7939 = 0u;
            _7940 = 0u;
            _7941 = 0u;
            _7942 = 0u;
            _7943 = 0u;
            _7944 = 0u;
            _7945 = 0u;
            _7946 = 0u;
            _9036 = false;
        }
    }

    if (!_9036)
    {
        return;
    }

    if (_576)
    {
        uint _7988 = last_slice;
        if (int(68u) > int(_7988))
        {
            uint _418_p = div3_small(px_packed & 65535u);
            uint _419_p = div3_small(px_packed >> 16u);
            float _7996 = log2(mad(saturate(v_mul_legacy(_1191, p_7835)), _757, 1.0f));
            uint _8001 = uint(int((p_7852 || (_7996 == 0.0f)) ? 0.0f : (p_7825 * _7996)));
            float4 s_col = float4(asfloat(_7926), asfloat(_7927), asfloat(_7928), 0.0f);
            float3 s_tr = float3(asfloat(_7936), asfloat(_7937), asfloat(_7938));
            uint _8004 = _7988;
            for (;;)
            {
                rw_t1_384[uint3(_418_p, _419_p, _8004)] = s_col;
                rw_t1_352[uint3(_418_p, _419_p, _8004)] = float4(s_tr, (int(_8004) > int(_8001)) ? 0.0f : 1.0f);
                _8004 = 1u + _8004;
                if (68u == _8004)
                {
                    break;
                }
            }
        }
    }

    float _8060 = 1.0f - _1311;
    float _8062 = asfloat(_7936) - _1311;
    float _8064 = asfloat(_7937) - _1311;
    float _8066 = asfloat(_7938) - _1311;
    float _8068 = asfloat(_7942) - _1311;
    float _8072 = asfloat(_7944) - _1311;
    float _8074 = asfloat(_7941) - _1311;
    float _8110 = fix_inf_abs(1.0f / _8060);
    float _8116 = saturate(v_mul_legacy(_8110, _8066));
    float _8118 = v_mul_legacy(_8110, _8068);
    float _8128 = saturate(v_mul_legacy(_8110, _8062));
    float _8134 = saturate(v_mul_legacy(_8110, _8064));
    float _8136 = v_mul_legacy(_8110, _8072);
    float _8142 = v_mul_legacy(_8110, _8074);
    float _8148 = asfloat(_7943);

    float2 cbv_2576 = asfloat(cbMedium[161u].xy);

    float _8592 = asfloat(exp012.y);
    uint _8349;
    uint _8350;
    uint _8351;
    uint _8352;
    uint _8353;
    uint _8354;
    uint _8355;
    uint _8356;
    uint _8357;
    if ((0.0f < asfloat(_7940)) ? (!(rt1_56 < _8148)) : true)
    {
        _8349 = asuint(_8116);
        _8350 = asuint(_8134);
        _8351 = _7926;
        _8352 = _7927;
        _8353 = _7928;
        _8354 = _7930;
        _8355 = _7931;
        _8356 = asuint(_8128);
        _8357 = _7935;
    }
    else
    {
        float2 rt0_288_1760 = asfloat(sceneData.Load2(1760u + sceneBias));
        float2 rt0_288_1772 = asfloat(sceneData.Load2(1772u + sceneBias));
        float3 _8240 = t_608.SampleLevel(samp0, float2(mad(rt0_288_1760.x, mad(_8148, _577, 0.0f - _737), rt0_288_1772.x), mad(rt0_288_1760.y, mad(_8148, _578, 0.0f - _738), rt0_288_1772.y)), 0.0f).xyz;
        float _8276 = asfloat(exp012.z);
        float _8287 = max(0.0500000007450580596923828125f, saturate(mad(_8148, cbv_2576.x, cbv_2576.y)));
        float _8292 = v_mul_legacy(_8276, _8240.x);
        float _8297 = v_mul_legacy(_8276, _8240.y);
        float _8302 = v_mul_legacy(_8276, _8240.z);
        float _8333 = v_max(v_max(_8292, _8297), _8302);
        _8349 = 0u;
        _8350 = 0u;
        _8351 = asuint(mad(v_mul_legacy(_8292, _8128), _8287, asfloat(_7926)));
        _8352 = asuint(mad(v_mul_legacy(_8297, _8134), _8287, asfloat(_7927)));
        _8353 = asuint(mad(v_mul_legacy(_8302, _8116), _8287, asfloat(_7928)));
        _8354 = asuint(_8333 + asfloat(_7930));
        _8355 = asuint(mad(_8333, _8148, asfloat(_7931)));
        _8356 = 0u;
        _8357 = _7943;
    }

    bool _8361 = (0u == _1284) || (0u != _7939);
    float _8366 = asfloat(_8357);
    float _8432 = asfloat(_8349);
    float _8433 = asfloat(_8350);
    float _8434 = asfloat(_8356);
    if ((_823 + _823) > _402)
    {
        float _8412 = max(0.0500000007450580596923828125f, saturate(mad(_402, cbv_2576.x, cbv_2576.y)));
        _8432 = v_mul_legacy(_8412, _8432);
        _8433 = v_mul_legacy(_8412, _8433);
        _8434 = v_mul_legacy(_8412, _8434);
    }

    float _8454 = asfloat(_8354);
    bool _8456 = 0.0f < _8454;
    float _8479 = _8456 ? v_mul_legacy(asfloat(_8355), 1.0f / _8454) : asfloat(_8355);
    float _8593 = (_8456 || (0.0f > _8454)) ? _8479 : ((_8366 > _1285) ? v_min(_8366, _402) : _402);

    float4 _8531 = asfloat(cbCam[26u]);
    float4 _8547 = asfloat(cbCam[27u]);
    float4 _8563 = asfloat(cbCam[28u]);
    float4 _8580 = asfloat(cbCam[29u]);
    float _8597 = _737 + mad(_8593, _577, 0.0f - _737);
    float _8598 = _738 + mad(_8593, _578, 0.0f - _738);
    float _8599 = _739 + mad(_8593, _579, 0.0f - _739);
    float _8680 = _8580.w + mad(_8563.w, _8599, mad(_8547.w, _8598, v_mul_legacy(_8531.w, _8597)));
    float _8701 = _8580.y + mad(_8563.y, _8599, mad(_8547.y, _8598, v_mul_legacy(_8531.y, _8597)));
    float _8707 = _8580.x + mad(_8563.x, _8599, mad(_8547.x, _8598, v_mul_legacy(_8531.x, _8597)));
    float _8702 = 1.0f / _8680;
    float _8725 = max(0.0500000007450580596923828125f, saturate(mad(asfloat(_1283), cbv_2576.x, cbv_2576.y)));
    float _8718 = 1.0f / max(1.0f, asfloat(_7945));

    float _8618 = v_mul_legacy(_8592, asfloat(_8351));
    float _8623 = v_mul_legacy(_8592, asfloat(_8352));
    float _8735 = v_mul_legacy(_8592, asfloat(_8353));
    float _8708 = asfloat(_8361 ? _7934 : _8351);
    float _8726 = asfloat(_8361 ? _7933 : _8352);
    float _8713 = asfloat(_8361 ? _7932 : _8353);
    float _8745 = _8361 ? saturate(_8118) : asfloat(_8356);
    float _8751 = _8361 ? saturate(_8142) : asfloat(_8349);
    float _8756 = _8361 ? saturate(_8136) : asfloat(_8350);

    uint2 px = uint2(px_packed & 65535u, px_packed >> 16u);
    float4 rmw0 = rw_t1_576[px];
    float4 _8844 = rw_t1_416[px];

    rw_t1_512[px] = float4(_8618, _8623, _8735, 0.0f);
    rw_t1_448[px] = float4(v_mul_legacy(_8592, _8708), v_mul_legacy(_8592, _8726), v_mul_legacy(_8592, _8713), 0.0f);
    rw_t1_320[px] = float4(_8434, _8433, _8432, 0.0f);
    rw_t1_288[px] = float4(v_mul_legacy(_8725, _8745), v_mul_legacy(_8725, _8756), v_mul_legacy(_8725, _8751), 0.0f);
    rw_t1_480[px] = float4(mad(0.5f, v_mul_legacy(_8707, _8702), 0.5f - _518), mad(-0.5f, v_mul_legacy(_8701, _8702), 0.5f - _501), _8479, v_mul_legacy(_8454, _8718));

    rw_t1_576[px] = float4(max(9.9999999747524270787835121154785e-07f, asfloat(_7929)), rmw0.yzw);
    float tr_max = max(max(_8434, _8433), _8432);
    rw_t1_416[px] = float4(mad(_8844.x, tr_max, mad(0.07209999859333038330078125f, _8735, mad(0.2125000059604644775390625f, _8618, v_mul_lit(_8623, 0.7153999805450439453125f)))), _8844.yzw);

    rw_t1_544[px] = 0.0f.xxxx;
}

[numthreads(8, 4, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    comp_main();
}
