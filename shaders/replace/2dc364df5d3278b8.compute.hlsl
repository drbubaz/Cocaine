// 2dc364df5d3278b8, compute: Screen-Space Radiance Probe GI sampling (reservoir resampling,
// L2 SH irradiance with bent-normal cone clamping, distant sky fallback, and octahedral specular probes).
// #1 compute shader in Sprint 6 (0.278 ms avg / 0.482 ms max, 18/24 windows).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (8 dwords): ud[1].x = tab0, ud[1].y = tab1, ud[1].z = USER_GROUP_BASE (Other(260),
//   with its top bit set where a host group runs two console groups, see "Group shape")
// - ud[1].w packs view biases. The .cbvs, .srvs, .tsrvs and .tuavs files declare promoted views.
// - s0, s1, space0: immediate static samplers
// - u0.., space2: RWTexture2D<float4> outputs as descriptor-table UAVs (.tuavs)
//
// Optimizations vs translated DXIL (3,021 IR insts, 103 raw loads, 151 selects, 126 branches):
// - Native [WaveSize(32)] [numthreads(8, 8, 1)]: two 8x4 waves per host group (see "Group shape").
// - Collapses 3x duplicated probe-grid reservoir loops (~900 IR insts) into a single unified 6-pass loop
//   with shared depth reciprocals and grid bounds derived at the cell lookup.
// - Collapses 3x duplicated 27-FMad L2 SH evaluators (~600 IR insts) into a single unified [loop] evaluator.
// - Collapses 2x duplicated octahedral specular probe atlas samplers into one [loop] sharing the probe
//   tangent basis, tile coordinates, and atlas metadata.
// - Coalesces tab1 descriptor table loads and buffer loads (giBuf, cbMain, probeBuf).
// - Unifies depth==0 and tile-skip early-clear paths and simplifies heightfield tint + RGB9E5 packing.
//
// Keep NDC and the G-buffer normal. Reload just the nine ray coefficients
// after the metadata store. Defer translation, environment and specular AO until use.
// The layer loop loads one record per iteration. Fallback neighbors are computed on demand.
// Decode SH in coefficient order, with the last two loads close to their first use.
//
// NaN/Inf guards (one non-finite texel here is spread over the screen by the temporal GI and bloom):
// - normalize() of the averaged bent normal and of the cone direction is guarded (fallback 0 / N);
//   bentVec / aoFinal divides by max(aoFinal, 1e-6).
// - x^e = exp2(e * log2(x)) with x == 0 is 0 (1 when e == 0) instead of exp2(-Inf * 0) = NaN
//   (AO cone exponent, sky height term, specular AO).
// - The octahedral radius is sqrt(saturate(1 - |lz|)).
// - Every radiance store is finite and in [0, 65504] (a non-finite texel is written as 0).
//
// Group shape. The console group is 8x4 (one wave). Ada (SM 8.9) keeps at most 24 resident thread groups
// per SM, so one-wave groups cap the SM at 24 of its 48 warps whatever the register count, and this pass sat
// at that cap for its whole length with the issue stage 72% busy (GPU trace, native 4K). Each host group here
// is two waves: console groups 2g and 2g + 1, the left and right 8x4 of one strip of the same tile. The host
// halves the group count it writes for the indirect dispatch and sets the top bit of the group base (`PAIRED`
// in crates/larp-gpu/src/shader_replace.rs). Without that bit a host group is one console group, and its
// second wave leaves at once. No group-shared memory, derivatives or quad operations; the one wave read of a
// value that differs between groups is the tile word, the same for both halves. Each pixel is computed by one
// thread exactly as before.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

cbuffer CbMain : register(b128, space1)
{
    uint4 cbMain_d[32];
};

cbuffer CbTile : register(b129, space1)
{
    uint4 cbTile_d[181];
};

cbuffer CbCam : register(b130, space1)
{
    uint4 cbCam_d[13];
};

ByteAddressBuffer camBuf : register(t128, space1);
ByteAddressBuffer giBuf  : register(t129, space1);
ByteAddressBuffer envBuf : register(t130, space1);
ByteAddressBuffer expBuf : register(t131, space1);

ByteAddressBuffer probeBuf         : register(t0,  space2);
ByteAddressBuffer shBuf            : register(t1,  space2);
Buffer<float4>    tileListBuf      : register(t2,  space2);
Texture2D<float4> depthTex         : register(t3,  space2);
Texture2D<float4> tileMaskTex      : register(t4,  space2);
Texture2D<float4> altDepthTex      : register(t5,  space2);
Texture2D<float4> gbufNormRoughTex : register(t6,  space2);
Texture2D<float4> gbufMatTex       : register(t7,  space2);
Buffer<float4>    noiseBuf         : register(t8,  space2);
Texture2D<float4> hfTexA           : register(t9,  space2);
Texture2D<float4> hfTexB           : register(t10, space2);
Texture2D<float4> bentNormTex      : register(t11, space2);
Texture2D<float4> skyMapTex        : register(t12, space2);
Buffer<float4>    probeAgeBuf      : register(t13, space2);
Texture2D<float4> giFlagsTex       : register(t14, space2);
Texture2D<float4> probeAtlasTex    : register(t15, space2);
Texture2D<float4> gbufSpecNormTex  : register(t16, space2);
Buffer<float4>    probeColorBuf    : register(t17, space2);

// Output textures: descriptor-table UAVs (`.tuavs`, space2), one per tab1 entry the
// program stores to (uavTab1_<byte offset of the entry>). The host binds the view the
// title's table names there, or a null UAV of the dimension when it holds none.
RWTexture2D<float4> uavTab1_352 : register(u0, space2);
RWTexture2D<float4> uavTab1_384 : register(u1, space2);
RWTexture2D<float4> uavTab1_416 : register(u2, space2);
RWTexture2D<float4> uavTab1_448 : register(u3, space2);
RWTexture2D<float4> uavTab1_480 : register(u4, space2);
RWTexture2D<float4> uavTab1_512 : register(u5, space2);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

static const uint RAW_MAX_OFFSET = 2147483584u;
static const uint BUF_MAX_INDEX  = 134217727u;

static const float INV_PI = 0.318309873f;

// Top bit of the group base: the host halved the group count.
static const uint PAIRED_SHIFT = 31u;

// The console group that wave `part` (0 or 1) of host group `gx` runs.
uint console_group(uint gx, uint part)
{
    const uint base = ud[1].z;
    return ((gx + (base & 0x7fffffffu)) << (base >> PAIRED_SHIFT)) + part;
}

uint srv_bias(uint shifts, uint idx)
{
    return ((shifts >> (idx << 1u)) & 3u) << 2u;
}

uint tsrv_bias(uint shifts, uint idx)
{
    return ((shifts >> (30u - (idx << 1u))) & 3u) << 2u;
}

float3 decode_oct24(float3 rgb)
{
    uint3 n8 = uint3(255.0f * rgb);
    uint n24 = n8.x | (n8.y << 8u) | (n8.z << 16u);
    float2 e = float2(n24 & 4095u, (n24 >> 12u) & 4095u) - 2047.5f;
    float nz = 2047.5f - abs(e.x) - abs(e.y);
    float t  = max(-nz, 0.0f);
    float2 xy = e + select(e >= 0.0f, -t, t);
    return normalize(float3(xy, nz));
}

float3 decode_norm8x3(uint w)
{
    float3 n = float3(unpack_u8u32(w).xyz) - 127.5f;
    return normalize(n);
}

float3 reconstruct_ray(float2 ndc, float2 cam16, float4 cam24, float3 cam40)
{
    return float3(
        mad(cam16.x, ndc.x, mad(cam16.y, ndc.y, cam24.x)),
        mad(cam24.y, ndc.x, mad(cam24.z, ndc.y, cam24.w)),
        mad(cam40.x, ndc.x, mad(cam40.y, ndc.y, cam40.z)));
}

// Input already clamped by finite_radiance to the RGB9E5 range.
uint pack_rgb9e5(float3 c)
{
    float maxC = max(1.52587891e-05f, max(c.x, max(c.y, c.z)));
    uint e = (asuint(maxC) + 125845504u) & 2139095040u;
    float bias = asfloat(e);
    uint r = asuint(bias + c.x) & 511u;
    uint g = asuint(bias + c.y);
    uint b = asuint(bias + c.z);
    return ((e << 4u) + 268435456u) | (b << 18u) | (g << 9u) | r;
}

float hash24_to_unit(uint seed)
{
    uint h = seed & 16777215u;
    h = mad(h, 12616645u, 1013904223u);
    h ^= (h >> 12u);
    h = mad(h & 16777215u, 12616645u, 1289706101u);
    h ^= (h >> 12u);
    h = mad(h & 16777215u, 12616645u, 1640531513u);
    h = (h & 16777215u) ^ (h >> 12u);
    return (float)h * 5.96046448e-08f;
}

// Factor (1 - coneCos) out of all 9 SH basis functions: 1 - c^2 = (1-c)(1+c), 1 - c^3 = (1-c)(1+c+c^2),
// so L1 uses shDir directly (0 extra b1/b2/b3 registers), L0 uses w0 = sqrt(3)/2 * (1+c)/(1+c+c^2)
// (denom >= 0.75 always), L2 uses w2 = w0 * (sqrt(15)/4) * (1 + 3*c^2), and k1 scales at the end
// once all 14 raw loaded words are dead.
float3 eval_probe_sh(uint shBase, int probeIdx, float3 shDir, float coneCos)
{
    // 38347920 * 56 + 12 + 48 = 2147483580 <= RAW_MAX_OFFSET (2147483584) for any bias in {0,4,8,12}.
    uint baseOff = min(asuint(probeIdx), 38347920u) * 56u + shBase;
    uint4 u0 = shBuf.Load4(baseOff);
    uint4 u1 = shBuf.Load4(baseOff + 16u);
    uint4 u2 = shBuf.Load4(baseOff + 32u);
    uint2 u3 = shBuf.Load2(baseOff + 48u);

    // Overlaps the shBuf round-trip; denom = 1 + c + c^2 >= 0.75 for all c in [-1, 1].
    float w0 = (0.866025404f * (1.0f + coneCos)) / mad(coneCos, coneCos + 1.0f, 1.0f);

    float3 acc;
    acc.x = f16tof32(u0.x) * w0;
    acc.y = f16tof32(u0.x >> 16u) * w0;
    acc.z = f16tof32(u0.y) * w0;
    acc.x = mad(f16tof32(u0.y >> 16u), shDir.x, acc.x);
    acc.x = mad(f16tof32(u0.z),        shDir.y, acc.x);
    acc.y = mad(f16tof32(u0.z >> 16u), shDir.y, acc.y);
    acc.z = mad(f16tof32(u0.w),        shDir.y, acc.z);
    acc.y = mad(f16tof32(u0.w >> 16u), shDir.x, acc.y);

    acc.x = mad(f16tof32(u1.x),        shDir.z, acc.x);
    acc.y = mad(f16tof32(u1.x >> 16u), shDir.z, acc.y);
    acc.z = mad(f16tof32(u1.y),        shDir.z, acc.z);
    acc.z = mad(f16tof32(u1.y >> 16u), shDir.x, acc.z);

    float w2 = w0 * mad(2.90473751f * coneCos, coneCos, 0.968245837f);
    float b4 = (shDir.x * shDir.z) * w2;
    acc.x = mad(f16tof32(u1.z),        b4, acc.x);
    acc.y = mad(f16tof32(u1.z >> 16u), b4, acc.y);
    acc.z = mad(f16tof32(u1.w),        b4, acc.z);
    float b7 = (0.5f * (shDir.x * shDir.x - shDir.y * shDir.y)) * w2;
    acc.x = mad(f16tof32(u1.w >> 16u), b7, acc.x);

    float b5 = (shDir.y * shDir.z) * w2;
    acc.x = mad(f16tof32(u2.x),        b5, acc.x);
    acc.y = mad(f16tof32(u2.x >> 16u), b5, acc.y);
    acc.z = mad(f16tof32(u2.y),        b5, acc.z);
    acc.y = mad(f16tof32(u2.y >> 16u), b7, acc.y);
    float b6 = (shDir.x * shDir.y) * w2;
    acc.x = mad(f16tof32(u2.z),        b6, acc.x);
    acc.y = mad(f16tof32(u2.z >> 16u), b6, acc.y);
    acc.z = mad(f16tof32(u2.w),        b6, acc.z);
    acc.z = mad(f16tof32(u2.w >> 16u), b7, acc.z);

    float b8 = mad(shDir.z * shDir.z, 0.866025448f, -0.288675159f) * w2;
    acc.x = mad(f16tof32(u3.x),        b8, acc.x);
    acc.y = mad(f16tof32(u3.x >> 16u), b8, acc.y);
    acc.z = mad(f16tof32(u3.y),        b8, acc.z);
    float k1 = 1.02332675f * mad(-(coneCos * coneCos), coneCos, 1.0f);
    return max(0.0f, acc) * k1;
}

// x^e for x in [0, 1]: exp2(e * log2(x)) as before when x > 0; at x == 0 the limit (1 when e == 0,
// else 0) instead of exp2(-Inf * 0) = NaN.
float pow01(float x, float e)
{
    return (x > 0.0f) ? exp2(e * log2(x)) : ((e == 0.0f) ? 1.0f : 0.0f);
}

// normalize(v) (same v * rsqrt(dot(v, v)) lowering) when v is not (near) zero, else the fallback.
float3 safe_normalize(float3 v, float3 fallback)
{
    float len2 = dot(v, v);
    return (len2 > 1e-12f) ? v * rsqrt(len2) : fallback;
}

// Radiance for an HDR target: a texel with any non-finite channel is written as 0, finite values are
// clamped to the destination range (65408 for RGB9E5, 65504 for half).
float3 finite_radiance(float3 c, float limit = 65504.0f)
{
    bool ok = all(isfinite(c));
    return select(ok, min(max(c, 0.0f), limit), float3(0.0f, 0.0f, 0.0f));
}

struct CamBasis
{
    float4 cam8, cam24;
    float3 cam40;
    float4 cam68;
};

CamBasis load_cam(uint camBias)
{
    CamBasis c;
    c.cam8  = asfloat(camBuf.Load4(camBias + 8u));
    c.cam24 = asfloat(camBuf.Load4(camBias + 24u));
    c.cam40 = asfloat(camBuf.Load3(camBias + 40u));
    c.cam68 = asfloat(camBuf.Load4(camBias + 68u));
    return c;
}

[WaveSize(32)]
[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
    const uint part = gidx >> 5u;
    if (part > (ud[1].z >> PAIRED_SHIFT))
    {
        return;
    }
    const uint groupId = console_group(gid.x, part);

    // 1. Load main CBV and resolve tile-dispatched pixel coordinate.
    uint4 cbMain496 = cbMain_d[31];
    const int   maxLayers        = asint(cbMain496.y);
    const uint  checkerboardMode = cbMain496.z;

    uint shiftAmt = select(checkerboardMode != 0u, 2u, 3u);
    uint maskAmt  = select(checkerboardMode != 0u, 2u, 6u);
    uint tileWord = WaveReadLaneFirst(asuint(tileListBuf[min(groupId >> shiftAmt, BUF_MAX_INDEX)].x));

    uint localX = ((groupId << 3u) & 8u) + gtid.x;
    uint localY = ((groupId & maskAmt) << 1u) + (gtid.y & 3u);
    uint localY2 = select(checkerboardMode != 0u, ((tileWord + localX) & 1u) + (localY << 1u), localY);
    uint pixX   = (tileWord & 65535u) + localX;
    uint pixY   = (tileWord >> 16u) + localY2;
    const uint2 pix = uint2(pixX, pixY);

    float4 screenParams = asfloat(cbMain_d[1]);
    if (((float)pixX > screenParams.x - 1.0f) | ((float)pixY > screenParams.y - 1.0f))
    {
        return;
    }

    uint2 cbMain32zw = cbMain_d[2].zw; // +32 .zw
    const uint frameIndex = cbMain32zw.x;
    const bool packDiffuse = cbMain32zw.y != 0u;

    // 2. Depth == 0 or optional 16x16 tile skip mask -> unified early clear. The mask texel (one per
    //    16x16 tile, so one line per wave) is fetched with depth rather than after it.
    float depth = depthTex.Load(int3(pix, 0)).x;

    uint tileSkip = 0u;
    uint2 tileEnable = cbTile_d[157].zw; // +2512 .zw
    [branch]
    if ((tileEnable.x != 0u) & (tileEnable.y != 0u))
    {
        tileSkip = asuint(tileMaskTex.Load(int3(pix >> 4u, 0)).x);
    }

    if ((depth == 0.0f) | (tileSkip != 0u))
    {
        if (packDiffuse)
        {
            RWTexture2D<float4> outDiffP = uavTab1_480;
            outDiffP[pix] = 0.0f;
        }
        else
        {
            RWTexture2D<float4> outDiffU = uavTab1_448;
            outDiffU[pix] = 0.0f;
        }
        return;
    }

    // 3. Camera basis, linearized surface plane and jittered probe coordinates.
    const float2 uv = saturate((float2(pix) + 0.5f) * screenParams.zw);

    // Issue independent pixel/noise/grid fetches before camBuf and depth loads.
    float4 normRough = gbufNormRoughTex.Load(int3(pix, 0));
    uint noiseIdx    = (pixX & 127u) | ((pixY << 7u) & 16256u) | ((frameIndex << 14u) & 114688u);
    uint3 noise      = unpack_u8u32(asuint(noiseBuf[noiseIdx].x)).xyz;
    uint3 gridMeta   = giBuf.Load3(srv_bias(ud[1].w, 1u) + 1796u); // gridW, gridH, cellSize

    const uint camBias = srv_bias(ud[1].w, 0u);
    const CamBasis cam = load_cam(camBias);

    float2 fullPixF = cam.cam68.xy * uv;
    uint2  fullPix  = uint2(fullPixF);
    bool isFoliage  = ((asuint(gbufMatTex.Load(int3(fullPix, 0)).y) >> 3u) & 1u) != 0u;

    bool useAltDepth = (cbMain_d[20].y & 1u) != 0u;
    float fullDepth = useAltDepth
        ? abs(altDepthTex.Load(int3(fullPix, 0)).x)
        : depthTex.Load(int3(fullPix, 0)).x;

    float depthScale = cam.cam8.x;
    float depthBias  = cam.cam8.y + 1.0f;
    float depthDen   = depthBias - fullDepth;
    float linearZ    = depthScale / depthDen;
    float invLinearZ = depthDen * (1.0f / depthScale);

    float3 N = decode_oct24(normRough.xyz);

    // Linearize dot(reconstruct_ray(ndc(px, py)) * z, N) * invLinearZ scaled by sqrt(500000)
    // so both spatial and plane exp2 terms merge into one exp2(-mad(pPlaneD, pPlaneD, dot(dGrid, dGrid))).
    float2 invFullSize = cam.cam68.zw;
    float2 fullNdc = float2(
        mad(invFullSize.x + invFullSize.x, (float)fullPix.x + 0.5f, -1.0f),
        mad(-(invFullSize.y + invFullSize.y), (float)fullPix.y + 0.5f, 1.0f));
    float rayNx      = dot(float3(cam.cam8.z,  cam.cam24.y, cam.cam40.x), N);
    float rayNy      = dot(float3(cam.cam8.w,  cam.cam24.z, cam.cam40.y), N);
    float rayN0      = dot(float3(cam.cam24.x, cam.cam24.w, cam.cam40.z), N);
    float negRayN    = -707.106781f * mad(rayNx, fullNdc.x, mad(rayNy, fullNdc.y, rayN0));
    float planeScale = 707.106781f * invLinearZ;
    float kX = (rayNx * (invFullSize.x + invFullSize.x)) * planeScale;
    float kY = (rayNy * -(invFullSize.y + invFullSize.y)) * planeScale;
    float k0 = mad(rayNx, invFullSize.x - 1.0f, mad(rayNy, 1.0f - invFullSize.y, rayN0)) * planeScale;

    // Byte centers are exact binary fractions: (2*n - 255)/256 and (2*n + 1)/512.
    float2 bnXY = mad(float2(noise.xy), 0.0078125f, -0.99609375f);
    uint   bnZBits = asuint(mad((float)noise.z, 0.00390625f, 0.001953125f));

    // Jittered probe-grid coordinate with surface-plane attenuation.
    // Sink WaveReadLaneFirst past gbufMatTex/fullDepth so the nounwind wave op does not block fetches.
    const float cellSizeF = (float)WaveReadLaneFirst(gridMeta.z);
    float  jitterScale = asfloat(cbMain_d[6].z); // +96 .z
    float2 jitterDir   = bnXY * jitterScale;
    uint2  jitPix      = uint2(mad(cellSizeF, jitterDir, fullPixF));
    float  jitDepth    = useAltDepth
        ? abs(altDepthTex.Load(int3(jitPix, 0)).x)
        : depthTex.Load(int3(jitPix, 0)).x;
    float  jitZ        = depthScale / (depthBias - jitDepth);
    float  relPlaneD   = mad(mad(kX, (float)jitPix.x, mad(kY, (float)jitPix.y, k0)), jitZ, negRayN);
    float  jitAtten    = mad(exp2(-0.02f * (relPlaneD * relPlaneD)), 0.75f, 0.25f);
    float  invCellSize = 1.0f / cellSizeF;
    float2 gridPos     = mad(jitAtten, jitterDir, fullPixF * invCellSize);

    // 4. Unified 6-pass probe-grid reservoir sampling (2x2 footprint + 2 fallback neighbors).

    // Hash input is 24 bits. Noise is (2*z+1)/512 with z a byte, so the low 15 mantissa bits are
    // zero. Preserve bytes 1 and 2, pack flags (bits 0..1) and 6-bit gidx (bits 2..7) below them
    // and roughness above so localX/localY/tileWord die before the probe loop.
    const uint flags = uint(isFoliage) | (uint(packDiffuse) << 1u) | (gidx << 2u);
    const uint tail = pack_u8(uint4(flags, bnZBits >> 8u, bnZBits >> 16u, (uint)(255.0f * normRough.w)));

    int4   topIdx    = int4(-1, -1, -1, -1);
    float4 topWeight = 0.0f;
    int    bestFallbackIdx = -1;
    float  bestFallbackNum = 0.0f;
    float  bestFallbackDen = 1.0f;
    int    risIdx          = -1;
    float  risWeightSum    = 0.0f;

    if (maxLayers > 0)
    {
        // probeBase is in {0,4,8,12}, so clamping the byte offset to RAW_MAX_OFFSET - 12 avoids
        // carrying a separate probeLimit register across the inner loop.
        const uint  gridW       = WaveReadLaneFirst(gridMeta.x);
        const uint  gridH       = WaveReadLaneFirst(gridMeta.y);
        const uint  probeBase   = tsrv_bias(ud[1].w, 0u);
        const float invSafeZ    = select(linearZ > 9.99999975e-06f, invLinearZ, 100000.0f);
        const float negInvSafeZ = -1.33333337f * invSafeZ;
        const int   layerCap    = min(maxLayers, 4096);

        // Dispatch-uniform unscaled grid arithmetic shared by all cells and layers. Keeping
        // negGridBias unscaled lets gridPos be rebuilt outside the inner layer loop with zero
        // rounding flips, dropping 2 VGPRs from the inner loop live set.
        const uint   layerStride = gridW * gridH;
        const float2 invCell     = float2(
            asfloat(WaveReadLaneFirst(asuint((float)gridW * invFullSize.x))),
            asfloat(WaveReadLaneFirst(asuint((float)gridH * invFullSize.y))));
        const float2 negGridBias = mad(invCell, 0.5f, -gridPos);
        // exp2(log2(u) / w) > minW iff log2(u) > w * minLogW (for w > 0, u > 0).
        // Initialize minLogW = -126 so empty slots match GPU FTZ exp2 underflow to 0.
        float minLogW = -126.0f;
        [loop]
        for (uint pass = 0u; ; ++pass)
        {
            float2 gPos = mad(invCell, 0.5f, -negGridBias);
            int2 cell;
            [branch]
            if (pass < 4u)
            {
                cell = int2(gPos - 0.5f) + int2(pass >> 1u, pass & 1u);
            }
            else
            {
                // Each fallback steps along a single axis. Preserve the half-cell tie.
                float coord = select(pass == 4u, gPos.x, gPos.y);
                float diff = (0.5f - coord) + floor(coord);
                int stepDir = select(diff < 0.0f, -1, select(diff > 0.0f, 1, 0));
                cell = int2(gPos) + (pass == 4u ? int2(stepDir, 0) : int2(0, stepDir));
            }

            uint2 bounded = uint2(clamp(cell, 0, int2(gridW, gridH) - 1));
            uint probeIdx = mad(bounded.y, gridW, bounded.x);
            [loop]
            for (int remaining = layerCap; ; probeIdx += layerStride)
            {
                uint3 pRaw = probeBuf.Load3(min(probeIdx * 12u, RAW_MAX_OFFSET - 12u) + probeBase);
                float pZ = asfloat(pRaw.y);
                if (pZ < 0.0f)
                {
                    break;
                }

                uint pWord0 = pRaw.x;
                // Arithmetic shift gives -1 for continuation, 0 for the last record.
                remaining = (remaining - 1) & (asint(pWord0) >> 31);
                // Consume pWord0 and pZ first so both die before rawN unpack, and issue exp2(totE)
                // ahead of rawN/rsqrt so MUFU.EX2 overlaps normal decoding.
                float2 pXYF    = float2(pWord0 & 8191u, (pWord0 >> 13u) & 8191u);
                float2 dGrid   = mad(invCell, pXYF, negGridBias);
                float  pPlaneD = mad(mad(kX, pXYF.x, mad(kY, pXYF.y, k0)), pZ, negRayN);
                float  absDz   = abs(pZ - linearZ);
                float  totE    = mad(-2.88539004f, dot(dGrid, dGrid), -(pPlaneD * pPlaneD));
                float  wDepth  = saturate(mad(negInvSafeZ, absDz, 1.0f));
                float  wExpD   = exp2(totE) * wDepth;

                // rawN scaled by 127.5 cancels cleanly in dot(rawN, N) * rsqrt(dot(rawN, rawN)).
                float3 rawN   = float3(unpack_u8u32(pRaw.z).xyz) - 127.5f;
                float  ndot   = max(0.0f, dot(rawN, N)) * rsqrt(dot(rawN, rawN));
                float  fbNum  = max(0.5f, ndot);
                float  fbDen  = absDz + 1.0f;
                if (fbNum * bestFallbackDen > bestFallbackNum * fbDen)
                {
                    bestFallbackNum = fbNum;
                    bestFallbackDen = fbDen;
                    bestFallbackIdx = (int)probeIdx;
                }

                float w = (ndot * ndot) * wExpD;
                if (w > 0.0f)
                {
                    risWeightSum += w;
                    float u = hash24_to_unit(probeIdx + (tail & 0x00ffff00u));
                    if (or(risIdx == -1, u * risWeightSum < w))
                    {
                        risIdx = (int)probeIdx;
                    }

                    // Only choose a slot when log2(u) > w * minLogW (exact match for key > minW).
                    if (and(u > 0.0f, log2(u) > w * minLogW))
                    {
                        float minXY = min(topWeight.x, topWeight.y);
                        float minW  = min(minXY, min(topWeight.z, topWeight.w));
                        bool xy = minXY == minW;
                        bool x  = topWeight.x == minW;
                        bool z  = topWeight.z == minW;
                        bool4 replaceSlot = bool4(x, and(xy, !x), and(!xy, z), !or(xy, z));
                        topIdx    = select(replaceSlot, (int)probeIdx, topIdx);
                        topWeight = select(replaceSlot, w,             topWeight);
                        float newMinW = min(min(topWeight.x, topWeight.y), min(topWeight.z, topWeight.w));
                        minLogW = select(topWeight.w > 0.0f, log2(max(newMinW, 1.17549435e-38f)), -126.0f);
                    }
                }

                if (remaining == 0)
                {
                    break;
                }
            }

            // Finish the four primary cells. Test at the latch so a hit does
            // not start another pass just to exit through the fallback path.
            if (pass >= select(risWeightSum != 0.0f, 3u, 5u))
            {
                break;
            }
        }
    }

    uint2 pixBN;
    {
        uint gidxBN    = (tail >> 2u) & 63u;
        uint groupIdBN = console_group(gid.x, gidxBN >> 5u);
        uint cbModeBN  = cbMain_d[31].z;
        uint shiftBN   = select(cbModeBN != 0u, 2u, 3u);
        uint maskBN    = select(cbModeBN != 0u, 2u, 6u);
        uint tileWBN   = WaveReadLaneFirst(asuint(tileListBuf[min(groupIdBN >> shiftBN, BUF_MAX_INDEX)].x));
        uint lxBN      = ((groupIdBN << 3u) & 8u) + (gidxBN & 7u);
        uint lyBN      = ((groupIdBN & maskBN) << 1u) + ((gidxBN >> 3u) & 3u);
        uint ly2BN     = select(cbModeBN != 0u, ((tileWBN + lxBN) & 1u) + (lyBN << 1u), lyBN);
        pixBN          = uint2((tileWBN & 65535u) + lxBN, (tileWBN >> 16u) + ly2BN);
    }
    const bool noProbeFound  = (risWeightSum == 0.0f);
    const int  selectedProbe = select(risIdx != -1, risIdx, bestFallbackIdx);
    const uint probeMetaIdx  = min(asuint(selectedProbe), BUF_MAX_INDEX);
    const uint ageByte       = asuint(probeAgeBuf[probeMetaIdx].y);

    // 5. 5-tap bent-normal cross filter and cone-clamped L2 SH basis. Issue all five loads
    //    back-to-back, then decode and accumulate one tap at a time to lower BB register peak.
    float3 bnRawR = bentNormTex.Load(int3(pixBN, 0), int2(1, 0)).xyz;
    float3 bnRawL = bentNormTex.Load(int3(pixBN, 0), int2(-1, 0)).xyz;
    float3 bnRawD = bentNormTex.Load(int3(pixBN, 0), int2(0, 1)).xyz;
    float3 bnRawU = bentNormTex.Load(int3(pixBN, 0), int2(0, -1)).xyz;
    float3 bnRawC = bentNormTex.Load(int3(pixBN, 0)).xyz;

    float3 bnC      = mad(bnRawC, 2.0f, -1.0f);
    float3 bnSum    = bnC;
    float  bnLenSum = sqrt(dot(bnC, bnC));
    float  bnW      = 1.0f;

    float3 bnR = mad(bnRawR, 2.0f, -1.0f);
    float  wR  = select(dot(bnR, N) > 0.0f, 0.800000012f, 0.0f);
    bnSum    = mad(bnR, wR, bnSum);
    bnLenSum = mad(sqrt(dot(bnR, bnR)), wR, bnLenSum);
    bnW     += wR;

    float3 bnL = mad(bnRawL, 2.0f, -1.0f);
    float  wL  = select(dot(bnL, N) > 0.0f, 0.800000012f, 0.0f);
    bnSum    = mad(bnL, wL, bnSum);
    bnLenSum = mad(sqrt(dot(bnL, bnL)), wL, bnLenSum);
    bnW     += wL;

    float3 bnD = mad(bnRawD, 2.0f, -1.0f);
    float  wD  = select(dot(bnD, N) > 0.0f, 0.800000012f, 0.0f);
    bnSum    = mad(bnD, wD, bnSum);
    bnLenSum = mad(sqrt(dot(bnD, bnD)), wD, bnLenSum);
    bnW     += wD;

    float3 bnU = mad(bnRawU, 2.0f, -1.0f);
    float  wU  = select(dot(bnU, N) > 0.0f, 0.800000012f, 0.0f);
    bnSum    = mad(bnU, wU, bnSum);
    bnLenSum = mad(sqrt(dot(bnU, bnU)), wU, bnLenSum);
    bnW     += wU;

    float  bnLenAvg = bnLenSum / bnW;
    float  bnLen2   = dot(bnSum, bnSum);
    float  bnThresh = 1e-12f * (bnW * bnW);
    bool   bnValid  = bnLen2 > bnThresh;
    float3 bentDir  = bnValid ? (bnSum * rsqrt(bnLen2)) : float3(0.0f, 0.0f, 0.0f);
    float  bentLen  = bnValid ? bnLenAvg : 0.0f;

    float3 shDir   = N;
    float  aoFinal = bentLen;
    float  coneCos = -1.0f;
    if (bentLen < 1.0f)
    {
        float2 cbMain224 = asfloat(cbMain_d[14].xy);
        float  camScale  = asfloat(cbCam_d[5].y); // +80 .y
        float  camHeight = asfloat(camBuf.Load(srv_bias(ud[1].w, 0u) + 72u));
        float  distT     = saturate((0.0500000007f * camScale * camHeight) * (1.0f / linearZ));
        float  pExp      = lerp(cbMain224.x, ((tail & 1u) != 0u) ? cbMain224.y : asfloat(cbMain_d[31].w), distT);
        aoFinal          = pow01(bentLen, pExp);

        float aoWeight = asfloat(cbMain_d[13].w); // +208 .w
        float aoBlend  = mad(aoWeight, aoFinal - 1.0f, 1.0f);
        coneCos        = saturate(1.0f - aoBlend);
        if (aoBlend > 0.0f)
        {
            float3 bentUnit = bentDir * (bentLen / max(aoFinal, 1e-6f));
            shDir = safe_normalize(lerp(bentUnit, N, aoBlend), N);
        }
    }

    // 6. GI roughness/probe-age metadata, stored here so the cone direction and bent length end with
    //    the SH basis rather than riding the SH loop.
    float agePow  = asfloat(cbMain_d[8].x);
    float ageVal  = exp2(agePow * log2(mad(-0.00392156886f, (float)ageByte, 1.0f)));

    float bentDotN = saturate((1.17647052f * bentLen) * dot(shDir, N));
    uint  metaWord = select(noProbeFound, 128u, 0u) | ((uint)(7.0f * bentDotN) << 4u) | (uint)(15.0f * ageVal);
    RWTexture2D<float4> outMetaTex = uavTab1_352;
    outMetaTex[pixBN] = float4(asfloat(metaWord), 0.0f, 0.0f, 0.0f);

    const float normalZ = N.z;
    // 7. Unified L2 SH evaluation across top-4 probes (plus single-probe fallback if sum == 0). The
    //    fallback runs only when topWeight.x == 0, when shAcc is still 0, so it lands in shAcc.
    const uint shBase = tsrv_bias(ud[1].w, 1u);

    float3 shAcc  = 0.0f;
    float  shWSum = 0.0f;

    // Each accepted key replaces the first minimum. Positive weights therefore fill a dense
    // prefix with valid probe ids. Stop immediately after the last populated slot.
    int4 ids = topIdx;
    float4 weights = topWeight;
    bool shFallback = weights.x == 0.0f;
    [loop]
    for (;;)
    {
        float3 rgb = eval_probe_sh(shBase, shFallback ? selectedProbe : ids.x, shDir, coneCos);
        if (shFallback)
        {
            shAcc = rgb;
            break;
        }
        float3 comp = min(rgb, sqrt(rgb));
        shAcc = mad(comp, weights.x, shAcc);
        shWSum += weights.x;
        if (weights.y == 0.0f)
        {
            break;
        }
        ids.xyz = ids.yzw;
        weights = float4(weights.yzw, 0.0f);
    }

    const uint envBias = srv_bias(ud[1].w, 2u);
    float2 expCur = asfloat(expBuf.Load2(srv_bias(ud[1].w, 3u)));

    // Reload the ray coefficients and full resolution from uniform buffers, overlapping giBuf and
    // envBuf loads with the shWSum normalization and ray reconstruction.
    const uint2 pixTail = pixBN;
    const uint camBiasTail = srv_bias(ud[1].w, 0u);
    float4 cam16 = asfloat(camBuf.Load4(camBiasTail + 16u));
    float4 cam32 = asfloat(camBuf.Load4(camBiasTail + 32u));
    float3 camZ = float3(cam32.zw, asfloat(camBuf.Load(camBiasTail + 48u)));
    float4 cam68Tail = asfloat(camBuf.Load4(camBiasTail + 68u));

    const uint giBiasTail = srv_bias(ud[1].w, 1u);
    float3 ambientTint = asfloat(giBuf.Load3(giBiasTail + 2016u));
    float2 skyParams   = asfloat(giBuf.Load3(giBiasTail + 1860u).xz);
    float  hfMinZ      = asfloat(envBuf.Load(envBias + 1744u));
    float3 hfP0        = asfloat(envBuf.Load3(envBias + 1756u)); // maxZ, scaleX, scaleY
    float2 hfBias      = asfloat(envBuf.Load2(envBias + 1772u));

    float3 diffIrr;
    if (shWSum > 0.0f)
    {
        float  invWSum  = 1.0f / shWSum;
        float3 avg      = shAcc * invWSum;
        float3 expanded = max(avg, avg * avg);
        diffIrr = (expanded * INV_PI) * expCur.x;
    }
    else
    {
        diffIrr = (shAcc * INV_PI) * expCur.x;
    }

    uint2 fullPixTail = uint2(cam68Tail.xy * saturate((float2(pixTail) + 0.5f) * asfloat(cbMain_d[1].zw)));
    float2 invSizeTail = cam68Tail.zw;
    float2 fullNdcTail = float2(
        mad(invSizeTail.x + invSizeTail.x, (float)fullPixTail.x + 0.5f, -1.0f),
        mad(-(invSizeTail.y + invSizeTail.y), (float)fullPixTail.y + 0.5f, 1.0f));
    float3 tailRay = reconstruct_ray(fullNdcTail, cam16.xy, float4(cam16.zw, cam32.xy), camZ);
    float3 worldPos = tailRay * linearZ - asfloat(cbCam_d[12].xyz);

    // Heightfield tint (sampled here rather than carried; its waits overlap the sky step).
    float2 hfUV   = mad(hfP0.yz, worldPos.xy, hfBias);
    float  hfTex0 = hfTexA.SampleLevel(s0, hfUV, 0.0f).x;
    float  hfTex1 = hfTexB.SampleLevel(s0, hfUV, 0.0f).x;

    // 8. Distant ambient tint and sky fallback.
    float4 cbMain416  = asfloat(cbMain_d[26]);
    float  cbMain464z = asfloat(cbMain_d[29].z); // +464 .z
    float  df0        = saturate(mad(linearZ, cbMain416.x, cbMain416.y));
    float  df1        = saturate(mad(linearZ, cbMain416.z, cbMain416.w));
    float  distFade   = mad(df1 - df0, cbMain464z, df0);

    const bool foliage = (tail & 1u) != 0u;
    diffIrr = mad(ambientTint, distFade * select(foliage, 1.0f, 0.0f), diffIrr);

    float  skyWeight = asfloat(WaveReadLaneFirst(asuint(skyParams.x)));
    if (skyWeight > 0.0f)
    {
        float2 cbMain432  = asfloat(cbMain_d[27].xy);
        float  skyLodMax  = asfloat(cbTile_d[138].w); // +2208 .w
        float4 skyUVXform = asfloat(cbTile_d[139]);
        float3 envSkyTint = asfloat(envBuf.Load3(envBias + 1276u));

        // Sink WaveReadLaneFirst past envSkyTint load so the nounwind wave op does not stall it.
        float  skyExp = asfloat(WaveReadLaneFirst(asuint(skyParams.y)));
        float hTerm  = pow01(saturate(mad(worldPos.z, cbMain432.x, cbMain432.y)), skyExp);
        float skyLod = skyLodMax * saturate(1.0f - hTerm);
        float2 skyUV = mad(skyUVXform.zw, worldPos.xy, skyUVXform.xy);

        float3 skySample = skyMapTex.SampleLevel(s1, skyUV, skyLod).xyz;

        float4 skyCircle = asfloat(cbTile_d[141]);
        float3 skyAdd    = asfloat(cbTile_d[180].yzw); // +2880 .yzw

        float skyGain  = skyWeight * (distFade * aoFinal);
        float nzBias   = 0.100000001f - normalZ;
        float nzWeight = mad(saturate(1.0f - nzBias), hTerm, saturate(nzBias));
        float3 skyContrib = (mad(skySample, skyGain, skyAdd) * envSkyTint) * nzWeight;

        float radialFade = 1.0f;
        if (skyCircle.z != -1.0f)
        {
            float2 dSky = worldPos.xy - skyCircle.xy;
            float dist2D = sqrt(dot(dSky, dSky));
            float t = saturate(mad(skyCircle.z, dist2D, -skyCircle.w) / (1.0f - skyCircle.w));
            radialFade = mad(t * t, mad(-2.0f, t, 3.0f), 9.99999975e-05f);
        }
        diffIrr = mad(skyContrib, radialFade, diffIrr);
    }

    float4 gi1944 = asfloat(giBuf.Load4(giBiasTail + 1944u)); // fogSlope, fogBias, hfFadeRange, hfStrength
    float4 gi1960 = asfloat(giBuf.Load4(giBiasTail + 1960u)); // tintA.rgb, tintB.r
    float4 gi1976 = asfloat(giBuf.Load4(giBiasTail + 1976u)); // tintB.g, tintB.b, unused, hfHeightBias
    // Issue giFlagsTex ahead of heightfield tint math and the diffuse store to hide its latency.
    uint giFlags = asuint(giFlagsTex.Load(int3(pixTail, 0)).y);

    float invHfRange = 1.0f / gi1944.z;
    invHfRange = select(isinf(invHfRange), abs(invHfRange), invHfRange);
    float hfDelta = mad(-(hfP0.x - hfMinZ), hfTex0, worldPos.z - hfMinZ) - gi1976.w;
    float tHeight = saturate(mad(hfDelta, invHfRange, -hfTex1));
    float tDist   = max(0.0f, (1.0f - select(foliage, 1.0f, 0.0f)) - saturate(mad(linearZ, gi1944.x, gi1944.y)));
    float  tMask  = saturate(hfTex1 * gi1944.w);
    float3 tintA  = gi1960.xyz;
    float3 tintB  = float3(gi1960.w, gi1976.xy);
    float3 hfTint = mad(mad(tintB - tintA, tDist, tintA - 1.0f), tMask * (1.0f - tHeight), 1.0f);

    bool packed = (tail & 2u) != 0u;
    float3 diffFinal = finite_radiance((diffIrr * hfTint) * expCur.y, select(packed, 65408.0f, 65504.0f));
    if (packed)
    {
        RWTexture2D<float4> outDiffP = uavTab1_480;
        outDiffP[pixTail] = asfloat(pack_rgb9e5(diffFinal)).xxxx;
    }
    else
    {
        RWTexture2D<float4> outDiffU = uavTab1_448;
        outDiffU[pixTail] = float4(diffFinal, 0.0f);
    }

    // 9. Specular octahedral probe atlas lookups (unified [loop] sharing tangent basis & probe header).
    const uint lobes     = giFlags & 12u;
    const bool doSpec1   = (giFlags & 4u) != 0u;
    const bool isEvenPix = ((pixTail.x | pixTail.y) & 1u) == 0u;

    RWTexture2D<float4> outSpec1Tex = uavTab1_384;
    if (!doSpec1)
    {
        outSpec1Tex[pixTail] = 0.0f;
    }

    // No half-resolution output or lobe remains for this pixel.
    if (and(lobes == 0u, !isEvenPix))
        return;

    const uint probeBaseTail = tsrv_bias(ud[1].w, 0u);
    uint3 selProbeRaw = probeBuf.Load3(min(asuint(selectedProbe) * 12u, RAW_MAX_OFFSET - 12u) + probeBaseTail);

    // Finish the half-resolution 6-5-5 probe depth-offset output before the lobe loop.
    // Probe coordinates, depth and camera Z coefficients die here.
    if (isEvenPix)
    {
        // min(selectedProbe, BUF_MAX_INDEX) in select form, so the index is rebuilt here, not carried.
        uint selU = asuint(selectedProbe);
        uint p16  = asuint(probeColorBuf[(selU > BUF_MAX_INDEX) ? BUF_MAX_INDEX : selU].x);
        float invRange = asfloat(cbTile_d[172].w); // +2752 .w

        float2 pNdc = float2(
            mad(invSizeTail.x + invSizeTail.x, (float)(selProbeRaw.x & 8191u) + 0.5f, -1.0f),
            mad(-(invSizeTail.y + invSizeTail.y), (float)((selProbeRaw.x >> 13u) & 8191u) + 0.5f, 1.0f));
        float pRayZ = mad(camZ.x, pNdc.x, mad(camZ.y, pNdc.y, camZ.z));
        float dz    = mad(-pRayZ, asfloat(selProbeRaw.y), tailRay.z * linearZ);

        // The largest product, 63 * float(1/63), rounds to exactly 1.
        float c0 = (float)(p16 & 63u) * 0.0158730168f;
        c0 = saturate(mad(dz, 1.0f / invRange, c0));

        // Truncating 31 * (v * float(1/31)) loses one only for 17, 21, 25, 29
        // (bit pattern 1xx01). Apply both corrections at bits 6 and 11 together.
        uint roundDown = p16 & (p16 >> 4u) & ~(p16 >> 1u) & 0x0840u;
        uint packed16 = (uint)(63.0f * c0) | ((p16 & 0xffc0u) - roundDown);
        RWTexture2D<float4> outHalfTex = uavTab1_512;
        outHalfTex[pixTail >> 1u] = asfloat(packed16).xxxx;
    }

    if (lobes != 0u)
    {
        float2 invAtlasSize = asfloat(giBuf.Load2(giBiasTail + 1812u));
        float4 specNR = 0.0f;
        if (doSpec1)
        {
            specNR = gbufSpecNormTex.Load(int3(pixTail, 0));
        }
        float  mipScale8    = asfloat(cbMain_d[16].y) * 8.0f; // +256 .y * 8
        float3 viewDir      = normalize(tailRay);
        float3 pN           = decode_norm8x3(selProbeRaw.z);

        // Shared Frisvad/Duff tangent basis and atlas tile origin for both specular lobes.
        float s        = select(pN.z >= 0.0f, 1.0f, -1.0f);
        float invDenom = 1.0f / (pN.z + s);
        float a        = pN.y * invDenom;
        float b        = pN.x * invDenom;
        float ab       = a * pN.x;
        float3 basisX  = float3(mad(b, s * pN.x, -1.0f), s * ab, s * pN.x);
        float3 basisY  = float3(ab, mad(a, pN.y, -s), pN.y);
        float2 tileXY  = float2((float)((asuint(selectedProbe) << 3u) & 2040u), (float)((asuint(selectedProbe) >> 5u) & 134217720u));
        float2 tileBaseUV = tileXY * invAtlasSize;

        [loop]
        for (uint pending = lobes; ; pending = 8u)
        {
            bool first = pending != 8u; // Only 4, 8 and 12 enter the loop.
            float3 octRGB;
            float  rough;
            if (!first)
            {
                // Reload L1-resident normal instead of carrying N.xy across SH, sky, and heightfield.
                octRGB = gbufNormRoughTex.Load(int3(pixTail, 0)).xyz;
                rough  = (float)((tail >> 24u) & 127u) * 0.00787401572f;
            }
            else
            {
                octRGB = specNR.xyz;
                rough  = specNR.w;
            }
            float3 surfN = decode_oct24(octRGB);
            float  rSq   = max(0.00100000005f, rough * rough);

            float3 R  = mad(surfN, -2.0f * dot(viewDir, surfN), viewDir);
            float  lx = dot(R, basisX);
            float  ly = dot(R, basisY);
            float  lz = dot(R, pN);

            float ax = abs(lx);
            float ay = abs(ly);
            float t  = min(ax, ay) / (max(ax, ay) + 5.42101086e-20f);
            float poly = mad(t, -0.0251390971f, 0.0419038832f);
            poly = mad(poly, t, 0.08817707f);
            poly = mad(poly, t, -0.247333735f);
            poly = mad(poly, t, 0.00615720171f);
            poly = mad(poly, t, 0.636226535f);
            float phi = select(ax < ay, mad(-poly, t, 0.999995947f), mad(poly, t, 4.06758545e-06f));

            float r  = sqrt(saturate(1.0f - abs(lz)));
            float v  = r * phi;
            float u  = mad(r, -phi, r);
            float eu = asfloat(asuint(select(lz < 0.0f, 1.0f - v, u)) ^ (asuint(lx) & 0x80000000u));
            float ev = asfloat(asuint(select(lz < 0.0f, 1.0f - u, v)) ^ (asuint(ly) & 0x80000000u));
            // Fold octUV * 8 = ((eu+ev, eu-ev) * 0.5 + 0.5) * 8 directly into base-level texels.
            float2 tileUV = mad(float2(eu + ev, eu - ev), 4.0f, 4.0f);

            float mipF    = log2(clamp(mipScale8 * rSq, 1.0f, 4.0f));
            // mipF is in [0, 2], so the next level is at most 3.
            float mip0    = floor(mipF);
            float mipFrac = frac(mipF);

            // Add mip0 (0..2) directly to the exponent of 0.5. Issue both fetches back-to-back.
            float inset0 = asfloat(mad((uint)mip0, 0x00800000u, 0x3f000000u));
            float2 uv0 = mad(clamp(tileUV, inset0, 8.0f - inset0), invAtlasSize, tileBaseUV);
            float3 s0rgb = probeAtlasTex.SampleLevel(s0, uv0, mip0).xyz;

            float inset1 = inset0 + inset0;
            float2 uv1 = mad(clamp(tileUV, inset1, 8.0f - inset1), invAtlasSize, tileBaseUV);
            float3 s1rgb = probeAtlasTex.SampleLevel(s0, uv1, mip0 + 1.0f).xyz;

            if (first)
            {
                // Compute specular AO while s0rgb/s1rgb are in flight before lerp consumes them.
                float4 cbMain224 = asfloat(cbMain_d[14]);
                float exN2    = exp2(max(-28.8539004f, -0.057707801f * linearZ));
                float th      = saturate((1.0f - exN2) / (1.0f + exN2));
                float aoExp   = max(cbMain224.z, cbMain224.w * (th * th));
                float aoScale = pow01(bentDotN, aoExp);
                float3 specRGB = mad(s1rgb - s0rgb, mipFrac, s0rgb);
                outSpec1Tex[pixTail] = float4(finite_radiance(specRGB * aoScale), 0.0f);
            }
            else
            {
                float3 specRGB = mad(s1rgb - s0rgb, mipFrac, s0rgb);
                RWTexture2D<float4> outSpec2Tex = uavTab1_416;
                outSpec2Tex[pixTail] = float4(finite_radiance(specRGB), 0.0f);
            }
            // Only a request for both lobes needs a second iteration.
            if (pending != 12u)
                break;
        }
    }
}
