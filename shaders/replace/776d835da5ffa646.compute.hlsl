// 776d835da5ffa646, CS_Gather_Classified_18. One 8 x 4 tile per wave.
// ud[1] = unused, table 1, packed raw SRV shifts, split-dispatch group base.
// All 31 table SRVs and the eight bundled UAVs match the cached bindings.
// The two remaining UAVs are heap slots at table 1 entries 16 and 17.
// Use spare dword 6 for the six raw SRV shifts instead of extending b0.
//
// vN follows the Wave 6 RTX 4080 translation's SSA numbering for audit.
// Keep precise arithmetic, including zero tests on legacy products, ordered
// comparisons and the infinity fixup in the resolve. The two original
// shadow loops share one guard. The other four guards remain independent.
// A failed guard returns immediately, leaving any earlier slice writes intact.
#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
cbuffer Constants128 : register(b128, space1) { float4 medium[214]; };
cbuffer Constants129 : register(b129, space1) { float4 shadow[36]; };
cbuffer Constants130 : register(b130, space1) { float4 atmosphere[15]; };
cbuffer Constants131 : register(b131, space1) { float4 camera[30]; };
cbuffer Constants132 : register(b132, space1) { float4 frame[1]; };
SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);
SamplerState s2 : register(s2, space0);
SamplerState s3 : register(s3, space0);
SamplerState s4 : register(s4, space0);
SamplerState s5 : register(s5, space0);
SamplerState s6 : register(s6, space0);
SamplerComparisonState s7 : register(s7, space0);
Texture3D<float4> noiseVolume : register(t0, space2);
Texture2D<float4> shadowMap : register(t1, space2);
Texture3D<float4> layers : register(t2, space2);
Texture2D<float4> t3 : register(t3, space2);
Texture3D<float4> t4 : register(t4, space2);
Texture2D<float4> t5 : register(t5, space2);
Texture2D<float4> depthPair : register(t6, space2);
Texture2D<float4> t7 : register(t7, space2);
Texture2D<float4> t8 : register(t8, space2);
Texture2DArray<float4> t9 : register(t9, space2);
Texture3D<float4> t10 : register(t10, space2);
Texture2DArray<float4> t11 : register(t11, space2);
Texture3D<float4> t12 : register(t12, space2);
Texture3D<float4> t13 : register(t13, space2);
Texture2D<float4> t14 : register(t14, space2);
Texture2D<float4> t15 : register(t15, space2);
Texture2D<float4> t16 : register(t16, space2);
Texture3D<float4> t17 : register(t17, space2);
Texture3D<float4> t18 : register(t18, space2);
Texture3D<float4> t19 : register(t19, space2);
Texture3D<float4> t20 : register(t20, space2);
Texture1D<float4> t21 : register(t21, space2);
Texture3D<float4> t22 : register(t22, space2);
Texture3D<float4> t23 : register(t23, space2);
Texture2D<float4> t24 : register(t24, space2);
Texture2D<uint4> t25 : register(t25, space2);
Texture2DArray<float4> t26 : register(t26, space2);
Buffer<float4> tiles : register(t27, space2);
Texture2D<float4> t28 : register(t28, space2);
Texture2D<float4> t29 : register(t29, space2);
Texture2D<float4> t30 : register(t30, space2);
ByteAddressBuffer sceneData : register(t128, space1);
ByteAddressBuffer skyData : register(t129, space1);
ByteAddressBuffer exposureData : register(t130, space1);
ByteAddressBuffer lightData : register(t131, space1);
ByteAddressBuffer cameraData : register(t132, space1);
ByteAddressBuffer shadowData : register(t133, space1);
ByteAddressBuffer tables : register(t252, space1);
RWTexture3D<float4> transSlices : register(u0, space2);
RWTexture3D<float4> scatterSlices : register(u1, space2);
RWTexture2D<float4> transTarget : register(u2, space2);
RWTexture2D<float4> scatterTarget : register(u3, space2);
RWTexture2D<float4> u4 : register(u4, space2);
RWTexture2D<float4> u5 : register(u5, space2);
RWTexture2D<float4> u6 : register(u6, space2);
RWTexture2D<float4> u7 : register(u7, space2);

// Console PC-relative dword table. Indices 32 through 69 have the same
// padding word. Clamp after the wrapping byte arithmetic, as in the DXIL.
static const uint codeWords[33] = {
    0u, 2u, 1u, 3u, 0u, 0u, 0u, 1056964608u,
    0u, 0u, 0u, 1056964608u, 0u, 0u, 0u, 1056964608u,
    1056964608u, 1056964608u, 0u, 1056964608u, 0u, 1056964608u, 0u, 1056964608u,
    1056964608u, 1056964608u, 1056964608u, 1056964608u, 0u, 0u, 0u, 3212902400u,
    3214868480u
};

precise float codeOffset(uint word)
{
    return asfloat(codeWords[min(word & 0x3fffffffu, 32u)]);
}

// Four layers, seven rows apart. The primary march uses three noise
// components. The light march has two, a different mad order and a scale
// in row six. Keep the maximum in channel order for NaNs and signed zero.
precise float layerDensity(float4 weights, float altitude, float3 a, float3 b, bool lightRay, float4 curve)
{
    precise float density = 0.0f;
    [loop]
    for (uint row = 186u; row < 214u; row += 7u)
    {
        precise float w = weights.x;
        weights = float4(weights.yzw, 0.0f);
        if (!(w > 0.0f)) continue;
        precise float4 n0 = medium[row + 3];
        precise float4 n1 = medium[row + 4];
        precise float3 noise = mad(n1.xyz, b, n0.xyz * a);
        precise float bias = mad(n1.w - n0.w, w, n0.w);
        precise float4 falloff = medium[row + 2];
        precise float t = saturate(mad(altitude, falloff.w, falloff.z));
        precise float gain = saturate(falloff.x * w);
        precise float4 lo = medium[row];
        precise float4 hi = medium[row + 1];
        precise float4 coeff = mad(hi - lo, t, lo);
        precise float signal;
        if (lightRay)
            signal = mad(noise.x, coeff.x, mad(noise.y, coeff.y, bias));
        else
            signal = bias + mad(noise.z, coeff.z, mad(noise.x, coeff.x, noise.y * coeff.y));
        precise float value = max(0.0f, (coeff.w * gain) * signal);
        precise float delta;
        if (lightRay)
        {
            precise float scale = medium[row + 6].x;
            delta = mad(-value, scale, w);
            value = scale * value;
        }
        else
            delta = w - value;
        precise float blend = saturate(mad(abs(delta), curve.y, curve.x));
        density = max(density, mad(curve.w, blend, curve.z) * value);
        // Both callers saturate the running maximum. Further layers
        // cannot lower it, even when a later candidate is NaN.
        if (density >= 1.0f) break;
    }
    return density;
}

// The cascade mask always includes bit 3. Selecting the first passing
// cascade in order implements firstbitlow without keeping four projections
// live. Cascade zero also requires the exact 1.0 bit pattern in scene data.
struct Projection
{
    float3 p;
    float extent;
    uint cascade;
};

Projection projectShadow(float3 position, float limit, bool checkDepth, uint firstCascade)
{
    Projection result;
    [loop]
    for (uint i = firstCascade; ; ++i)
    {
        precise float3 p = mad(shadow[9 + i].xyz, position, shadow[13 + i].xyz);
        precise float extent = max(abs(p.x), abs(p.y));
        if (checkDepth)
            extent = max(5.00000048f * max(0.0f, -0.400000006f + abs(-0.5f + p.z)), extent);
        result.p = p;
        result.extent = extent;
        result.cascade = i;
        if ((limit > extent) | (i == 3u)) break;
    }
    return result;
}

precise float3 shadowSpace(float3 position)
{
    return mad(shadow[2].xyz, position.z, mad(shadow[1].xyz, position.y, shadow[0].xyz * position.x));
}

precise float atlasY(Projection q)
{
    return (0.5f + float(q.cascade)) + q.p.y;
}

precise float2 atlasUV(Projection q)
{
    return float2(0.5f + q.p.x, 0.25f * atlasY(q));
}

bool validShadow(Projection q)
{
    // The z rejection uses two ordered comparisons, including for NaN.
    return !(q.p.z < 0.0f || q.p.z > 1.0f) && abs(q.extent) <= 0.5f;
}

precise float3 shadowTint(float2 uv, float z)
{
    if (t5.SampleLevel(s6, uv, 0.0f).x < z)
        return t3.SampleLevel(s0, uv, 0.0f).xyz;
    return 1.0f;
}

// Finish a single channel at a time to bound the number of live
// transmission, phase and incident-light intermediates.
precise float cloudChannel(float light, float illumination, float baseLight, float directional,
                           float indirect, float weight, float direct, float anisotropy,
                           float ramp, float cloudLight)
{
    precise float delta = -0.00999999978f + light;
    precise float transmission = saturate(1.01010096f * delta);
    precise float scattered = mad(0.5f, saturate(mad(delta, -1.01010096f, 1.0f)), transmission);
    precise float incident = (illumination * transmission) * (baseLight + directional);
    precise float combined = mad(incident, weight * direct, scattered * indirect);
    precise float phase = mad(anisotropy, mad(weight, direct, -1.0f), 1.0f);
    precise float factor = mad(0.75f, mad(-phase, transmission, 1.0f), phase * transmission);
    return mad(ramp * cloudLight, factor, combined);
}

// Keep the legacy zero products even for the initial distance.
int sliceIndex(float distance, float invRange, float scale, float bias)
{
    precise float normalized = (distance == 0.0f) ? 0.0f : distance * invRange;
    precise float slice = (scale == 0.0f) ? 0.0f : scale * log2(mad(saturate(normalized), bias, 1.0f));
    return int(slice);
}

[WaveSize(32)]
[numthreads(8, 4, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    // Class 18 tile and its full-resolution and one-third-resolution coordinates.
    precise float4 v11 = medium[27u];
    uint4 v14 = asuint(medium[151u]);
    uint biasBits = ud[1].z;
    uint cameraBias = (biasBits >> 6u) & 12u;
    // The depth pair and three camera rows span exactly bytes 8..51.
    // Keep dword alignment for every packed root-view bias.
    precise float4 camera8 = cameraData.Load<float4>(8u + cameraBias);
    precise float4 camera24 = cameraData.Load<float4>(24u + cameraBias);
    precise float3 v24 = cameraData.Load<float3>(40u + cameraBias);
    precise float2 v29 = cameraData.Load<float2>(68u + cameraBias);
    precise float3 exposure = exposureData.Load<float3>((biasBits >> 2u) & 12u);
    precise float camera56 = cameraData.Load<float>(56u + cameraBias);
    uint sceneBias = (biasBits & 3u) << 2u;
    uint2 v37 = sceneData.Load2(900u + sceneBias);
    precise float3 v41 = float3(camera8.zw, camera24.x);
    precise float3 v46 = camera24.yzw;
    uint tileIndex = v14.x * v14.y * 18u + group.x + ud[1].w;
    uint tile = asuint(tiles[min(tileIndex, 134217727u)].x);
    uint pixelY = (((tile >> 8u) & 255u) << 2u) + lane.y;
    uint pixelX = ((tile << 3u) & 2040u) + lane.x;
    uint v67 = pixelY << 1u;
    precise float4 v70 = depthPair.Load(int3(pixelX, pixelY, 0u));
    precise float v72 = v70.y;
    uint v73 = pixelX << 1u;
    uint cellX = pixelX / 3u;
    uint cellY = pixelY / 3u;
    uint v83 = cellX * 3u;
    uint v85 = cellY * 3u;
    precise float4 v86 = depthPair.Load(int3(v83, v85, 0u));
    uint v87 = 1u + v83;
    precise float4 v89 = depthPair.Load(int3(v87, v85, 0u));
    uint v90 = 2u + v83;
    uint v91 = 1u + v85;
    uint v92 = 2u + v85;
    precise float4 v94 = depthPair.Load(int3(v90, v85, 0u));
    precise float4 v96 = depthPair.Load(int3(v83, v91, 0u));
    precise float4 v98 = depthPair.Load(int3(v87, v91, 0u));
    precise float4 v100 = depthPair.Load(int3(v83, v92, 0u));
    uint v101 = uint(v70.x);
    // Only classes 1/2 select the right sample and 2/3 the lower one.
    uint v115 = v73 | uint(v101 - 1u < 2u);
    uint v108 = v67 | uint(v101 - 2u < 2u);
    precise float4 v110 = depthPair.Load(int3(v90, v91, 0u));
    precise float4 v112 = depthPair.Load(int3(v87, v92, 0u));
    precise float4 v114 = depthPair.Load(int3(v90, v92, 0u));
    precise float uvY = v11.y * (0.5f + float(v108));
    precise float uvX = v11.x * (0.5f + float(v115));
    uint v130 = uint((v29.y * uvY));
    precise float v131 = mad(uvX, 2.0f, -1.0f);
    uint v136 = min((v37.y + 4294967295u), (v130 >> 4u));
    uint4 v139 = t25.Load(int3((min((v37.x + 4294967295u), (uint((v29.x * uvX))))), v136, 0u));
    precise float v142 = max((max((max((max((max((max(max(0.0f, v86.y), v89.y)), v94.y)), v96.y)), v98.y)), v110.y)), v100.y);
    precise float v143 = mad(uvY, -2.0f, 1.0f);
    bool writeSlices = v72 == (max(max(v142, v112.y), v114.y));
    precise float v151 = mad(v41.x, v131, mad(v143, v41.y, v41.z));
    precise float v152 = mad(v46.x, v131, mad(v143, v46.y, v46.z));
    precise float v153 = mad(v24.x, v131, mad(v143, v24.y, v24.z));
    precise float rayStart;
    if ((0u != (v139.x & (1u << (15u & v130)))))
    {
        precise float4 v250 = t28.GatherRed(s0, float2(uvX, uvY));
        precise float v257 = min((min(min(v250.x, v250.y), v250.z)), v250.w);
        if (0.0f < v257)
        {
            precise float2 v262 = camera8.xy;
            precise float v263 = v262.x;
            precise float v270 = (v263 == 0.0f) ? 0.0f : (v263 * (1.0f / ((v262.y + 1.0f) - v257)));
            rayStart = max(0.0f, v270);
        }
        else
        {
            rayStart = 0.0f;
        }
    }
    else
    {
        rayStart = 0.0f;
    }

    // Intersect the reconstructed ray with the two shells.
    precise float v276 = mad(v153, v153, (mad(v151, v151, (v152 * v152))));
    precise float v277 = 4.0f * v276;
    bool v278 = 0.0f == v276;
    precise float4 v279 = camera[12u];
    precise float v280 = v279.x;
    precise float v281 = v279.y;
    precise float v282 = v279.z;
    uint skyBias = biasBits & 12u;
    precise float sky576 = skyData.Load<float>(576u + skyBias);
    precise float4 v286 = skyData.Load<float4>(592u + skyBias);
    precise float v287 = v286.x;
    precise float v288 = v286.y;
    precise float v289 = v286.z;
    precise float v290 = v286.w;
    precise float4 v291 = medium[62u];
    precise float v292 = v291.x;
    precise float v294 = v291.z;
    precise float4 v295 = medium[145u];
    precise float v298 = (-0.0f - v281) - v290;
    precise float v300 = (-0.0f - v280) - v289;
    precise float v301 = v295.z;
    precise float v303 = v301 + (-0.0f - v282);
    precise float v304 = v291.y + v301;
    precise float v312 = (mad(v303, v153, (mad(v300, v151, (v298 * v152))))) * 2.0f;
    precise float v315 = -0.0f - (((mad(v303, v303, (mad(v298, v298, (v300 * v300))))) - (v304 * v304)) * v277);
    precise float v316 = mad(v312, v312, v315);
    bool v318 = (0.0f > v316) | v278;
    precise float v319 = sqrt(v316);
    precise float v321 = 1.0f / (v276 + v276);
    precise float v323 = (-0.0f - v312) - v319;
    precise float v324 = v319 - v312;
    precise float v327 = (v323 == 0.0f) ? 0.0f : (v323 * v321);
    precise float v328 = v318 ? -1.0f : v327;
    precise float v331 = (v324 == 0.0f) ? 0.0f : (v324 * v321);
    precise float v332 = v318 ? -1.0f : v331;
    precise float4 v336 = atmosphere[2u];
    precise float v337 = v336.x;
    precise float v342 = (-0.00100000005f * v280) - v336.y;
    precise float v343 = (-0.00100000005f * v281) - v336.z;
    precise float v344 = v337 + ((-0.00100000005f * v282) - v336.w);
    precise float v352 = (mad(v344, v153, (mad(v342, v151, (v343 * v152))))) * 2.0f;
    precise float v354 = ((mad(v344, v344, (mad(v343, v343, (v342 * v342))))) - (v337 * v337)) * v277;
    precise float v356 = mad(v352, v352, (-0.0f - v354));
    bool v358 = (0.0f > v356) | v278;
    precise float v359 = sqrt(v356);
    precise float v361 = (-0.0f - v352) - v359;
    precise float v362 = v359 - v352;
    precise float v365 = (v362 == 0.0f) ? 0.0f : (v362 * v321);
    precise float v369 = (v361 == 0.0f) ? 0.0f : (v361 * v321);
    precise float v371 = v358 ? -1000.0f : (1000.0f * v365);
    precise float v373 = v358 ? -1000.0f : (1000.0f * v369);
    bool v376 = (0.0f < v371) & (0.0f < v373);
    // The atmosphere entry is used only when both roots are positive and
    // the pixel lies beyond the camera threshold.
    uint4 v391 = asuint(medium[150u]);
    uint v392 = v391.w;
    precise float v400 = ((0.0f < v328) | (0.0f < v332)) ? (min(v72, max(v328, v332))) : 0.0f;
    precise float v401 = (v376 & (camera56 < v72)) ? min(min(v72, v373), v371) : v400;
    precise float4 v402 = frame[0u];
    precise float4 v408 = medium[128u];
    precise float v409 = v408.y;
    precise float v411 = v408.w;
    precise float rayEnd = min(v408.z, v401);
    precise float4 v415 = t26.Load(int4((63u & v115), (63u & v108), 0u, 0u));
    uint v429 = asuint(int(medium[75u].x)) & 0x3fffffffu;

    precise float4 v434 = t29.Load(int3((uint((v402.z * uvX))), (uint((v402.w * uvY))), 0u));
    precise float v435 = v434.x;
    precise float v440 = frac(mad(0.25f, float(asint(codeWords[min(v429, 32u)])), v415.x));
    precise float jitter = (v440 >= 1.0f) ? 0.99999994f : v440;
    precise float crossingDepth = asfloat(0xffffffffu);
    if ((v392 & 512u) != 0u)
        crossingDepth = t30.Load(int3(pixelX, pixelY, 0u)).x;
    precise float v454 = 0.0f - v280;
    precise float v455 = 0.0f - v281;
    precise float v456 = 0.0f - v282;
    precise float4 v458 = medium[65u];
    precise float cutoff = v458.z;
    precise float v460 = v458.w;
    precise float finalScatterR;
    precise float finalScatterG;
    precise float finalScatterB;
    precise float v3653;
    precise float v3654;
    precise float v3655;
    precise float v3656;
    precise float v3657;
    precise float v3658;
    precise float v3660;
    uint v3661;
    precise float v3662;
    precise float v3663;
    precise float finalTransR;
    precise float finalTransG;
    precise float finalTransB;
    precise float v3667;
    bool hitMedium;
    precise float v3669;
    precise float v3670;
    precise float v3671;
    precise float v3672;
    precise float v3673;
    // Advance the slice cursor once per step and reuse it in the tail.
    precise float invSliceRange = 1.0f / sky576;
    precise float sliceScale = 68.0f * v287;
    int nextSlice = 0;
    if (writeSlices)
        nextSlice = sliceIndex(0.0f, invSliceRange, sliceScale, v288);
    // The height threshold and the two resolve scales are adjacent.
    precise float3 sceneHeightScale = sceneData.Load<float3>(1756u + sceneBias);
    if (((cutoff < 1.0f) & (rayStart <= rayEnd)))
    {
        // March setup. State carried across steps is local to each pixel.
        precise float v467 = rsqrt(max(v276, 1.17549435e-38f));
        precise float v468 = v467 * v152;
        precise float v469 = v467 * v151;
        precise float v470 = v467 * v153;
        uint4 v471 = asuint(medium[71u]);
        precise float4 v474 = medium[73u];
        precise float v475 = v474.x;
        precise float v476 = v474.y;
        precise float v477 = v474.z;
        precise float4 v478 = medium[126u];
        precise float v479 = v478.x;
        precise float v480 = v478.y;
        precise float v481 = v478.z;
        precise float v482 = v478.w;
        precise float4 v487 = medium[160u];
        precise float v488 = v487.x;
        precise float v490 = v487.z;
        precise float v491 = v487.w;
        precise float4 v492 = medium[178u];
        precise float v493 = v492.x;
        precise float v494 = v492.y;
        precise float v496 = atmosphere[6u].w;
        precise float v500 = v488 * v488;
        precise float v504 = v496 * v496;
        precise float v505 = 1.0f - v500;
        precise float v513 = min((max((mad(v477, v470, (mad(v475, v469, (v476 * v468))))), -1.0f)), 1.0f);
        precise float v516 = 0.119366206f * (1.0f - v504);
        precise float v517 = abs(v513);
        bool v521 = 0.0f < v513;
        precise float v522 = exp2((-0.142908603f * (1.0f / (-1.67154002f + v482))));
        precise float v527 = (v516 == 0.0f) ? 0.0f : (v516 * (1.0f / (2.0f + v504)));
        precise float v528 = mad(v513, v513, 1.0f);
        precise float v529 = sqrt((1.0f - v517));
        precise float v530 = mad(v517, (mad(v517, mad(v517, -0.0187292993f, 0.0742610022f), -0.212114394f)), 1.57072878f);
        uint v532 = v521 ? v471.x : v471.y;
        precise float v533 = v522 * v522;
        precise float v535 = v529 * v530;
        precise float v537 = mad((-0.0f - v529), v530, 3.14159274f);
        precise float v540 = exp2((5.22961092f - (11.964097f * (1.0f / (5.52825022f + v482)))));
        precise float v545 = (!(v517 >= 0.0f)) ? v537 : v535;
        precise float v549 = 0.0795774683f * (1.0f - v533);
        precise float v553 = v521 ? 0.4375f : 0.5625f;
        precise float4 v554 = t7.SampleLevel(s0, float2(v553, (saturate((2.86478901f * v545)))), 0.0f);
        precise float v559 = 0.0596831031f * v528;
        precise float v561 = exp2((-0.618820965f - (3.18372488f * (1.0f / (3.91029f + v482)))));
        precise float v563 = -0.0f - (v513 + v513);
        precise float v568 = v561 * v561;
        precise float v570 = (!(-0.0f >= v513)) ? v537 : v535;
        precise float v580 = 0.0795774683f * (1.0f - v568);
        precise float v595 = (v580 == 0.0f) ? 0.0f : (v580 * (1.0f / (exp2((1.5f * (log2((mad(v563, v561, (1.0f + v568))))))))));
        precise float v600 = (v505 == 0.0f) ? 0.0f : (v505 * (1.0f / (exp2((1.5f * (log2((mad(v488, v563, (1.0f + v500))))))))));
        precise float v601 = v527 * v528;
        precise float v605 = (v549 == 0.0f) ? 0.0f : (v549 * (1.0f / (exp2((1.5f * (log2((mad(v563, v522, (1.0f + v533))))))))));
        precise float v606 = v595 * (mad((v513 * v513), v540, 1.0f));
        precise float v609 = saturate((1.9098593f * (-0.52359879f + v570)));
        precise float v612 = mad(v606, (1.0f / (mad((1.0f + (v568 + v568)), (0.333333343f * v540), 1.0f))), (-0.0f - v605));
        precise float v613 = v487.y * (0.0795774683f * v600);
        precise float v616 = (v601 == 0.0f) ? 0.0f : (v601 * (1.0f / (exp2((1.5f * (log2((mad(v496, v563, (1.0f + v504))))))))));
        precise float v617 = mad((exp2((-0.960673332f - (0.864296913f * (1.0f / (-0.641583025f + v482)))))), v612, v605);
        precise float v618 = asfloat(v532);
        precise float v619 = v618 * v554.x;
        precise float v620 = v618 * v554.y;
        precise float v621 = v618 * v554.z;

        // Only the distance part of the shadow filter changes per step.
        bool v1711 = asuint(shadow[3u].w) == 0u;
        uint firstCascade = 0u;
        precise float slope = 0.0f;
        precise float intercept = 0.0f;
        if (!v1711)
        {
            precise float3 v1730 = shadowData.Load<float3>((272u + ((biasBits >> 8u) & 12u)));
            precise float v1745 = mad(v470, (-0.0f - v1730.z), (mad(v469, (-0.0f - v1730.x), (v468 * (-0.0f - v1730.y)))));
            precise float v1760 = mad((mad((v1745 * v1745), -0.698131025f, -0.872663975f)), v1745, 1.57079637f);
            precise float v1761 = v494 + -2.0f;
            precise float v1763 = saturate(mad(-0.318309873f, v1760, 1.0f));
            slope = mad(-v1763, v1761, -1.0f);
            intercept = mad(v1763, v1761, 2.0f);
            firstCascade = sceneData.Load(1324u + sceneBias) == 0x3f800000u ? 0u : 1u;
        }

        precise float invStepRange = 1.0f / v460;
        // Hoist the scalar view data. Load the two wide lighting vectors
        // at their uses to keep seven components out of the nested loops.
        precise float2 v2482 = skyData.Load<float2>(1024u + skyBias);
        uint lightBias = (biasBits >> 4u) & 12u;
        precise float v2543 = lightData.Load<float>(240u + lightBias);
        uint v2579 = skyData.Load(1012u + skyBias);
        precise float v3347 = sceneData.Load<float>(1224u + sceneBias);
        precise float invSkyLayers = 1.0f / float(v2579);
        precise float invHeight = 1.0f / medium[138u].z;
        precise float invFalloff = 1.0f / (1.00000001e-7f + medium[167u].w);

        uint marchStep = 0u;
        precise float scatterR = 0.0f;
        precise float scatterG = 0.0f;
        precise float scatterB = 0.0f;
        precise float rayDistance = rayStart;
        precise float v629 = 0.0f;
        precise float v630 = 0.0f;
        precise float v631 = 0.0f;
        precise float v632 = 0.0f;
        precise float v633 = 0.0f;
        precise float v634 = 0.0f;
        precise float v636 = rayStart;
        uint v637 = 0u;
        precise float v638 = 0.0f;
        precise float v639 = 0.0f;
        precise float transR = 1.0f;
        precise float transG = 1.0f;
        precise float transB = 1.0f;
        precise float v644 = 0.0f;
        precise float v646 = 1.0f;
        precise float v647 = 1.0f;
        precise float v648 = 1.0f;
        precise float distanceState = v295.y;
        precise float stepLimit = 0.100000001f;
        [loop]
        while (true)
        {
            // Sample the volumes and compute the density at this step.
            precise float stepLength = min(stepLimit, (max(0.00999999978f, (rayEnd - rayDistance))));
            precise float sampleDistance = mad(stepLength, jitter, rayDistance);
            precise float clippedDistance = min(sampleDistance, rayEnd);
            precise float sampleY = mad(clippedDistance, v152, v455);
            precise float sampleX = mad(clippedDistance, v151, v454);
            precise float sampleZ = mad(clippedDistance, v153, v456);
            precise float v1636 = v280 + sampleX;
            precise float v1637 = v281 + sampleY;
            precise float v1638 = v282 + sampleZ;

            precise float v661 = sampleY - v290;
            precise float v662 = sampleX - v289;
            precise float v663 = v301 + sampleZ;
            precise float v671 = sqrt((mad(v663, v663, (mad(v662, v662, (v661 * v661))))));
            precise float height = saturate((((v671 - v301) - v292) * v294));
            precise float v852 = sqrt(mad(v1638, v1638, mad(v1636, v1636, v1637 * v1637)));
            precise float layerScale = medium[63u].x;
            // Compute the span once for both marches, outside the light loop.
            precise float4 curve = medium[149u];
            curve.w -= curve.z;
            precise float4 v902 = medium[123u];
            precise float4 v906 = medium[124u];
            bool inLayer = (v493 > height) & (0.0f < height);
            precise float v1286 = 0.0f;
            if (inLayer)
            {
                precise float v824 = layerScale;
                precise float4 v829 = layers.SampleLevel(s2, float3(mad(v824, sampleX, 0.5f), mad(v824, sampleY, 0.5f), height), 0.0f);
                precise float v830 = v829.x;
                precise float v831 = v829.y;
                precise float v832 = v829.z;
                precise float v833 = v829.w;
                precise float v1228;
                if (((0.0f < v833) | ((0.0f < v832) | ((0.0f < v830) | (0.0f < v831)))))
                {
                    precise float4 v849 = medium[164u];
                    precise float v854 = saturate((32.0f * height));
                    precise float v855 = v854 * v830;
                    precise float v856 = v854 * v831;
                    precise float v857 = v854 * v832;
                    precise float v858 = v854 * v833;
                    precise float v860 = saturate(mad(v852, v849.x, v849.y));
                    bool v861 = 0.0f < v860;
                    precise float v895;
                    precise float v896;
                    if (v861)
                    {
                        precise float v864 = v849.z;
                        precise float v867 = mad(v864, sampleZ, v481);
                        precise float4 v871 = noiseVolume.SampleLevel(s3, float3(mad(v864, sampleX, v479), mad(v864, sampleY, v480), v867), 0.0f);
                        precise float4 v877 = medium[163u];
                        precise float v885 = mad(v877.z, v857, (mad(v877.w, v858, (mad(v877.x, v855, (v877.y * v856))))));
                        precise float v888 = (v885 == 0.0f) ? 0.0f : (v885 * (1.0f / ((v855 + v856) + (v857 + v858))));
                        precise float v889 = v888 * v860;
                        v895 = ((-0.5f + v871.y) * v889);
                        v896 = ((-0.5f + v871.x) * v889);
                    }
                    else
                    {
                        v895 = 0.0f;
                        v896 = 0.0f;
                    }
                    precise float v899 = v896 + sampleZ;
                    precise float v900 = v895 + sampleY;
                    precise float v901 = v896 + sampleX;
                    precise float v912 = asfloat(v391.y);
                    precise float v915 = asfloat(v391.x);
                    precise float v918 = mad(v915, v899, v902.z);
                    precise float v919 = mad(v912, v899, v906.z);
                    precise float4 v922 = noiseVolume.SampleLevel(s4, float3(mad(v912, v901, v906.x), mad(v912, v900, v906.y), v919), 0.0f);
                    precise float4 v925 = noiseVolume.SampleLevel(s4, float3(mad(v915, v901, v902.x), mad(v915, v900, v902.y), v918), 0.0f);
                    precise float v945;
                    precise float v946;
                    if ((v852 < abs(v409)))
                    {
                        precise float4 v933 = medium[125u];
                        precise float v937 = asfloat(v391.z);
                        precise float v940 = mad(v937, v899, v933.z);
                        precise float4 v941 = noiseVolume.SampleLevel(s4, float3(mad(v937, v901, v933.x), mad(v937, v900, v933.y), v940), 0.0f);
                        v945 = v941.x;
                        v946 = v941.y;
                    }
                    else
                    {
                        v945 = 0.5f;
                        v946 = 0.5f;
                    }
                    precise float v947 = mad(v925.x, 2.0f, -1.0f);
                    precise float v948 = mad(v922.x, 2.0f, -1.0f);
                    precise float v949 = mad(v945, 2.0f, -1.0f);
                    precise float v950 = mad(v925.y, 2.0f, -1.0f);
                    precise float v951 = mad(v922.y, 2.0f, -1.0f);
                    precise float v952 = mad(v946, 2.0f, -1.0f);
                    v1228 = layerDensity(float4(v855, v856, v857, v858), height, float3(v947, v948, v949), float3(v950, v951, v952), false, curve);
                }
                else
                {
                    v1228 = 0.0f;
                }
                v1286 = saturate(v1228);
            }

            // March toward the light while only the primary density is live.
            bool hasDensity = 0.0f < v1286;
            precise float v3135 = 1.0f, v3136 = 1.0f, v3137 = 1.0f;
            if (hasDensity)
            {
                precise float v2739 = (8.0f * (saturate(mad(-0.000199999995f, sampleDistance, 1.0f)))) * (sqrt((max(max(transR, transG), transB))));
                uint lightSteps = asuint(int(max(4.0f, v2739)));
                if ((0 < asint(lightSteps)))
                {
                    precise float4 v2745 = medium[74u];
                    precise float v2746 = v2745.x;
                    precise float v2747 = v2745.y;
                    precise float v2748 = v2745.z;
                    precise float4 v3093 = medium[59u];
                    precise float invLightSteps = 1.0f / float(asint(lightSteps));
                    uint lightStep = 0u;
                    precise float v2760 = 1.0f;
                    precise float v2761 = 1.0f;
                    precise float v2762 = 1.0f;
                    precise float v2763 = 0.0f;
                    [loop]
                    while (true)
                    {
                        precise float v2765 = 0.5f + (float(asint(lightStep)));
                        precise float v2770 = v2765 * invLightSteps;
                        precise float v2772 = 500.0f * (v2770 * v2770);
                        precise float v2773 = mad(v2747, v2772, sampleY);
                        precise float v2774 = mad(v2746, v2772, sampleX);
                        precise float v2775 = v2773 - v290;
                        precise float v2776 = v2774 - v289;
                        precise float v2778 = mad(v2748, v2772, sampleZ);
                        precise float v2780 = v301 + v2778;
                        precise float v2785 = (((sqrt((mad(v2780, v2780, (mad(v2776, v2776, (v2775 * v2775))))))) - v301) - v292) * v294;
                        precise float v2786 = saturate(v2785);
                        precise float v3101;
                        precise float v3102;
                        precise float v3103;
                        if (((1.0f > v2786) & (0.0f < v2786)))
                        {
                            precise float v2793 = layerScale;
                            precise float4 v2798 = layers.SampleLevel(s2, float3(mad(v2793, v2774, 0.5f), mad(v2793, v2773, 0.5f), v2786), 0.0f);
                            precise float v2799 = v2798.x;
                            precise float v2800 = v2798.y;
                            precise float v2801 = v2798.z;
                            precise float v2802 = v2798.w;
                            precise float v3091;
                            if (((0.0f < v2802) | ((0.0f < v2801) | ((0.0f < v2799) | (0.0f < v2800)))))
                            {
                                precise float4 v2812 = v902;
                                precise float4 v2818 = v906;
                                precise float v2822 = asfloat(v391.x);
                                precise float v2824 = mad(v2822, v2773, v2812.y);
                                precise float v2825 = asfloat(v391.y);
                                precise float v2827 = mad(v2822, v2778, v2812.z);
                                precise float v2828 = mad(v2825, v2773, v2818.y);
                                precise float v2829 = mad(v2825, v2778, v2818.z);
                                precise float4 v2832 = noiseVolume.SampleLevel(s4, float3(mad(v2822, v2774, v2812.x), v2824, v2827), 2.0f);
                                precise float4 v2835 = noiseVolume.SampleLevel(s4, float3(mad(v2825, v2774, v2818.x), v2828, v2829), 2.0f);
                                precise float v2839 = saturate((32.0f * v2786));
                                precise float v2840 = v2839 * v2799;
                                precise float v2841 = v2839 * v2800;
                                precise float v2842 = v2839 * v2801;
                                precise float v2843 = v2839 * v2802;
                                precise float v2844 = mad(v2832.x, 2.0f, -1.0f);
                                precise float v2845 = mad(v2832.y, 2.0f, -1.0f);
                                precise float v2846 = mad(v2835.y, 2.0f, -1.0f);
                                precise float v2847 = mad(v2835.x, 2.0f, -1.0f);
                                v3091 = layerDensity(float4(v2840, v2841, v2842, v2843), v2786, float3(v2844, v2847, 0.0f), float3(v2845, v2846, 0.0f), true, curve);
                            }
                            else
                            {
                                v3091 = 0.0f;
                            }
                            precise float v3092 = saturate(v3091);
                            v3101 = (v3093.z * v3092);
                            v3102 = (v3093.y * v3092);
                            v3103 = (v3093.x * v3092);
                        }
                        else
                        {
                            v3101 = 0.0f;
                            v3102 = 0.0f;
                            v3103 = 0.0f;
                        }
                        precise float v3105 = -1.44269502f * (v2772 - v2763);
                        // All channels start at one. A zero immediately exits,
                        // so no zero input can reach these legacy products.
                        precise float v3114 = exp2(v3105 * v3103) * v2762;
                        precise float v3117 = exp2(v3105 * v3102) * v2761;
                        precise float v3121 = exp2(v3105 * v3101) * v2760;
                        uint nextLightStep = lightStep + 1u;
                        if ((0.0f == v3121) | (0.0f == v3117) | (0.0f == v3114) |
                            (asint(nextLightStep) >= asint(lightSteps)))
                        {
                            v3135 = v3121;
                            v3136 = v3117;
                            v3137 = v3114;
                            break;
                        }
                        if (nextLightStep >= 4096u) return;
                        lightStep = nextLightStep;
                        v2760 = v3121;
                        v2761 = v3117;
                        v2762 = v3114;
                        v2763 = v2772;
                    }
                }
                else
                {
                    v3135 = 1.0f;
                    v3136 = 1.0f;
                    v3137 = 1.0f;
                }
            }

            // Project after the light march so its inner loops carry no
            // visibility or coverage state. Neither path writes UAVs.
            bool inShadowRange = !v1711 && v490 > sampleDistance;
            bool haveShadow = false;
            precise float3 visibility = 1.0f;
            if (inShadowRange)
            {
                precise float taps = max(1.0f, round(mad(slope, saturate(0.0714285746f * (-16.0f + rayDistance)),
                                                        intercept)));
                precise float v1737 = shadow[23u].z;
                precise float limit = 0.5f - (v1737 + v1737);
                bool checkDepth = asuint(shadow[28u].y) != 0u;
                precise float3 centerPos = shadowSpace(float3(v1636, v1637, v1638));
                Projection center = projectShadow(centerPos, limit, checkDepth, firstCascade);
                precise float2 centerUV = atlasUV(center);
                if (1.0f < taps)
                {
                    precise float invTaps = 1.0f / taps;
                    precise float3 origin = float3(v280, v281, v282);
                    precise float3 direction = float3(v151, v152, v153);
                    precise float3 base = float3(v454, v455, v456);
                    precise float3 startPos = shadowSpace(origin + mad(rayDistance, direction, base));
                    precise float3 endPos = shadowSpace(origin + mad(stepLength + rayDistance, direction, base));
                    precise float3 delta = endPos - startPos;
                    precise float3 firstTap = mad(jitter * invTaps, delta, startPos);
                    Projection first = projectShadow(firstTap, limit, checkDepth, firstCascade);
                    if (validShadow(first))
                    {
                        haveShadow = true;
                        precise float3 tint = shadowTint(centerUV, center.p.z);
                        precise float last = (-1.0f + jitter) + taps;
                        precise float3 lastTap = mad(last * invTaps, delta, startPos);
                        Projection finalTap = projectShadow(lastTap, limit, checkDepth, firstCascade);
                        precise float2 uv0 = atlasUV(first);
                        precise float2 uv1 = atlasUV(finalTap);
                        precise float span = -1.0f + taps;
                        precise float sum = shadowMap.SampleCmpLevelZero(s7, uv0, first.p.z);
                        if (1.0f < span)
                        {
                            // Interpolate in atlas space only for a single cascade.
                            // Otherwise project each interior tap independently.
                            precise float invSpan = 1.0f / span;
                            bool sameCascade = first.cascade == finalTap.cascade;
                            precise float3 baseTap = sameCascade ? float3(uv0, first.p.z) : firstTap;
                            precise float3 tapDelta = sameCascade
                                ? float3(uv1.x - uv0.x, 0.25f * (atlasY(finalTap) - atlasY(first)), finalTap.p.z - first.p.z)
                                : delta * ((last - jitter) * invTaps);
                            precise float index = 1.0f;
                            [loop]
                            while (true)
                            {
                                precise float t = index * invSpan;
                                precise float3 tapPos = mad(t, tapDelta, baseTap);
                                precise float2 uv = tapPos.xy;
                                precise float z = tapPos.z;
                                if (!sameCascade)
                                {
                                    Projection tap = projectShadow(tapPos, limit, checkDepth, firstCascade);
                                    uv = atlasUV(tap);
                                    z = tap.p.z;
                                }
                                sum = shadowMap.SampleCmpLevelZero(s7, uv, z) + sum;
                                index = 1.0f + index;
                                if (index >= span) break;
                                // Exact integer steps from 1 through 4097 include 4096 interior taps.
                                if (index == 4097.0f) return;
                            }
                        }
                        sum = shadowMap.SampleCmpLevelZero(s7, uv1, finalTap.p.z) + sum;
                        visibility = (sum * invTaps) * tint;
                    }
                }
                else if (validShadow(center))
                {
                    haveShadow = true;
                    precise float2 bounds = t16.SampleLevel(s6, centerUV, 0.0f).xy;
                    visibility = 0.0f;
                    if (center.p.z <= bounds.y)
                    {
                        visibility = shadowTint(centerUV, center.p.z);
                        if (center.p.z >= bounds.x)
                            visibility = shadowMap.SampleCmpLevelZero(s7, centerUV, center.p.z) * visibility;
                    }
                }
            }

            // Integrate the atmosphere only after both nested marches.
            precise float v664 = 0.00100000005f * sampleY;
            precise float v665 = 0.00100000005f * sampleX;
            precise float v670 = mad(0.00100000005f, sampleZ, v337);
            precise float v675 = sqrt((mad(v670, v670, (mad(v665, v665, (v664 * v664))))));
            precise float v704;
            precise float v705;
            precise float v706;
            if (((0.0500000007f + v337) >= v675))
            {
                precise float v681 = v675 - v337;
                precise float v682 = 1.0f / v675;
                precise float v685 = (v664 == 0.0f) ? 0.0f : (v664 * v682);
                precise float v688 = (v670 == 0.0f) ? 0.0f : (v670 * v682);
                precise float v698 = (v665 == 0.0f) ? 0.0f : (v665 * v682);
                precise float v699 = v337 + (max(min(v681, 0.0500000007f), (min(max(v681, 0.0500000007f), (atmosphere[5u].x - v337)))));
                v704 = (v699 * v688);
                v705 = (v699 * v698);
                v706 = (v699 * v685);
            }
            else
            {
                v704 = v670;
                v705 = v665;
                v706 = v664;
            }
            precise float v722 = mad(v477, v704, (mad(v475, v705, (v476 * v706))));
            precise float v735 = -0.0f - v722;
            precise float v736 = mad(v735, v476, v706);
            precise float v737 = mad(v735, v475, v705);
            precise float v738 = mad(v735, v477, v704);
            precise float4 v744 = atmosphere[11u];
            precise float v746 = v744.z;
            precise float4 v748 = atmosphere[12u];
            precise float v749 = v748.x;
            precise float4 v750 = atmosphere[14u];
            precise float v757 = (0.0f < v722) ? 1.0f : 0.0f;
            precise float v758 = max(v757, (saturate(((1.0f - v337) + (sqrt((mad(v738, v738, (mad(v737, v737, (v736 * v736)))))))))));
            precise float v760 = saturate((v750.x * clippedDistance));
            precise float v762 = v744.w * (v746 - v760);
            precise float v768 = v746 * v760;
            precise float v772 = (v768 == 0.0f) ? 0.0f : (v768 * (1.0f / (v762 + v760)));
            precise float v779 = mad(((1.0f - v746) * (-1.0f + v760)), (1.0f / ((1.00000095f - v760) - v762)), 1.0f);
            precise float v780 = (v746 > v760) ? v772 : v779;
            precise float4 v796 = medium[162u];
            precise float4 v800 = medium[72u];
            precise float v806 = mad((v748.y - v749), (saturate(mad(v671, v750.y, v750.z))), v749);
            precise float v807 = (0.0000999999975f * (mad((v744.y + -1.0f), saturate(v780), 1.0f))) * v806;
            precise float v709 = sqrt((v411 * clippedDistance));
            precise float4 v714 = t20.SampleLevel(s1, float3(uvX, uvY, v709), 0.0f);
            precise float4 v718 = t12.SampleLevel(s1, float3(uvX, uvY, v709), 0.0f);
            precise float4 v731 = t19.SampleLevel(s1, float3(uvX, uvY, v709), 0.0f);
            // Consume all three samples here. Only their weighted RGB
            // contributes to the later integration.
            precise float3 volumeRGB = (v796.xyz * mad(mad(v718.xyz, v616, v714.xyz * v559), v758, v731.xyz)) * v807;
            precise float4 v723 = t18.SampleLevel(s1, float3(uvX, uvY, v709), 0.0f);
            precise float4 v727 = t22.SampleLevel(s1, float3(uvX, uvY, v709), 0.0f);
            precise float v808 = v807 * v723.x;
            precise float v809 = v807 * v723.y;
            precise float v810 = v807 * v723.z;
            precise float v811 = v807 * v727.x;
            precise float v812 = v807 * v727.y;
            precise float v813 = v807 * v727.z;
            precise float v816 = max(max(v808, v809), v810);
            precise float v1272;
            precise float v1273;
            precise float v1274;
            precise float v1276;
            precise float v1279;
            precise float v1280;
            precise float v1281;
            precise float v1282;
            precise float v1283;
            precise float v1284;
            precise float v1285;
            if (inLayer)
            {
                precise float v1229 = v1286;
                precise float4 v1230 = medium[41u];
                precise float4 v1234 = medium[53u];
                precise float4 v1238 = medium[59u];
                precise float v1239 = v1238.x;
                precise float v1240 = v1238.y;
                precise float v1241 = v1238.z;
                precise float v1246 = v1234.x * v1229;
                precise float v1247 = v1234.y * v1229;
                precise float v1248 = v1234.z * v1229;
                precise float v1253 = max(max(v1246, v1247), v1248);
                precise float v1254 = v1240 * v1253;
                precise float v1255 = v1239 * v1253;
                precise float v1256 = v1241 * v1253;
                precise float v1264 = sqrt((mad(v1256, v1256, (mad(v1255, v1255, (v1254 * v1254))))));
                v1272 = mad(v1240, v1229, v812);
                v1273 = mad(v1239, v1229, v811);
                v1274 = mad(v1241, v1229, v813);
                v1276 = v1264;
                v1279 = v1248;
                v1280 = v1247;
                v1281 = v1246;
                v1282 = (v1253 + v816);
                v1283 = (v1230.z * v1253);
                v1284 = (v1230.x * v1253);
                v1285 = (v1230.y * v1253);
            }
            else
            {
                v1272 = v812;
                v1273 = v811;
                v1274 = v813;
                v1276 = 0.0f;
                v1279 = 0.0f;
                v1280 = 0.0f;
                v1281 = 0.0f;
                v1282 = v816;
                v1283 = 0.0f;
                v1284 = 0.0f;
                v1285 = 0.0f;
            }

            bool exitMedium = false;
            precise float v1401;
            precise float v1402;
            precise float v1403;
            precise float v1404;
            precise float v1405;
            precise float v1406;
            precise float v1407;
            precise float v1408;
            precise float v1409;
            precise float v1410;
            precise float v1411;
            precise float v1412;
            precise float v1413;
            if (sceneHeightScale.x > sampleZ)
            {
                precise float4 v1295 = medium[164u];
                precise float v1300 = v902.w * (saturate(mad(clippedDistance, v1295.x, v1295.y)));
                precise float v1323;
                precise float v1324;
                if (0.0f < v1300)
                {
                    precise float4 v1304 = medium[127u];
                    precise float v1309 = medium[165u].z;
                    precise float v1311 = mad(v1309, sampleY, v1304.y);
                    precise float v1312 = mad(v1309, sampleZ, v1304.z);
                    precise float4 v1315 = noiseVolume.SampleLevel(s3, float3(mad(v1309, sampleX, v1304.x), v1311, v1312), 0.0f);
                    v1323 = ((-0.5f + v1315.x) * v1300);
                    v1324 = ((-0.5f + v1315.y) * v1300);
                }
                else
                {
                    v1323 = 0.0f;
                    v1324 = 0.0f;
                }
                precise float v1327 = v1323 + sampleZ;
                precise float4 v1328 = medium[33u];
                precise float4 v1331 = medium[34u];
                precise float v1345 = mad((v1324 + sampleY), (-0.0f - v1328.y), (1.0f - v1331.y));
                precise float4 v1349 = t8.SampleLevel(s5, float2((mad(v1328.x, (v1323 + sampleX), v1331.x)), v1345), 0.0f);
                precise float v1351 = v1349.y;
                precise float v1356 = v1349.x - v1327;
                precise float v1360 = (v1356 == 0.0f) ? 0.0f : (v1356 * invFalloff);
                precise float v1364 = (sampleZ < (v1351 - medium[179u].x)) ? 0.0f : 1.0f;
                precise float v1366 = saturate(v1360) * v1349.z;
                // A hit exits immediately, so the previous step cannot have hit.
                exitMedium = (camera56 < rayDistance) & (v1327 < v1351) & (0.0f < v1351);
                if (0.0f < v1366)
                {
                    precise float4 v1371 = medium[39u];
                    precise float4 v1375 = medium[45u];
                    precise float4 v1378 = medium[51u];
                    precise float4 v1382 = medium[57u];
                    precise float v1386 = v1378.x * v1366;
                    precise float v1387 = v1378.y * v1366;
                    precise float v1388 = v1378.z * v1366;
                    precise float v1393 = max(max(v1386, v1387), v1388);
                    v1401 = mad(v1382.y, v1366, v1272);
                    v1402 = mad(v1382.x, v1366, v1273);
                    v1403 = mad(v1382.z, v1366, v1274);
                    v1404 = v1388;
                    v1405 = v1364;
                    v1406 = v1387;
                    v1407 = v1386;
                    v1408 = (v1375.y * v1393);
                    v1409 = (v1375.x * v1393);
                    v1410 = v1393;
                    v1411 = mad(v1371.z, v1393, v1283);
                    v1412 = mad(v1371.x, v1393, v1284);
                    v1413 = mad(v1371.y, v1393, v1285);
                }
                else
                {
                    v1401 = v1272;
                    v1402 = v1273;
                    v1403 = v1274;
                    v1404 = 0.0f;
                    v1405 = v1364;
                    v1406 = 0.0f;
                    v1407 = 0.0f;
                    v1408 = 0.0f;
                    v1409 = 0.0f;
                    v1410 = 0.0f;
                    v1411 = v1283;
                    v1412 = v1284;
                    v1413 = v1285;
                }
            }
            else
            {
                v1401 = v1272;
                v1402 = v1273;
                v1403 = v1274;
                v1404 = 0.0f;
                v1405 = 1.0f;
                v1406 = 0.0f;
                v1407 = 0.0f;
                v1408 = 0.0f;
                v1409 = 0.0f;
                v1410 = 0.0f;
                v1411 = v1283;
                v1412 = v1284;
                v1413 = v1285;
            }
            precise float v1415 = v1410 + v1282;
            precise float v1416 = mad(v800.y, v1410, (v800.x * v816));
            precise float4 v1420 = medium[32u];
            precise float v1422 = v1420.w * v1410;
            bool v1423 = 0.0f < v1415;
            precise float v1424 = 1.0f / v1415;
            precise float v1427 = (v1416 == 0.0f) ? 0.0f : (v1424 * v1416);
            precise float v1428 = v1423 ? v1427 : v1416;
            precise float v1432 = v1423 ? (v1424 * v1415) : 1.0f;
            precise float v1439 = (v1409 == 0.0f) ? 0.0f : (v1424 * v1409);
            precise float v1440 = v1423 ? v1439 : v1409;
            precise float v1443 = (v1408 == 0.0f) ? 0.0f : (v1424 * v1408);
            precise float v1444 = v1423 ? v1443 : v1408;
            precise float v1447 = (v1412 == 0.0f) ? 0.0f : (v1424 * v1412);
            precise float v1448 = v1423 ? v1447 : v1412;
            precise float v1451 = (v1413 == 0.0f) ? 0.0f : (v1424 * v1413);
            precise float v1452 = v1423 ? v1451 : v1413;
            precise float v1455 = (v1411 == 0.0f) ? 0.0f : (v1424 * v1411);
            precise float v1456 = v1423 ? v1455 : v1411;
            // Keep the modulation row local and form its table base only on demand.
            precise float4 v1417 = medium[31u];
            precise float v1460 = saturate((mad(v1417.x, rayDistance, v1417.y)));
            precise float v1630;
            precise float v1631;
            precise float v1632;
            precise float v1633;
            precise float v1634;
            precise float v1635;
            if ((1.0f > v1460) & ((0.0f < v1444) | (0.0f > v1444)) & ((0.0f < v1440) | (0.0f > v1440)))
            {
                precise float v1435 = (v1422 == 0.0f) ? 0.0f : (v1424 * v1422);
                precise float v1436 = v1423 ? v1435 : v1422;
                precise float4 v1479 = medium[30u];
                precise float v1480 = v1479.z;
                precise float v1482 = v1480 * sampleX;
                uint v1483 = asuint(v1417.z) * 3u;
                precise float v1484 = v1480 * sampleY;
                precise float v1486 = v1479.w * sampleZ;
                precise float v1493 = v1420.x * v1436;

                precise float v1501 = v1417.w;
                precise float v1502 = v1501 + -1.0f;
                precise float v1504 = v1420.y * v1436;
                precise float v1511 = v1420.z * v1436;

                precise float v1581 = mad(codeOffset(v1483 + 4u), v1436, (mad(v1482, 4.0f, (-0.0f - (v1501 * v1493)))));
                precise float v1589 = mad(codeOffset(v1483 + 5u), v1436, (mad(v1484, 4.0f, (-0.0f - (v1501 * v1504)))));
                precise float v1591 = mad(codeOffset(v1483 + 6u), v1436, (mad(v1486, 4.0f, (-0.0f - (v1501 * v1511)))));

                precise float4 v1606 = t4.SampleLevel(s4, float3(v1581, v1589, v1591), 0.0f);
                precise float v1607 = v1606.x;
                precise float v1599 = mad(codeOffset(v1483 + 7u), v1436, (mad(v1482, 4.0f, (-0.0f - (v1502 * v1493)))));
                precise float v1601 = mad(codeOffset(v1483 + 8u), v1436, (mad(v1484, 4.0f, (-0.0f - (v1502 * v1504)))));
                precise float v1603 = mad(codeOffset(v1483 + 9u), v1436, (mad(v1486, 4.0f, (-0.0f - (v1502 * v1511)))));
                precise float4 v1608 = t4.SampleLevel(s4, float3(v1599, v1601, v1603), 0.0f);
                precise float v1612 = mad(v1501, (v1608.x - v1607), (v1607 - v1440));
                precise float v1615 = (v1612 == 0.0f) ? 0.0f : (v1612 * (1.0f / v1444));
                precise float v1616 = saturate(v1615);
                precise float v1617 = v1616 * v1616;
                precise float v1618 = mad(-2.0f, v1616, 3.0f);
                precise float v1622 = mad((mad((-0.0f - v1617), v1618, 1.0f)), v1460, (v1617 * v1618));
                v1630 = (v1622 * v1401);
                v1631 = (v1622 * v1402);
                v1632 = (v1622 * v1403);
                v1633 = (v1622 * v1404);
                v1634 = (v1622 * v1406);
                v1635 = (v1622 * v1407);
            }
            else
            {
                v1630 = v1401;
                v1631 = v1402;
                v1632 = v1403;
                v1633 = v1404;
                v1634 = v1406;
                v1635 = v1407;
            }
            precise float4 v1639 = shadow[33u];
            precise float4 v1644 = shadow[34u];
            precise float4 v1649 = shadow[35u];
            precise float v1663 = v1639.w + (mad(v1639.z, v1638, (mad(v1639.y, v1637, (v1639.x * v1636)))));
            precise float v1664 = v1644.w + (mad(v1644.z, v1638, (mad(v1644.y, v1637, (v1644.x * v1636)))));
            precise float v1666 = mad(v1663, 2.0f, -1.0f);
            precise float v1667 = mad(v1664, 2.0f, -1.0f);
            precise float v1690;
            precise float v1691;
            precise float v1692;
            precise float v1693;
            if (((abs(v1667) > 1.0f) | (abs(v1666) > 1.0f)))
            {
                v1690 = 1.0f;
                v1691 = 0.0f;
                v1692 = 0.0f;
                v1693 = 0.0f;
            }
            else
            {
                precise float4 v1678 = t14.SampleLevel(s0, float2(v1663, v1664), 1.0f);
                precise float v1684 = max((asfloat((2147483647u & asuint(v1666)))), (asfloat((2147483647u & asuint(v1667)))));
                v1690 = (saturate((10.0f * (-0.899999976f + v1684))));
                v1691 = v1678.x;
                v1692 = v1678.y;
                v1693 = v1678.z;
            }
            precise float v1694 = -0.0f - v1691;
            precise float v1695 = mad(v1692, (v1649.w + (mad(v1649.z, v1638, (mad(v1649.y, v1637, (v1649.x * v1636)))))), v1694);
            precise float4 v1699 = medium[68u];
            precise float4 v1702 = medium[185u];
            precise float v1708 = v1699.y + (exp2((-1.44269502f * (min(v1693, max(0.0f, v1695))))));
            precise float v1712 = saturate(v1708);
            precise float v1715 = (saturate(mad(rayDistance, v1702.z, v1702.w))) * v1432;
            precise float v1717 = (saturate((1.0f - v1708))) * v1690;
            precise float v1718 = mad((v1699.z - v1712), v1690, v1712);
            // Invalid projected coordinates use the local lighting fallback.
            precise float3 fallback = v1711 ? v1715 : v1432;
            precise float3 filtered = haveShadow ? visibility : fallback;

            // Evaluate lighting and attenuation.
            precise float v2483 = v2482.x;
            precise float v2488 = exposure.z;
            precise float v2489 = v2488;
            precise float3 v2491 = skyData.Load<float3>(1996u + skyBias);
            precise float v2494 = v2491.z;
            precise float v2497 = mad(v2494, v1636, v2491.x);
            precise float v2498 = mad(v2494, v1637, v2491.y);
            precise float4 v2499 = t9.SampleLevel(s0, float3(v2497, v2498, 0.0f), 0.0f);
            precise float4 v2503 = t11.SampleLevel(s0, float3(v2497, v2498, 0.0f), 0.0f);
            precise float v2504 = v2503.x;
            precise float v2505 = v2503.y;
            precise float v2506 = v2503.z;
            precise float v2530 = saturate((medium[134u].w * sampleZ));
            precise float v2541 = mad((v2489 * (0.886227548f * (v2499.y - v2505))), v2530, (v2489 * (0.886227548f * v2505)));
            precise float v2544 = v2543;
            precise float v2546 = mad((v2489 * (0.886227548f * (v2499.x - v2504))), v2530, (v2489 * (0.886227548f * v2504)));
            precise float v2551 = mad((v2489 * (0.886227548f * (v2499.z - v2506))), v2530, (v2489 * (0.886227548f * v2506)));
            precise float v2563 = mad(v491, (filtered.z - v1715), v1715);
            precise float v2564 = mad(v491, (filtered.y - v1715), v1715);
            precise float v2566 = mad(v491, (filtered.x - v1715), v1715);
            precise float v2571 = (v2483 == 0.0f) ? 0.0f : (v2483 * (log2(mad(v2482.y, sampleDistance, 1.0f))));
            precise float v2549 = v2541 * v1432;
            precise float v2552 = v2546 * v1432;
            precise float v2557 = v2551 * v1432;
            precise float v2612;
            precise float v2613;
            precise float v2614;
            if (1.0f > v2571)
            {
                precise float v2576 = exposure.x;
                precise float v2577 = v2576;
                precise float v2587 = saturate((19.9999962f * (-0.949999988f + v2571)));
                precise float4 v2588 = t17.SampleLevel(s0, float3(uvX, uvY, (max(0.0f, (v2571 - invSkyLayers)))), 0.0f);
                precise float v2595 = max(0.0f, (0.886227548f * v2588.z));
                precise float v2596 = max(0.0f, (0.886227548f * v2588.y));
                precise float v2597 = max(0.0f, (0.886227548f * v2588.x));
                precise float v2598 = -0.0f - v2577;
                v2612 = ((mad(mad(v2598, v2596, v2541), v2587, (v2577 * v2596))) * v1432);
                v2613 = ((mad(mad(v2598, v2595, v2551), v2587, (v2577 * v2595))) * v1432);
                v2614 = ((mad(mad(v2598, v2597, v2546), v2587, (v2577 * v2597))) * v1432);
            }
            else
            {
                v2612 = v2549;
                v2613 = v2557;
                v2614 = v2552;
            }
            precise float v2681 = sqrt((mad(v2557, v2557, (mad(v2552, v2552, (v2549 * v2549))))));
            precise float v2615 = v796.w;
            precise float v2619 = medium[161u].z * v1405;
            precise float v2620 = v2619 * v2614;
            precise float v2621 = v2619 * v2612;
            precise float v2622 = v2619 * v2613;
            precise float v2678;
            precise float v2679;
            precise float v2680;
            if (0.0f < v1448)
            {
                precise float4 v2670 = t7.SampleLevel(s0, float2((0.3125f * v1452), v609), 0.0f);
                v2678 = (v2670.z * v1448);
                v2679 = (v2670.y * v1448);
                v2680 = (v2670.x * v1448);
            }
            else
            {
                v2678 = 0.0f;
                v2679 = 0.0f;
                v2680 = 0.0f;
            }
            bool v2683 = 0.0f < v1456;
            precise float v2685 = saturate((1.25f * height));
            precise float v2690 = v2683 ? (mad((v619 * v1456), v2685, v2680)) : v2680;
            precise float v2692 = v2683 ? (mad((v620 * v1456), v2685, v2679)) : v2679;
            precise float v2694 = v2683 ? (mad((v621 * v1456), v2685, v2678)) : v2678;
            precise float v2699 = saturate(((v1718 + -0.5f) * 2.0f));
            precise float v2700 = v1405 * v613;
            precise float4 v2510 = lightData.Load<float4>(144u + lightBias);
            precise float v2514 = v2510.w;
            precise float4 v2515 = t21.SampleLevel(s0, (exp2((0.25f * (log2((0.000125000006f * sampleZ)))))), 0.0f);
            precise float4 v2519 = medium[69u];
            precise float v2558 = v2519.x * v2515.x;
            precise float v2561 = v2519.y * v2515.y;
            precise float v2562 = v2519.z * v2515.z;
            precise float v2723 = v2510.x * ((v2700 * v2566) * v2681);
            precise float v2725 = v2510.y * ((v2700 * v2564) * v2681);
            precise float v2726 = v2510.z * ((v2700 * v2563) * v2681);
            precise float v3225;
            precise float v3226;
            precise float v3227;
            if (hasDensity)
            {
                precise float weight = saturate(1.11111116f * ((-0.100000001f + v1712) + v1717));
                precise float3 ramp = saturate(mad(max(max(v1281, v1280), v1279), medium[130].xyz, medium[131].xyz));
                precise float baseLight = mad(0.318309873f, ramp.y, ramp.x * v617);
                precise float v2629 = layerScale;
                precise float4 v2634 = t23.SampleLevel(s2, float3(mad(v2629, sampleX, 0.5f), mad(v2629, sampleY, 0.5f), height), 0.0f);
                precise float3 cloudLight = v2489 * v2634.xyz;
                v3227 = cloudChannel(v3137, v2514 * v2558, baseLight, v2699 * v2690, v2723,
                                     weight, inShadowRange ? filtered.x : 1.0f, abs(v2519.w), ramp.z, cloudLight.x);
                v3226 = cloudChannel(v3136, v2514 * v2561, baseLight, v2699 * v2692, v2725,
                                     weight, inShadowRange ? filtered.y : 1.0f, abs(v2519.w), ramp.z, cloudLight.y);
                v3225 = cloudChannel(v3135, v2514 * v2562, baseLight, v2699 * v2694, v2726,
                                     weight, inShadowRange ? filtered.z : 1.0f, abs(v2519.w), ramp.z, cloudLight.z);
            }
            else
            {
                v3225 = 0.0f;
                v3226 = 0.0f;
                v3227 = 0.0f;
            }
            precise float4 v2648 = medium[148u];
            precise float v2651 = -2.0f;
            precise float v2654 = (saturate(((mad(v2648.z, (max(max(v1635, v1634), v1633)), -1.0f)) * v2651))) * v1428;
            precise float v2658 = mad((-0.0f - v2654), v2654, 1.0f);
            precise float v2663 = v2658 * (1.0f / (exp2((1.5f * (log2((mad(v563, v2654, mad(v2654, v2654, 1.0f)))))))));
            precise float v2665 = (v2658 == 0.0f) ? 0.0f : v2663;
            precise float v2682 = 0.0795774683f * v2665;
            precise float4 v3236 = medium[139u];
            precise float v3252 = (sampleZ == 0.0f) ? 0.0f : (sampleZ * invHeight);
            precise float v3257 = max(0.0f, (v2648.w + (1.0f + log2(v3252))));
            precise float4 v3260 = t15.SampleLevel(s5, float2(mad(v3236.z, sampleX, v3236.x), mad(v3236.w, sampleY, v3236.y)), v3257);
            precise float4 v3264 = medium[137u];
            precise float v3267 = v3264.w;
            precise float4 v3241 = medium[140u];
            precise float v3244 = v3241.z;
            precise float v3280 = mad(v852, v3241.x, v3241.y);
            precise float v3283 = mad((v3241.w - v3244), saturate(v3280), v3244);
            precise float v3286 = (v3267 == 0.0f) ? 0.0f : (v3267 * (log2((saturate((1.0f - mad(v3264.z, sampleZ, v3264.y)))))));
            precise float v3287 = exp2(v3286);
            precise float4 v3230 = medium[136u];
            precise float4 v3269 = medium[180u];
            precise float v3288 = mad(v3230.x, v3260.x, v3269.y);
            precise float v3289 = mad(v3230.y, v3260.y, v3269.z);
            precise float v3290 = mad(v3230.z, v3260.z, v3269.w);
            precise float v3293 = (v3288 == 0.0f) ? 0.0f : (v3287 * v3288);
            precise float v3296 = (v3289 == 0.0f) ? 0.0f : (v3287 * v3289);
            precise float v3299 = (v3290 == 0.0f) ? 0.0f : (v3287 * v3290);
            precise float4 v3249 = medium[141u];
            precise float v3250 = v3249.z;
            precise float v3325;
            if (v3250 == -1.0f)
            {
                v3325 = 1.0f;
            }
            else
            {
                precise float v3306 = v3249.w;
                precise float v3307 = sampleY - v3249.y;
                precise float v3308 = sampleX - v3249.x;
                precise float v3315 = mad(v3250, (sqrt((mad(v3308, v3308, (v3307 * v3307))))), (-0.0f - v3306));
                precise float v3318 = (v3315 == 0.0f) ? 0.0f : (v3315 * (1.0f / (1.0f - v3306)));
                precise float v3319 = saturate(v3318);
                v3325 = (mad((v3319 * v3319), mad(-2.0f, v3319, 3.0f), 0.0000999999975f));
            }
            precise float v3327 = (v3296 * v3283) * v3325;
            precise float v3328 = (v3293 * v3283) * v3325;
            precise float v3329 = (v3299 * v3283) * v3325;
            precise float v3332 = saturate((1.33333337f * (-0.25f + v1718)));
            precise float v3333 = v1711 ? v1432 : 1.0f;
            precise float v3334 = mad(v3333, v3327, ((v2544 * ((v2564 * v1718) * v2561)) * mad(v2699, v2692, v2682)));
            precise float v3338 = mad(v3333, v3328, ((v2544 * ((v2566 * v1718) * v2558)) * mad(v2699, v2690, v2682)));
            precise float v3339 = mad(v3333, v3329, ((v2544 * ((v2563 * v1718) * v2562)) * mad(v2699, v2694, v2682)));

            precise float v3343 = (volumeRGB.y * v2564) * v3332;
            precise float v3348 = v3347;

            precise float v3353 = (volumeRGB.x * v2566) * v3332;

            precise float v3356 = (volumeRGB.z * v2563) * v3332;
            precise float v2724 = mad(0.5f, (1.0f - v1718), v1718);
            precise float v3361 = mad(v3339, v1405, (v2622 + (v2726 * v2724)));
            precise float v3363 = mad((mad((v3328 * v1405), v3333, (v2615 * v2620))), v808, (v3227 * v1281));
            precise float v3365 = mad((mad((v3327 * v1405), v3333, (v2615 * v2621))), v809, (v3226 * v1280));
            precise float v3382 = (max(min(v3343, 0.0f), (min(max(v3343, 0.0f), v3348)))) * v1405;
            precise float nextDistance = stepLength + rayDistance;
            precise float v3384 = (max(min(v3353, 0.0f), (min(max(v3353, 0.0f), v3348)))) * v1405;
            precise float v3385 = mad(v3361, v1633, (mad((mad((v3329 * v1405), v3333, (v2615 * v2622))), v810, (v3225 * v1279))));
            precise float v3390 = mad(v3384, v3333, (mad((mad(v3338, v1405, (v2620 + (v2723 * v2724)))), v1635, v3363)));
            precise float v3391 = mad(v3382, v3333, (mad((mad(v3334, v1405, (v2621 + (v2725 * v2724)))), v1634, v3365)));
            precise float v3392 = mad(((max(min(v3356, 0.0f), (min(max(v3356, 0.0f), v3348)))) * v1405), v3333, v3385);
            precise float v3394 = max((max(((v1281 + v808) + v1635), ((v1280 + v809) + v1634))), ((v1279 + v810) + v1633));
            precise float v3395 = 1.0f / max(9.99999997e-7f, v1631);
            precise float v3396 = 1.0f / max(9.99999997e-7f, v1630);
            precise float v3397 = 1.0f / max(9.99999997e-7f, v1632);
            uint v3434;
            precise float v3435;
            precise float v3436;
            precise float v3437;
            precise float v3438;
            precise float v3439;
            precise float v3440;
            if (((crossingDepth < nextDistance) & (rayDistance < crossingDepth)))
            {
                precise float v3403 = -1.44269502f * (crossingDepth - rayDistance);
                precise float v3409 = exp2((v3403 * v1631));
                precise float v3410 = exp2((v3403 * v1630));
                precise float v3411 = exp2((v3403 * v1632));
                precise float v3417 = (transR == 0.0f) ? 0.0f : (v3409 * transR);
                precise float v3425 = (transB == 0.0f) ? 0.0f : (v3411 * transB);
                precise float v3430 = (transG == 0.0f) ? 0.0f : (v3410 * transG);
                v3434 = 1u;
                v3435 = (mad((((1.0f - v3411) * v3392) * v3397), transB, scatterB));
                v3436 = (mad((((1.0f - v3410) * v3391) * v3396), transG, scatterG));
                v3437 = (mad((((1.0f - v3409) * v3390) * v3395), transR, scatterR));
                v3438 = v3425;
                v3439 = v3417;
                v3440 = v3430;
            }
            else
            {
                v3434 = v637;
                v3435 = v638;
                v3436 = v639;
                v3437 = v644;
                v3438 = v646;
                v3439 = v647;
                v3440 = v648;
            }
            // Integrate the step and emit crossed depth slices.
            precise float v3441 = -1.44269502f * stepLength;
            // Defer the vector until integration. A nonpositive or NaN
            // length contributes exactly zero on all three channels.
            precise float3 offset = 0.0f;
            if (0.0f < v1276)
            {
                precise float3 weighted = v1276 * (-0.0f - medium[122u].xyz);
                precise float invLength = 1.0f / v1276;
                offset.x = weighted.x == 0.0f ? 0.0f : weighted.x * invLength;
                offset.y = weighted.y == 0.0f ? 0.0f : weighted.y * invLength;
                offset.z = weighted.z == 0.0f ? 0.0f : weighted.z * invLength;
            }
            precise float v3455 = exp2((v3441 * v1631));
            precise float v3456 = exp2((v3441 * v1630));
            precise float v3457 = exp2((v3441 * v1632));
            precise float v3468 = ((1.0f - v3455) * v3390) * v3395;
            precise float nextScatterR = mad(v3468, transR, scatterR);
            precise float nextTransR = (transR == 0.0f) ? 0.0f : (v3455 * transR);
            precise float v3475 = ((1.0f - v3457) * v3392) * v3397;
            precise float v3476 = ((1.0f - v3456) * v3391) * v3396;
            precise float nextScatterB = mad(v3475, transB, scatterB);
            precise float nextScatterG = mad(v3476, transG, scatterG);
            precise float v3481 = nextTransR * nextTransR;
            precise float nextTransB = (transB == 0.0f) ? 0.0f : (v3457 * transB);
            precise float v3485 = max(9.99999996e-13f, (max(max(v3468, v3476), v3475)));
            precise float nextTransG = (transG == 0.0f) ? 0.0f : (v3456 * transG);
            precise float v3494 = mad(v3485, rayDistance, v631);
            precise float v3495 = v3485 + v630;
            precise float v3497 = mad(offset.x, v3485, v634);
            precise float v3499 = mad(offset.y, v3485, v633);
            precise float v3501 = mad(offset.z, v3485, v632);
            precise float v3502 = mad((v3481 * v3481), (rayDistance - v636), v636);
            if (writeSlices)
            {
                int firstSlice = nextSlice;
                nextSlice = sliceIndex(nextDistance, invSliceRange, sliceScale, v288);
                if (firstSlice < nextSlice)
                {
                    uint sliceZ = asuint(firstSlice);
                    // Unsigned addition wraps with the cursor. Test completion
                    // first so exactly 4096 writes still succeed.
                    uint sliceStop = sliceZ + 4096u;
                    [loop]
                    while (true)
                    {
                        scatterSlices[uint3(cellX, cellY, sliceZ)] = float4(nextScatterR, nextScatterG, nextScatterB, 0.0f);
                        transSlices[uint3(cellX, cellY, sliceZ)] = float4(nextTransR, nextTransG, nextTransB, 1.0f);
                        uint v3620 = 1u + sliceZ;
                        if (v3620 == asuint(nextSlice))
                        {
                            break;
                        }
                        if (v3620 == sliceStop) return;
                        sliceZ = v3620;
                    }
                }
            }
            uint nextStep = marchStep + 1u;
            precise float v3639 = (nextDistance > v435) ? v629 : max(v629, v3394);
            bool v3642 = (nextDistance > rayEnd) | ((cutoff >= nextTransB) & ((cutoff >= nextTransG) & (cutoff >= nextTransR)));
            if (exitMedium | v3642)
            {
                finalScatterR = nextScatterR;
                finalScatterG = nextScatterG;
                finalScatterB = nextScatterB;
                v3653 = v3639;
                v3654 = v3495;
                v3655 = v3494;
                v3656 = v3501;
                v3657 = v3499;
                v3658 = v3497;
                v3660 = v3502;
                v3661 = v3434;
                v3662 = v3435;
                v3663 = v3436;
                finalTransR = nextTransR;
                finalTransG = nextTransG;
                finalTransB = nextTransB;
                v3667 = v3437;
                hitMedium = exitMedium;
                v3669 = v3438;
                v3670 = v3439;
                v3671 = v3440;
                v3672 = nextDistance;
                v3673 = float(nextStep);
                break;
            }
            // The translation aborts before a 4097th step, even though the console cap is higher.
            if (nextStep >= 4096u) return;

            // Only continuing rays need a new distance bound and step limit.
            precise float v3489 = saturate(nextDistance == 0.0f ? 0.0f : nextDistance * invStepRange);
            precise float v3587;
            if (1.0f > v3489)
            {
                precise float4 v3508 = medium[154u];
                precise float v3512 = v3508.w;
                uint4 v3513 = asuint(medium[155u]);
                precise float2 stepSize = float2(v3513.xy);
                int2 stepXY = int2(min(-1.0f + stepSize, floor(stepSize * float2(uvX, uvY))));
                precise float v3525 = float(v3513.z);
                precise float v3536 = (v3512 == 0.0f) ? 0.0f : (v3512 * (log2(mad(v3508.z, nextDistance, 1.0f))));
                precise float4 v3541 = t10.SampleLevel(s0, float3(uvX, uvY, v3536), 0.0f);
                precise float v3547 = distanceState;
                uint v3554 = asuint(int((min((-1.0f + v3525), (floor((v3525 * v3536)))))));
                precise float4 v3556 = t13.Load(int4(stepXY, asint(v3554), 0));
                precise float v3567 = saturate((v3508.y * (-1.0f + (exp2((v3508.x * nextDistance))))));
                precise float v3570 = -0.0f - medium[157u].x;
                precise float v3571 = mad((-1.0f + (exp2((asfloat(v3513.w) * (medium[156u].z * (float(asint(v3554)))))))), v3570, nextDistance);
                precise float v3575 = saturate((mad((-0.0f - (saturate((1.0f - v3547)))), v3489, v3541.x)));
                precise float3 stepParams = medium[153u].xyz;
                precise float v3577 = mad((stepParams.z + -1.0f), v3575, 1.0f);
                precise float v3582 = v3577 * (mad(v3567, (mad((mad(v3489, (stepParams.y + -1.0f), 1.0f)), stepParams.x, -0.100000001f)), 0.100000001f));
                precise float v3583 = (mad(0.100000001f, (1.0f - (max(max(nextTransR, nextTransG), nextTransB))), 1.0f)) * (v3556.x - max(0.0f, v3571));
                distanceState = max(0.0f, v3547 - v3575);
                v3587 = min(v3582, v3583);
            }
            else
            {
                v3587 = stepLength;
            }
            marchStep = nextStep;
            scatterR = nextScatterR;
            scatterG = nextScatterG;
            scatterB = nextScatterB;
            rayDistance = nextDistance;
            v629 = v3639;
            v630 = v3495;
            v631 = v3494;
            v632 = v3501;
            v633 = v3499;
            v634 = v3497;
            v636 = v3502;
            v637 = v3434;
            v638 = v3435;
            v639 = v3436;
            transR = nextTransR;
            transG = nextTransG;
            transB = nextTransB;
            v644 = v3437;
            v646 = v3438;
            v647 = v3439;
            v648 = v3440;
            stepLimit = max(0.100000001f, v3587);
        }
    }
    else
    {
        finalScatterR = 0.0f;
        finalScatterG = 0.0f;
        finalScatterB = 0.0f;
        v3653 = 0.0f;
        v3654 = 0.0f;
        v3655 = 0.0f;
        v3656 = 0.0f;
        v3657 = 0.0f;
        v3658 = 0.0f;
        v3660 = rayStart;
        v3661 = 0u;
        v3662 = 0.0f;
        v3663 = 0.0f;
        finalTransR = 1.0f;
        finalTransG = 1.0f;
        finalTransB = 1.0f;
        v3667 = 0.0f;
        hitMedium = false;
        v3669 = 1.0f;
        v3670 = 1.0f;
        v3671 = 1.0f;
        v3672 = rayStart;
        v3673 = 0.0f;
    }

    // Fill the remaining slices, including the no-march path.
    if (writeSlices & (nextSlice < 68))
    {
        int endSlice = sliceIndex(rayEnd, invSliceRange, sliceScale, v288);
        uint tailZ = asuint(nextSlice);
        uint tailStop = tailZ + 4096u;
        [loop]
        while (true)
        {
            scatterSlices[uint3(cellX, cellY, tailZ)] = float4(finalScatterR, finalScatterG, finalScatterB, 0.0f);
            precise float v3708 = (asint(tailZ) > endSlice) ? 0.0f : 1.0f;
            transSlices[uint3(cellX, cellY, tailZ)] = float4(finalTransR, finalTransG, finalTransB, v3708);
            uint v3709 = 1u + tailZ;
            if (68u == v3709)
            {
                break;
            }
            if (v3709 == tailStop) return;
            tailZ = v3709;
        }
    }

    // Resolve full-resolution scattering and transmittance.
    precise float v3718 = finalTransG - cutoff;
    precise float v3719 = finalTransB - cutoff;
    precise float v3720 = v3671 - cutoff;
    precise float v3721 = v3669 - cutoff;
    precise float v3722 = 1.0f / (1.0f - cutoff);
    uint v3723 = asuint(v3722);
    precise float v3725 = camera56;
    uint v3729 = isinf(v3722) ? (v3723 & 2147483647u) : v3723;
    precise float v3730 = finalTransR - cutoff;
    precise float v3731 = v3670 - cutoff;
    precise float v3733 = asfloat(v3729);
    precise float v3736 = (v3718 == 0.0f) ? 0.0f : (v3733 * v3718);
    precise float v3737 = saturate(v3736);
    precise float v3740 = (v3730 == 0.0f) ? 0.0f : (v3733 * v3730);
    precise float v3741 = saturate(v3740);
    precise float v3744 = (v3719 == 0.0f) ? 0.0f : (v3733 * v3719);
    precise float v3745 = saturate(v3744);
    precise float v3748 = (v3731 == 0.0f) ? 0.0f : (v3733 * v3731);
    precise float v3751 = (v3720 == 0.0f) ? 0.0f : (v3733 * v3720);
    precise float v3754 = (v3721 == 0.0f) ? 0.0f : (v3733 * v3721);
    precise float v3804;
    precise float v3805;
    precise float v3806;
    precise float v3807;
    precise float v3808;
    precise float v3809;
    precise float v3810;
    precise float v3811;
    precise float v3812;
    precise float4 v3869 = medium[161u];
    if ((v3725 < v3672) & hitMedium)
    {
        precise float2 v3762 = sceneData.Load<float2>(1772u + sceneBias);
        precise float2 v3766 = sceneHeightScale.yz;
        precise float v3770 = mad(v3766.y, mad(v3672, v152, v455), v3762.y);
        precise float4 v3773 = t24.SampleLevel(s0, float2((mad(v3766.x, mad(v3672, v151, v454), v3762.x)), v3770), 0.0f);
        precise float4 v3777 = v3869;
        precise float v3785 = exposure.z;
        precise float v3786 = v3785;
        precise float v3789 = max(0.0500000007f, (saturate(mad(v3672, v3777.x, v3777.y))));
        precise float v3790 = v3786 * v3773.y;
        precise float v3791 = v3786 * v3773.z;
        precise float v3792 = v3786 * v3773.x;
        precise float v3797 = max(max(v3792, v3790), v3791);
        v3804 = 0.0f;
        v3805 = (mad((v3792 * v3741), v3789, finalScatterR));
        v3806 = (mad((v3790 * v3737), v3789, finalScatterG));
        v3807 = (mad((v3791 * v3745), v3789, finalScatterB));
        v3808 = (v3797 + v3654);
        v3809 = mad(v3797, v3672, v3655);
        v3810 = v3672;
        v3811 = 0.0f;
        v3812 = 0.0f;
    }
    else
    {
        v3804 = v3745;
        v3805 = finalScatterR;
        v3806 = finalScatterG;
        v3807 = finalScatterB;
        v3808 = v3654;
        v3809 = v3655;
        v3810 = v3660;
        v3811 = v3741;
        v3812 = v3737;
    }
    precise float v3819 = v295.w;
    bool v3821 = (0u != v3661) | (asuint(crossingDepth) == 0xffffffffu);
    precise float v3822 = v3821 ? saturate(v3748) : v3811;
    precise float v3823 = v3821 ? v3667 : v3805;
    precise float v3824 = v3821 ? saturate(v3751) : v3812;
    precise float v3825 = v3821 ? saturate(v3754) : v3804;
    precise float v3827 = v3821 ? v3663 : v3806;
    precise float v3828 = v3821 ? v3662 : v3807;
    precise float v3830 = (v3810 > rayStart) ? min(v3810, v72) : v72;
    precise float v3844;
    precise float v3845;
    precise float v3846;
    if (((v3819 + v3819) > v72))
    {
        precise float4 v3834 = v3869;
        precise float v3839 = max(0.0500000007f, (saturate(mad(v72, v3834.x, v3834.y))));
        v3844 = (v3839 * v3804);
        v3845 = (v3839 * v3811);
        v3846 = (v3839 * v3812);
    }
    else
    {
        v3844 = v3804;
        v3845 = v3811;
        v3846 = v3812;
    }
    bool v3848 = 0.0f < v3808;
    precise float v3849 = 1.0f / v3654;
    bool v3850 = 0.0f < v3654;
    precise float v3854 = (v3809 == 0.0f) ? 0.0f : (v3809 * (1.0f / v3808));
    precise float v3857 = (v3658 == 0.0f) ? 0.0f : (v3658 * v3849);
    precise float v3858 = v3848 ? v3854 : v3809;
    precise float v3863 = (v3657 == 0.0f) ? 0.0f : (v3657 * v3849);
    precise float v3866 = (v3656 == 0.0f) ? 0.0f : (v3656 * v3849);
    precise float v3868 = (v3848 | (0.0f > v3808)) ? v3858 : v3830;
    precise float4 v3872 = camera[26u];
    precise float4 v3876 = camera[27u];
    precise float4 v3880 = camera[28u];
    precise float4 v3884 = camera[29u];
    precise float v3896 = exposure.y;
    precise float v3897 = v3896;
    precise float v3898 = v3850 ? v3857 : 0.0f;
    precise float v3900 = v3850 ? v3863 : 0.0f;
    precise float v3904 = v3850 ? v3866 : 0.0f;
    precise float v3906 = v280 + (mad(v3868, v151, v454) + v3898);
    precise float v3907 = v281 + (mad(v3868, v152, v455) + v3900);
    precise float v3908 = v282 + (mad(v3868, v153, v456) + v3904);
    precise float v3915 = max(0.0500000007f, (saturate(mad(crossingDepth, v3869.x, v3869.y))));
    precise float v3919 = v3897 * v3805;
    precise float v3927 = v3884.x + (mad(v3880.x, v3908, (mad(v3876.x, v3907, (v3872.x * v3906)))));
    precise float v3928 = v3884.y + (mad(v3880.y, v3908, (mad(v3876.y, v3907, (v3872.y * v3906)))));
    precise float v3929 = v3897 * v3807;
    precise float v3930 = v3897 * v3806;
    precise float v3931 = 1.0f / (v3884.w + (mad(v3880.w, v3908, (mad(v3876.w, v3907, (v3872.w * v3906))))));
    // The two non-promoted UAVs are adjacent. Strip the table flags before clamping.
    uint2 outputSlots = tables.Load2(((ud[1].y >> 5u) << 2u) + 64u);
    RWTexture2D<float4> radianceOut = ResourceDescriptorHeap[min(outputSlots.x & 0x0fffffffu, NULL_SLOT)];
    radianceOut[uint2(pixelX, pixelY)] = float4(v3919, v3930, v3929, 0.0f);
    u6[uint2(pixelX, pixelY)] = float4((v3897 * v3823), (v3897 * v3827), (v3897 * v3828), 0.0f);
    u5[uint2(pixelX, pixelY)] = float4(v3845, v3846, v3844, 0.0f);
    precise float v3949 = (v3927 == 0.0f) ? 0.0f : (v3927 * v3931);
    precise float v3952 = (v3928 == 0.0f) ? 0.0f : (v3928 * v3931);
    u4[uint2(pixelX, pixelY)] = float4((v3915 * v3822), (v3915 * v3824), (v3915 * v3825), 0.0f);
    precise float v3955 = mad(0.5f, v3949, (0.5f - uvX));
    precise float v3956 = mad(-0.5f, v3952, (0.5f - uvY));
    precise float v3959 = max(max(v3845, v3846), v3844);
    u7[uint2(pixelX, pixelY)] = float4(v3955, v3956, v3858, (v3808 * (1.0f / max(1.0f, v3673))));
    precise float4 v3960 = scatterTarget[uint2(pixelX, pixelY)];
    scatterTarget[uint2(pixelX, pixelY)] = float4(max(9.99999997e-7f, v3653), v3960.y, v3960.z, v3960.w);
    precise float4 v3964 = transTarget[uint2(pixelX, pixelY)];
    precise float v3965 = v3964.x;
    precise float v3969 = mad(v3965, v3959, (mad(0.0720999986f, v3929, (mad(0.212500006f, v3919, (0.715399981f * v3930))))));
    transTarget[uint2(pixelX, pixelY)] = float4(v3969, v3964.y, v3964.z, v3964.w);
    RWTexture2D<float4> clearOut = ResourceDescriptorHeap[min(outputSlots.y & 0x0fffffffu, NULL_SLOT)];
    clearOut[uint2(pixelX, pixelY)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
}
