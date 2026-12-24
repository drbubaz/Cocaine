// 2f03a2df10503cef: depth hierarchy, tile classification and voxel marking.
// Each lane handles one 2x2 gather in a 16x16 tile. Gather order is BL, BR, TR, TL.
cbuffer User : register(b0) { uint4 ud[2]; }
cbuffer Origin : register(b128, space1) { float4 origin[13]; }
cbuffer Projection : register(b129, space1) { float4 projection; }
ByteAddressBuffer displacement : register(t128, space1);
ByteAddressBuffer camera : register(t129, space1);
ByteAddressBuffer scene : register(t0, space2);
Texture2D<float4> surface : register(t1, space2);
Texture2D<float4> flags : register(t2, space2);
Texture2D<float4> material : register(t3, space2);
Texture2D<float4> depth : register(t4, space2);
Texture2D<float4> overlay : register(t5, space2);
SamplerState gatherSampler : register(s0);
SamplerState overlaySampler : register(s1);
RWBuffer<float4> voxels : register(u0, space2);
RWTexture2D<float4> signedDepth : register(u1, space2);
RWTexture2D<float4> tileRange : register(u2, space2);
RWTexture2D<float4> minDepth2 : register(u3, space2);
RWTexture2D<float4> tileClasses : register(u4, space2);
RWTexture2D<float4> minDepth4 : register(u5, space2);
RWTexture2D<float4> tileFar : register(u6, space2);
RWTexture2D<float4> tileCoords : register(u7, space2);
RWTexture2D<float4> maxDistance : register(u8, space2);
RWTexture2D<uint> regionMask : register(u9, space2);

float3 normalizeSafe(float3 v)
{
    float n = mad(v.z, v.z, mad(v.x, v.x, v.y * v.y));
    float inv = rsqrt(max(n, asfloat(0x00800000)));
    // Keep the Y product rounded before it is multiplied by the other direction.
    // An explicit mad with negative zero prevents reassociation across normalize.
    return float3(v.x * inv, mad(v.y, inv, -0.0), v.z * inv);
}

float3 cascadePosition(uint base, float3 p)
{
    float4 transform = asfloat(scene.Load4(base + 1200));
    float zScale = asfloat(scene.Load(base + 1292));
    return mad(float3(transform.ww, zScale), p, transform.xyz);
}

void markVoxels(uint base, float3 p, float3 ray)
{
    uint level = 0;
    float3 q = cascadePosition(base, p);
    uint last = min(scene.Load(base + 1836) - 1u, 4095u);
    [loop] while (any(abs(q) > 1) && level < last)
    {
        ++level;
        q = cascadePosition(base + 16 * level, p);
    }
    if (!any(abs(q) > 1))
    {
        uint2 size = scene.Load2(base + 1032);
        float3 dim = float3(size.xxy);
        float3 uvw = mad(q, 0.5, 0.5);
        int3 cell = int3(mad(dim, uvw, -0.5));
        float3 offset = mad(-dim, uvw, 0.5);
        float3 view = -normalizeSafe(ray);
        // The reference traverses two X slices with four fixed YZ taps per slice.
        [loop] for (int slice = 0; slice < 2; ++slice)
        {
            [unroll] for (uint i = 0; i < 4; ++i)
            {
                int3 c = cell + int3(slice, (i >> 1) & 1, i & 1);
                float3 dir = normalizeSafe(offset + float3(c));
                float facing = mad(dir.z, view.z, mad(view.x, dir.x, view.y * dir.y));
                if (and(and(all(c >= 0), all(uint3(c) < size.xxy)), saturate(facing) > 0))
                {
                    uint index = ((level * size.x + c.x) * size.x + c.y) * size.y + c.z;
                    voxels[min(index, 0x07ffffffu)] = asfloat(2u);
                }
            }
        }
    }
}

float ramp(float v, float scale)
{
    float delta = v - 0.02;
    // Saturate maps NaN to zero. Either sign of zero gives the same mask tests.
    return saturate(scale * delta);
}

uint classify(uint base, float2 uv, float2 pos, float4 z, uint4 f, uint4 mat, bool4 special)
{
    if (all(z <= 0)) return 0;
    float4 g = surface.GatherGreen(gatherSampler, uv);
    float blend = 0;
    uint3 params = scene.Load3(base + 524);
    uint rampParam = scene.Load(base + 504);
    if ((f.x & 72) == 0 && (params.z & 4096) != 0)
    {
        float2 scale = f16tof32(uint2(params.x >> 16, params.x));
        float2 bias = f16tof32(uint2(params.y >> 16, params.y));
        float2 coord = mad(scale, pos - origin[12].xy, bias);
        float2 sampleGB = overlay.SampleLevel(overlaySampler, coord, 0).gb;
        float weight = saturate((sampleGB.x - 0.1) * asfloat(0x3f8e38e4));
        blend = (f.x & 7) == 4 ? weight * sampleGB.y : weight;
    }
    // The constant lies strictly between adjacent half values, so the reciprocal cannot overflow.
    float inv = rcp(asfloat(0x3ef7c491) - f16tof32(rampParam >> 16));
    uint mask = (any(mat) ? 32 : 0) | (any(special) ? 16 : 0);
    [unroll] for (uint i = 0; i < 4; ++i)
    {
        float v = g[i];
        float a = saturate(v);
        bool adjust = or((f[i] & 72) == 0, (f[i] & 79) == 67);
        float b = mad(-saturate(mad(-10.0, a, 1.0)), max(saturate(-v), blend), a);
        float before = ramp(a, inv);
        float after = select(adjust, ramp(saturate(b), inv), before);
        // Keep the lower bound for NaN. Positive values saturate to zero after negation.
        float neg = saturate(-select(adjust, max(b, -1.0), v));
        float strength = saturate((neg - 0.02) * asfloat(0x3f829cbc));
        bool valid = z[i] > 0 && !special[i];
        mask |= and(valid, after > 0.02) ? 1 : 0;
        mask |= or(and(valid, strength > 0.02), and(z[i] > 0, abs(before - after) > 0.001)) ? 4 : 0;
    }
    return mask;
}

float reduceMax(float4 v)
{
    return max(v.x, max(max(v.y, v.z), v.w));
}

struct Tile
{
    float3 range;
    uint nearest, farthest, flagsPacked;
};
groupshared Tile halves[2];
groupshared uint nextLane;

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    // Allocate contiguous logical lanes without assuming SV_GroupIndex maps to wave lanes.
    if (index == 0) nextLane = 0;
    GroupMemoryBarrierWithGroupSync();
    uint first = 0;
    if (WaveIsFirstLane()) InterlockedAdd(nextLane, WaveGetLaneCount(), first);
    uint id = WaveReadLaneFirst(first) + WaveGetLaneIndex();
    uint2 local = uint2(id & 7, id >> 3);
    uint2 xy = group.xy * 8 + local;
    uint2 pixel = xy * 2;
    float2 uv = float2(pixel + 1) * projection.xy;
    uint shifts = ud[1].z;
    uint cam = shifts & 12;
    uint base = (shifts >> 28) & 12;
    float4 z = depth.GatherRed(gatherSampler, uv);
    uint4 f = asuint(flags.GatherGreen(gatherSampler, uv));
    uint4 mat = uint4(material.GatherAlpha(gatherSampler, uv) * 255.0) & 31;
    float4 h = mad(surface.GatherRed(gatherSampler, uv), 2.0, -1.0);
    float scale = WaveReadLaneFirst(asfloat(displacement.Load(308 + ((shifts & 3) << 2))));
    float nearZ = projection.z;
    float k = projection.w + 1;
    bool4 special;
    float4 distanceZ;
    float m = 1e7;
    uint present = 0, sharedClasses = ~0u;
    static const uint2 taps[4] = {uint2(0,1), uint2(1,1), uint2(1,0), uint2(0,0)};
    [unroll] for (uint i = 0; i < 4; ++i)
    {
        uint kind = f[i] & 7;
        bool type1 = (kind & 3) == 1;
        special[i] = and(type1, or(mat[i] - 21u < 2u, mat[i] == 29));
        bool apply = and(or(z[i] > 0, z[i] < 0),
                         or(or((kind & 3) == 0, kind == 2), and(type1, !special[i])));
        float delta = (asfloat(0x40384a12) * abs(h[i])) * h[i];
        float denom = k - z[i];
        float d = nearZ == 0 ? 0 : nearZ * rcp(denom);
        distanceZ[i] = select(apply, mad(-delta, scale, d), d);
        float corrected = mad(rcp(mad(scale * delta, -denom, nearZ)), -(nearZ * denom), k);
        float outZ = apply ? corrected : z[i];
        bool flip = or(mat[i] == 6, and(mat[i] == 5, kind == 3));
        signedDepth[pixel + taps[i]] = outZ * (flip ? -1.0 : 1.0);
        m = min(m, outZ);
        uint classes = ((f[i] >> 1) & 4) | uint(type1) | (kind == 7 ? 2 : 0) | (kind == 3 ? 8 : 0);
        present |= classes;
        sharedClasses &= kind == 7 ? 45 : classes;
    }
    float lo = min(distanceZ.x, min(min(distanceZ.y, distanceZ.z), distanceZ.w));
    float hi = reduceMax(distanceZ);
    maxDistance[xy] = hi;
    minDepth2[xy] = m;

    // Four adjacent gathers share a 4x4 output. The LDS atomic used unsigned bits.
    uint lane = WaveGetLaneIndex();
    uint bits = min(asuint(m), WaveReadLaneAt(asuint(m), lane ^ 1));
    bits = min(bits, WaveReadLaneAt(bits, lane ^ 8));
    if (((local.x | local.y) & 1) == 0)
        minDepth4[xy >> 1] = asfloat(min(bits, 0x7f7fffffu));

    uint4 packed = (f32tof16(distanceZ) << 16) | ((local.x * 2) << 8) |
                   (local.y * 2) | uint4(1, 257, 256, 0);
    // TL uses an ordered nonzero test, while the other taps test equality to zero.
    uint4 low = select(bool4(z.xyz == 0, !or(z.w > 0, z.w < 0)), 0xffffffffu.xxxx, packed);
    uint4 high = select(z == 0, 0u.xxxx, packed);
    Tile t;
    t.nearest = WaveActiveMin(min(min(low.x, low.y), min(low.z, low.w)));
    t.farthest = WaveActiveMax(max(max(high.x, high.y), max(high.z, high.w)));
    // OR the region mask [0:5], occupancy [6], present classes [8:11] and
    // missing classes [12:17] together. Complementing the last field recovers AND.
    uint tileFlags = (present << 8) | ((~sharedClasses & 63u) << 12) |
                     (!all(z == 0) ? 64u : 0u);

    float3 r0 = asfloat(camera.Load3(cam + 16));
    float3 r1 = asfloat(camera.Load3(cam + 28));
    float3 r2 = asfloat(camera.Load3(cam + 40));
    float2 ndc = mad(uv, float2(2, -2), float2(-1, 1));
    float3 ray = mad(float3(r0.x, r1.x, r2.x), ndc.x,
                     mad(ndc.y, float3(r0.y, r1.y, r2.y), float3(r0.z, r1.z, r2.z)));
    float3 pos = ray * (((xy.x ^ xy.y) & 1) ? lo : hi);
    t.flagsPacked = WaveActiveBitOr(tileFlags | classify(base, uv, pos.xy, z, f, mat, special));

    // Keep the console's five XOR stages within each 32-lane half on both wave widths.
    float3 range = float3(lo, hi, reduceMax(select(z == 0, 0.0.xxxx, distanceZ)));
    static const uint steps[5] = {1, 2, 8, 16, 4};
    [unroll] for (uint step = 0; step < 5; ++step)
    {
        float3 other = WaveReadLaneAt(range, lane ^ steps[step]);
        range = float3(min(range.x, other.x), max(range.yz, other.yz));
    }
    t.range = range;
    if ((id & 31) == 0) halves[id >> 5] = t;
    GroupMemoryBarrierWithGroupSync();
    if (id == 0)
    {
        Tile a = halves[0], b = halves[1];
        uint combined = a.flagsPacked | b.flagsPacked;
        uint both = ~combined >> 12;
        uint code = (both & 32) ? 2u : both & 15;
        uint coord = (min(a.nearest, b.nearest) << 16) | (max(a.farthest, b.farthest) & 65535);
        float farZ = (combined & 64) ? max(b.range.z, a.range.z) : asfloat(camera.Load(cam + 56));
        tileRange[group.xy] = float4(min(b.range.x, a.range.x), max(b.range.y, a.range.y), 0, 0);
        tileFar[group.xy] = farZ;
        tileCoords[group.xy] = asfloat(coord);
        tileClasses[group.xy] = asfloat(((combined >> 4) & 0xf0u) | code);
        InterlockedOr(regionMask[(xy >> 4) & 0x7ffffff], combined & 63u);
    }

    // Keep the voxel traversal after the tile work so the gathered values are dead.
    markVoxels(base, pos, ray);
}
