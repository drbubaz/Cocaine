// Six-level weighted color pyramid. Each group covers a 32x32 source tile.
// The Morton order puts both axes of each successive reduction in adjacent bits.
cbuffer UserData : register(b0) { uint4 ud[2]; }
cbuffer Params : register(b128, space1) {
    uint2 extent : packoffset(c0.x);
    float2 invSize : packoffset(c1.z);
    uint useExposure : packoffset(c3.z);
}
ByteAddressBuffer scales : register(t128, space1);
Texture2D<float4> limits : register(t0, space2);
Texture2D<float4> source : register(t1, space2);
Texture2D<float4> exposure : register(t2, space2);
Texture2D<float4> depths : register(t3, space2);
SamplerState filterState : register(s0);
SamplerState depthState : register(s1);
RWTexture2D<float4> mip0 : register(u0, space2);
RWTexture2D<float4> mip1 : register(u3, space2);
RWTexture2D<float4> mip2 : register(u2, space2);
RWTexture2D<float4> mip3 : register(u5, space2);
RWTexture2D<float4> mip4 : register(u1, space2);
RWTexture2D<float4> mip5 : register(u4, space2);

groupshared uint nextLane;
groupshared float4 lowerRow[4];
groupshared float lowerDepth[4];
groupshared float4 tiles[4];

// The source's legacy multiplies return +0 even for a zero times infinity.
float3 scaleRGB(float a, float3 b)
{
    return select((a == 0) | (b == 0), 0.0, a * b);
}

struct Tap {
    float inv, mask, weight;
    float4 product;
    float z;
};

Tap weigh(float3 rgb, float z, float limit, float e, bool valid = true)
{
    Tap t;
    float lum = mad(0.0721, rgb.b, mad(0.2125, rgb.r, 0.7154 * rgb.g));
    float inv = 1.0 / mad(lum, e, 1.0);
    t.inv = inv;
    t.mask = (((limit == 0) | (z < limit)) & any(abs(rgb) > 0)) ? 1.0 : 0.0;
    t.weight = (valid & (t.mask != 0)) ? inv : 0.0;
    t.product = float4(scaleRGB(t.weight, rgb), t.weight);
    t.z = max(0.0, ((t.weight == 0) | (z == 0)) ? 0.0 : t.weight * z);
    return t;
}

// The weight sum uses the unmasked reciprocal as the MAD operand.
float4 accumulate(Tap t, float3 rgb, float4 other)
{
    return float4(mad(t.weight, rgb, other.rgb), mad(t.inv, t.mask, other.w));
}

float3 resolve(float4 sums)
{
    float inv = 1.0 / max(0.0001, sums.w);
    return select(inv == 0, 0.0, sums.rgb * inv);
}

void addTap(float3 c, float depth, float limit, float e, float inputScale,
            inout float4 sums, inout float z)
{
    c = scaleRGB(inputScale, c);
    Tap t = weigh(c, depth, limit, e);
    sums = accumulate(t, c, sums);
    z = max(t.z, z);
}

// Mask the weight before forming the horizontal product and depth.
// The row still needs its own mask when the horizontal neighbor is valid.
void reduceLevel(uint level, uint id, uint lane, uint2 p, float threshold, bool valid,
                 float e, float outputScale, inout float3 rgb, inout float z)
{
    uint stepX = 1u << (2 * level - 2);
    Tap t = weigh(rgb, z, threshold, e, valid);
    float4 neighbor = WaveReadLaneAt(t.product, lane ^ stepX);
    float otherZ = WaveReadLaneAt(t.z, lane ^ stepX);
    float4 row = select(valid, accumulate(t, rgb, neighbor), 0.0);
    float rowZ = select(valid, max(t.z, otherZ), 0.0);
    if (level < 3) {
        float4 bottom = WaveReadLaneAt(row, lane ^ (stepX * 2));
        float bottomZ = WaveReadLaneAt(rowZ, lane ^ (stepX * 2));
        rgb = resolve(row + bottom);
        z = max(rowZ, bottomZ);
    } else {
        // Only the first lane of each 64-thread tile consumes this row.
        // Write all five values together to avoid reusing a scratch slot.
        uint tile = id >> 6;
        if ((id & 63) == 32) {
            lowerRow[tile] = row;
            lowerDepth[tile] = valid ? rowZ : asfloat(id);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (valid && (id & (4 * stepX - 1)) == 0) {
        if (level == 3) {
            rgb = resolve(row + lowerRow[id >> 6]);
            z = max(rowZ, lowerDepth[id >> 6]);
        }
        float4 color = float4(scaleRGB(outputScale, rgb), 1);
        if (level == 1) mip2[p >> 1] = color;
        if (level == 2) mip3[p >> 2] = color;
        if (level == 3) {
            mip4[p >> 3] = color;
            tiles[id >> 6] = float4(rgb, z);
        }
    }
}

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    float e = 0;
    if (useExposure) e = exposure.Load(int3(0, 0, 0)).x;
    float2 scale = asfloat(scales.Load2((ud[1].z & 3) * 4));

    if (index == 0) nextLane = 0;
    GroupMemoryBarrierWithGroupSync();
    uint base = 0;
    if (WaveIsFirstLane()) InterlockedAdd(nextLane, WaveGetLaneCount(), base);
    uint lane = WaveGetLaneIndex();
    uint id = WaveReadLaneFirst(base) + lane;

    uint bits = (id & 0x55) | ((id & 0xaa) << 15);
    uint pairs = bits | (bits >> 1);
    bits = pairs & 0x33333333;
    uint nibbles = bits | (bits >> 2);
    bits = nibbles & 0x0f0f0f0f;
    bits |= bits >> 4;
    uint2 p = group.xy * 16 + uint2(bits & 15, bits >> 16);
    bool valid = all(p < extent);
    float2 uv = select(valid, (float2(p * 2) + 1) * invSize, 0.0);
    float4 r = source.GatherRed(filterState, uv).wzxy;
    float4 g = source.GatherGreen(filterState, uv).wzxy;
    float4 b = source.GatherBlue(filterState, uv).wzxy;
    float4 depth = depths.GatherRed(depthState, uv).wzxy;
    float limit = limits.SampleLevel(filterState, uv, 0).x;
    float3 c0 = float3(r.x, g.x, b.x);
    float3 c1 = float3(r.y, g.y, b.y);
    float3 c2 = float3(r.z, g.z, b.z);
    float3 c3 = float3(r.w, g.w, b.w);
    if (valid) {
        mip0[p * 2] = float4(c0, 1);
        mip0[p * 2 + uint2(1, 0)] = float4(c1, 1);
        mip0[p * 2 + uint2(0, 1)] = float4(c2, 1);
        mip0[p * 2 + 1] = float4(c3, 1);
    }

    c0 = scaleRGB(scale.x, c0);
    Tap first = weigh(c0, depth.x, limit, e);
    float4 sums = first.product;
    float z = first.z;
    addTap(c1, depth.y, limit, e, scale.x, sums, z);
    addTap(c2, depth.z, limit, e, scale.x, sums, z);
    addTap(c3, depth.w, limit, e, scale.x, sums, z);
    float3 rgb = resolve(sums);
    if (valid) mip1[p] = float4(scaleRGB(scale.y, rgb), 1);

    // Issue each subsequent limit fetch before the preceding wave reduction.
    float limit1 = limits.SampleLevel(filterState, uv, 1).x;
    float limit2 = limits.SampleLevel(filterState, uv, 2).x;
    reduceLevel(1, id, lane, p, limit1, valid, e, scale.y, rgb, z);
    float limit3 = limits.SampleLevel(filterState, uv, 3).x;
    reduceLevel(2, id, lane, p, limit2, valid, e, scale.y, rgb, z);
    reduceLevel(3, id, lane, p, limit3, valid, e, scale.y, rgb, z);
    // Only the shared tile data needs synchronization. All mip UAVs are write-only.
    GroupMemoryBarrierWithGroupSync();

    // The first quad samples mip 4 at its original UVs. Preserve the
    // translation's inactive register values on a clipped last quad.
    if (id < 4) {
        float4 tile = tiles[id];
        Tap t = weigh(tile.rgb, tile.w, limits.SampleLevel(filterState, uv, 4).x, e);
        // For id < 4 only bits 0 and 16 survive Morton separation.
        // Rebuild both intermediate masks here to shorten their live ranges.
        uint x = id & 1;
        uint y = id & 2;
        uint quadNibbles = x | (y * 0xa000);
        uint quadPairs = x | (y * 0xc000);
        float4 fallback = float4(e, 0, asfloat(quadNibbles), 0);
        float4 other = QuadReadAcrossX(valid ? t.product : fallback);
        float4 row = valid ? accumulate(t, tile.rgb, other) : float4(fallback.rgb, asfloat(quadPairs));
        float4 bottom = QuadReadAcrossY(row);
        if (id == 0 && valid)
            mip5[group.xy] = float4(scaleRGB(scale.y, resolve(bottom + row)), 1);
    }
}
