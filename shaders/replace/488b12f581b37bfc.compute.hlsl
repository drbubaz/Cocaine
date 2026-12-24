// 488b12f581b37bfc. Reproject a 3x3 material mask and test history depth.
// One 8x8 tile per group. Both waves share the same one-pixel border.
// The two low bits of user dword 6 hold the bias of t128 in dwords.
cbuffer UserData : register(b0) { uint4 ud[2]; };
cbuffer Parameters : register(b128, space1)
{
    float4 viewport;
    float4 rejection;
    float4 reserved[4094];
};
ByteAddressBuffer projection : register(t128, space1);
Texture2D<float4> depth : register(t0, space2);
Texture2D<uint4> material : register(t1, space2);
Texture2D<uint4> previousMask : register(t2, space2);
Texture2D<float4> previousDepth : register(t3, space2);
Texture2D<float4> motion : register(t4, space2);
RWTexture2D<float4> maskTarget : register(u0, space2);
RWTexture2D<float4> rejectionTarget : register(u1, space2);

// A wave reads four rows of eight consecutive dwords per tap. A stride
// of 24 maps their starts to banks 0, 24, 16, 8 on 32-bank shared memory.
static const uint pitch = 24;
groupshared float tileDepth[10 * pitch];
groupshared uint tileMask[10 * pitch];
static const float farthest = asfloat(0xff7fffff);

float legacyMul(float a, float b)
{
    return (a == 0.0f || b == 0.0f) ? 0.0f : a * b;
}

[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint2 origin = group.xy * 8;
    float4 vp = viewport;
    // Cull invalid depths once at load time. The mask includes the border
    // even when it lies outside the viewport (texture loads return zero).
    uint2 border = origin - 1;
    uint i = lane;
    [loop]
    do
    {
        // i = 10*y + x < 100, so 103*i = 1024*y + (6*y + 103*x).
        // The remainder is at most 981, giving the exact row.
        uint row = (103 * i) >> 10;
        int2 p = border + uint2(mad(row, -10u, i), row);
        bool valid = !any(bool4(vp.xy <= float2(p), p < 0));
        // Issue both texture reads before consuming either result.
        uint bits = material.Load(int3(p, 0)).y;
        float z = valid ? depth.Load(int3(p, 0)).x : farthest;
        uint slot = mad(row, pitch - 10u, i);
        // One nibble per low-three-bit material ID, low to high:
        // 8, 1, 4, 8, 8, 1, 8, 8.
        tileMask[slot] = (0x88188418u >> ((bits & 7) * 4)) & 15;
        tileDepth[slot] = z;
        i += 64;
    } while (i < 100);
    GroupMemoryBarrierWithGroupSync();

    uint2 local = uint2(lane & 7, lane >> 3);
    uint2 pixel = origin + local;
    uint base = mad(local.y, pitch, local.x);
    uint mask = 0;
    float nearest = farthest;
    int winner = -4; // Pack the signed x offset above the two row bits.
    // Column first, strict comparison. On equal depths the first tap wins.
    [unroll]
    for (uint tap = 0; tap < 9; ++tap)
    {
        uint index = base + tap / 3 + pitch * (tap % 3);
        mask |= tileMask[index];
        float z = tileDepth[index];
        // Both coordinates are constants after unrolling.
        winner = select(z > nearest, 4 * (int(tap / 3) - 1) + int(tap % 3), winner);
        nearest = max(z, nearest);
    }

    uint2 source = select(nearest > farthest, pixel + uint2(winner >> 2, (winner & 3) - 1), 0u);
    float2 delta = motion.Load(int3(source, 0)).xy;
    uint bias = (ud[1].z & 3) * 4;
    float2 proj = asfloat(projection.Load2(8 + bias));
    delta *= any(abs(delta) > 0.01f) ? 1.0f : 0.0f;
    float2 uv = mad(vp.zw, delta, vp.zw * (float2(pixel) + 0.5f));
    float2 history = mad(uv, vp.xy, -0.5f);
    int2 start = int2(floor(history));
    float2 f = frac(history);
    f = select(f >= 1.0f, asfloat(0x3f7fffff), f);

    float offset = proj.y + 1.0f;
    precise float current = legacyMul(proj.x, rcp(offset - nearest));

    // Keep the loop to stop DXC from reassociating the sum of four weights.
    // Row first for bilinear accumulation. A disjoint mask rejects the tap
    // without reading depth. Keep the reciprocal normalization at the end.
    float threshold = rejection.y;
    float negScale = -proj.x;
    float rejected = 0.0f;
    float total = 0.0f;
    [loop]
    for (uint j = 0; j < 4; ++j)
    {
        uint2 corner = uint2(j & 1, j >> 1);
        float wx = select(corner.x != 0, f.x, 1.0f - f.x);
        float wy = select(corner.y != 0, f.y, 1.0f - f.y);
        // Both factors are finite fractions. An exact texel center
        // needs only one history tap and an exact row or column two.
        float weight = wy * wx;
        [branch]
        if (weight == 0.0f) continue;
        int2 p = start + int2(corner);
        float contribution = weight;
        [branch]
        if ((previousMask.Load(int3(p, 0)).x & mask) != 0)
        {
            float z = previousDepth.Load(int3(p, 0)).x;
            float inverse = rcp(offset - z);
            float difference = saturate(mad(negScale, inverse, current));
            contribution = select(threshold < difference, weight, 0.0f);
        }
        rejected += contribution;
        total += weight;
    }
    maskTarget[pixel] = asfloat(mask).xxxx;
    // At least one bilinear weight is >= 1/4, so the reciprocal is finite.
    rejectionTarget[pixel] = (rejected * rcp(total)).xxxx;
}
