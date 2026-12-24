// TAA_Utilities / CS_ReconstructSurfaces, 11bbed94ee7a3243.
// Table 1 entry 2 alternates between a float copy and a uint atomic
// target. Keep the heap lookup and type the UAV inside each mode.
#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0) { uint4 ud[2]; };
cbuffer Parameters : register(b128, space1)
{
    float4 viewport;
    uint copyDepth;
};
ByteAddressBuffer tables : register(t252, space1);
Texture2D<float4> depth : register(t0, space2);
Texture2D<float4> velocity : register(t1, space2);

[WaveSize(32)]
[numthreads(8, 8, 1)]
void main(uint2 pixel : SV_DispatchThreadID)
{
    float2 v = velocity.Load(int3(pixel, 0)).xy;
    if (all(abs(v) <= 0.01f) || all(v == -10000))
        return;

    float2 uv = viewport.zw * v;
    float speed = sqrt(mad(uv.x, uv.x, uv.y * uv.y));
    if (speed == 0 || speed > 0.2f)
        return;

    // The host supplies eight times the byte offset of a dword-aligned list.
    uint entry = tables.Load((ud[1].y >> 3) + 8);
    uint index = min(entry & 0x0fffffffu, NULL_SLOT);
    bool copy = copyDepth != 0;
    float d = depth.Load(int3(pixel, 0)).x;
    if (copy)
    {
        RWTexture2D<float4> dst = ResourceDescriptorHeap[index];
        dst[pixel] = d.xxxx;
        return;
    }

    RWTexture2D<uint> dst = ResourceDescriptorHeap[index];
    uint bits = asuint(d);
    float2 pos = mad(viewport.xy, viewport.zw * ((float2(pixel) + 0.5f) + v), -0.5f);

    // A negative subpixel coordinate can round frac up to one.
    float2 f = frac(pos);
    f = select(f >= 1, asfloat(0x3f7fffff), f);

    // Mask one column at a time so left dies before right is needed.
    // A zero factor fails the strict weight test even if the row factor is NaN.
    // Unsigned bounds reject negatives. Ceil retains partial edge pixels.
    uint x = uint(int(floor(pos.x)));
    uint width = uint(ceil(viewport.x));
    float left = x < width ? 1 - f.x : 0;
    bool bottomLeft = f.y * left > 0.1f;
    float top = 1 - f.y;
    bool topLeft = top * left > 0.1f;

    float right = x + 1u < width ? f.x : 0;
    bool bottomRight = f.y * right > 0.1f;
    bool topRight = top * right > 0.1f;

    uint y = uint(int(floor(pos.y)));
    uint height = uint(ceil(viewport.y));
    bool topInBounds = y < height;
    if (and(topLeft, topInBounds))
        InterlockedMax(dst[uint2(x, y)], bits);
    if (and(topRight, topInBounds))
        InterlockedMax(dst[uint2(x + 1, y)], bits);
    bool bottomInBounds = y + 1u < height;
    if (and(bottomLeft, bottomInBounds))
        InterlockedMax(dst[uint2(x, y + 1)], bits);
    if (and(bottomRight, bottomInBounds))
        InterlockedMax(dst[uint2(x + 1, y + 1)], bits);
}
