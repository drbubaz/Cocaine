// The sun's shadow in the tiles of 16 x 16 pixels that lie outside the cascades' own passes: cloud shadow, traced shadow and the
// march through the depth picture (CS_ShadowRenderTiledMisc). Two programs:
// - 65de113e23fa4fdd.compute.hlsl: every pixel
// - 804b342cb4b9d1e9.compute.hlsl: every second pixel, for itself and its neighbour (EVERY_SECOND_PIXEL)
//
// Written by hand from the console code. Every value comes from the same operations in the same order as there (mad() where the
// console multiplies and adds in one step, sums of squares and dot products in the order y, x, z). Compared with the translation
// in an interpreter: the same bits in every pixel. What is laid out differently:
// - One host thread a pixel. The translation carries two pixels a thread, so it does the work of both sides of every branch either
//   of them takes and holds twice the registers.
// - The console code holds the whole program twice, for materials with and without the test against the sun's direction in front;
//   here that test decides whether the one copy runs.
// - The march's 12 samples are read in three batches of four, the later ones only by pixels that still have light.
// - The normal from the depth picture (two reads), the second depth and the second normal are made only where they are used.
// - The nine directions of the traced shadow's filter are the whole-pixel steps they come down to.
// - The buffer reads every pixel needs are started together with the pictures', so that they are waited for once.
//
// The march in two parts (bit 5 of row 15) goes on past its fourth sample when any pixel of the console's wave asks for it. The
// console's wave is 64 threads, here i >> 6, so a group-shared word and two barriers carry the answer.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[3]; };          // [1].w: first group of this part; [2].x: the raw views' byte shifts
cbuffer Cb128 : register(b128, space1) { uint4 cb128_d[40]; };     // camera, march settings
cbuffer Cb129 : register(b129, space1) { uint4 cb129_d[30]; };     // projection
cbuffer Cb130 : register(b130, space1) { uint4 cb130_d[40]; };     // cloud shadow's projection
cbuffer Cb131 : register(b131, space1) { uint4 cb131_d[10]; };     // hair
cbuffer Cb132 : register(b132, space1) { uint4 cb132_d[40]; };     // the marched depth picture's place in the heap
cbuffer Cb133 : register(b133, space1) { uint4 cb133_d[4]; };      // which tile list

ByteAddressBuffer lightBuf : register(t128, space1);
ByteAddressBuffer sizeBuf  : register(t129, space1);
ByteAddressBuffer frameBuf : register(t130, space1);
ByteAddressBuffer cloudBuf : register(t131, space1);

ByteAddressBuffer      t0  : register(t0,  space2);
ByteAddressBuffer      t1  : register(t1,  space2);
ByteAddressBuffer      t2  : register(t2,  space2);
ByteAddressBuffer      t3  : register(t3,  space2);
Texture2D<uint4>       t4  : register(t4,  space2);     // traced shadow
Texture2D<float4>      t5  : register(t5,  space2);     // its depth, half size
Texture2D<float4>      t6  : register(t6,  space2);     // depth
Texture2D<float4>      t7  : register(t7,  space2);     // depth behind
Texture2D<float4>      t8  : register(t8,  space2);     // cloud shadow
Texture2DArray<float4> t9  : register(t9,  space2);     // noise
Buffer<float4>         t10 : register(t10, space2);     // a bit a pixel
Texture2D<float4>      t11 : register(t11, space2);     // hair's waves
Texture2D<uint4>       t12 : register(t12, space2);     // .y: kind of surface
Texture2D<float4>      t13 : register(t13, space2);     // .w: material
Texture2D<float4>      t14 : register(t14, space2);
Texture2D<float4>      t15 : register(t15, space2);     // second normal
Texture2D<float4>      t16 : register(t16, space2);
Texture2D<float4>      t17 : register(t17, space2);     // normal in .yzw
Texture2D<float4>      t18 : register(t18, space2);

RWBuffer<float4>    u0 : register(u0, space2);          // tile list
RWTexture2D<float4> u1 : register(u1, space2);
RWTexture2D<float4> u2 : register(u2, space2);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);
SamplerState s2 : register(s2, space0);

groupshared uint gsGoOn;    // bit 2 * wave + (material without the facing test): some pixel asks for the march's second part

static const uint MAT_FLAGS[32] = {
    0u, 1u, 4u, 2u, 64u, 16u, 128u, 8u,
    4096u, 512u, 16384u, 32768u, 98304u, 5u, 32769u, 98305u,
    3u, 4097u, 12u, 44u, 10u, 1058u, 1570u, 576u,
    32832u, 33280u, 135168u, 135184u, 262144u, 8224u, 0u, 0u
};

float4 row(uint4 v) { return asfloat(v); }

// The console's multiply that takes 0 times anything as 0.
float mulz(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }

float dotYxz(float3 a, float3 b) { return mad(a.z, b.z, mad(a.x, b.x, a.y * b.y)); }

// Unit length; the zero vector stays zero, as with the console's multiply.
float3 unit(float3 v)
{
    const float l = dotYxz(v, v);
    return v * (l > 0.0f ? rsqrt(l) : 0.0f);
}

float3 decodeNormal(float3 c)
{
    const uint3 b = uint3(255.0f * c);
    const uint lo = (b.y << 8) | b.x;
    const uint hi = (b.z << 16) | lo;
    const float x = mad(asfloat(0x3a000801u), float(lo & 0xfffu), -1.0f);
    const float y = mad(asfloat(0x3a000801u), float((hi >> 12) & 0xfffu), -1.0f);
    const float z = (1.0f - abs(x)) - abs(y);
    const float t = saturate(-z);
    const float ny = (0.0f <= y ? -t : t) + y;
    const float nx = (0.0f <= x ? -t : t) + x;
    const float r = rsqrt(mad(z, z, mad(nx, nx, ny * ny)));
    return float3(nx * r, ny * r, r * z);
}

// The surface's normal from the depth picture: the pixel to the right and the one below (left and above at the picture's end).
float3 depthNormal(int2 px, float3 p, float4 size, float4 lens, uint bSize)
{
    const float4 m1 = asfloat(sizeBuf.Load4(0x18u + bSize));
    const float3 m2 = asfloat(sizeBuf.Load3(0x28u + bSize));
    const int2 end = int2(size.xy - 1.0f);
    const int sx = float(px.x) == size.x - 1.0f ? -1 : 1;
    const int sy = float(px.y) == size.y - 1.0f ? -1 : 1;
    const float dx = t6.Load(int3(clamp(px.x + sx, 0, end.x), clamp(px.y, 0, end.y), 0)).x;
    const float dy = t6.Load(int3(clamp(px.x, 0, end.x), clamp(px.y + sy, 0, end.y), 0)).x;
    const float nx = mad((float(px.x) + 0.5f) * 2.0f, size.z, -1.0f);
    const float ny = mad(-((float(px.y) + 0.5f) * 2.0f), size.w, 1.0f);
    const float ny2 = mad(-(float(sy) * 2.0f), size.w, ny);
    const float nx2 = mad(float(sx) * 2.0f, size.z, nx);
    const float farD = lens.y + 1.0f;
    const float zx = lens.x * rcp(farD - abs(dx));
    const float zy = lens.x * rcp(farD - abs(dy));
    // rows of the matrix from the picture to space: (lens.zw, m1.x), m1.yzw, m2
    const float3 a = float3(mad(mad(lens.z, nx2, mad(lens.w, ny, m1.x)), zx, -p.x),
                            mad(mad(m1.y, nx2, mad(m1.z, ny, m1.w)), zx, -p.y),
                            mad(mad(m2.x, nx2, mad(ny, m2.y, m2.z)), zx, -p.z));
    const float3 b = float3(mad(mad(lens.z, nx, mad(lens.w, ny2, m1.x)), zy, -p.x),
                            mad(mad(m1.y, nx, mad(m1.z, ny2, m1.w)), zy, -p.y),
                            mad(mad(m2.x, nx, mad(ny2, m2.y, m2.z)), zy, -p.z));
    const float3 c = float3(mad(b.y, a.z, -mulz(b.z, a.y)),
                            mad(b.z, a.x, -mulz(b.x, a.z)),
                            mad(b.x, a.y, -mulz(b.y, a.x)));
    const float r = rsqrt(dotYxz(c, c)) * (sx != sy ? -1.0f : 1.0f);
    const float3 g = float3(mulz(r, c.x), mulz(r, c.y), mulz(r, c.z));
    const float s = rsqrt(dotYxz(g, g));
    return float3(mulz(g.x, s), mulz(g.y, s), mulz(g.z, s));
}

// The march through the depth picture.
struct March
{
    float3 at;          // place in the picture and depth
    float3 by;          // the next step
    float t;            // its share of the ray
    float grow;         // each step is this much longer
    float jitter;
    float thick;
    float kPos, kNeg;   // how near a depth must be to stop the light: seen surfaces, and those marked by a negative depth
    float wPos, wNeg;   // how much light they stop
};

// What four samples s at depths z leave of the light.
float after4(float vis, float4 s, float4 z, float4 t, March m, float wPos, bool byThickness, float farM)
{
    const bool4 marked = 0.0f > s;
    const float4 d = abs(s);
    const float4 w = select(marked, m.wNeg, wPos);
    float4 f;
    [branch]
    if (byThickness)
    {
        f = select(abs(mad(m.thick, t, z) - d) < m.thick * t, 1.0f - w, 1.0f);
    }
    else
    {
        f = select(farM - z < select(marked, m.kNeg, m.kPos) * (farM - d), mad(select(d < z, 0.0f, -1.0f), w, 1.0f), 1.0f);
    }
    return vis * f.x * f.y * f.z * f.w;
}

#ifdef EVERY_SECOND_PIXEL
[numthreads(128, 1, 1)]
#else
[numthreads(256, 1, 1)]
#endif
void main(uint3 groupId : SV_GroupID, uint i : SV_GroupIndex)
{
    const uint sh = ud[2].x;
    const uint bLight = (sh & 3u) << 2;
    const uint bSize = sh & 12u;
    const uint bFrame = (sh >> 2) & 12u;
    const uint bCloud = (sh >> 4) & 12u;

    const uint tileAt = min(t3.Load(((cb133_d[0].x & 31u) << 3) + ((sh >> 22) & 12u)) + groupId.x + ud[1].w, 134217727u);
    const uint tile = asuint(u0.Load(tileAt).x);
    const uint tileFlags = tile >> 16;

    const uint frame = frameBuf.Load(0x5f0u + bFrame);
#ifdef EVERY_SECOND_PIXEL
    // The even or the odd pixels of a row, in turn from row to row and from frame to frame. 64 threads are 8 rows.
    const uint2 px = uint2(((tile & 255u) << 4) + (((i & 7u) << 1) | ((frame + (i >> 3)) & 1u)), (((tile >> 8) & 255u) << 4) + (i >> 3));
#else
    // 32 threads are 8 x 4 pixels, for the texture caches; 64 threads are four rows of the tile, the console's wave.
    const uint2 px = uint2(((tile & 255u) << 4) + ((i & 7u) | ((i >> 2) & 8u)),
                           (((tile >> 8) & 255u) << 4) + (((i >> 3) & 3u) | ((i >> 4) & 12u)));
#endif
    const int3 at0 = int3(px, 0);
    const float2 pxf = float2(px);

    const float4 size = asfloat(sizeBuf.Load4(0x44u + bSize));     // width, height, 1 / width, 1 / height
    const bool inside = size.x > pxf.x && size.y > pxf.y;

    const bool twoPart = (cb128_d[15].w & 32u) != 0u;
    [branch]
    if (twoPart)
    {
        if (i == 0u)
            gsGoOn = 0u;
        GroupMemoryBarrierWithGroupSync();
    }

    const float farM = asfloat(cb128_d[3].w) + 1.0f;
    const bool byThickness = ((cb128_d[15].w >> 9) & 1u) != 0u;
    Texture2D<float4> marched = ResourceDescriptorHeap[min(cb132_d[33].z & 0x7ffffffu, TITLE_LIMIT)];

    float lit = 0.0f;
    float seen = 0.0f;
    float vis = 1.0f;
    float fade = 0.0f;
    float front = 0.0f;
    bool march = false;
    bool lateSeen = false;      // seen surfaces stop light in the march's later samples too
    uint slot = 0u;
    March m = (March)0;

    [branch]
    if (inside)
    {
        const float4 e52 = t17.Load(at0);
        const float mat = t13.Load(at0).w;
        const float4 e43 = t16.Load(at0);
        const float depth = t6.Load(at0).x;
        const uint state = t12.Load(at0).y;
        const float4 e34 = t14.Load(at0);
        const float noise = t9.Load(int4(px & 63u, 0u, 0)).x;
        const float4 lens = asfloat(sizeBuf.Load4(0x08u + bSize));
        const float3 L = asfloat(lightBuf.Load3(0x110u + bLight));

        const uint kind = state & 7u;
        [branch]
        if (kind != 7u)
        {
            const float farD = lens.y + 1.0f;
            const float Z = lens.x * rcp(farD - abs(depth));

            float3 N = decodeNormal(e52.yzw);
            float mask = 1.0f - e52.x;

            const uint matId = uint(255.0f * mat) & 31u;
            uint flags = MAT_FLAGS[matId];
            bool wrap;      // the surface has its own say about its far side
            [branch]
            if ((flags & 0x2400u) == 0u)
            {
                // materials 2 to 7, 11, 12, 18 to 20, 28; 27 by the upper four bits alone
                const bool some = matId == 27u ? (uint(255.0f * e34.w) & 0xf0u) != 0u : 0.0f < e34.w;
                wrap = some && ((0x181c18fcu >> matId) & 1u) != 0u;
                flags |= some && ((0x101c189cu >> matId) & 1u) != 0u ? 16u : 0u;
            }
            else
            {
                const uint bitAt = uint(mad(size.x, pxf.y, pxf.x));
                const bool on = (asuint(t10.Load(bitAt >> 5).x) & (1u << (bitAt & 31u))) != 0u;
                const float4 R = t18.Load(at0);
                bool blend = ((uint(255.0f * e43.x) >> 6) & 1u) != 0u;
                float3 n2 = 0.0f;
                float w2 = 0.0f;
                [branch]
                if (blend)
                {
                    const float4 q = t15.Load(at0);
                    n2 = decodeNormal(q.xyz);
                    w2 = 1.0f - q.w;
                }
                if ((flags & 0x2000u) == 0u)
                {
                    // hair: 21, 22
                    const uint ry = uint(255.0f * R.y);
                    const uint id = ((ry << 8) & 0x700u) | uint(255.0f * R.x);
                    const float bend = (ry & 8u) == 0u ? R.z : 0.0f;
                    const bool known = id != 0x7ffu;
                    const bool bent = known && asfloat(0x3ca0a0a1u) < bend;
                    float3 T1 = 0.0f;
                    float3 T = 0.0f;
                    float3 B = 0.0f;
                    [branch]
                    if (known && (blend || bent))
                    {
                        const uint rec = id * 32u + ((sh >> 26) & 12u);
                        const float3 T0 = asfloat(t1.Load3(rec));
                        T1 = asfloat(t1.Load3(rec + 12u));
                        T = unit(mad(T1, -dotYxz(T0, T1), T0));
                        B = unit(float3(mad(T1.z, T0.y, -(T1.y * T0.z)),
                                        mad(T1.x, T0.z, -(T1.z * T0.x)),
                                        mad(T1.y, T0.x, -(T1.x * T0.y))));
                    }
                    if (blend)
                    {
                        float3 base = N;
                        [branch]
                        if (known && 1.0f > R.z)
                        {
                            const float4 r3 = row(cb131_d[3]);
                            const float2 s = mad(t11.SampleLevel(s0, r3.w * e34.yz, 0.0f).xy, 2.0f, -1.0f) * r3.z;
                            base = unit(mad(mad(s.x, T, s.y * B), 1.0f - R.z, N));
                        }
                        n2 = unit(mad(n2 - base, w2, base));
                    }
                    [branch]
                    if (bent)
                    {
                        const float2 ab = mad(e34.yz, 2.0f, -1.0f);
                        const float4 r5 = row(cb131_d[5]);
                        const float bite = exp2(mulz(r5.z, log2(saturate(r5.x * sqrt(mad(ab.x, ab.x, ab.y * ab.y))))));
                        const float3 v = mad(B, ab.y, T * ab.x);
                        const float3 off = mad(-v, rsqrt(dotYxz(v, v)), -T1);
                        const float3 e = mad(-bite, r5.y * off, mad(r5.y, off, T1));
                        mask = asfloat(cb131_d[4].x);
                        N = unit(mad(mad(e, rsqrt(dotYxz(e, e)), -N), bend, N));
                    }
                    wrap = false;
                }
                else
                {
                    // 29
                    flags |= 16u;
                    wrap = 0.0f < R.w;
                    blend = blend && on;
                    if (blend)
                        n2 = unit(mad(w2, n2 - N, N));
                }
                if (blend)
                    N = unit(mad(w2, n2 - N, N));
            }

            const float facing = dotYxz(L, N);      // of the light's travel: a lit side is below 0
            const bool anySide = (flags & 0x490u) != 0u;
            [branch]
            if (anySide || 0.0f <= 0.01f - facing)
            {
                seen = 1.0f;
                const float4 r0 = row(cb128_d[0]);
                const float4 r1 = row(cb128_d[1]);
                const float4 r3 = row(cb128_d[3]);
                const float2 r4 = row(cb128_d[4]).xy;
                const float2 uv = size.zw * (0.5f + pxf);
                const float a = r0.w * (r4.x + mad(uv.x, 2.0f, -1.0f));
                const float b = r1.w * (r4.y + mad(uv.y, -2.0f, 1.0f));
                const float3 dir = mad(r1.xyz, b, r0.xyz * a) - row(cb128_d[2]).xyz;

                const bool wholeTraced = (cb128_d[17].z & 2u) != 0u;
                float Zs = Z;
                [branch]
                if (mask == 0.0f && ((flags >> 6) & 1u) != 0u)
                    Zs = lens.x * rcp(farD - t7.Load(at0).x);
                const float far01 = wholeTraced ? saturate(0.1f * (Zs - 75.0f)) : 1.0f;

                float cover = 1.0f;
                [branch]
                if ((tileFlags & 8u) != 0u)
                {
                    const float2 k = asfloat(cloudBuf.Load2(0x244u + bCloud));
                    const float3 w = mad(Zs, dir, r3.xyz);
                    const float4 c0 = row(cb130_d[33]);
                    const float4 c1 = row(cb130_d[34]);
                    const float4 c2 = row(cb130_d[35]);
                    const float3 c = float3(c0.w + mad(c0.z, w.z, mad(c0.y, w.y, c0.x * w.x)),
                                            c1.w + mad(c1.z, w.z, mad(c1.y, w.y, c1.x * w.x)),
                                            c2.w + mad(c2.z, w.z, mad(c2.y, w.y, c2.x * w.x)));
                    const float2 s = abs(mad(c.xy, 2.0f, -1.0f));
                    float3 cloud = 0.0f;
                    float edge = 1.0f;
                    [branch]
                    if (s.x <= 1.0f && s.y <= 1.0f)
                    {
                        cloud = t8.SampleLevel(s1, c.xy, 1.0f).xyz;
                        edge = saturate(10.0f * (max(s.x, s.y) - 0.9f));
                    }
                    const float o = min(cloud.z, max(0.0f, mad(cloud.y, c.z, -cloud.x)));
                    const float through = saturate(exp2(asfloat(0xbfb8aa3bu) * o) + k.y);
                    cover = mad(k.x - through, edge, through);
                }

                const float jitter = frac(mad(asfloat(0x3f1e377au), float(frame & 63u), noise));

                float side = 1.0f;
                [branch]
                if (kind == 0u && wrap)
                {
                    const uint rec = (uint(255.0f * e43.w) << 8) | uint(255.0f * e43.z);
                    const uint skin = t2.Load(rec * 48u + 12u + ((sh >> 24) & 12u)) >> 16;
                    if (((t0.Load(skin * 32u + 24u + ((sh >> 28) & 12u)) >> 20) & 1u) != 0u)
                    {
                        const float q = saturate(5.0f * facing);
                        side = saturate(mad(-(q * q), mad(-2.0f, q, 3.0f), 1.0f));
                    }
                }
                cover = asfloat(0x38d1b717u) < side ? side * cover : side;

                [branch]
                if (asfloat(0x38d1b717u) < cover && (tileFlags & 0x2004u) != 0u)
                {
                    float traced;
                    [branch]
                    if (wholeTraced)
                    {
                        const float v = asfloat(0x3b808081u) * float(t4.Load(at0).x & 255u);
                        traced = saturate(v * v);
                    }
                    else
                    {
                        // Four half-size pixels around, turned one of nine ways, those near in depth.
                        const uint2 off = frameBuf.Load2(0x5fcu + bFrame);
                        const float2 third = asfloat(0x3eaaaaabu) * float2(off + px);
                        const uint n = (frame + uint(int(mad(9.0f, frac(third.y), 3.0f * frac(third.x))))) % 9u;
                        // floor(1.05 * sin), floor(-1.05 * sin), floor(1.05 * cos), floor(-1.05 * cos) of
                        // .45, .1, .25, .15, .3, .35, .2, .4, .05 turns
                        const int sp = n == 2u ? 1 : 0;
                        const int sm = -1 - sp;
                        const int cp = -int((0xb1u >> n) & 1u);
                        const int cm = -int((0x14au >> n) & 1u);
                        const int2 p = int2(px);
                        const int x1 = max(p.x + sp, 0) >> 1;
                        const int x2 = max(p.x + cm, 0) >> 1;
                        const int x3 = max(p.x + cp, 0) >> 1;
                        const int y1 = max(p.y + sp, 0) >> 1;
                        const int y2 = max(p.y + sm, 0) >> 1;
                        const int y3 = max(p.y + cp, 0) >> 1;
                        const float4 td = float4(t5.Load(int3(x2, y1, 0)).x, t5.Load(int3(x1, y3, 0)).x,
                                                 t5.Load(int3(x3, y2, 0)).x, t5.Load(int3(x2, y2, 0)).x);
                        const uint4 tv = uint4(t4.Load(int3(x2, y1, 0)).x, t4.Load(int3(x1, y3, 0)).x,
                                               t4.Load(int3(x3, y2, 0)).x, t4.Load(int3(x2, y2, 0)).x);
                        const uint mid = t4.Load(int3(p >> 1, 0)).x;
                        const float4 w = select(abs(mad(-abs(Zs), rcp(abs(td)), 1.0f)) < asfloat(0x3d99999au), 1.0f, 0.0f);
                        float4 v = asfloat(0x3b808081u) * float4(tv & 255u);
                        v = v * v;
                        const float sum = mad(v.w, w.w, mad(v.z, w.z, mad(v.x, w.x, v.y * w.y)));
                        const float weight = w.x + w.y + w.z + w.w;
                        const bool held = ((tv.x | tv.y | tv.z | tv.w | mid) & 0x2000u) != 0u;
                        const float c = asfloat(0x3b808081u) * float(mid & 255u);
                        const float r = weight == 0.0f ? (held ? 0.0f : c * c) : sum * rcp(weight);
                        traced = held ? r : saturate(r);
                    }
                    cover = traced * cover;
                }
                lit = cover;

                [branch]
                if (asfloat(0x38d1b717u) < cover)
                {
                    march = true;
                    const float4 r6 = row(cb128_d[6]);
                    const float4 r7 = row(cb128_d[7]);
                    const float4 r9 = row(cb128_d[9]);
                    const float4 r11 = row(cb128_d[11]);
                    const float4 r15 = row(cb128_d[15]);
                    const float4 r17 = row(cb128_d[17]);
                    uint how = cb128_d[15].w;

                    const float soft = saturate(mad(1.0f - far01, -2.0f, 1.0f));
                    const bool plain = soft == 0.0f;
                    const bool hard = ((state >> 3) & 1u) != 0u;
                    const bool close = plain && ((state & 3u) == 1u || hard);
                    m.kPos = close ? r11.z : mad(r7.y, soft, r6.y);
                    float amount = close ? r9.z : mad(r7.z, soft, r6.z);
                    float kFar = close ? r15.z : mad(r15.y, soft, r15.x);
                    float reach = close ? r11.y : mad(r7.x, soft, r6.x);
                    [branch]
                    if (!plain)
                    {
                        const float4 r16 = row(cb128_d[16]);
                        float s = saturate((Z - r16.x) * rcp(r16.y - r16.x));
                        s = (s * s) * mad(-2.0f, s, 3.0f);
                        kFar = mad(s, r16.z - kFar, kFar);
                        reach = mad(r16.w - reach, s, reach);
                        amount = mad(r17.x - amount, s, amount);
                    }
                    m.wNeg = sqrt(amount);
                    m.grow = close ? 1.15f : 1.25f;
                    m.jitter = jitter;

                    // The start: off the surface a little.
                    float3 P = Z * dir;
                    const float3 lift = N * Z;
                    [branch]
                    if (((state >> 6) & 1u) != 0u || close || (wrap && (flags & 0xc20u) == 0u && kind != 5u))
                    {
                        const float3 g = depthNormal(int2(px), P, size, lens, bSize);
                        float d = dotYxz(g, N);
                        d = d * d;
                        d = saturate(mad(-d, d, 1.0f)) * mad(asfloat(0x3ba3d70au), jitter, asfloat(0x3ba3d70au));
                        P = mad(d, g, mad(r6.w, lift, P));
                    }
                    else
                    {
                        P = mad(r6.w, lift, P);
                    }

                    reach = max(Z, close ? 0.4f : 2.5f) * reach;
                    if (plain)
                    {
                        reach = min(close ? 0.2f : 8.0f, reach);
                    }
                    else
                    {
                        reach = mad(mad(reach, mad(0.65f, soft, 1.0f), -8.0f), soft, 8.0f);
                        how = soft > jitter ? how & ~16u : how;
                    }
                    lateSeen = !twoPart && (how & 16u) == 0u;
                    const bool apart = ((how >> 2) & 1u) != 0u;
                    m.wPos = apart ? (hard ? 0.9f : r17.y) : m.wNeg;
                    m.kNeg = apart ? kFar : m.kPos;
                    front = 0.0f > facing ? 1.0f : 0.0f;
                    fade = saturate((kind - 3u > 1u && !close ? r9.w : 0.0125f) * Z);

                    // Its start and end in the picture.
                    const float4 v0 = row(cb128_d[31]);
                    const float4 v1 = row(cb128_d[32]);
                    const float4 v2 = row(cb128_d[33]);
                    const float4 v3 = row(cb128_d[34]);
                    const float3 E = P - L * reach;
                    const float4 e = mad(v2, E.z, mad(v1, E.y, v0 * E.x));
                    const float ew = v3.w + e.w;
                    const float2 half2 = float2((v3.x + e.x) + ew, (-v3.y - e.y) + ew) * 0.5f;
                    const float rw = rcp(ew);
                    const float endZ = (v3.z + e.z) * rw;
                    const float2 p0 = row(cb129_d[22]).zw;
                    const float2 p1 = row(cb129_d[23]).zw;
                    const float2 p2 = row(cb129_d[24]).zw;
                    const float2 p3 = row(cb129_d[25]).zw;
                    const float2 zw = p3 + mad(p2, P.z, mad(p1, P.y, p0 * P.x));
                    const float r = rcp(zw.y);
                    m.t = close ? 1.0f / 6.0f : 1.0f / 32.0f;
                    m.by = float3(mad(half2, rw, -uv), mad(r, -zw.x, endZ)) * m.t;
                    const float2 pix = size.xy * m.by.xy;
                    const float ahead = rsqrt(mad(pix.x, pix.x, pix.y * pix.y));
                    m.at = mad(m.by * (cb128_d[18].z != 0u ? 2.0f : 1.0f), ahead, float3(uv, zw.x * r));
                    const float q = endZ - m.at.z;
                    m.thick = max(abs(q), m.at.z - q);

                    float2 where[4];
                    float4 z;
                    float4 t;
                    [unroll]
                    for (uint k = 0u; k < 4u; ++k)
                    {
                        const float3 c = mad(m.by, m.jitter, m.at);
                        where[k] = c.xy;
                        z[k] = c.z;
                        t[k] = m.t;
                        m.at += m.by;
                        m.by *= m.grow;
                        m.t *= m.grow;
                    }
                    const float4 s = float4(marched.SampleLevel(s2, where[0], 0.0f).x, marched.SampleLevel(s2, where[1], 0.0f).x,
                                            marched.SampleLevel(s2, where[2], 0.0f).x, marched.SampleLevel(s2, where[3], 0.0f).x);
                    vis = after4(1.0f, s, z, t, m, m.wPos, byThickness, farM);

                    [branch]
                    if (twoPart)
                    {
                        slot = ((i >> 6) << 1) | (anySide ? 1u : 0u);
                        const float2 goal = half2 * rw;
                        const bool ask = 0.0f > t6.SampleLevel(s2, mad(goal - m.at.xy, m.jitter, m.at.xy), 0.0f).x;
                        const uint bits = WaveActiveBitOr(ask ? 1u << slot : 0u);
                        if (bits != 0u && WaveIsFirstLane())
                            InterlockedOr(gsGoOn, bits);
                    }
                }
            }
        }
    }

    [branch]
    if (twoPart)
    {
        GroupMemoryBarrierWithGroupSync();
        if (((gsGoOn >> slot) & 1u) == 0u)
            m.t = -1.0f;    // no pixel of the wave asked
    }

    [branch]
    if (march)
    {
        const float wPos = lateSeen ? m.wPos : 0.0f;
        [unroll]
        for (uint part = 0u; part < 2u; ++part)
        {
            [branch]
            if (vis != 0.0f && m.t > 0.0f)
            {
                float2 where[4];
                float4 z;
                float4 t;
                float3 last = 0.0f;
                [unroll]
                for (uint k = 0u; k < 4u; ++k)
                {
                    float3 c = mad(m.by, m.jitter, m.at);
                    // The console code goes from the 11th sample to the 12th in one step, which rounds in its own way.
                    if (part == 1u && k == 2u)
                        last = mad(m.grow * m.jitter, m.by, m.by) + m.at;
                    if (part == 1u && k == 3u && !twoPart)
                        c = last;
                    where[k] = c.xy;
                    z[k] = c.z;
                    t[k] = m.t;
                    m.at += m.by;
                    m.by *= m.grow;
                    m.t *= m.grow;
                }
                const float4 s = float4(marched.SampleLevel(s2, where[0], 0.0f).x, marched.SampleLevel(s2, where[1], 0.0f).x,
                                        marched.SampleLevel(s2, where[2], 0.0f).x, marched.SampleLevel(s2, where[3], 0.0f).x);
                vis = after4(vis, s, z, t, m, wPos, byThickness, farM);
            }
        }
        const float base = mad(vis - 1.0f, front, 1.0f);
        lit = saturate(mad(vis - base, fade, base)) * lit;
    }

    if (inside)
    {
        if (seen != 0.0f)
            lit = mad(asfloat(cb128_d[5].z), 1.0f - lit, lit);
        const float root = sqrt(lit);
        u2[px] = root.xxxx;
        u1[px] = seen.xxxx;
#ifdef EVERY_SECOND_PIXEL
        const uint2 beside = uint2(px.x ^ 1u, px.y);
        u2[beside] = root.xxxx;
        u1[beside] = seen.xxxx;
#endif
    }
}
