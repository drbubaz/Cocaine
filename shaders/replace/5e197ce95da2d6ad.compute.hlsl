// 5e197ce95da2d6ad, compute: GatherRaymarchedLocalLightsClassified22, the light that lamps throw into the fog.
// For each pixel of the half size picture it walks along the part of the view ray that each lamp of the pixel's tile
// reaches (balls, spots, tubes and rectangles, with shadow maps, picture masks, measured profiles and fog volumes), adds the
// light up and writes it to the froxels too. Indirect dispatch over tiles of 8 x 4 pixels, one wave of 32 lanes each.
//
// Interface (promoted bindings, declared in the .cbvs, .srvs, .tsrvs and .tuavs beside this file):
// - b0 space0: user data; ud[1].w the group base, ud[2].x the raw view shifts (t128 bits 0-1, t129 2-3, t130 4-5, t131 6-7,
//   t3 24-25, t2 26-27, t1 28-29, t0 30-31).
// - b128..b131 space1: constant buffers. The rows of the last one (the fog volumes) are picked by index; the translation reads
//   them as raw memory from the view heap.
// - t128..t131 space1: raw buffers. t0..t21 and u0..u5 space2: views from the tables. Shadow maps and masks: the view heap.
//
// Against the translation (8,979 -> 5,287 instructions, 150 -> 43 raw loads, 135 -> 90 conditional branches; values alive per
// lane at the worst place 162 -> 84, and that number limits how many waves run at once):
// - The two copies of the march, for the two parts of a spot light's cone, are one loop that is entered twice.
// - A lamp's record, its shadow's record and its colour are the same for the whole wave. They are read once for each lamp, not
//   again at every step, and kept in uniform registers.
// - A lamp that is off for the fog or has no strength is left out at once, and so is one whose reach no lane's ray crosses.
//   The console program walks through the first kind and adds nothing.
// - At each step the fetches that need only the place (shadow, air, cover, wind, volume mask) are asked for together, while
//   the step before is still being finished. The console program waits for each in turn.
// - The mask dwords of the fog volumes are joined over the wave only where lanes differ, and those before the first and after
//   the last that a lane needs are left out. A volume's colours and noise are fetched only where its fog is not zero.
// - Little is kept across the loops: the pixel's place, its ray and three depths. The rest is worked out again where needed.
//
// The writes are the same, in the same order for each lane; the froxel's old value is read earlier in the same step.
// Rounding is not the same in the last places where factors that a whole lamp shares are multiplied once (strength, shadow
// strength, camera place + shadow place), where the phase x^-1.5 and the root in the height lookup are worked out without
// logarithms, and where the mean place of the light is taken along the ray. The reach of each lamp, the number of steps and
// their places are worked out as in the console program, and what they need is marked precise. That is nearly all of the
// program, because the light found so far decides how many steps the next lamp gets.
// One case differs on purpose: where the nearer depth falls exactly on the end of a step that is not the last, the console
// program loses the light before it (outFront); here it counts.
cbuffer UserData : register(b0, space0) { uint4 ud[3]; };             // [1].w group base, [2].x raw view shifts
cbuffer CbMedium : register(b128, space1) { float4 cbMedium[172]; };  // table 0 entry 101
cbuffer CbHeight : register(b129, space1) { float4 cbHeight[15]; };   // table 0 entry 99
cbuffer CbView   : register(b130, space1) { float4 cbView[30]; };     // table 1 entry 15
cbuffer CbFog    : register(b131, space1) { float4 cbFog[4096]; };    // table 0 entry 100: grid, range, volumes

ByteAddressBuffer skyData    : register(t128, space1);  // table 0 entry 8
ByteAddressBuffer sceneData  : register(t129, space1);  // table 0 entry 9
ByteAddressBuffer cameraData : register(t130, space1);  // table 1 entry 2
ByteAddressBuffer exposure   : register(t131, space1);  // table 0 entry 6

ByteAddressBuffer lights      : register(t0, space2);   // 512 bytes a light
ByteAddressBuffer shadows     : register(t1, space2);   // 136 bytes a shadow
ByteAddressBuffer lightColors : register(t2, space2);
ByteAddressBuffer lightReach  : register(t3, space2);
Texture3D<float4>      noiseTex      : register(t4, space2);
Buffer<float4>         volumeColors  : register(t5, space2);
Texture2D<float4>      heightTex     : register(t6, space2);
Texture3D<uint4>       volumeMasks   : register(t7, space2);
Texture3D<float4>      windTex       : register(t8, space2);
Texture2D<float4>      layerTex      : register(t9, space2);
Texture2D<float4>      coverTex      : register(t10, space2);
Texture2D<float4>      groundTex     : register(t11, space2);
Texture3D<float4>      transmitTex   : register(t12, space2);
Buffer<float4>         tileLights    : register(t13, space2);
Texture2D<float4>      depthTex      : register(t14, space2);
Texture2D<float4>      exposureTex   : register(t15, space2);
Texture2DArray<float4> blueNoiseTex  : register(t16, space2);
Buffer<float4>         tileList      : register(t17, space2);
Texture2D<float4>      halfDepthTex  : register(t18, space2);
Texture2D<float4>      halfScaleTex  : register(t19, space2);
Texture2D<float4>      extinctionTex : register(t20, space2);
Texture2D<float4>      frontDepthTex : register(t21, space2);

RWTexture3D<float4> outFroxels  : register(u0, space2);
RWTexture2D<float4> outFront    : register(u1, space2);
RWTexture2D<float4> outTotal    : register(u2, space2);
RWTexture2D<float4> outMaxSlice : register(u3, space2);
RWTexture2D<float4> outMinSlice : register(u4, space2);
RWTexture2D<float4> outMotion   : register(u5, space2);

SamplerState s0 : register(s0);
SamplerState s1 : register(s1);
SamplerState s2 : register(s2);
SamplerState s3 : register(s3);
SamplerState s4 : register(s4);
SamplerState s5 : register(s5);
SamplerComparisonState sShadow : register(s6);

#include "view_heap_layout.hlsli"

static const float kMax = 3.4028235e+38;
static const float kTiny = 1.1754944e-38;
static const float kByte = 0.003921569;

// the console program's table: four frame offsets, then the noise steps of the fog detail; all after 32 are alike
static const uint kCode[38] = {
    0u, 2u, 1u, 3u, 0u, 0u, 0u, 0x3f000000u, 0u, 0u, 0u, 0x3f000000u, 0u, 0u, 0u, 0x3f000000u,
    0x3f000000u, 0x3f000000u, 0u, 0x3f000000u, 0u, 0x3f000000u, 0u, 0x3f000000u,
    0x3f000000u, 0x3f000000u, 0x3f000000u, 0x3f000000u, 0u, 0u, 0u, 0xbf810000u,
    0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u
};

float lo16(uint x) { return f16tof32(x); }
float hi16(uint x) { return f16tof32(x >> 16); }
// 0 times anything is 0
float mul0(float a, float b) { return select(a == 0.0, 0.0, a * b); }
float dot3(float3 a, float3 b) { return mad(a.z, b.z, mad(a.x, b.x, a.y * b.y)); }
float sq3(float3 v) { return mad(v.z, v.z, mad(v.x, v.x, v.y * v.y)); }
float3 unit(float3 v) { return rsqrt(max(sq3(v), kTiny)) * v; }
// b x a
float3 crossBA(float3 a, float3 b)
{
    return float3(mad(a.z, b.y, -(a.y * b.z)), mad(a.x, b.z, -(a.z * b.x)), mad(a.y, b.x, -(a.x * b.y)));
}
float max3(float3 v) { return max(max(v.x, v.y), v.z); }

float  first(float x)  { return WaveReadLaneFirst(x); }
float2 first(float2 x) { return WaveReadLaneFirst(x); }
float3 first(float3 x) { return WaveReadLaneFirst(x); }
float4 first(float4 x) { return WaveReadLaneFirst(x); }
uint   first(uint x)   { return WaveReadLaneFirst(x); }
uint2  first(uint2 x)  { return WaveReadLaneFirst(x); }
uint3  first(uint3 x)  { return WaveReadLaneFirst(x); }
uint4  first(uint4 x)  { return WaveReadLaneFirst(x); }
bool   first(bool x)   { return WaveReadLaneFirst((uint)x) != 0u; }

// x as it is: the highest bit of `n` is never set in what is passed for it (in a froxel's number it would mean a place outside
// of the texture, where x no longer matters). The compiler does not know that, so it works out what follows from x again at
// this place, in place of keeping it in registers over the long way from where it was needed before.
uint  anew(uint x, uint n)  { return x + (n >> 31u); }
float anew(float x, uint n) { return asfloat(asuint(x) + (n >> 31u)); }

// The bits that any lane has. Joining them takes many instructions, a look whether all lanes have the same takes few.
uint wave_or(uint x)
{
    uint all1 = WaveReadLaneFirst(x);
    [branch] if (!WaveActiveAllTrue(x == all1)) all1 = WaveActiveBitOr(x);
    return all1;
}

// The part of the ray a light reaches, .x to .y; none where .x > .y.
static const float2 kNone = float2(kMax, -kMax);

// What the side of a plane through `at` that `normal` points away from leaves of a ray along N.
float2 plane_cut(float3 N, float3 at, float3 normal)
{
    float den = dot3(normal, N);
    float t = mul0(dot3(at, normal), 1.0 / den);
    bool cuts = abs(den) > 0.0;
    bool ahead = 0.0 <= den;
    return float2(select(cuts, select(ahead, t, -10000.0), kMax), select(cuts, select(ahead, 10000.0, t), -kMax));
}

float2 cut(float2 span, float2 by) { return float2(max(span.x, by.x), min(span.y, by.y)); }
float2 widen(float2 span, bool by, float t)
{
    return float2(select(by, min(span.x, t), span.x), select(by, max(span.y, t), span.y));
}

float2 sphere_span(float3 P, float3 N, float range)
{
    float b = dot3(P, N);
    float d = mad(range, range, mad(b, b, -sq3(P)));
    float r = sqrt(d);
    return float2(select(0.0 > d, kMax, b - r), select(0.0 > d, -kMax, r + b));
}

// A rectangle's half sphere, cut by its barn doors.
float2 area_span(float3 P, float3 D, float3 Traw, float3 N, float range, float2 halfSize, uint doors)
{
    float b = dot3(P, N);
    float d = mad(range, range, mad(b, b, -sq3(P)));
    float r = sqrt(d);
    float2 span = float2(b - r, r + b);
    float side0 = dot3(D, mad(span.x, N, -P));
    float side1 = dot3(D, mad(span.y, N, -P));
    float t = mul0(dot3(D, P), 1.0 / dot3(D, N));
    span = float2(select(0.0 > side0, max(span.x, t), span.x), select(0.0 > side1, min(span.y, t), span.y));
    float2 angle = float2(lo16(doors), hi16(doors));
    [branch] if (!and(3.1415927 <= angle.y, 3.1415927 <= angle.x))
    {
        float3 T = unit(Traw);
        float3 B = crossBA(T, D);
        float3 C = crossBA(B, D);
        float2 turn = mad(angle, 0.15915494, -trunc(0.15915494 * angle));
        turn = (turn - round(turn)) * 6.2831855;
        float2 sn = sin(turn), cs = cos(turn);
        float3 q = -dot3(B, D) * B;
        span = cut(span, plane_cut(N, mad(T, halfSize.y, P), mad(q, 1.0 - cs.x, mad(sn.x, C, -(D * cs.x)))));
        span = cut(span, plane_cut(N, mad(halfSize.y, -T, P), mad(q, 1.0 - cs.x, mad(-sn.x, C, -(D * cs.x)))));
        float3 p = -dot3(T, D) * T;
        span = cut(span, plane_cut(N, mad(halfSize.x, -B, P), mad(p, 1.0 - cs.y, mad(sn.y, B, -(D * cs.y)))));
        span = cut(span, plane_cut(N, mad(B, halfSize.x, P), mad(p, 1.0 - cs.y, mad(-sn.y, B, -(D * cs.y)))));
    }
    bool any = and(0.0 <= d, or(0.0 < side1, 0.0 < side0));
    return float2(select(any, span.x, kMax), select(any, span.y, -kMax));
}

// A capsule around a tube.
float2 tube_span(float3 P, float3 D, float3 N, float range, float len)
{
    float halfLen = len * 0.5;
    float3 seg = D * len;
    float ll = len * len;
    float rr = range * range;
    float3 a = mad(D, halfLen, -P);
    float3 b = -P - D * halfLen;
    float sn = dot3(seg, N);
    float sa = dot3(seg, a);
    float qa = mad(len, len, -(sn * sn));
    float qc = mad(mad(a.z, a.z, mad(a.y, a.y, a.x * a.x)), ll, mad(-sa, sa, -(rr * ll)));
    float qb = mad(dot3(a, N), ll, -(sa * sn));
    float disc = mad(qb, qb, -(qc * qa));
    float root = sqrt(disc);
    float inv = 1.0 / qa;
    float t0 = mul0(-qb - root, inv);
    float t1 = mul0(root - qb, inv);
    float h0 = mad(t0, sn, sa);
    float h1 = mad(t1, sn, sa);
    float3 e0 = select((0.0 >= h0).xxx, a, b);
    float3 e1 = select((0.0 >= h1).xxx, a, b);
    float n0 = dot3(N, e0);
    float n1 = dot3(N, e1);
    float d0 = mad(n0, n0, -(sq3(e0) - rr));
    float d1 = mad(n1, n1, -(sq3(e1) - rr));
    float2 span = kNone;
    span = widen(span, and(h0 < ll, 0.0 < h0), t0);
    span = widen(span, and(0.0 < h1, h1 < ll), t1);
    span = widen(span, 0.0 < d0, -n0 - sqrt(d0));
    span = widen(span, 0.0 < d1, sqrt(d1) - n1);
    bool any = 0.0 <= disc;
    return float2(select(any, span.x, kMax), select(any, span.y, -kMax));
}

// A spot light's cone, its cut tip and the cone in front of it: up to two parts, .xy and .zw.
float4 spot_spans(float3 P, float3 D, float3 N, float range, uint cone, uint near, uint soft)
{
    float tanA = hi16(cone) * (1.0 / lo16(cone));
    float invTan = 1.0 / tanA;
    float nearR = 1.0 / lo16(near);
    float capD = min(range, max(hi16(soft), select(or(nearR == 0.0, invTan == 0.0), 0.0, nearR * invTan)));
    float3 A = D * capD;
    float rim = capD * tanA;
    float capSq = capD * capD;
    float pp = mad(P.z, P.z, mad(P.y, P.y, P.x * P.x));
    float pa = -dot3(P, A);
    float an = dot3(A, N);
    float pn = -dot3(P, N);
    float cosSq = mul0(capSq, 1.0 / mad(rim, rim, capSq));
    float inv = 1.0 / (pa * pa);
    float scaled = mul0(capSq, inv);
    float qa = mad(cosSq, scaled, -(mul0(an, inv) * an));
    float qb = mad(scaled * pn, cosSq, -(mul0(pa, inv) * an));
    float disc = mad(qb, qb, -(mad(scaled * pp, cosSq, -1.0) * qa));
    float4 r = float4(kNone, kNone);
    [branch] if (0.0 < 0.1 + disc)
    {
        float3 Q = -A - P;
        float sr = rim * an;
        float qA = dot3(Q, A);
        float3 V = mad(an, Q, -(qA * N));
        float2 span = kNone;
        span = widen(span, sq3(V) < sr * sr, mul0(-qA, 1.0 / an));
        float root = sqrt(max(0.0, disc));
        float invQa = 1.0 / qa;
        float t0 = mul0(-qb - root, invQa);
        float t1 = mul0(root - qb, invQa);
        float h0 = mad(t0, an, pa);
        float h1 = mad(t1, an, pa);
        span = widen(span, and(0.0 <= 0.1 + h0, h0 <= capSq), t0);
        span = widen(span, and(h1 <= capSq, 0.0 <= 0.1 + h1), t1);
        float2 more = kNone;
        float2 far = kNone;
        [branch] if (!(nearR >= tanA * range))
        {
            float farD = max(capD, (1.0 / lo16(soft)) + hi16(soft));
            float h = farD - capD;
            float3 F = mad(-farD, D, -P);
            float3 H = D * h;
            float qh = dot3(Q, H);
            float hn = dot3(N, H);
            float hh = sq3(H);
            float fh = dot3(F, H);
            float invHn = 1.0 / hn;
            float s1 = rim * hn;
            float s2 = nearR * hn;
            float3 V1 = mad(hn, Q, -(qh * N));
            float3 V2 = mad(hn, F, -(fh * N));
            more = widen(more, sq3(V1) < s1 * s1, mul0(-qh, invHn));
            more = widen(more, sq3(V2) < s2 * s2, mul0(-fh, invHn));
            float dr = rim - nearR;
            float m = mad(dr, dr, hh);
            float ma = mad(hh, hh, -((hn * hn) * m));
            float mc = mad(sq3(Q), hh, mad(dr + dr, qh, -(hh * rim)) * rim);
            float mb = mad((dr * rim) * hh, hn, mad(hh * hh, dot3(N, Q), -((m * qh) * hn)));
            float md = mad(mb, mb, -(mad(mc, hh, -((qh * qh) * m)) * ma));
            [branch] if (0.0 < md)
            {
                float mr = sqrt(md);
                float mi = 1.0 / ma;
                float u0 = mul0(-mb - mr, mi);
                float u1 = mul0(mr - mb, mi);
                float g0 = mad(u0, hn, qh);
                float g1 = mad(u1, hn, qh);
                more = widen(more, and(g0 < hh, 0.0 < g0), u0);
                more = widen(more, and(0.0 < g1, g1 < hh), u1);
            }
            float3 W = D * (range - farD);
            float ww = sq3(W);
            float wf = dot3(W, F);
            float wn = dot3(W, N);
            float ka = mad(wn, -wn, ww);
            float kb = mad(dot3(F, N), ww, -(wf * wn));
            float kc = mad(sq3(F), ww, mad(-wf, wf, -((nearR * nearR) * ww)));
            float kd = mad(kb, kb, -(kc * ka));
            [branch] if (0.0 < kd)
            {
                float kr = sqrt(kd);
                float ki = 1.0 / ka;
                float wi = 1.0 / wn;
                float u0 = mul0(-kb - kr, ki);
                float u1 = mul0(kr - kb, ki);
                float g0 = mad(u0, wn, wf);
                float g1 = mad(u1, wn, wf);
                float c0 = mul0(select(0.0 <= g0, ww, 0.0) - wf, wi);
                float c1 = mul0(select(0.0 <= g1, ww, 0.0) - wf, wi);
                far = widen(far, and(g0 < ww, 0.0 < g0), u0);
                far = widen(far, and(0.0 < g1, g1 < ww), u1);
                far = widen(far, abs(mad(c0, ka, kb)) < kr, c0);
                far = widen(far, abs(mad(c1, ka, kb)) < kr, c1);
            }
        }
        float dr2 = mad(range, range, mad(pn, pn, -pp));
        float br = sqrt(dr2);
        float2 ball = float2(select(0.0 < dr2, -pn - br, kMax), select(0.0 < dr2, br - pn, -kMax));
        // touching parts become one
        bool joinA = 0.001 > abs(max(span.x, more.x) - min(span.y, more.y));
        span = widen(span, joinA, more.x);
        span = widen(span, joinA, more.y);
        more = float2(select(joinA, kMax, more.x), select(joinA, -kMax, more.y));
        bool joinB = 0.001 > abs(max(span.x, far.x) - min(span.y, far.y));
        r.x = max(select(joinB, min(span.x, far.x), span.x), ball.x);
        r.y = min(select(joinB, max(span.y, far.y), span.y), ball.y);
        r.z = max(select(joinB, more.x, min(more.x, far.x)), ball.x);
        r.w = min(select(joinB, more.y, max(more.y, far.y)), ball.y);
    }
    return r;
}

// Brightness windows of a light: to zero at its range, and none right at its middle.
float window(float d2, float invRange2)
{
    float e = d2 * invRange2;
    float a = saturate(mad(-e, e, 1.0));
    return a * a;
}

// ---- one light, the same in every lane, kept in uniform registers ----
struct Lamp
{
    uint   at;            // where its record starts
    uint   flags;         // the kind in the two highest bits (0 sphere, 1 spot, 2 tube, 3 rectangle), switches, levels of its profile << 8, planes
    float3 P, D, T;       // place, axis, sideways
    float  r2, invRange2;
    float2 cone, fade;    // brightness with the angle and with the distance: scale, offset
    float4 own;           // spot: slope and start of its dark ring, the ring's radii; tube: length, radius; sphere: -, radius; rectangle: half sides, other barn doors
    float2 back;          // how far the source lies behind; spot: how far it reaches along its axis
    float3 color;         // with its strength
    float  g;             // how much of it the fog scatters forwards
    uint   gobo, ies;     // heap places of its two masks, 0 for none
};

uint lamp_kind(Lamp l) { return l.flags >> 30u; }

struct Shadow
{
    uint   map;           // place in the heap, 1 << 24 a cube's faces, 1 << 25 two of them in one, 1 << 31 there is none
    float3 rowX, rowY, rowZ, shift;
    float  scale, bias, strength;
};

// The light that comes through its shadow map.
float shadow_sample(Shadow s, float3 rel)
{
    float3 p = s.shift + rel;
    float3 q = float3(dot3(s.rowX, p), dot3(s.rowY, p), dot3(s.rowZ, p));
    float lit;
    [branch] if ((s.map & 0x1000000u) != 0u)
    {
        // six faces in an array
        float d2 = mad(q.z, q.z, mad(q.y, q.y, q.x * q.x));
        q = -q;
        float3 a = abs(q);
        bool isZ = and(a.z >= a.x, a.z >= a.y);
        bool isY = a.y >= a.x;
        float k = 1.0 / abs(select(isZ, q.z, select(isY, q.y, q.x)) * 2.0);
        float u = mad(k, select(isZ, select(q.z < 0.0, -q.x, q.x), select(isY, q.x, select(q.x < 0.0, q.z, -q.z))), 0.5);
        float v = mad(k, select(isZ, -q.y, select(isY, select(q.y < 0.0, -q.z, q.z), -q.y)), 0.5);
        uint face = select(isZ, select(q.z < 0.0, 5u, 4u), select(isY, select(q.y < 0.0, 3u, 2u), select(q.x < 0.0, 1u, 0u)));
        Texture2DArray<float4> map = ResourceDescriptorHeap[s.map & 0xffffffu];
        lit = map.SampleCmpLevelZero(sShadow, float3(u, v, (float)(face >> ((s.map >> 25u) & 1u))), mad(s.scale, sqrt(d2), -s.bias));
    }
    else
    {
        float inv = 1.0 / q.z;
        float2 uv = float2(mad(mul0(q.x, inv), -0.5, 0.5), mad(mul0(q.y, inv), 0.5, 0.5));
        Texture2D<float4> map = ResourceDescriptorHeap[s.map & 0xffffffu];
        lit = map.SampleCmpLevelZero(sShadow, uv, mad(s.scale, sqrt(sq3(p)), -s.bias));
    }
    return lit;
}

float shadow_factor(Shadow s, float lit)
{
    float a = mad(-1.0 + lit, s.strength, 1.0);
    return mad(-1.0 + a, s.strength, 1.0);
}

// arc cosine of the angle between two sides of the rectangle
float arc(float c)
{
    float a = abs(c);
    float p = mad(mad(mad(mad(mad(-0.0043601324, a, 0.019467467), a, -0.045130268), a, 0.08797309), a, -0.21453293), a, 1.5707964);
    float s = sqrt(1.0 - a);
    return select(-0.0 > c, p * s, mad(-p, s, 3.1415927));
}

// b x a, of length one
float3 side(float3 a, float3 b) { return unit(crossBA(a, b)); }

// The place on a tube that is closest to rel.
float3 tube_near(Lamp l, float3 rel)
{
    float3 seg = l.own.x * l.D;
    float3 start = mad(l.D, -(0.5 * l.own.x), l.P);
    float t = saturate(dot3(rel - start, seg) * (1.0 / sq3(seg)));
    return mad(t, seg, start);
}

// the cosine between the way to a light and the ray
float along(float3 L, float d2, float3 R, float invR)
{
    return dot3(R, L) * (invR * rsqrt(max(d2, kTiny)));
}

// How bright one light is at one place (.x), without the strength that its colour holds, and the cosine between the way to it
// and the ray (.y).
float2 lamp_shine(Lamp l, float3 rel, float3 R, float invR)
{
    float power, cosine;
    float3 L = l.P - rel;
    float d2 = sq3(L);
    [branch] if (lamp_kind(l) == 1u)
    {
        float axis = dot3(L, l.D);
        float ahead = -axis;
        float ring = sqrt(sq3(mad(l.D, axis, -L)));
        float t = saturate(max(0.0, ahead - l.own.y) * l.own.x);
        ring = saturate(mad((t * t) * (l.own.z - l.own.w), mad(t, -2.0, 3.0), l.own.w) * ring);
        float3 q = mad(l.back.x, l.D, L);
        float c = saturate(ahead * rsqrt(max(d2, kTiny)));
        float p = ((window(d2, l.invRange2) * select(l.back.y >= ahead, 1.0, 0.0)) * saturate(mad(d2, l.fade.x, l.fade.y)));
        c = saturate(mad(c, l.cone.x, l.cone.y));
        float c2 = c * c;
        float q2 = sq3(q);
        p = (p * c) * mad(c2 * c2, mad(-c, c, mad(-c, c, 3.0)), mad(c, -c, c));
        p = p * mad(-(ring * ring), mad(ring, -2.0, 3.0), 1.0);
        power = p * mul0(l.r2, 1.0 / (q2 + l.r2));
        cosine = along(q, q2, R, invR);
    }
    else [branch] if (lamp_kind(l) == 0u)
    {
        float p = window(d2, l.invRange2) * saturate(mad(d2, l.fade.x, l.fade.y));
        power = mul0(p, 1.0 / d2);
        cosine = along(L, d2, R, invR);
    }
    else [branch] if (lamp_kind(l) == 2u)
    {
        L = tube_near(l, rel) - rel;
        d2 = sq3(L);
        float p = window(d2, l.invRange2) * saturate(mad(l.fade.x, d2, l.fade.y));
        power = p * mul0(l.r2, 1.0 / d2);
        cosine = along(L, d2, R, invR);
    }
    else
    {
        power = 0.0;
        cosine = along(L, d2, R, invR);
        [branch] if (-0.0 > dot3(L, l.D))
        {
            float3 B = crossBA(l.T, l.D);
            float u = -dot3(B, L);
            float w = -dot3(l.T, L);
            // the nearest places on the two pairs of sides, for the barn doors
            float3 a = mad(-select(0.0 <= w, l.own.x, -l.own.x), l.T, mad(-u, B, -L));
            float ca = dot3(l.T, rsqrt(max(sq3(a), kTiny)) * a);
            ca = saturate(mad(select(0.0 <= w, -ca, ca), l.cone.x, l.cone.y));
            a = mad(-select(0.0 <= u, l.own.y, -l.own.y), B, mad(-w, l.T, -L));
            float cb = dot3(B, rsqrt(max(sq3(a), kTiny)) * a);
            cb = saturate(mad(select(0.0 <= u, -cb, cb), l.own.z, l.own.w));
            float e = d2 * l.invRange2;
            float w2 = (saturate(mad(-e, e, 1.0)) * ca) * cb;
            float p = (saturate(mad(d2, l.fade.x, l.fade.y)) * ((-2.0 * ca) + 3.0)) * mad(cb, -2.0, 3.0);
            p = p * (w2 * w2);
            // the solid angle of the rectangle: its four corners in turn, and the angles between the sides
            float3 k = mad(l.T, l.own.x, -(B * l.own.y));
            float3 c0 = unit(mad(-B, l.own.y, mad(l.own.x, -l.T, L)));
            float3 c1 = unit(k + L);
            float3 n0 = side(c1, c0);
            float3 c2 = unit(mad(B, l.own.y, mad(l.T, l.own.x, L)));
            float3 n1 = side(c2, c1);
            float angle = -6.2831855 + arc(dot3(n0, n1));
            c1 = unit(L - k);
            c2 = side(c1, c2);
            angle = angle + arc(dot3(n1, c2));
            c0 = side(c0, c1);
            angle = angle + arc(dot3(c2, c0));
            angle = angle + arc(dot3(c0, n0));
            power = p * max(0.0, angle);
        }
    }
    return float2(power, cosine);
}

// Where a light's two masks are looked up: the way to it in its own axes.
float3 mask_place(Lamp l, float3 L, float3 rel)
{
    float3 B = crossBA(l.T, l.D);
    float3 v = L;
    float z = 0.0;
    [branch] if (lamp_kind(l) == 1u)
    {
        v = -mad(l.back.x, l.D, L);
        z = -dot3(L, l.D) - l.back.x;
    }
    else [branch] if (lamp_kind(l) == 0u)
        v = rsqrt(max(sq3(L), kTiny)) * L;
    else [branch] if (lamp_kind(l) == 2u)
    {
        float3 on = tube_near(l, rel);
        v = mad(l.back.x, l.P - on, on - rel);
    }
    else
        v = -L;
    float3 m = float3(dot3(B, v), dot3(l.T, v), dot3(l.D, v));
    [branch] if ((lamp_kind(l) & 1u) == 0u) m.y = -m.y;
    [branch] if (lamp_kind(l) == 1u) m.z = z;
    [branch] if (lamp_kind(l) == 3u) m.z = -m.z;
    return m;
}

// The part of a light's record that only its two masks need.
struct MaskRecord
{
    uint  w40, w52, w64, w100;
    uint2 w80;
    uint3 w112;
};

// What a light's two masks and their record say, asked for some time before it is used.
struct Masks
{
    float3 g0, g1, g2, g3;   // the picture in front of it, a spot light's at four places along the step
    float3 profile;          // its measured profile
    float  d2;
    uint   tint, slope, start, strength;
};

float3 spot_gobo(Texture2D<float4> map, float3 a, float3 b, float2 size, float2 tangent, float t)
{
    float3 c = mad(0.25 * t, b, a);
    float2 at = mad(size, c.xy * (tangent.x / (c.z * tangent.y)), 0.5);
    return map.SampleLevel(s3, at, 0.0).xyz;
}

Masks ask_masks(Lamp l, MaskRecord r, float3 R, float jitter, float s, float len, float at)
{
    Masks m = (Masks)0;
    float3 rel = at * R;
    float3 L = l.P - rel;
    uint kind = lamp_kind(l);
    float3 where = mask_place(l, L, rel);
    m.d2 = sq3(kind == 2u ? tube_near(l, rel) - rel : L);
    [branch] if (l.gobo != 0u)
    {
        uint heap = min(l.gobo, TITLE_LIMIT);
        m.tint = r.w64;
        m.slope = r.w52;
        m.start = r.w100;
        [branch] if (kind == 1u)
        {
            float3 B = crossBA(l.T, l.D);
            float3 a = l.P - s * R;
            float3 b = l.P - (len + s) * R;
            float3 la = float3(dot3(B, a), -dot3(l.T, a), dot3(l.D, a));
            float3 lb = float3(dot3(B, b) - la.x, dot3(l.T, a) - dot3(l.T, b), dot3(l.D, b) - la.z);
            Texture2D<float4> map = ResourceDescriptorHeap[heap];
            float2 size = float2(lo16(r.w112.x), hi16(r.w112.x)) * 0.5;
            float2 tangent = float2(lo16(r.w40), hi16(r.w40));
            m.g0 = spot_gobo(map, la, lb, size, tangent, jitter);
            m.g1 = spot_gobo(map, la, lb, size, tangent, 1.0 + jitter);
            m.g2 = spot_gobo(map, la, lb, size, tangent, 2.0 + jitter);
            m.g3 = spot_gobo(map, la, lb, size, tangent, 3.0 + jitter);
        }
        else [branch] if (kind == 3u)
        {
            float inv = (1.0 / (1.0 - where.z)) * 0.5;
            Texture2D<float4> map = ResourceDescriptorHeap[heap];
            m.g0 = map.SampleLevel(s1, float2(mad((where.x * hi16(r.w80.x)) * lo16(r.w112.x), inv, 0.5), mad(-((where.y * lo16(r.w80.x)) * hi16(r.w112.x)), inv, 0.5)), 0.0).xyz;
        }
        else
        {
            TextureCube<float4> map = ResourceDescriptorHeap[heap];
            m.g0 = map.SampleLevel(s1, where, 0.0).xyz;
        }
    }
    [branch] if (l.ies != 0u)
    {
        uint heap = min(l.ies, TITLE_LIMIT);
        m.strength = r.w80.y;
        [branch] if ((kind & 1u) != 0u)
        {
            float inv = 1.0 / (kind == 1u ? 1.0 + where.z : 1.0 - where.z);
            float mips = (float)((l.flags >> 8u) & 15u);
            float lod = kind == 1u ? lo16(r.w80.x) * where.z : (-0.5 * where.z) * (hi16(r.w80.x) + lo16(r.w80.x));
            Texture2D<float4> map = ResourceDescriptorHeap[heap];
            m.profile = map.SampleLevel(s0, float2(mad(where.x * lo16(r.w112.y), inv, lo16(r.w112.z)), mad(-(where.y * hi16(r.w112.y)), inv, hi16(r.w112.z))), mips * saturate(lod)).xyz;
        }
        else
        {
            TextureCube<float4> map = ResourceDescriptorHeap[heap];
            m.profile = map.SampleLevel(s4, where, 40.0 * l.own.y).xyz;
        }
    }
    return m;
}

float3 mask_color(Lamp l, Masks m)
{
    float3 color = l.color;
    [branch] if (l.gobo != 0u)
    {
        float3 g = m.g0;
        [branch] if (lamp_kind(l) == 1u) g = 0.25 * (m.g3 + (m.g2 + (m.g1 + g)));
        [branch] if ((m.tint & 0xffffffu) != 0u)
            g = saturate(mad(kByte, (float3)(uint3(m.tint, m.tint >> 8u, m.tint >> 16u) & 255u), 1.0 - g.y)) * g.x;
        float a = saturate(mad(lo16(m.slope), m.d2, asfloat(m.start)));
        color = mad(a, 1.0 - g, g) * color;
    }
    [branch] if (l.ies != 0u)
        color = color * mad(kByte * (float)((m.strength >> 9u) & 255u), -1.0 + m.profile, 1.0);
    return color;
}

// ---- the fog at one place ----
struct Fog
{
    float3 air;       // light scattered by the air
    float3 haze;      // and by all the rest
    float3 loss;      // light lost on the way
    float  total;     // of the scattering, for the means below
    float  forward;   // how strongly it scatters forwards
    float  grain, low, high;   // the fine noise: size, floor, height
    float  lamps;     // how much of it lets certain lights through
};

// One of them: a bent and tapering box or ball that thins out towards its sides.
void fog_volume(inout Fog f, uint index, float at, float3 R)
{
    uint row = index * 9u + 2u;
    float4 r4 = cbFog[row], r0 = cbFog[row + 5u], r1 = cbFog[row + 6u], r2 = cbFog[row + 7u];
    float3 c = at * R - r4.xyz;
    float3 g = mad(r2.xyz, c.z, mad(r1.xyz, c.y, r0.xyz * c.x));
    float4 r3 = cbFog[row + 8u];
    uint fall = asuint(r4.w);
    uint4 e = asuint(cbFog[row + 1u]);
    float bz = select(or(r3.z < 0.0, r3.z > 0.0), r3.z, 0.0001);
    float h = mad(-r3.z, g.y, mad(r3.y, g.z, 1.0));
    float y = (sqrt(mad(4.0 * g.y, bz, h * h)) - h) * (1.0 / (bz + bz));
    float z = mul0(g.z, 1.0 / mad(y, r3.z, 1.0));
    float x = mul0(g.x, 1.0 / mad(r3.x, z, mad(y, r3.w, 1.0)));
    bool box = ((e.w >> 2u) & 1u) == 1u;
    float ball = sqrt(mad(x, x, mad(z, z, y * y)));
    float dx = select(box, abs(x), ball), dy = select(box, abs(y), ball), dz = select(box, abs(z), ball);
    float a = kByte * saturate(exp2(log2(saturate(mad(r0.w, -dx, r0.w))) * hi16(fall)));
    a = a * saturate(exp2(log2(saturate(mad(r1.w, -dy, r1.w))) * lo16(fall)));
    a = a * saturate(exp2(log2(saturate(mad(r2.w, -dz, r2.w))) * hi16(e.w)));
    a = a * (float)(asuint(cbFog[row + 4u].w) & 255u);
    // the cells a volume is listed in reach further than its fog: outside of the fog there is nothing more to do
    [branch] if (a != 0.0)
    {
        float base = lo16(e.y), gain = hi16(e.y);
        uint4 p = asuint(cbFog[row + 2u]);
        float3 haze = volumeColors.Load(index << 1u).xyz;
        float3 loss = volumeColors.Load((index << 1u) | 1u).xyz;
        float amount = a;
        [branch] if (!or(0.0 == base, 10000.0 <= gain))
        {
            float n = noiseTex.SampleLevel(s4, float3(mad(hi16(p.x), x, lo16(p.x)), mad(hi16(p.w), y, hi16(p.y)), mad(lo16(p.w), z, lo16(p.y))), 0.0).x;
            float o = saturate(mad(n, gain, base));
            amount = saturate(((-1.0 + a) + o) * abs(1.0 / o));
        }
        haze = amount * haze;
        loss = amount * loss;
        float total = max3(haze);
        uint q = asuint(cbFog[row + 3u].w);
        float forward = total * hi16(e.z);
        float low = total * hi16(q);
        float high = total * lo16(q);
        float grain = total * lo16(p.z);
        [branch] if ((e.w & 3u) != 0u)
        {
            // it takes the place of the fog that was there
            f.air = (1.0 - a) * f.air;
            haze = (haze - f.haze) * a;
            loss = (loss - f.loss) * a;
            total = (total - f.total) * a;
            forward = (forward - f.forward) * a;
            low = (low - f.low) * a;
            high = (high - f.high) * a;
            grain = (grain - f.grain) * a;
        }
        f.haze += haze;
        f.loss += loss;
        f.total += total;
        f.forward += forward;
        f.low += low;
        f.high += high;
        f.grain += grain;
        float lamps = 0.032258064 * (float)((e.w >> 3u) & 31u);
        f.lamps = mad(mad(0.032258064 * (float)((e.w >> 8u) & 31u), f.lamps - lamps, lamps - f.lamps), a, f.lamps);
    }
}

// The fog volumes any lane is inside of. Every lane walks through all of them, as on the console.
// `inside` has a bit for each of the five mask dwords that is not empty.
void fog_volumes(inout Fog f, uint inside, uint kept, uint slice, float at, float3 R)
{
    uint word = 0u, last = 0u;
    [branch] if (WaveActiveAnyTrue(inside > 1u))
    {
        uint used = WaveActiveBitOr(inside);
        word = firstbitlow(used);
        last = firstbithigh(used);
    }
    uint mask = volumeMasks.Load(int4(kept & 8191u, (kept >> 13u) & 8191u, slice + word, 0)).x;
    [loop] for (;;)
    {
        // the next dword is asked for before the volumes of this one are walked through
        uint next = 0u;
        [branch] if (word < last)
        {
            uint cell = anew(kept, word);
            next = volumeMasks.Load(int4(cell & 8191u, (cell >> 13u) & 8191u, slice + word + 1u, 0)).x;
        }
        uint bits = wave_or(mask);
        [loop] while (bits != 0u)
        {
            uint index = firstbitlow(bits) + (word << 5u);
            bits &= bits - 1u;
            fog_volume(f, index, anew(at, index), R);
        }
        if (word >= last) break;
        ++word;
        mask = next;
    }
}

// The noise steps of the console program's table.
float3 noise_step(uint at) { return asfloat(uint3(kCode[min(at, 37u)], kCode[min(at + 1u, 37u)], kCode[min(at + 2u, 37u)])); }

// One of the ten places at which a light's strength is looked at beforehand.
void probe(Lamp l, float3 q, float soft, inout float bright, inout float near)
{
    float d2 = sq3(q);
    bright = mad(l.r2, 1.0 / (soft + d2), bright);
    near = mad(window(d2, l.invRange2), saturate(10000.0 * d2), near);
}

void probe_tube(Lamp l, float3 start, float3 seg, float inv, float3 q, inout float bright, inout float near)
{
    float t = saturate(dot3(q, seg) * inv);
    probe(l, mad(t, seg, start) - l.P, 0.0, bright, near);
}

// How many steps a light is worth: its strength at ten places of its part of the ray.
float guess_steps(Lamp l, uint w16, uint quality, float beam, float4 color, float volumetric, float3 N, float first0, float from, float to,
                  float start, float end, float range, float3 T, float loss, float glow)
{
    float len = to - from;
    float light = ((color.w * loss) * mad(0.0721, color.z, mad(0.2125, color.x, 0.7154 * color.y))) * f16tof32(32736u & (w16 >> 17u));
    float power;
    [branch] if (lamp_kind(l) == 3u)
    {
        float3 seg = len * N;
        float t = saturate(dot3(l.P - from * N, seg) * (1.0 / sq3(seg)));
        float d2 = sq3(mad(t, seg, from * N) - l.P);
        power = (window(d2, l.invRange2) * mul0(light, 1.0 / d2)) * saturate(10000.0 * d2);
    }
    else
    {
        float near = 0.0, bright = 0.0;
        [branch] if (lamp_kind(l) == 2u)
        {
            float3 start0 = mad(l.own.x * 0.5, -l.D, l.P);
            float3 seg = l.D * l.own.x;
            float inv = 1.0 / sq3(seg);
            float step = 0.11111111 * len;
            probe_tube(l, start0, seg, inv, mad(mad(step, 0.0, from), N, -start0), bright, near);
            probe_tube(l, start0, seg, inv, mad(mad(step, 1.0, from), N, -start0), bright, near);
            probe_tube(l, start0, seg, inv, mad(mad(step, 2.0, from), N, -start0), bright, near);
            probe_tube(l, start0, seg, inv, mad(mad(step, 3.0, from), N, -start0), bright, near);
            probe_tube(l, start0, seg, inv, mad(mad(step, 4.0, from), N, -start0), bright, near);
            probe_tube(l, start0, seg, inv, mad(mad(step, 5.0, from), N, -start0), bright, near);
            probe_tube(l, start0, seg, inv, mad(mad(step, 6.0, from), N, -start0), bright, near);
            probe_tube(l, start0, seg, inv, mad(mad(step, 7.0, from), N, -start0), bright, near);
            probe_tube(l, start0, seg, inv, mad(mad(step, 8.0, from), N, -start0), bright, near);
            probe_tube(l, start0, seg, inv, mad(mad(step, 9.0, from), N, -start0), bright, near);
        }
        else
        {
            float soft = select(lamp_kind(l) == 1u, l.r2, 0.0);
            probe(l, from * N - l.P, soft, bright, near);
            probe(l, mad(mad(0.11111111, len, from), N, -l.P), soft, bright, near);
            probe(l, mad(mad(0.22222222, len, from), N, -l.P), soft, bright, near);
            probe(l, mad(mad(0.33333334, len, from), N, -l.P), soft, bright, near);
            probe(l, mad(mad(0.44444445, len, from), N, -l.P), soft, bright, near);
            probe(l, mad(mad(0.5555556, len, from), N, -l.P), soft, bright, near);
            probe(l, mad(mad(0.6666667, len, from), N, -l.P), soft, bright, near);
            probe(l, mad(mad(0.7777778, len, from), N, -l.P), soft, bright, near);
            probe(l, mad(mad(0.8888889, len, from), N, -l.P), soft, bright, near);
            probe(l, mad(len + from, N, -l.P), soft, bright, near);
        }
        power = ((0.010000001 * volumetric) * light) * bright;
        power = power * near;
        [branch] if (lamp_kind(l) == 1u)
        {
            // and how squarely the ray crosses its beam
            float3 a1 = to * N - l.P;
            float3 a0 = first0 * N - l.P;
            float l0 = sqrt(sq3(a0));
            float3 m = mad((to - first0) * N, mul0(l0, 1.0 / (sqrt(sq3(a1)) + l0)), a0);
            m = m * rsqrt(max(sq3(m), kTiny));
            float c = saturate(mad(l.cone.x, saturate(dot3(l.D, m)), l.cone.y));
            float c2 = c * c;
            float s = mad(c2 * c2, mad(-2.0, c2, 3.0), mad(c, -c, c)) * c;
            s = s * s;
            power = power * max(0.001, s * s);
        }
    }
    float3 b0 = l.P - from * N;
    float3 b1 = l.P - to * N;
    float most = (0.031746034 * max(4.0, min(ceil(100.0 * range), mad(sqrt(saturate(0.2 * start)), -20.0, 32.0)))) * (float)((quality >> 10u) & 63u);
    float c0 = dot3(rsqrt(max(sq3(b0), kTiny)) * b0, N);
    float c1 = dot3(rsqrt(max(sq3(b1), kTiny)) * b1, N);
    float seen = (power * beam) * (0.028647885 * (1.0 / exp2(1.5 * log2(mad(max(abs(c0), abs(c1)), -1.6, 1.6400001)))));
    seen = ((1.0 - exp2((-1.442695 * loss) * max(0.0, end - start))) * seen) * (1.0 / max(1e-06, loss));
    float share = max(max(seen * T.x, seen * T.y), seen * T.z);
    share = saturate(share * (1.0 / glow));
    return max(2.0, round(most * sqrt(sqrt((share * share) * mad(-2.0, share, 3.0)))));
}

// Where a step is.
struct Place
{
    float3 pos;              // in the world
    float  radius, height;   // from the middle of the planet and above its ground
    float2 bank;             // on the map of the fog banks
    float  sway;             // how far the wind bends the layer of fog here
};

Place place_of(float at, float3 R, float2 planet, float layerTop)
{
    Place p;
    p.pos = mad(at, R, -cbView[12].xyz);
    p.radius = sqrt(sq3(float3(p.pos.xy - planet, cbMedium[145].z + p.pos.z)));
    p.height = p.radius - cbMedium[145].z;
    float lean = saturate(mul0(-p.height, 1.0 / cbMedium[62].x) + 1.0);
    p.bank = mad(cbMedium[132].zw, lean, p.pos.xy);
    p.sway = select(layerTop > p.pos.z, cbMedium[123].w * saturate(mad(at, cbMedium[164].x, cbMedium[164].y)), 0.0);
    return p;
}

uint volume_slice(float at, float sliceScale)
{
    return (uint)(32.0 * saturate((at - cbFog[1].x) * sliceScale)) * 6u;
}

// What a step asks for that needs only its place. It is asked for while the step before is still being finished, so that nobody
// has to wait for it.
struct Asked
{
    float  lit;
    float3 airScatter, airLoss;
    float2 wind;
    float  cover;
    uint   inside;
};

Asked ask(Shadow sh, float at, float3 R, float2 planet, float layerTop, uint2 grid, float sliceScale)
{
    Asked a;
    a.lit = 1.0;
    [branch] if ((int)sh.map >= 0)
        a.lit = shadow_sample(sh, at * R);
    Place p = place_of(at, R, planet, layerTop);
    float up = sqrt(saturate(0.00025 * p.height));
    a.airScatter = heightTex.SampleLevel(s1, float2(up, 0.375), 0.0).xyz;
    a.airLoss = heightTex.SampleLevel(s1, float2(up, 0.625), 0.0).xyz;
    a.cover = coverTex.SampleLevel(s2, mad(p.bank, cbMedium[63].x, 0.5), 0.0).x;
    a.inside = volumeMasks.Load(int4(grid, 5u + volume_slice(at, sliceScale), 0)).x;
    a.wind = 0.0;
    [branch] if (0.0 < p.sway)
        a.wind = windTex.SampleLevel(s2, mad(cbMedium[165].z, p.pos, cbMedium[127].xyz), 0.0).xy;
    return a;
}

// How far along the light's part of the ray the step ends that is x of all steps.
float step_share(float x, float bend)
{
    return saturate(select(1.0 > x, x * (1.0 / mad(bend, 1.0 - x, x)), 1.0));
}

// The pixel of a lane, at half resolution.
// (Asked for again wherever it is needed: the lane's number costs next to nothing.)
uint2 lane_pixel(uint tile)
{
    uint lane = WaveGetLaneIndex();
    return uint2(((tile << 3u) & 2040u) + (lane & 7u), ((tile >> 6u) & 1020u) + ((lane >> 3u) & 3u));
}

// The middle of the full pixel that was taken for it.
uint2 full_pixel(uint2 pixel, uint pick)
{
    return pixel * 2u + uint2(select(or(pick == 1u, pick == 2u), 1u, 0u), select(or(pick == 2u, pick == 3u), 1u, 0u));
}
float2 pixel_uv(uint2 pixel, uint pick) { return cbMedium[27].xy * (0.5 + (float2)full_pixel(pixel, pick)); }

float slice_of(float depth, float3 curve) { return log2(mad(saturate(depth * curve.z), curve.y, 1.0)); }

[numthreads(32, 1, 1)]
[WaveSize(32)]
void main(uint3 group : SV_GroupID)
{
    uint tile = first(asuint(tileList.Load(asuint(cbMedium[151].x) * asuint(cbMedium[151].y) * 22u + group.x + ud[1].w).x));
    uint shifts = ud[2].x;
    uint skyAt = (shifts << 2u) & 12u;
    uint sceneAt = shifts & 12u;
    uint cameraAt = (shifts >> 2u) & 12u;

    // ---- the pixel: only what every step needs is kept, the rest is worked out or asked for again for each light
    float3 R;
    float invR, jitter, sliceScale, front;
    uint cell;        // place in the froxels (16 + 16 bits)
    uint kept;        // place in the grid of volumes (13 + 13 bits), which full pixel was taken (2), writes froxels (1)
    {
        uint2 pixel = lane_pixel(tile);
        float pick0 = halfDepthTex.Load(int3(pixel, 0)).x;
        front = frontDepthTex.Load(int3(pixel, 0)).x;
        front = select(isnan(front), -kMax, front);      // a NaN says that there is no nearer depth; it is compared as a number below
        float4 camX = asfloat(cameraData.Load4(cameraAt + 16u));
        float4 camY = asfloat(cameraData.Load4(cameraAt + 28u));
        float4 camZ = asfloat(cameraData.Load4(cameraAt + 40u));
        uint pick = (uint)pick0;
        uint2 full = full_pixel(pixel, pick);
        float2 uv = pixel_uv(pixel, pick);
        uint2 grid = (uint2)(cbFog[0].zw * uv);
        float depth = depthTex.Load(int3(grid, 0)).y;
        float noise = blueNoiseTex.Load(int4(63u & full, 0, 0)).x;
        float2 ndc = float2(mad(uv.x, 2.0, -1.0), mad(uv.y, -2.0, 1.0));
        R = float3(mad(camX.x, ndc.x, mad(ndc.y, camX.y, camX.z)), mad(camY.x, ndc.x, mad(ndc.y, camY.y, camY.z)), mad(camZ.x, ndc.x, mad(camZ.y, ndc.y, camZ.z)));
        invR = rsqrt(max(sq3(R), kTiny));
        jitter = frac(mad(0.25, (float)(int)kCode[min((uint)(int)cbMedium[75].x & 0x3fffffffu, 37u)], noise));
        jitter = select(jitter >= 1.0, 0.99999994, jitter);
        sliceScale = 1.0 / (max(min(depth, camZ.w), min(max(depth, camZ.w), cbFog[1].y)) - cbFog[1].x);
        uint2 column = min((uint2)(cbMedium[29].xy * uv), 0xffffu);      // what does not fit lies outside the texture either way
        cell = column.x | (column.y << 16u);
        kept = grid.x | (grid.y << 13u) | (min(pick, 4u) % 4u << 26u) | select(all(pixel % 3u == 0u), 1u << 28u, 0u);
    }
    float bright = first(exposureTex.Load(int3(0, 0, 0)).x);
    float layerTop = first(asfloat(sceneData.Load(sceneAt + 1756u)));
    float2 planet = first(asfloat(skyData.Load2(skyAt + 600u)));
    float3 curve = float3(asfloat(skyData.Load2(skyAt + 592u)), 1.0 / asfloat(skyData.Load(skyAt + 576u)));
    curve = first(curve);

    float3 total = 0.0, totalFront = 0.0;
    float4 motion = float4(0.0, 0.0, 0.0, 1e-08);
    uint slices = 68u;      // the highest one written << 16, the lowest one

    // ---- the lights of the tile: twelve dwords of bits, joined over the wave where any lane has one
    uint words = 0u;
    {
        float2 uv = pixel_uv(lane_pixel(tile), (kept >> 26u) & 3u);
        uint2 count = sceneData.Load2(sceneAt + 1292u);
        uint at = (((uint)((float)count.x * uv.x) * count.y) + (uint)((float)count.y * uv.y)) * 13u + 1u;
        [unroll] for (uint m = 0; m < 12; ++m)
            words |= select(asuint(tileLights.Load(at + m).x) != 0u, 1u << m, 0u);
        words = wave_or(words);
    }
    [loop] while (words != 0u)
    {
        uint word = firstbitlow(words);
        words &= words - 1u;
        uint bits;
        {
            float2 uv = pixel_uv(lane_pixel(tile), (kept >> 26u) & 3u);
            uint2 count = sceneData.Load2(sceneAt + 1292u);
            uint at = (((uint)((float)count.x * uv.x) * count.y) + (uint)((float)count.y * uv.y)) * 13u + 1u;
            bits = wave_or(asuint(tileLights.Load(at + word).x));
        }
        bool again = false;      // the second part of a spot light's two
        float weight = 0.0;
        float placeSum = 0.0;    // along the ray
        uint taken = 0u;
        [loop] while (bits != 0u)
        {
            uint index = firstbitlow(bits) + (word << 5u);
            uint at0 = (index << 9u) + ((shifts >> 28u) & 12u);
            float3 P = asfloat(lights.Load3(at0));
            uint4 w16 = lights.Load4(at0 + 16u);
            uint4 w32 = lights.Load4(at0 + 32u);
            uint4 w60 = lights.Load4(at0 + 60u);
            uint2 w88 = lights.Load2(at0 + 88u);
            uint w124 = lights.Load(at0 + 124u);
            uint kind = first(w16.z >> 30u);
            // a light that is off for the fog, or of no strength, adds nothing: the console program walks through it for nothing
            float glare = f16tof32(32736u & (w16.x >> 17u));
            float gain = first((w16.z & 0x20000u) != 0u ? 0.0 : (asfloat(w88.x) * glare) * (kind == 0u ? lo16(w32.w) * lo16(w32.w) : 1.0));
            [branch] if (!(gain > 0.0))
            {
                bits &= bits - 1u;
                continue;
            }
            float range = lo16(w124);
            float3 D = unit(float3(lo16(w16.y), hi16(w16.y), lo16(w16.z)));
            float3 sideways = float3(lo16(w32.x), hi16(w32.x), lo16(w32.y));
            float3 N = invR * R;
            precise float4 span = float4(kNone, kNone);
            [branch] if (kind == 1u)
                span = spot_spans(P, D, N, range, w32.z, w60.z, w88.y);
            else [branch] if (kind == 0u)
                span.xy = sphere_span(P, N, range);
            else [branch] if (kind == 2u)
                span.xy = tube_span(P, D, N, range, hi16(w32.w));
            else
                span.xy = area_span(P, D, sideways, N, range, float2(hi16(w32.w), lo16(w32.w)), w60.z);
            [branch] if (and((w16.z & 0x9000000u) == 0x1000000u, w60.x >= 0x1000000u))
            {
                uint planes = w60.x >> 24u;
                [loop] for (uint p = 0; p < planes; ++p)
                {
                    float4 plane = asfloat(lights.Load4(at0 + 144u + (p << 5u)));
                    float2 by = plane_cut(N, mad(plane.w, -plane.xyz, P), plane.xyz);
                    span.xy = cut(span.xy, by);
                    span.zw = cut(span.zw, by);
                }
            }
            bool more = false;
            [branch] if (kind == 1u)
                more = and(!again, WaveActiveAnyTrue(span.w > max(0.0, span.z)));
            precise float first0 = select(again, span.z, span.x);
            precise float to = select(again, span.w, span.y);
            precise float from = max(0.0, first0);
            [branch] if (!again)
            {
                weight = 0.0;
                placeSum = 0.0;
                taken = 0u;
            }
            [branch] if (WaveActiveAnyTrue(to > from))
            {
                // ---- what is known of the light goes to registers that the wave shares, before more is asked for
                Lamp l;
                l.at = at0;
                l.flags = first((w16.z & 0xffff0000u) | ((w16.x >> 10u) & 0xf00u) | (w60.x >> 24u));
                l.P = first(P);
                l.D = first(D);
                l.T = first(unit(sideways));
                l.r2 = first(lo16(w32.w) * lo16(w32.w));
                l.invRange2 = first(hi16(w124));
                l.cone = first(float2(lo16(w16.w), hi16(w16.w)));
                l.own = first(kind == 1u ? float4(lo16(w88.y), hi16(w88.y), lo16(w60.z), hi16(w60.z))
                                         : float4(select(kind == 3u, lo16(w32.w), hi16(w32.w)), select(kind == 3u, hi16(w32.w), lo16(w32.w)), lo16(w32.z), hi16(w32.z)));
                l.fade.x = first(lo16(w60.x));
                l.back.x = first(kByte * (float)(w60.y >> 24u));

                // ---- the rest of the light and of the pixel, asked for in one go
                uint2 w48 = lights.Load2(at0 + 48u);
                float w56 = asfloat(lights.Load(at0 + 56u));
                uint w76 = lights.Load(at0 + 76u);
                uint w96 = lights.Load(at0 + 96u);
                uint w132 = lights.Load(at0 + 132u);
                float reach = asfloat(lightReach.Load((index << 3u) + ((shifts >> 22u) & 12u)));
                float4 color = asfloat(lightColors.Load4(((w16.x & 511u) << 4u) + ((shifts >> 24u) & 12u)));
                uint shadowIndex = (w16.x >> 9u) & 511u;
                uint shadowAt = shadowIndex * 136u + ((shifts >> 26u) & 12u);
                uint2 s0w = shadows.Load2(shadowAt);
                float4 s16 = asfloat(shadows.Load4(shadowAt + 16u));
                float4 s32 = asfloat(shadows.Load4(shadowAt + 32u));
                float4 s48 = asfloat(shadows.Load4(shadowAt + 48u));
                float3 s92 = asfloat(shadows.Load3(shadowAt + 92u));
                float3 shadowCam = asfloat(skyData.Load3(skyAt + 220u));
                uint2 pixel = lane_pixel(tile);
                float2 uv = pixel_uv(pixel, (kept >> 26u) & 3u);
                float deep = -dot3(cbView[10].xyz, N);
                precise float s = deep * from;
                float3 T = transmitTex.SampleLevel(s0, float3(uv, mul0(curve.x, slice_of(s, curve))), 0.0).xyz;
                float limit = halfDepthTex.Load(int3(pixel, 0)).y;
                float loss = extinctionTex.Load(int3(pixel, 0)).x;
                float glow = halfScaleTex.Load(int3(pixel, 0)).x;
                glow = asfloat(exposure.Load((shifts >> 4u) & 12u)) * glow;
                [branch] if (kind != 1u)
                {
                    l.back.x = first(kByte * (float)(w48.x >> 24u));
                }
                l.back.y = first(reach);
                l.fade.y = first(w56);
                l.color = first((color.xyz * color.w) * gain);
                l.g = first(0.007874016 * (float)(w48.y >> 25u));
                l.gobo = first(w48.x & 0xffffffu);
                l.ies = first(w76 & 0xffffffu);
                Shadow sh;
                sh.map = first(min(s0w.y & 0x7ffffffu, TITLE_LIMIT) | select((s0w.x & 3u) != 3u, 0x1000000u, 0u) | ((s0w.x & 64u) << 19u)
                               | select(shadowIndex == 511u, 0x80000000u, 0u));
                sh.rowX = first(s16.xyz);
                sh.rowY = first(float3(s16.w, s32.xy));
                sh.rowZ = first(float3(s32.zw, s48.x));
                sh.scale = first(s92.x);
                sh.bias = first(s92.z);
                sh.shift = first(s48.yzw + shadowCam);
                sh.strength = first(kByte * (float)(w96 >> 24u));

                [branch] if (to > from)
                {
                    precise float reachDepth = deep * (to - from);
                    precise float end = min(deep * to, limit);
                    uint steps = asuint(cbMedium[147].z) & 255u;
                    [branch] if (steps == 0u)
                        steps = (uint)guess_steps(l, w16.x, w60.w, hi16(w132), color, asfloat(w88.x), N, first0, from, to, s, end, reachDepth, T, loss,
                                                  max3(total) + max(0.0001, glow));
                    float bend = 1.0;
                    [branch] if (kind == 1u)
                    {
                        float l0 = sqrt(sq3(first0 * N - l.P));
                        float inv = 1.0 / (sqrt(sq3(to * N - l.P)) + l0);
                        float skew = mad(saturate(mad(l0, inv, l0 * inv)), -0.8, 0.8);
                        float k = 1.0 - sqrt(abs(skew));
                        bend = select(0.0 < skew, 1.0 / k, k);
                    }
                    [branch] if (s < end)
                    {
                        float invSteps = 1.0 / (float)steps;
                        uint count = (steps << 10u) | (taken << 20u);     // steps done, steps to do, steps of the part before
                        precise float d1 = step_share(saturate(invSteps), bend);
                        precise float len = min(d1 * reachDepth, end - s);
                        float at = mad(len, jitter, s);
                        Asked a = ask(sh, at, R, planet, layerTop, uint2(kept & 8191u, (kept >> 13u) & 8191u), sliceScale);
                        [loop] for (;;)
                        {
                            // ---- the light here: its strength, its masks and its fading planes
                            float3 rel = at * R;
                            MaskRecord r = (MaskRecord)0;
                            [branch] if ((l.gobo | l.ies) != 0u)
                            {
                                r.w40 = lights.Load(l.at + 40u);
                                r.w52 = lights.Load(l.at + 52u);
                                r.w64 = lights.Load(l.at + 64u);
                                r.w80 = lights.Load2(l.at + 80u);
                                r.w100 = lights.Load(l.at + 100u);
                                r.w112 = lights.Load3(l.at + 112u);
                            }
                            float2 shine = lamp_shine(l, rel, R, invR);
                            bool masks = and(shine.x != 0.0, (l.gobo | l.ies) != 0u);
                            Masks m;
                            [branch] if (masks)
                                m = ask_masks(l, r, R, jitter, s, len, at);
                            float shade = 1.0;
                            [branch] if ((l.flags & 0x1000000u) != 0u)
                            {
                                float3 L = l.P - rel;
                                uint planes = l.flags & 255u;
                                [loop] for (uint p1 = 0; p1 < planes; ++p1)
                                {
                                    float4 plane = asfloat(lights.Load4(l.at + 160u + (p1 << 5u)));
                                    float c = saturate(mad(-L.z, plane.z, mad(-L.x, plane.x, -L.y * plane.y)) + plane.w);
                                    shade = (c * c) * shade;
                                }
                                shade = select(((l.flags >> 27u) & 1u) == 1u, 1.0 - shade, shade);
                            }

                            // ---- the fog here: air, a layer, fog on the ground, drifting banks
                            Place p = place_of(at, R, planet, layerTop);
                            bool layered = layerTop > p.pos.z;
                            a.wind = select((0.0 < p.sway).xx, (-0.5 + a.wind) * p.sway, 0.0);
                            float3 ly = 0.0;
                            [branch] if (layered)
                                ly = layerTex.SampleLevel(s3, float2(mad(cbMedium[33].x, a.wind.x + p.pos.x, cbMedium[34].x), mad(-cbMedium[33].y, a.wind.y + p.pos.y, 1.0 - cbMedium[34].y)), 0.0).xyz;
                            float bank = 0.0, bankPhase = 1.0, bankNoise = 0.0, edge = 0.0, ground = 0.0;
                            [branch] if (abs(a.cover) > 0.0)
                            {
                                bankNoise = noiseTex.SampleLevel(s4, float3(0.002 * (cbMedium[133].xy + p.bank), 0.001 * (cbMedium[133].z + p.pos.z)), 0.0).x;
                                float low = saturate((p.height - cbMedium[62].x) * cbMedium[62].z) - (-0.05 + cbMedium[131].w);
                                bank = saturate(select(-low == 0.0, 0.0, -20.0 * low) + 1.0) * a.cover;
                                [branch] if (and(0.0 < cbMedium[169].w * bank, !(cbMedium[171].x <= 0.0)))
                                {
                                    // they are thinner above what stands on the ground
                                    float2 mapUv = mad(asfloat(skyData.Load2(skyAt + 148u)), p.pos.xy, asfloat(skyData.Load2(skyAt + 160u)));
                                    float2 off = abs(-0.5 + mapUv);
                                    edge = saturate(-4.0 * (-0.5 + max(off.x, off.y)));
                                    [branch] if (0.0 < edge)
                                        ground = groundTex.SampleLevel(s5, mapUv, 0.0).x;
                                }
                            }
                            float through = select((int)sh.map >= 0, shadow_factor(sh, a.lit), 1.0);
                            float3 light = l.color;
                            [branch] if (masks) light = mask_color(l, m);
                            light = light * max(0.0, (shine.x * through) * shade);

                            float fall = saturate(cbHeight[14].x * s);
                            float bow = cbHeight[11].w * (cbHeight[11].z - fall);
                            float rise = select(cbHeight[11].z > fall, (cbHeight[11].z * fall) * (1.0 / (bow + fall)),
                                                mad((-1.0 + fall) * (1.0 - cbHeight[11].z), 1.0 / ((1.000001 - fall) - bow), 1.0));
                            float thick = mad(cbHeight[12].y - cbHeight[12].x, saturate(mad(p.radius, cbHeight[14].y, cbHeight[14].z)), cbHeight[12].x)
                                        * mad(cbHeight[11].y + -1.0, saturate(rise), 1.0);
                            float g0 = saturate((-(p.height - cbMedium[66].x) * cbMedium[66].y) + 1.0);
                            float g1 = saturate((-(p.height - cbMedium[67].x) * cbMedium[67].y) + 1.0);
                            float low1 = mad(cbMedium[67].z, (g1 * g1) * g1, cbMedium[66].z * ((g0 * g0) * g0));
                            float layer = saturate(((-p.pos.z - a.wind.x) + ly.x) * (1.0 / (1e-07 + cbMedium[167].w))) * ly.z;
                            layer = select(0.0 < layer, layer, 0.0);
                            float bankMore = cbMedium[169].w * bank;
                            bank = max(0.0, mad(bank, cbMedium[169].w, -saturate((-0.75 + bankNoise) * 4.0)));
                            float above = p.pos.z - ground;
                            [branch] if (and(0.0 < edge, 0.0 < above))
                            {
                                float inv = 1.0 / -cbMedium[171].x;
                                float c = saturate((above - cbMedium[171].x) * select(isinf(inv), abs(inv), inv));
                                bankPhase = mad(-0.25 * edge, c, 1.25);
                                bank = mad(cbMedium[171].y, (edge * bankMore) * c, bank);
                            }

                            Fog f;
                            f.air = a.airScatter * thick;
                            float air = max3(f.air);
                            float3 h = cbMedium[51].xyz * layer;
                            float layerMost = max3(h);
                            float groundMost = max3(cbMedium[50].xyz * low1);
                            float bankMost = max3(cbMedium[52].xyz * bank);
                            f.haze = mad(cbMedium[52].xyz, bank, mad(cbMedium[50].xyz, low1, h));
                            f.loss = mad(cbMedium[58].xyz, bank, mad(cbMedium[56].xyz, low1, mad(cbMedium[57].xyz, layer, a.airLoss * thick)));
                            float most = (groundMost + layerMost) + bankMost;
                            f.high = mad(bankMost, cbMedium[46].y * bankPhase, mad(cbMedium[44].y, groundMost, cbMedium[45].y * layerMost));
                            f.low = mad(bankMost, cbMedium[46].x * bankPhase, mad(cbMedium[44].x, groundMost, cbMedium[45].x * layerMost));
                            f.grain = cbMedium[32].w * most;
                            f.total = most + air;
                            f.forward = mad(cbMedium[72].y, most, cbMedium[72].x * air);
                            f.lamps = 0.0;
                            [branch] if (WaveActiveAnyTrue(a.inside != 0u))
                                fog_volumes(f, a.inside, kept, volume_slice(at, sliceScale), at, R);

                            float mean = select(0.0 < f.total, 1.0 / f.total, 1.0);
                            f.forward = f.forward * mean;
                            f.grain = f.grain * mean;
                            f.low = f.low * mean;
                            f.high = f.high * mean;

                            // ---- how much of the light gets here
                            float open = select(((l.flags >> 20u) & 1u) == 1u, f.lamps, 1.0);
                            open = select(((l.flags >> 21u) & 1u) == 1u, open * (1.0 - f.lamps), open);

                            // ---- the fine noise close by, and all that the next step needs
                            float at1 = anew(at, count);
                            float3 pos = mad(at1, R, -cbView[12].xyz);
                            precise float next = len + s;
                            float near = saturate(mad(s, cbMedium[31].x, cbMedium[31].y));
                            bool fine = and(1.0 > near, and(or(0.0 < f.high, 0.0 > f.high), or(0.0 < f.low, 0.0 > f.low)));
                            float n0 = 0.0, n1 = 0.0;
                            [branch] if (fine)
                            {
                                float3 q = float3(cbMedium[30].zz * pos.xy, cbMedium[30].w * pos.z);
                                float3 drift = cbMedium[32].xyz * f.grain;
                                float w = cbMedium[31].w;
                                uint row = (asuint(cbMedium[31].z) * 3u + 4u) & 0x3fffffffu;
                                n0 = noiseTex.SampleLevel(s4, mad(noise_step(row), f.grain, mad(q, 4.0, -(w * drift))), 0.0).x;
                                n1 = noiseTex.SampleLevel(s4, mad(noise_step(row + 3u), f.grain, mad(q, 4.0, -((w + -1.0) * drift))), 0.0).x;
                            }
                            // what is in the froxel now: asked for before it is known whether something will be added
                            uint froxel = 0u;
                            float4 old = 0.0;
                            [branch] if ((kept & 0x10000000u) != 0u)
                            {
                                froxel = (uint)(int)((68.0 * curve.x) * slice_of(s, curve));
                                uint cell0 = anew(cell, froxel);
                                old = outFroxels[uint3(cell0 & 0xffffu, cell0 >> 16u, froxel)];
                            }
                            uint done = (count & 1023u) + 1u;
                            bool last = or(done >= ((count >> 10u) & 1023u), next >= end);
                            precise float d2, len2;
                            float at2;
                            Asked a2;
                            [branch] if (!last)
                            {
                                d2 = step_share(saturate((1.0 + (float)(int)done) * invSteps), bend);
                                len2 = min((d2 - d1) * reachDepth, end - next);
                                at2 = mad(len2, jitter, next);
                                uint grid1 = anew(kept, count);
                                a2 = ask(sh, at2, R, planet, layerTop, uint2(grid1 & 8191u, (grid1 >> 13u) & 8191u), sliceScale);
                            }

                            [branch] if (fine)
                            {
                                // the fine noise eats into the fog
                                float c = saturate(mad(cbMedium[31].w, n1 - n0, n0 - f.low) * (1.0 / f.high));
                                float b = c * c;
                                c = -2.0 * c + 3.0;
                                float left = mad(mad(-b, c, 1.0), near, b * c);
                                f.loss = left * f.loss;
                                f.haze = left * f.haze;
                            }

                            // ---- the light of this step
                            float3 source = 0.0;
                            [branch] if (and(0.0 < open, any(light != 0.0)))
                            {
                                float g = mad(-l.g, f.forward, f.forward);
                                float y = mad(-2.0 * shine.y, g, mad(g, g, 1.0));
                                float r = rsqrt(y);
                                float phase = 0.07957747 * mul0(mad(-g, g, 1.0), (r * r) * r);
                                source = light * (open * phase);
                            }
                            source = source * (f.air + f.haze);
                            float3 invLoss = 1.0 / max(1e-06, f.loss);
                            float3 pass = exp2((-1.442695 * len) * f.loss);
                            float3 add = ((1.0 - pass) * source) * invLoss;
                            total = mad(add, T, total);
                            totalFront = select((next <= front).xxx, mad(add, T, totalFront), totalFront);
                            [branch] if (and(front < next, s < front))
                                totalFront = mad(((1.0 - exp2((-1.442695 * (front - s)) * f.loss)) * source) * invLoss, T, totalFront);
                            float w = max3(add);
                            placeSum = mad(w, at, placeSum);
                            weight = w + weight;
                            add = add * T;
                            T = select(T == 0.0, 0.0, pass * T);
                            [branch] if (and((kept & 0x10000000u) != 0u, any(0.0001 < add * bright)))
                            {
                                uint cell1 = anew(cell, count);
                                slices = (max(slices >> 16u, froxel) << 16u) | min(slices & 0xffffu, froxel);
                                outFroxels[uint3(cell1 & 0xffffu, cell1 >> 16u, froxel)] = float4(old.xyz + add, old.w);
                            }
                            count += 1u;
                            kept ^= 0x80000000u;    // a bit nobody reads: what follows from `kept` is worked out at each step, not kept
                            if (last) break;
                            s = next;
                            d1 = d2;
                            len = len2;
                            at = at2;
                            a = a2;
                        }
                        taken = (count & 1023u) + (count >> 20u);
                    }

                    // ---- where the light of this part was, for the history
                    [branch] if (and(0.0 < weight, taken != 0u))
                    {
                        float inv = 1.0 / weight;
                        float3 mid = select(placeSum == 0.0, 0.0, placeSum * inv) * R;
                        float4 row0 = asfloat(lights.Load4(l.at + 400u));
                        float4 row1 = asfloat(lights.Load4(l.at + 416u));
                        float4 row2 = asfloat(lights.Load4(l.at + 432u));
                        float3 was = float3(row0.w, row1.w, row2.w) + mad(row2.xyz, mid.z, mad(row1.xyz, mid.y, row0.xyz * mid.x));
                        float2 uv1 = pixel_uv(lane_pixel(tile), (kept >> 26u) & 3u);
                        float4 clip = cbView[29] + mad(cbView[28], was.z, mad(cbView[27], was.y, cbView[26] * was.x));
                        float w = 1.0 / clip.w;
                        float invTaken = 1.0 / (float)taken;
                        float share = weight * invTaken;
                        motion.x = mad(mad(0.5, mul0(clip.x, w), 0.5 - uv1.x), share, motion.x);
                        motion.y = mad(mad(-0.5, mul0(clip.y, w), 0.5 - uv1.y), share, motion.y);
                        motion.z = mad(mad(-cbView[10].z, mid.z, mad(-cbView[10].x, mid.x, (-cbView[10].y) * mid.y)), share, motion.z);
                        motion.w = mad(weight, invTaken, motion.w);
                    }
                }
            }
            again = more;
            bits = select(more, bits, bits & (bits - 1u));
        }
    }

    uint2 pixel = lane_pixel(tile);
    [branch] if ((kept & 0x10000000u) != 0u)
    {
        uint2 to = uint2(cell & 0xffffu, cell >> 16u);
        outMinSlice[to] = asfloat(slices & 0xffffu).xxxx;
        outMaxSlice[to] = asfloat(slices >> 16u).xxxx;
    }
    float4 oldTotal = outTotal[pixel];
    float4 oldFront = outFront[pixel];
    float scale = asfloat(exposure.Load(((shifts >> 4u) & 12u) + 4u));
    outTotal[pixel] = float4(mad(scale, total, oldTotal.xyz), oldTotal.w);
    outFront[pixel] = float4(mad(scale, totalFront, oldFront.xyz), oldFront.w);
    outMotion[pixel] = motion;
}
