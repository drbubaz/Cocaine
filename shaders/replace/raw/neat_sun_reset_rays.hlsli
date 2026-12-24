// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later.
// The extra rays of a moving sun shadow: one traced pixel's visibility as the mean of several rays, each to another point
// of the sun's disc, for the half, quarter and eighth rate sun-shadow trace programs (ffd9788ba9fec033, 693d1d787d4a22eb,
// 7ec122fc9eedf367). Ours, not the console's: the programs trace one ray a pixel and leave the rest to the history, which
// they drop where the shadow of something moving falls (each program's header says when it calls this).
//
// Include in a program that declares, as those three do, its descriptor table memory table_lists (t252 space1), the byte
// shifts of the heap's views view_shifts (t253 space1), the structure view of the near walks scene0 and that of the far
// walks scene1. The caller gives:
// - SunLight, the sun as the program reads it (one for the wave);
// - SunPixel, the pixel's surface: sun_pixel() from the values the program's own ray set-up has made, then `traced` and
//   `far_flags` where the program goes on to trace the pixel's own ray;
// - to sun_mean(): the visibility its own ray found, the pass's descriptor table (dword 4 of the program's root data, the
//   one the walks' records come from), the slice of the light-sample noise the own ray read (0 to 7), the real frame
//   number, the number of rays, and the sampler the program's alpha test uses (s3).
//
// An extra ray is the program's own ray set-up, its one to three queries, its alpha test and its stop, term for term, with
// another light sample; so the mean estimates what the one ray does. Nothing here uses the wave, writes, or depends on what
// other lanes do, and an extra ray gives a visibility and nothing else: hit distance, motion, flags and blur stay the first
// ray's.
#ifndef SUN_RESET_RAYS_HLSLI
#define SUN_RESET_RAYS_HLSLI

// SUN_RESET_RAYS: the rays of a traced pixel, the program's own included, in tiles that come in flagged and in waves that drop
// their history. At most 8 (the slices of the noise).
#ifndef SUN_RESET_RAYS
#define SUN_RESET_RAYS 4
#endif

// SUN_MOVABLE_RAYS: the same in waves that hold a pixel of something movable (clothes, hair), whose history the programs cap
// at one sample. 1 is off: the code for it is not compiled.
#ifndef SUN_MOVABLE_RAYS
#define SUN_MOVABLE_RAYS 1
#endif

// The sun: its direction and the two axes its disc is spanned by (the rows at +208 and +224 of the light's constants).
struct SunLight
{
    float3 axis_cos;
    float3 axis_sin;
    float3 to_sun;
};

// What a pixel's extra rays take from the set-up of its own ray: the values that do not depend on the light sample.
struct SunPixel
{
    bool traced;     // the pixel's own ray ran
    uint far_flags;  // the ray flags of its far query (516, the face cull and the opacity cull by distance)
    uint2 pixel;
    float3 pos;      // the surface point
    float3 normal;   // the normal the origin moves along
    float slope;     // how far the mapped normal leans from the surface's: the factor of the offset
    float unit;      // the offset at u3 = 0 and slope 1
    float off_min;   // the floor of the offset
    float back;      // what lets light through from behind, 0 when nothing does
    uint curve;      // the record that turns it into a depth, or 0
    uint stencil;    // the surface class, 0 to 7
    uint material;
    float bias;      // what the program adds to both t min
    float tmin;      // of the near queries
    float far_step;  // what the far query's t min adds for the distance from the camera
    float disc;      // the sine of the sun's half angle; 0 where the program takes the sun as a point
};

// The part of the program's ray set-up that its light sample does not enter. `geometric` and `shading` are the two normals
// whose angle scales the offset, `depth` the distance along the view axis, `tmin_base` the t min before the bias, `cls` the
// material class bits, `stencil` the stencil word.
SunPixel sun_pixel(uint2 pixel, float3 pos, float3 normal, float3 geometric, float3 shading, float depth, float tmin_base, float bias, uint cls, float back, uint curve, uint stencil, uint material, float disc)
{
    SunPixel s;
    s.traced = false;
    s.far_flags = 516u;
    s.pixel = pixel;
    s.pos = pos;
    s.normal = normal;
    float lean = dot(geometric, shading);
    float lean2 = lean * lean;
    s.slope = clamp(1.0f - lean2 * lean2, 0.0f, 1.0f);
    s.stencil = 7u & stencil;
    s.unit = ((0.0f < back) && ((3104u & cls) == 0u) && (s.stencil != 5u)) ? 0.004999999888241291046142578125f : 0.001000000047497451305389404296875f;
    s.off_min = ((3u & s.stencil) == 1u) ? 0.0f : (0.004999999888241291046142578125f * (0.5f * depth));
    s.back = back;
    s.curve = curve;
    s.material = material;
    s.bias = bias;
    s.tmin = max(0.001000000047497451305389404296875f, tmin_base + bias);
    float away = clamp(0.01666666753590106964111328125f * (depth - 140.0f), 0.0f, 1.0f);
    s.far_step = (away * (away * (3.0f - 2.0f * away))) * (-5.0f) + 8.5f;
    s.disc = disc;
    return s;
}

// The slot in the table at `table` + `entry`, and reads through a view of the heap with its shift, as the programs take them.
uint sun_slot(uint table, uint entry) { return table_lists.Load<uint>(min(((table + entry) >> 5u) << 2u, 2147483584u)); }
uint sun_at(uint slot, uint off)
{
    uint shift = view_shifts.Load<uint>(min(slot, 2097151u) << 2u);
    return min(((off + shift) < shift) ? off : (off + shift), 2147483584u) & 4294967292u;
}
uint sun_load(uint slot, uint off) { ByteAddressBuffer r = ResourceDescriptorHeap[min(slot, 999999u)]; return r.Load<uint>(sun_at(slot, off)); }
uint4 sun_load4(uint slot, uint off) { ByteAddressBuffer r = ResourceDescriptorHeap[min(slot, 999999u)]; return r.Load4(sun_at(slot, off)); }

// A float at the precision of a half, the nearest one and the even one of two as near (the program does it in whole numbers).
float sun_to_half(float v)
{
    uint a = asuint(v) & 2147483647u;
    float h = (a < 947912704u) ? (round(asfloat(a) * 16777216.0f) * 0.000000059604644775390625f) : asfloat(((a + 4095u + ((a >> 13u) & 1u)) >> 13u) << 13u);
    return (v < 0.0f) ? (-h) : h;
}

// The candidate body of every walk: whether a non-opaque triangle stops the ray at `at`. `record` is its instance's
// contribution and its geometry, `instance` the instance's word.
bool sun_commits(uint table, uint record, uint instance, float3 at, SamplerState smp)
{
    uint records = sun_slot(table, 256u);
    uint rec = record * 116u;
    if ((32u & sun_load(records, rec + 4u)) == 0u)
    {
        return 3u == (7u & sun_load(records, rec));
    }
    uint instances = sun_slot(table, 32u);
    uint inst = ((instance >> 10u) & 8191u) * 68u;
    uint picture = (sun_load(instances, inst + 48u) << 5u) >> 5u;
    uint row = ((sun_load(instances, inst + 60u) >> 16u) + (1023u & instance)) << 5u;
    uint rows = sun_slot(table, 672u);
    float4 u = asfloat(sun_load4(rows, row));
    float4 v = asfloat(sun_load4(rows, row + 16u));
    float2 uv = float2((u.x * at.x + u.y * at.y) + (u.z * at.z + u.w), (v.x * at.x + v.y * at.y) + (v.z * at.z + v.w));
    Texture2D<float4> t = ResourceDescriptorHeap[NonUniformResourceIndex(min(min(picture, 606782u), 999999u))];
    return sun_to_half(t.SampleLevel(smp, uv, 0.0f).y) >= asfloat(sun_load(records, rec + 84u));
}

// One query, as the program's sites make theirs: the first hit ends it, and so does the cap on the candidates.
struct SunHit
{
    bool hit;
    bool back;    // the committed triangle shows its back
    float t;
    uint record;  // contribution and geometry of the committed triangle
    uint count;
};

SunHit sun_trace(RaytracingAccelerationStructure scene, uint flags, uint mask, float3 origin, float tmin, float3 direction, uint table, SamplerState smp)
{
    SunHit h;
    h.hit = false;
    h.back = false;
    h.t = 4096.0f;
    h.record = 0u;
    h.count = 0u;
    float from = max(tmin, 0.0f);
    if ((from < 4096.0f) && !isnan(tmin) && !any(isnan(origin)) && !any(isnan(direction)))
    {
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> rq;
        RayDesc ray = { origin, from, direction, 4096.0f };
        rq.TraceRayInline(scene, flags, mask, ray);
        while (rq.Proceed())
        {
            if (!(65535u > h.count))
            {
                rq.Abort();
                break;
            }
            h.count = h.count + 1u;
            if ((rq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
                && sun_commits(table, rq.CandidateGeometryIndex() + (16383u & rq.CandidateInstanceContributionToHitGroupIndex()), rq.CandidateInstanceID(), direction * rq.CandidateTriangleRayT() + origin, smp))
            {
                rq.CommitNonOpaqueTriangleHit();
                break;
            }
        }
        if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            h.hit = true;
            h.back = !rq.CommittedTriangleFrontFace();
            h.t = rq.CommittedRayT();
            h.record = rq.CommittedGeometryIndex() + (16383u & rq.CommittedInstanceContributionToHitGroupIndex());
        }
    }
    return h;
}

// One more ray of a traced pixel, from the light-sample noise at slice `slice` and `shift` pixels away from the pixel's own
// texel. 1 where it reaches the sun, 0 where it hits or stops at the cap.
float sun_ray(SunPixel s, SunLight sun, uint table, uint slice, uint2 shift, SamplerState smp)
{
    uint2 q = (s.pixel + shift) & 127u;
    Buffer<float4> texels = ResourceDescriptorHeap[min(sun_slot(table, 576u), 999999u)];
    uint noise = asuint(texels.Load((slice << 14u) | (q.y << 7u) | q.x).x);
    float u1 = 0.00390625f * (0.5f + float(noise & 255u));
    float u2 = 0.00390625f * (0.5f + float((noise >> 8u) & 255u));
    float u3 = 0.00390625f * (0.5f + float((noise >> 16u) & 255u));

    // The square to the sun's disc, concentric, and the disc to a direction.
    float a = u1 * 2.0f - 1.0f;
    float b = u2 * 2.0f - 1.0f;
    bool wide = abs(a) > abs(b);
    float turn = wide ? (0.785398185253143310546875f * (b / a)) : (1.57079637050628662109375f - 0.785398185253143310546875f * (a / b));
    float2 e = s.disc * ((wide ? a : b) * float2(cos(turn), sin(turn)));
    float3 direction = (sun.axis_cos * e.x + sun.axis_sin * e.y) + sun.to_sun * sqrt(1.0f - dot(e, e));

    float3 origin = s.pos + s.normal * max(s.slope * (u3 * s.unit + s.unit), s.off_min);
    float facing = dot(s.normal, direction);

    // A ray that leaves through the back of a surface that lets light through starts behind it.
    if ((0.0f < s.back) && (s.stencil != 5u) && (0.0f > facing))
    {
        bool keep = false;
        if (s.stencil == 0u)
        {
            uint entry = sun_load(sun_slot(table, 608u), s.material * 48u + 12u) >> 16u;
            keep = (1u & (sun_load(sun_slot(table, 96u), entry * 32u + 24u) >> 20u)) != 0u;
        }
        if (!keep)
        {
            float depth = ((3u & s.stencil) == 1u) ? 0.02999999932944774627685546875f : 0.100000001490116119384765625f;
            if (s.curve != 0u)
            {
                uint curves = sun_slot(table, 640u);
                float3 k = asfloat(uint3(sun_load(curves, s.curve * 48u + 36u), sun_load(curves, s.curve * 48u + 40u), sun_load(curves, s.curve * 48u + 44u)));
                float rem = saturate(1.0f - s.back);
                depth = ((rem > 0.0f) ? exp2(k.x * log2(rem)) : 0.0f) * (k.z - k.y) + k.y;
            }
            origin = s.pos - s.normal * depth;
        }
    }

    // Near; on from a close back face of a kind that a ray passes (record bit 13); then far, if nothing was hit.
    SunHit h = sun_trace(scene0, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xE5u, origin, s.tmin, direction, table, smp);
    if (h.hit && h.back && (0.4000000059604644775390625f > h.t) && ((1u & (sun_load(sun_slot(table, 256u), h.record * 116u) >> 13u)) != 0u))
    {
        h = sun_trace(scene0, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xE5u, direction * (0.001000000047497451305389404296875f + h.t) + origin, s.tmin, direction, table, smp);
    }
    if (!h.hit)
    {
        float far_tmin = s.tmin + ((0.20000000298023223876953125f * (1.0f / max(0.100000001490116119384765625f, abs(facing))) + s.bias) + s.far_step);
        h = sun_trace(scene1, s.far_flags, 0xA0u, origin, far_tmin, direction, table, smp);
    }
    return (h.hit || (h.count > 65534u)) ? 0.0f : 1.0f;
}

// The mean visibility of a traced pixel: `first`, its own ray's, and rays - 1 more (rays is at most 8). `own_slice` is the
// slice of the noise the own ray read. The extra rays never read that slice, no two of one frame read the same, and over
// seven frames all seven others come up equally often. The table holds only 8 slices, so the rays also read it at another
// place each frame, (97, 73) texels on from the last: a sample comes back after 128 frames, not after 8. `frame` is the real
// frame number, also where the program holds its own at 0, so what noise is left changes every frame. `first` as it is where
// the own ray did not run, and where the sun is a point (every sample has the same direction; only the small offset of
// the origin would differ).
float sun_mean(float first, SunPixel s, SunLight sun, uint table, uint own_slice, uint frame, uint rays, SamplerState smp)
{
    float mean = first;
    if (s.traced && (0.0f < s.disc))
    {
        uint2 shift = uint2(97u, 73u) * frame;
        float sum = first;
        [loop] for (uint k = 0u; k + 1u < rays; k++)
        {
            sum += sun_ray(s, sun, table, (own_slice + 1u + (3u * frame + k) % 7u) & 7u, shift, smp);
        }
        mean = sum / float(rays);
    }
    return mean;
}

#endif
