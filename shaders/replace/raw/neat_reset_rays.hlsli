// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later.
// The extra rays of a moving shadow: one traced pixel's visibility as the mean of RESET_RAYS rays, for the lamp-shadow
// trace programs (96ccb14ef981fd85, 0e64f14fae060d04, 002e93a6cc2aa355, dbdbf36298727135). Ours, not the console's: the
// programs trace one ray a pixel and leave the rest to the history, which they drop in the tiles a moving occluder's
// shadow falls in; in the flagged tiles around those the noise stands still and many pixels have no history (each
// program's header says when it calls this).
//
// Include after trace_shadow_rays.hlsli (shifted, shows_structure, shadow_rays_trace_at), in a program that declares the
// pass's fixed view as scene0 and defines RESET_TABLES as its descriptor table memory (t252 space1).
//
// An extra ray is the program's own ray set-up with another light sample, so the mean estimates what the one ray does. The
// names in comments are dbdbf36298727135's; the other three programs set their one ray up the same way. Nothing here uses
// the wave, writes, or depends on what other lanes do.
#ifndef RESET_RAYS_HLSLI
#define RESET_RAYS_HLSLI

// RESET_RAYS: the rays of one traced pixel, the program's own included; at most 8, the slices of the light-sample noise.
static const uint RESET_RAYS = 4u;

// What a pixel's extra rays take from the set-up of its own ray: the values that do not depend on the light sample
// (after each, dbdb's names at trace 1 and at trace 2).
struct ResetPixel
{
    bool traced;     // the pixel's own ray ran
    float3 pos;      // the surface point: _1152 _1163 _1156, _18476 _18466 _18481
    float3 normal;   // the normal the origin moves along: _2569 _2573 _2579, _20059 _20063 _20070
    float slope;     // the normal offset at u3 = 0: clamp(_2489) * _2500, clamp(_19962) * _19952
    float off_min;   // its floor: _2365, _19810
    float off_add;   // what is added past its cap, 0.155 or 0 (in _2538, _20037)
    float thick;     // the floor of the sum, from the material: _2455, _19896
    float back;      // what lets light through from behind, 0 when nothing does: _2458, _19898
    uint curve;      // the record that turns it into a depth, or 0: _2126, _19609
    uint cls;        // the surface class: _1244, _18593
    uint material;   // _828, _18059
    float tmin_add;  // what is added to t min (in _3306, _20832)
};

// The views of the heap that the set-up reads, as the programs take them.
ByteAddressBuffer reset_raw(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Buffer<float4> reset_texels(uint i) { Buffer<float4> r = ResourceDescriptorHeap[i]; return r; }

// The slot in the table at `table` (_110) + `entry`, and reads through a view of the heap with its shift.
uint reset_slot(uint table, uint entry) { return RESET_TABLES.Load<uint>(((table + entry) >> 5u) << 2u); }
uint reset_load(uint slot, uint off) { return reset_raw(min(slot, 999999u)).Load<uint>(shifted(slot, off)); }
uint4 reset_load4(uint slot, uint off) { return reset_raw(min(slot, 999999u)).Load4(shifted(slot, off)); }

// The light sample: the vector from the origin to the light's point at (u1, u2), as the program's four shapes make it
// (_3048 _3047 _3046 at trace 1, _20546 _20545 _20547 at trace 2). `to_light` is the light's centre less the origin, `a` and
// `b` the record's two axes, `size` its radius (or first half extent) and length (or second half extent).
float3 reset_light_point(uint shape, float3 to_light, float3 a, float3 b, float2 size, float u1, float u2)
{
    float2 q = 2.0f * float2(u2, u1) - 1.0f;
    float3 c = cross(a, b);
    // The square to the unit disk, concentric (shapes 0 and 1).
    bool wide = abs(q.x) > abs(q.y);
    float turn = wide
        ? (0.785398185253143310546875f * (q.y / q.x))
        : ((q.y != 0.0f) ? (1.57079637050628662109375f - 0.785398185253143310546875f * (q.x / q.y)) : 0.0f);
    float2 disk = (wide ? q.x : q.y) * float2(cos(turn), sin(turn));
    float3 p;
    if (shape == 0u)
    {
        // A sphere: a direction in its cone, met with the plane through its centre.
        float d2 = dot(to_light, to_light);
        float d = sqrt(max(1e-12f, d2));
        float3 n = to_light / d;
        float3 up = (abs(n.z) < 0.9900000095367431640625f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
        float3 t = normalize(cross(up, n));
        float3 s = cross(n, t);
        float sin2 = min(size.x * size.x / max(1e-4f, d2), 1.0f);
        float2 e = sqrt(sin2) * disk;
        float3 w = n * sqrt(max(0.0f, 1.0f - dot(e, e))) + t * e.x + s * e.y;
        p = w * (d / max(9.9999997473787516355514526367188e-05f, dot(w, n)));
    }
    else if (shape == 1u)
    {
        // A disk.
        p = to_light + size.x * (b * disk.x + c * disk.y);
    }
    else if (shape == 2u)
    {
        // A tube along `a`: the angle along it uniform in its sine, then across it.
        float3 v = to_light - (0.5f * size.y) * a;
        float v2 = max(dot(v, v), 1e-12f);
        float t0 = dot(a, v);
        float h2 = max(v2 - t0 * t0, 1e-12f);
        float t1 = t0 + size.y;
        float s0 = t0 * rsqrt(v2);
        float s1 = t1 * rsqrt(max(t1 * t1 + h2, 1e-12f));
        float s = s0 + u2 * (s1 - s0);
        float3 w = (v - a * t0) * (rsqrt(h2) * sqrt(max(0.0f, 1.0f - s * s))) + a * s;
        float3 n_raw = a * dot(w, a) - w;
        float3 n = n_raw * rsqrt(max(dot(n_raw, n_raw), 1e-12f));
        float den = dot(n, w);
        float at = (9.9999997473787516355514526367188e-05f < abs(den)) ? (dot(v + size.x * n, n) / den) : -1.0f;
        bool met = (9.9999997473787516355514526367188e-05f < abs(den)) && (0.0f <= at);
        float3 wa = cross(w, a);
        p = w * (met ? at : -1.0f) + (wa * rsqrt(max(dot(wa, wa), 1e-12f))) * (q.y * size.x);
    }
    else
    {
        // A rectangle.
        p = to_light + b * (size.x * q.x) + c * (size.y * q.y);
    }
    return p;
}

// One more ray of a traced pixel: the program's ray set-up (trace 1 at its noise word _2355 to _3328, trace 2 _19779 to
// _20854) from the light-sample noise of `frame`, then the same query. 1 where the ray reaches its light point, 0 where it
// hits or stops at the cap, as X reads it. `light` is the light's record (_264), `kind` the hit kind the walk is
// entered with (trace 1: 0, trace 2: trace 1's).
float reset_ray(ResetPixel s, uint table, uint light, uint2 pixel, uint frame, uint kind, SamplerState s0)
{
    uint noise = asuint(reset_texels(min(reset_slot(table, 1312u), 999999u)).Load(((frame << 13u) & 114688u) | ((pixel.y & 127u) << 7u) | (pixel.x & 127u)).x);
    float u1 = 0.00390625f * (0.5f + float((noise >> 8u) & 255u));
    float u2 = 0.00390625f * (0.5f + float(noise & 255u));
    float u3 = 0.00390625f * (0.5f + float((noise >> 16u) & 255u));

    uint records = reset_slot(table, 864u);
    uint at = light << 9u;
    float3 centre = asfloat(reset_load4(records, at).xyz);
    uint4 r20 = reset_load4(records, at + 20u);   // +20, +24, +28, +32
    uint r36 = reset_load(records, at + 36u);
    uint4 r96 = reset_load4(records, at + 96u);   // +96, +100, +104, +108
    uint4 r128 = reset_load4(records, at + 128u); // +128, +132, +136, +140
    uint shape = r20.y >> 30u;
    float3 a = normalize(float3(f16tof32(r20.x & 65535u), f16tof32(r20.x >> 16u), f16tof32(r20.y & 65535u)));
    float3 b = normalize(float3(f16tof32(r20.w & 65535u), f16tof32(r20.w >> 16u), f16tof32(r36 & 65535u)));
    float2 size = float2(f16tof32(r128.x & 65535u), f16tof32(r128.x >> 16u));
    float gap = f16tof32(r96.z & 65535u);

    float offset = max(min(0.0500000007450580596923828125f, max(s.slope * (1.0f + u3), s.off_min)) + s.off_add, s.thick);
    float3 origin = s.pos + s.normal * offset;
    float3 to_point = reset_light_point(shape, centre - origin, a, b, max(size, 0.00999999977648258209228515625f), u1, u2);
    float reach = length(to_point);
    float3 direction = to_point * rsqrt(dot(to_point, to_point));

    // A ray that leaves through the back of a surface that lets light through starts behind it (_3261 to _3264, _20789 to _20792).
    if ((s.cls != 5u) && (0.0f < s.back) && (0.0f > dot(s.normal, direction)))
    {
        bool keep = false;
        if (s.cls == 0u)
        {
            uint entry = reset_load(reset_slot(table, 1344u), s.material * 48u + 12u) >> 16u;
            keep = ((reset_load(reset_slot(table, 224u), entry * 32u + 24u) >> 20u) & 1u) != 0u;
        }
        if (!keep)
        {
            float depth = ((s.cls & 3u) == 1u) ? 0.02999999932944774627685546875f : 0.100000001490116119384765625f;
            if (s.curve != 0u)
            {
                uint curves = reset_slot(table, 1440u);
                float3 k = asfloat(uint3(reset_load(curves, s.curve * 48u + 36u), reset_load(curves, s.curve * 48u + 40u), reset_load(curves, s.curve * 48u + 44u)));
                float rem = saturate(1.0f - s.back);
                depth = ((rem > 0.0f) ? exp2(k.x * log2(rem)) : 0.0f) * (k.z - k.y) + k.y;
            }
            origin = s.pos - s.normal * depth;
            offset = -depth;
        }
    }

    float edge = (shape == 1u) ? (0.0039215688593685626983642578125f * float(reset_load(records, at + 64u) >> 24u)) : 0.0f;
    float bias = asfloat(reset_load(reset_slot(table, 320u), (light << 3u) | 4u));
    float tmin = 0.001000000047497451305389404296875f + 0.001000000047497451305389404296875f * u3 + s.tmin_add;
    float tmax = max(reach - gap - bias - edge - abs(dot(s.normal, direction)) * offset, tmin);
    float bound = reach - tmin - gap;

    ShadowRaysPass p;
    p.records = min(reset_slot(table, 640u), 999999u);
    p.palette = min(reset_slot(table, 448u), 999999u);
    p.key52 = ((r36 << 5u) & 4292870144u) | (r96.w & 2097151u);
    p.key53 = ((((r96.w >> 23u) & 1u) != 0u) ? 2147483648u : 0u) | ((r128.w >> 3u) & 2097151u);
    p.lod_scale = max(max(size.x, size.y), 9.9999997473787516355514526367188e-05f) / length(centre - s.pos);
    p.zero_term = origin;

    // The same choice of structure as sites 1 to 4: the pass's fixed view where the record's slot is 0, else the slot's, if
    // it shows a structure.
    uint slot = r96.x & 16777215u;
    ShadowRaysHit h = shadow_rays_miss(tmax);
    if (slot == 0u)
    {
        h = shadow_rays_trace_at(scene0, origin, tmin, direction, tmax, p, s0, kind, bound);
    }
    else if (shows_structure(slot))
    {
        RaytracingAccelerationStructure scene = ResourceDescriptorHeap[slot];
        h = shadow_rays_trace_at(scene, origin, tmin, direction, tmax, p, s0, kind, bound);
    }
    return (h.hit || (h.count > 65534u)) ? 0.0f : 1.0f;
}

// The mean visibility of a traced pixel: `first`, its own ray's, and RESET_RAYS - 1 more. `frame` is the program's frame
// scaled so that its own slice of the noise is (frame / 2) mod 8 (dbdb's and 002e's frame as it is, 0e64's >> 1, 96cc's
// >> 2). Ray k reads the k-th next of the table's 8 slices.
float reset_mean(float first, ResetPixel s, uint table, uint light, uint2 pixel, uint frame, uint kind, SamplerState s0)
{
    float sum = first;
    [loop] for (uint k = 1u; k < RESET_RAYS; k++)
    {
        sum += reset_ray(s, table, light, pixel, frame + 2u * k, kind, s0);
    }
    return sum / float(RESET_RAYS);
}

#endif
