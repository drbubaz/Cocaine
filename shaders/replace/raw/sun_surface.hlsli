// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later.
// What a ray to the sun needs to know of a pixel's surface, and the ray: the set-up of the game's sun trace program
// (ffd9788ba9fec033), whose translation is 40,000 lines long, written out by hand for the one case where a pixel gets one
// ray and only whether it reaches the sun is asked. The values are the program's, term for term.
//
// Include in a program that declares, as sun_reset_rays.hlsli asks, the descriptor table memory table_lists (t252 space1),
// the byte shifts of the heap's views view_shifts (t253 space1), and the structure views scene0 (near) and scene1 (far).
// The two tables below are the program's root data: `pass` its dword 5 (T1), `title` its dword 4 (T0). The includer also
// names its samplers s1 (the cloud picture's), s2 (the fibres') and s3 (the alpha test's) SUN_SAMPLER_CLOUD,
// SUN_SAMPLER_FIBRE and SUN_SAMPLER_ALPHA.
#ifndef SUN_SURFACE_HLSLI
#define SUN_SURFACE_HLSLI

#include "neat_sun_reset_rays.hlsli"

// Wave-uniform descriptor slot and view-shift helpers so hoisted slots/shifts live in SGPRs.
uint sun_slot_u(uint table, uint entry)
{
    return WaveReadLaneFirst(sun_slot(table, entry));
}
uint sun_shift(uint slot)
{
    return WaveReadLaneFirst(view_shifts.Load<uint>(min(slot, 2097151u) << 2u));
}
uint sun_tex_slot(uint table, uint entry)
{
    return min(sun_slot_u(table, entry), 999999u);
}
uint sun_at_fast(uint shift, uint off)
{
    uint sum = off + shift;
    return min((sum < shift) ? off : sum, 2147483584u) & 4294967292u;
}
uint sun_load_fast(uint slot, uint shift, uint off)
{
    ByteAddressBuffer r = ResourceDescriptorHeap[slot];
    return r.Load<uint>(sun_at_fast(shift, off));
}
uint2 sun_load2_fast(uint slot, uint shift, uint off)
{
    ByteAddressBuffer r = ResourceDescriptorHeap[slot];
    return r.Load2(sun_at_fast(shift, off));
}
uint4 sun_load4_fast(uint slot, uint shift, uint off)
{
    ByteAddressBuffer r = ResourceDescriptorHeap[slot];
    return r.Load4(sun_at_fast(shift, off));
}

// Constants that the table may name by their address: then the view of the whole heap at the address, else the view itself,
// without the shift that a structured view has.
struct SunBlock { uint slot; uint first; };
SunBlock sun_block(uint table, uint entry)
{
    uint e = sun_slot(table, entry);
    bool placed = (e >> 31u) != 0u;
    SunBlock b;
    b.slot = min(placed ? 606783u : e, 999999u);
    b.first = placed ? (e << 4u) : 0u;
    return b;
}
SunBlock sun_block_u(uint table, uint entry)
{
    uint e = sun_slot_u(table, entry);
    bool placed = (e >> 31u) != 0u;
    SunBlock b;
    b.slot = min(placed ? 606783u : e, 999999u);
    b.first = placed ? (e << 4u) : 0u;
    return b;
}
float4 sun_block4(SunBlock b, uint off)
{
    ByteAddressBuffer r = ResourceDescriptorHeap[b.slot];
    return asfloat(r.Load4(min(b.first + off, 2147483584u)));
}

Texture2D<float4> sun_image(uint table, uint entry)
{
    Texture2D<float4> t = ResourceDescriptorHeap[min(sun_slot(table, entry), 999999u)];
    return t;
}

// What is the same for every pixel of a frame. All uniform descriptor slots, view shifts,
// cloud transform constants, and alpha-test table descriptors are hoisted once here into SGPRs.
struct SunView
{
    uint pass;             // the two descriptor tables (kept for rare shading/backlit paths)
    uint title;
    float2 size;           // of the picture, in pixels
    float2 texel;          // 1 / size
    float reach;           // the distance along the view axis is reach / (top - depth)
    float top;
    float tangent;         // of half the angle the picture's height spans
    float3 across;         // the view ray through (x, y) from -1 to 1: across * x + down * y + ahead
    float3 down;
    float3 ahead;
    uint frame;
    float start;           // the factor of a ray's t min for the distance from the camera
    float2 cosine;         // of the sun's half angle: near the middle of the cloud picture's reach, and where that says nothing
    float2 moving;         // the same for what moves
    float bump;            // the depth that a height of the material's picture stands for
    SunLight sun;
    float2 thin;           // between these distances the far query drops what is not opaque, pixel by pixel
    uint3 dither;          // and the order it does so in
    float max_disc;        // conservative upper bound on sin(half_angle) for fast back-face reject

    // Hoisted cloud transform and transmission scalars
    float4 cloud_rx;
    float4 cloud_ry;
    float4 cloud_rz;
    float cloud_base;
    float cloud_edge;

    // Hoisted pass/block descriptor slots & tile list base
    uint depths_slot;
    uint words_slot;
    uint info_slot;
    uint list_slot;
    uint list_base;

    // Hoisted G-buffer / noise / cloud texture slots
    uint stencil_slot;
    uint normal_slot;
    uint rough_slot;
    uint moves_slot;
    uint kind_slot;
    uint thin_slot;
    uint detail_slot;
    uint depth_below_slot;
    uint layer_depth_slot;
    uint noise_slot;
    uint cloud_tex_slot;

    // Hoisted world buffer & current frame id (for moving-blocker detection)
    uint world_slot;
    uint world_shift;
    uint world_frame_id;

    // Hoisted alpha-test / commit-record buffer slots & shifts
    uint records_slot;
    uint records_shift;
    uint instances_slot;
    uint instances_shift;
    uint rows_slot;
    uint rows_shift;

    // True when `LARP_SUN_LEAF_SHADOWS` (default on) is enabled: run per-triangle vertex-UV
    // alpha testing on non-opaque `(32u & rec4) == 0u` candidates in `scene0` (the game's
    // original Near Shadow TLAS, mask 0xE5), instead of unconditionally committing class-3
    // leaf triangles solid.
    bool leaf_mode;
};

SunView sun_view(uint pass, uint title, bool leaf_mode)
{
    SunView v;
    v.pass = pass;
    v.title = title;
    v.leaf_mode = WaveReadLaneFirst(leaf_mode);

    uint view_raw = sun_slot_u(pass, 128u);
    uint view_slot = min(view_raw, 999999u);
    uint view_shift = sun_shift(view_raw);
    float4 a = asfloat(sun_load4_fast(view_slot, view_shift, 4u));
    float4 b = asfloat(sun_load4_fast(view_slot, view_shift, 20u));
    float4 c = asfloat(sun_load4_fast(view_slot, view_shift, 36u));
    float4 d = asfloat(sun_load4_fast(view_slot, view_shift, 68u));
    v.tangent = a.x;
    v.reach = a.y;
    v.top = a.z + 1.0f;
    v.across = float3(a.w, b.z, c.y);
    v.down = float3(b.x, b.w, c.z);
    v.ahead = float3(b.y, c.x, c.w);
    v.size = d.xy;
    v.texel = d.zw;

    SunBlock settings = sun_block_u(title, 2240u);
    float4 e = sun_block4(settings, 208u);
    v.start = e.x;
    v.frame = asuint(e.w);
    v.cosine = sun_block4(settings, 176u).zw;
    v.moving = sun_block4(settings, 192u).zw;
    float min_cos = min(min(v.cosine.x, v.cosine.y), min(v.moving.x, v.moving.y));
    v.max_disc = sqrt(max(0.0f, 1.0f - min_cos * min_cos)) + 1.0e-4f;

    uint world_raw = sun_slot_u(title, 320u);
    v.world_slot = min(world_raw, 999999u);
    v.world_shift = sun_shift(world_raw);
    v.bump = asfloat(sun_load_fast(v.world_slot, v.world_shift, 308u));
    v.dither = uint3(
        sun_load_fast(v.world_slot, v.world_shift, 1520u),
        sun_load_fast(v.world_slot, v.world_shift, 1532u),
        sun_load_fast(v.world_slot, v.world_shift, 1536u));
    v.world_frame_id = WaveReadLaneFirst(sun_load_fast(v.world_slot, v.world_shift, 1808u));

    SunBlock light = sun_block_u(pass, 544u);
    v.sun.axis_cos = sun_block4(light, 208u).xyz;
    v.sun.axis_sin = sun_block4(light, 224u).xyz;
    v.thin = sun_block4(light, 256u).xy;

    SunBlock rows = sun_block_u(pass, 480u);
    v.sun.to_sun = -float3(sun_block4(rows, 0u).z, sun_block4(rows, 16u).z, sun_block4(rows, 32u).z);
    v.cloud_rx = sun_block4(rows, 528u);
    v.cloud_ry = sun_block4(rows, 544u);
    v.cloud_rz = sun_block4(rows, 560u);

    uint clouds_raw = sun_slot_u(title, 288u);
    uint clouds_slot = min(clouds_raw, 999999u);
    uint clouds_shift = sun_shift(clouds_raw);
    v.cloud_base = asfloat(sun_load_fast(clouds_slot, clouds_shift, 584u));
    v.cloud_edge = asfloat(sun_load_fast(clouds_slot, clouds_shift, 580u));

    uint counts_raw = sun_slot_u(pass, 64u);
    uint count_at = (asuint(sun_block4(sun_block_u(pass, 448u), 0u).x) & 31u) << 3u;
    v.list_base = WaveReadLaneFirst(sun_load_fast(min(counts_raw, 999999u), sun_shift(counts_raw), count_at));

    v.depths_slot = sun_tex_slot(pass, 224u);
    v.words_slot = sun_tex_slot(pass, 384u);
    v.info_slot = sun_tex_slot(pass, 352u);
    v.list_slot = sun_tex_slot(title, 1920u);

    v.stencil_slot = sun_tex_slot(title, 800u);
    v.normal_slot = sun_tex_slot(title, 1664u);
    v.rough_slot = sun_tex_slot(title, 1376u);
    v.moves_slot = sun_tex_slot(title, 1888u);
    v.kind_slot = sun_tex_slot(title, 960u);
    v.thin_slot = sun_tex_slot(title, 1088u);
    v.detail_slot = sun_tex_slot(title, 1856u);
    v.depth_below_slot = sun_tex_slot(title, 1344u);
    v.layer_depth_slot = sun_tex_slot(title, 1440u);
    v.noise_slot = sun_tex_slot(title, 576u);
    v.cloud_tex_slot = sun_tex_slot(title, 1248u);

    uint rec_raw = sun_slot_u(title, 256u);
    v.records_slot = min(rec_raw, 999999u);
    v.records_shift = sun_shift(rec_raw);
    uint inst_raw = sun_slot_u(title, 32u);
    v.instances_slot = min(inst_raw, 999999u);
    v.instances_shift = sun_shift(inst_raw);
    uint rows_raw = sun_slot_u(title, 672u);
    v.rows_slot = min(rows_raw, 999999u);
    v.rows_shift = sun_shift(rows_raw);
    return v;
}

float sun_distance(SunView v, float depth) { return v.reach * (1.0f / (v.top - depth)); }

// The view ray through a point of the picture, x and y from -1 to 1.
float3 sun_ahead(SunView v, float2 at) { return v.ahead + (v.across * at.x + v.down * at.y); }

float3 sun_unit(float3 n) { return n * rsqrt(n.z * n.z + (n.x * n.x + n.y * n.y)); }

// Two 12 bit octahedral coordinates in three bytes.
float3 sun_octahedral(float3 texel)
{
    uint low = (uint(255.0f * texel.y) << 8u) | uint(255.0f * texel.x);
    float2 e;
    e.x = (0.00024420025874860584735870361328125f * float(4095u & low)) * 2.0f + (-1.0f);
    e.y = (0.00024420025874860584735870361328125f * float((((uint(255.0f * texel.z) << 16u) | low) >> 12u) & 4095u)) * 2.0f + (-1.0f);
    float z = (1.0f - abs(e.x)) - abs(e.y);
    float fold = clamp(-z, 0.0f, 1.0f);
    e.x = e.x + ((0.0f <= e.x) ? -fold : fold);
    e.y = e.y + ((0.0f <= e.y) ? -fold : fold);
    return sun_unit(float3(e, z));
}

// The depth image of the surfaces below what the main one holds, as a distance.
float sun_distance_below(SunView v, int2 at)
{
    Texture2D<float4> t = ResourceDescriptorHeap[v.depth_below_slot];
    return v.reach * (1.0f / (v.top - abs(t.Load(int3(at, 0)).x)));
}

// The normal of the triangle in the depth image: from the pixel to the next one right and the next one down, or to the one
// before at the picture's last column and row.
float3 sun_geometric(SunView v, uint2 pixel, float2 at, float3 ahead)
{
    int2 last = int2(v.size + (-1.0f));
    int step_x = (float(int(pixel.x)) == (v.size.x + (-1.0f))) ? -1 : 1;
    int step_y = (float(int(pixel.y)) == (v.size.y + (-1.0f))) ? -1 : 1;
    int2 p = int2(pixel);
    int2 here = clamp(p, 0, last);
    float3 from = ahead * sun_distance_below(v, p);
    float3 right = sun_ahead(v, float2(v.texel.x * (float(step_x) * 2.0f) + at.x, at.y)) * sun_distance_below(v, int2(clamp(p.x + step_x, 0, last.x), here.y)) - from;
    float3 below = sun_ahead(v, float2(at.x, v.texel.y * -(float(step_y) * 2.0f) + at.y)) * sun_distance_below(v, int2(here.x, clamp(p.y + step_y, 0, last.y))) - from;
    float3 n = sun_unit(cross(below, right));
    return sun_unit(((step_x != step_y) ? -1.0f : 1.0f) * n);
}

// The normal of the two kinds of material (21, 22 and 29 of the game's list) whose lighting does not go by the normal in
// the picture: along a fibre's direction, or a blend with the normal of what lies under it.
float3 sun_shading(SunView v, uint2 pixel, uint kind, float3 normal, float4 cover, float4 detail, float height)
{
    uint bit = uint(v.size.x * float(pixel.y) + float(pixel.x));
    Buffer<float4> marks = ResourceDescriptorHeap[min(sun_slot(v.title, 160u), 999999u)];
    uint marked = (1u << (bit & 31u)) & asuint(marks.Load(min(bit >> 5u, 134217727u)).x);

    float4 lower = sun_image(v.title, 1152u).Load(int3(pixel, 0));
    float3 under = sun_octahedral(lower.xyz);
    float weight = 1.0f - lower.w;
    uint blends = (uint(255.0f * height) >> 6u) & 1u;

    if (kind == 29u)
    {
        if (blends == 0u || marked == 0u)
        {
            return normal;
        }
        float3 mixed = sun_unit((under - normal) * weight + normal);
        return sun_unit((mixed - normal) * weight + normal);
    }

    uint word = uint(255.0f * detail.y);
    uint strand = ((word << 8u) & 1792u) | uint(255.0f * detail.x);
    float3 along = float3(1.0f, 0.0f, 0.0f);
    float3 beside = float3(0.0f, 1.0f, 0.0f);
    float3 axis = float3(0.0f, 0.0f, 1.0f);
    float3 base = normal;
    if (strand != 2047u)
    {
        uint strands = sun_slot(v.title, 480u);
        float3 t = asfloat(sun_load4(strands, strand * 32u)).xyz;
        axis = asfloat(sun_load4(strands, strand * 32u + 12u)).xyz;
        along = sun_unit(t - axis * (t.z * axis.z + (t.x * axis.x + t.y * axis.y)));
        beside = sun_unit(cross(t, axis));
        if (1.0f > detail.z)
        {
            float2 scale = sun_block4(sun_block(v.title, 2112u), 48u).zw;
            float2 ripple = scale.x * (sun_image(v.title, 704u).SampleLevel(SUN_SAMPLER_FIBRE, scale.y * cover.yz, 0.0f).xy * 2.0f + (-1.0f));
            base = sun_unit((1.0f - detail.z) * (along * ripple.x + beside * ripple.y) + normal);
        }
    }
    float3 mixed = sun_unit(weight * (under - base) + base);

    float3 bent = normal;
    float amount = ((word & 8u) == 0u) ? detail.z : 0.0f;
    if ((0.01960784383118152618408203125f < amount) && (strand != 2047u))
    {
        float2 e = cover.yz * 2.0f + (-1.0f);
        float3 w = along * e.x + beside * e.y;
        float3 shape = sun_block4(sun_block(v.title, 2112u), 80u).xyz;
        float3 low = shape.y * (w * -rsqrt(max(dot(w, w), 1e-12f)) - axis) + axis;
        float rad = clamp(sqrt(e.x * e.x + e.y * e.y) * shape.x, 0.0f, 1.0f);
        float3 high = (axis - low) * ((rad > 0.0f) ? exp2(shape.z * log2(rad)) : 0.0f) + low;
        bent = sun_unit(amount * (sun_unit(high) - normal) + normal);
    }
    return (blends != 0u) ? sun_unit((mixed - bent) * weight + bent) : bent;
}

// How far from its middle the sun's disc counts here: 0 under the open sky, 1 where the cloud picture says nothing.
float sun_cover(SunView v, float3 pos)
{
    float4 rx = v.cloud_rx;
    float4 ry = v.cloud_ry;
    float4 rz = v.cloud_rz;
    float2 uv = float2(rx.w + (rx.z * pos.z + (rx.y * pos.y + rx.x * pos.x)), ry.w + (ry.z * pos.z + (ry.y * pos.y + ry.x * pos.x)));
    float high = rz.w + (rz.z * pos.z + (rz.y * pos.y + rz.x * pos.x));
    float2 off = abs(uv * 2.0f + (-1.0f));
    float3 cloud = 0.0f;
    float edge = 1.0f;
    if (!(off.x > 1.0f) && !(off.y > 1.0f))
    {
        Texture2D<float4> tex = ResourceDescriptorHeap[v.cloud_tex_slot];
        cloud = tex.SampleLevel(SUN_SAMPLER_CLOUD, uv, 1.0f).xyz;
        edge = clamp(10.0f * ((-0.89999997615814208984375f) + max(off.x, off.y)), 0.0f, 1.0f);
    }
    float through = clamp(v.cloud_base + exp2((-1.44269502162933349609375f) * min(cloud.z, max(0.0f, high * cloud.y - cloud.x))), 0.0f, 1.0f);
    return edge * (v.cloud_edge - through) + through;
}

// Whether the depth is that of the layer the tile says lies over part of it: there the sun is a point.
bool sun_on_layer(SunView v, uint flags, uint2 pixel, float depth)
{
    if ((flags & 128u) == 0u)
    {
        return false;
    }
    Texture2D<float4> layer_depth = ResourceDescriptorHeap[v.layer_depth_slot];
    return 9.9999997473787516355514526367188e-06f > abs(depth - layer_depth.Load(int3(pixel, 0)).x);
}

// A pixel's surface. `flags` is the tile's word of the list, `layer` as sun_on_layer() says.
// Returns true if the pixel is strictly back-facing opaque (`away = true`, no ray needed).
bool sun_surface_fast(SunView v, uint2 pixel, float depth, uint flags, bool layer, out SunPixel s, out bool movable, out bool glossy, out bool skin)
{
    s = (SunPixel)0;
    movable = false;
    glossy = false;
    skin = false;

    Texture2D<float4> normal_tex = ResourceDescriptorHeap[v.normal_slot];
    float4 norm_raw = normal_tex.Load(int3(pixel, 0));
    glossy = (norm_raw.x > 0.75f);
    float3 normal = sun_octahedral(norm_raw.yzw);
    Texture2D<float4> kind_tex = ResourceDescriptorHeap[v.kind_slot];
    uint kind = 31u & uint(255.0f * kind_tex.Load(int3(pixel, 0)).w);
    skin = (kind == 19u) || (kind == 20u);
    bool has_thin_back = (((0x101c18fcu >> kind) & 1u) != 0u) || (kind == 27u);

    Texture2D<float4> stencil_tex = ResourceDescriptorHeap[v.stencil_slot];
    uint stencil = asuint(stencil_tex.Load(int3(pixel, 0)).y);
    movable = ((stencil & 3u) == 1u) || ((stencil & 7u) == 2u) || ((stencil & 8u) != 0u) || ((stencil & 64u) != 0u) || skin;

#if SUN_AWAY_ALONE
    // Strictly back-facing opaque pixels have N.L < -max_disc across the entire sun disc and back == 0:
    // lighting multiplies by max(N.L, 0) = 0, so skip all remaining G-buffer loads and ray setup.
    // `movable` is read above so back-facing moving character contours still trigger 8 spp on edge tiles.
    if (!layer && !has_thin_back && (kind != 29u) && (dot(normal, v.sun.to_sun) < -v.max_disc))
    {
        return true;
    }
#endif

    float distance = abs(sun_distance(v, depth));
    float2 at = v.texel * (0.5f + float2(pixel)) * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f);
    float3 ahead = sun_ahead(v, at);
    float3 pos = distance * ahead;
    Texture2D<float4> rough_tex = ResourceDescriptorHeap[v.rough_slot];
    float4 rough = rough_tex.Load(int3(pixel, 0));

    // The ray starts later by the depth the material's height stands for, seen along the view ray.
    float bias = 0.0f;
    if (!layer && !movable)
    {
        float height = rough.x * 2.0f + (-1.0f);
        float sunk = (abs(height) * height) * (5.75904178619384765625f * (v.bump * 0.5f));
        float seen = sunk * (-normal.z * ahead.z + (normal.x * -ahead.x - normal.y * ahead.y));
        float most = v.bump * 0.5f;
        bias = 1.5f * abs(max(min(seen, -most), min(max(seen, -most), most))) + 0.5f * min(abs(sunk), most);
    }

    // The sun's size: smaller or larger under clouds, and another one for what moves.
    float cover = ((flags & 8u) != 0u) ? sun_cover(v, pos) : 1.0f;
    Texture2D<float4> moves_tex = ResourceDescriptorHeap[v.moves_slot];
    float moves = max(((stencil & 8u) != 0u) ? 1.0f : 0.0f, moves_tex.Load(int3(pixel, 0)).x);
    float cosine = layer ? 1.0f : (cover * (v.cosine.x - v.cosine.y) + v.cosine.y);
    if (0.0f < moves)
    {
        cosine = moves * ((cover * (v.moving.x - v.moving.y) + v.moving.y) - cosine) + cosine;
    }

    // What lets light through from behind, by the kind of material.
    float4 thin = 0.0f;
    float back = 0.0f;
    if (has_thin_back)
    {
        Texture2D<float4> thin_tex = ResourceDescriptorHeap[v.thin_slot];
        thin = thin_tex.Load(int3(pixel, 0));
        back = (kind == 27u)
            ? (0.066666670143604278564453125f * float((uint(255.0f * thin.w) >> 4u) & 15u))
            : thin.w;
    }

    uint curve = 0u;
    float4 detail = 0.0f;
    bool has_detail = false;
    if ((kind == 19u) || (kind == 29u))
    {
        Texture2D<float4> detail_tex = ResourceDescriptorHeap[v.detail_slot];
        detail = detail_tex.Load(int3(pixel, 0));
        has_detail = true;
        if (kind == 19u)
        {
            bool late = 32767u < ((uint(255.0f * detail.w) << 8u) + uint(255.0f * detail.z));
            curve = sun_load_fast(v.world_slot, v.world_shift, late ? 1504u : 1508u);
        }
        else
        {
            back = detail.w;
            curve = uint(255.0f * detail.x) & 127u;
        }
    }

    // Exact sun_pixel() fields; skip sun_geometric() and sun_shading() whenever off_min >= 2 * unit
    // (since slope <= 1 and u.z < 1 guarantee slope * (u.z * unit + unit) <= 2 * unit <= off_min).
    uint st = 7u & stencil;
    float unit = ((0.0f < back) && (kind != 19u) && (kind != 29u) && (st != 5u))
        ? 0.004999999888241291046142578125f
        : 0.001000000047497451305389404296875f;
    float off_min = ((3u & st) == 1u) ? 0.0f : (0.004999999888241291046142578125f * (0.5f * distance));
    float slope = 0.0f;
    if (off_min < (2.0f * unit))
    {
        float3 shading = normal;
        if ((kind == 21u) || (kind == 22u) || (kind == 29u))
        {
            if (!has_detail)
            {
                Texture2D<float4> detail_tex = ResourceDescriptorHeap[v.detail_slot];
                detail = detail_tex.Load(int3(pixel, 0));
            }
            if (!has_thin_back && (kind != 29u))
            {
                Texture2D<float4> thin_tex = ResourceDescriptorHeap[v.thin_slot];
                thin = thin_tex.Load(int3(pixel, 0));
            }
            shading = sun_shading(v, pixel, kind, normal, thin, detail, rough.x);
        }
        float3 geometric = sun_geometric(v, pixel, at, ahead);
        float lean = dot(geometric, shading);
        float lean2 = lean * lean;
        slope = clamp(1.0f - lean2 * lean2, 0.0f, 1.0f);
    }

    uint material = (uint(255.0f * rough.w) << 8u) | uint(255.0f * rough.z);
    float start = distance * v.start;
    s.traced = false;
    s.pixel = pixel;
    s.pos = pos;
    s.normal = normal;
    s.slope = slope;
    s.stencil = st;
    s.unit = unit;
    s.off_min = off_min;
    s.back = back;
    s.curve = curve;
    s.material = material;
    s.bias = bias;
    s.tmin = max(0.001000000047497451305389404296875f, (start + start) + bias);
    float away_f = clamp(0.01666666753590106964111328125f * (distance - 140.0f), 0.0f, 1.0f);
    s.far_step = (away_f * (away_f * (3.0f - 2.0f * away_f))) * (-5.0f) + 8.5f;
    s.disc = sqrt(max(0.0f, 1.0f - cosine * cosine));

    // The far query looks at one side of the triangles, and with the distance at the opaque ones alone.
    uint sides = (0.0f < moves) ? 16u : 32u;
    if (v.thin.x <= distance)
    {
        float2 third = 0.3333333432674407958984375f * float2(v.dither.yz + pixel);
        float2 part = min(frac(third), 0.999999940395355224609375f);
        uint turn = (v.dither.x + uint(int(3.0f * part.x + 3.0f * (3.0f * part.y)))) % 9u;
        float keep = (turn != 0u) ? (0.100000001490116119384765625f * float((407331666u >> ((turn - 1u) << 2u)) & 15u)) : 0.89999997615814208984375f;
        sides |= (keep > clamp((distance - v.thin.x) * (1.0f / (v.thin.y - v.thin.x)), 0.0f, 1.0f)) ? 0u : 128u;
    }
    s.far_flags = 516u | sides;
    return false;
}

// One ray to a point of the sun's disc.
struct SunRay
{
    float3 origin;
    float3 direction;
    float facing;  // the cosine between the direction and the surface's normal
};

// Load one 128x128x8 STBN slice per pixel per frame so Cranley-Patterson shifted Sobol
// preserves both 2D spatial blue noise (canceled cleanly by pre-RR SSSS on skin) and
// 8-frame inter-frame temporal STBN anti-correlation.
float3 sun_noise(SunView v, uint2 pixel, uint slice, uint2 shift)
{
    uint2 q = (pixel + shift) & 127u;
    Buffer<float4> texels = ResourceDescriptorHeap[v.noise_slot];
    uint noise = asuint(texels.Load((slice << 14u) | (q.y << 7u) | q.x).x);
    return 0.00390625f * (0.5f + float3(noise & 255u, (noise >> 8u) & 255u, (noise >> 16u) & 255u));
}

SunRay sun_aim(SunView v, SunPixel s, float3 base_u, uint r_idx)
{
    // Exact 16-point 2D Sobol (0,4,2)-net scaled by 1/16: every power-of-2 prefix
    // (1, 2, 4, 8, 16) is an unbiased stratified (0,m,2)-net on the sun disc.
    // Because base_u is an odd half-integer / 256 and sob * 0.0625 is an even multiple / 256,
    // u.xy can never equal 0.5 (so `a` and `b` below are guaranteed non-zero).
    static const uint2 SOBOL16[16] = {
        uint2( 0u,  0u), uint2( 8u,  8u), uint2( 4u, 12u), uint2(12u,  4u),
        uint2( 2u, 10u), uint2(10u,  2u), uint2( 6u,  6u), uint2(14u, 14u),
        uint2( 1u, 15u), uint2( 9u,  7u), uint2( 5u,  3u), uint2(13u, 11u),
        uint2( 3u,  5u), uint2(11u, 13u), uint2( 7u,  9u), uint2(15u,  1u)
    };
    uint2 sob = SOBOL16[r_idx & 15u];
    float3 u = frac(base_u + float3(float(sob.x), float(sob.y), float(sob.x)) * 0.0625f);

    // The square to the disc, ring by ring, and the disc to a direction.
    float a = u.x * 2.0f - 1.0f;
    float b = u.y * 2.0f - 1.0f;
    bool wide = abs(a) > abs(b);
    float turn = wide ? (0.785398185253143310546875f * (b * (1.0f / a))) : ((a * (1.0f / b)) * (-0.785398185253143310546875f) + 1.57079637050628662109375f);
    float2 ring;
    sincos(turn, ring.y, ring.x);
    float2 e = s.disc * ((wide ? a : b) * ring);

    SunRay r;
    r.direction = (v.sun.axis_cos * e.x + v.sun.axis_sin * e.y) + v.sun.to_sun * sqrt(max(0.0f, 1.0f - dot(e, e)));
    r.origin = s.pos + s.normal * max(s.slope * (u.z * s.unit + s.unit), s.off_min);
    r.facing = dot(s.normal, r.direction);

    // A ray that leaves through the back of a surface that lets light through starts behind it.
    if ((0.0f < s.back) && (s.stencil != 5u) && (0.0f > r.facing))
    {
        bool keep = false;
        if (s.stencil == 0u)
        {
            uint entry = sun_load(sun_slot(v.title, 608u), s.material * 48u + 12u) >> 16u;
            keep = (1u & (sun_load(sun_slot(v.title, 96u), entry * 32u + 24u) >> 20u)) != 0u;
        }
        if (!keep)
        {
            float depth = ((3u & s.stencil) == 1u) ? 0.02999999932944774627685546875f : 0.100000001490116119384765625f;
            if (s.curve != 0u)
            {
                float3 k = asfloat(sun_load4(sun_slot(v.title, 640u), s.curve * 48u + 36u)).xyz;
                float rem = saturate(1.0f - s.back);
                depth = ((rem > 0.0f) ? exp2(k.x * log2(rem)) : 0.0f) * (k.z - k.y) + k.y;
            }
            r.origin = s.pos - s.normal * depth;
        }
    }
    return r;
}

// Whether the sun can light the surface along this ray at all.
bool sun_faces(SunPixel s, SunRay r) { return (s.back != 0.0f) || !(0.0f >= r.facing); }

// Per-triangle barycentric vertex-UV alpha test for non-opaque foliage candidates in scene0
// (matches trace_shadow_rays.hlsli:158-375; uses SUN_SAMPLER_FIBRE s2, the wrap linear sampler).
bool sun_commits_vertex_uv(SunView v, uint rec, uint rec0, uint rec4, uint primitive, float2 bary)
{
    if ((rec0 & (0x3C000u | 0x1000u | 0x0800u | 0x0200u)) != 0u)
    {
        return false;
    }
    float alpha_ref = asfloat(sun_load_fast(v.records_slot, v.records_shift, rec + 84u));
    if (!(0.0f < alpha_ref))
    {
        return (rec0 & 7u) == 3u;
    }
    uint2 r12_16 = sun_load2_fast(v.records_slot, v.records_shift, rec + 12u);
    uint idx_slot = (r12_16.x << 5u) >> 5u;
    uint vtx_slot = (r12_16.y << 5u) >> 5u;
    if ((idx_slot == 0u) || (vtx_slot == 0u))
    {
        return (rec0 & 7u) == 3u;
    }

    uint idx_buf_slot = min(idx_slot, 606782u);
    ByteAddressBuffer idx_buf = ResourceDescriptorHeap[NonUniformResourceIndex(idx_buf_slot)];
    uint idx_shift = view_shifts.Load<uint>(min(idx_buf_slot, 2097151u) << 2u);
    uint2 hdr = idx_buf.Load2(sun_at_fast(idx_shift, 0u));
    uint tri_base = ((hdr.x << 4u) & 2097136u) | 12u;
    uint tri_word = idx_buf.Load<uint>(sun_at_fast(idx_shift, (primitive << 2u) + tri_base));
    uint grp_off = 12u + (32752u & (tri_word >> 17u));
    uint2 grp = idx_buf.Load2(sun_at_fast(idx_shift, grp_off));
    uint v_base = (tri_base + (hdr.y << 2u)) + ((((grp.x << 2u) & 65536u) | (65535u & grp.y)) << 1u);

    uint off0 = v_base + (254u & (tri_word << 1u));
    uint w0 = idx_buf.Load<uint>(sun_at_fast(idx_shift, off0 & 0xFFFFFFFCu));
    uint vi0 = ((off0 & 2u) != 0u) ? (w0 >> 16u) : (w0 & 65535u);

    uint off1 = v_base + (254u & (tri_word >> 6u));
    uint w1 = idx_buf.Load<uint>(sun_at_fast(idx_shift, off1 & 0xFFFFFFFCu));
    uint vi1 = ((off1 & 2u) != 0u) ? (w1 >> 16u) : (w1 & 65535u);

    uint off2 = v_base + (254u & (tri_word >> 13u));
    uint w2 = idx_buf.Load<uint>(sun_at_fast(idx_shift, off2 & 0xFFFFFFFCu));
    uint vi2 = ((off2 & 2u) != 0u) ? (w2 >> 16u) : (w2 & 65535u);

    bool swap_v = ((rec4 >> 6u) & 1u) != 0u;
    uint v0 = (swap_v ? vi2 : vi0) & 0xFFFFFFu;
    uint v1 = vi1 & 0xFFFFFFu;
    uint v2 = (swap_v ? vi0 : vi2) & 0xFFFFFFu;

    uint vtx_buf_slot = min(vtx_slot, 606782u);
    ByteAddressBuffer vtx_buf = ResourceDescriptorHeap[NonUniformResourceIndex(vtx_buf_slot)];
    uint vtx_shift = view_shifts.Load<uint>(min(vtx_buf_slot, 2097151u) << 2u);
    uint fmt_word = vtx_buf.Load<uint>(sun_at_fast(vtx_shift, 12u));
    uint stride = (fmt_word >> 3u) & 60u;
    uint fmt = fmt_word & 15u;
    uint uv_base = (fmt_word >> 7u) & 33554428u;

    float2 uv0, uv1, uv2;
    if (fmt == 2u)
    {
        uv0 = asfloat(vtx_buf.Load2(sun_at_fast(vtx_shift, v0 * stride + uv_base)));
        uv1 = asfloat(vtx_buf.Load2(sun_at_fast(vtx_shift, v1 * stride + uv_base)));
        uv2 = asfloat(vtx_buf.Load2(sun_at_fast(vtx_shift, v2 * stride + uv_base)));
    }
    else
    {
        float uv_scale = asfloat(vtx_buf.Load<uint>(sun_at_fast(vtx_shift, 124u)));
        uint p0 = vtx_buf.Load<uint>(sun_at_fast(vtx_shift, v0 * stride + uv_base));
        uint p1 = vtx_buf.Load<uint>(sun_at_fast(vtx_shift, v1 * stride + uv_base));
        uint p2 = vtx_buf.Load<uint>(sun_at_fast(vtx_shift, v2 * stride + uv_base));
        uv0 = uv_scale * max(float2(int(p0 << 16u) >> 16, int(p0) >> 16) * (1.0f / 32767.0f), -1.0f);
        uv1 = uv_scale * max(float2(int(p1 << 16u) >> 16, int(p1) >> 16) * (1.0f / 32767.0f), -1.0f);
        uv2 = uv_scale * max(float2(int(p2 << 16u) >> 16, int(p2) >> 16) * (1.0f / 32767.0f), -1.0f);
    }

    float w_bary = (1.0f - bary.x) - bary.y;
    float2 uv_raw = w_bary * uv0 + bary.x * uv1 + bary.y * uv2;
    float4 uv_xform = asfloat(sun_load4_fast(v.records_slot, v.records_shift, rec + 68u));
    float2 uv = uv_raw * uv_xform.xy + uv_xform.zw;
    uint tex_slot = min((sun_load_fast(v.records_slot, v.records_shift, rec + 52u) << 5u) >> 5u, 606782u);
    Texture2D<float4> tex = ResourceDescriptorHeap[NonUniformResourceIndex(tex_slot)];
    return tex.SampleLevel(SUN_SAMPLER_FIBRE, uv, 0.0f).w >= alpha_ref;
}

// Fast alpha-test commit using hoisted buffer slots and shifts (zero table_lists/view_shifts loads per candidate).
bool sun_commits_fast(SunView v, uint leg, uint record, uint instance, uint primitive, float2 bary, float3 at, SamplerState smp)
{
    uint rec = record * 116u;
    uint rec4 = sun_load_fast(v.records_slot, v.records_shift, rec + 4u);
    if ((32u & rec4) == 0u)
    {
        uint rec0 = sun_load_fast(v.records_slot, v.records_shift, rec);
        if (v.leaf_mode && (leg < 2u))
        {
            return sun_commits_vertex_uv(v, rec, rec0, rec4, primitive, bary);
        }
        return 3u == (7u & rec0);
    }
    uint inst = ((instance >> 10u) & 8191u) * 68u;
    uint picture = (sun_load_fast(v.instances_slot, v.instances_shift, inst + 48u) << 5u) >> 5u;
    uint row = ((sun_load_fast(v.instances_slot, v.instances_shift, inst + 60u) >> 16u) + (1023u & instance)) << 5u;
    float4 u = asfloat(sun_load4_fast(v.rows_slot, v.rows_shift, row));
    float4 vr = asfloat(sun_load4_fast(v.rows_slot, v.rows_shift, row + 16u));
    float2 uv = float2((u.x * at.x + u.y * at.y) + (u.z * at.z + u.w), (vr.x * at.x + vr.y * at.y) + (vr.z * at.z + vr.w));
    Texture2D<float4> t = ResourceDescriptorHeap[NonUniformResourceIndex(min(picture, 606782u))];
    return sun_to_half(t.SampleLevel(smp, uv, 0.0f).y) >= asfloat(sun_load_fast(v.records_slot, v.records_shift, rec + 84u));
}

struct SunReach
{
    bool lit;
    bool hit_moved;
};

// Whether the ray reaches the sun, plus hit metadata (moving blocker).
// Near (leg 0), close back-face continuation (leg 1), far (leg 2). One query object and one loop
// for all legs, so there is one alpha test in the program.
SunReach sun_reaches(SunView v, SunPixel s, SunRay r)
{
    SunReach res;
    res.lit = false;
    res.hit_moved = false;
    if (!isfinite(s.tmin) || !all(isfinite(r.origin)) || !all(isfinite(r.direction)))
    {
        res.lit = true;  // as the program: a ray that is no ray hits nothing
        return res;
    }
    uint leg = 0u;
    RayDesc ray = { r.origin, min(max(s.tmin, 0.0f), 4096.0f), r.direction, 4096.0f };
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    [loop] while (true)
    {
        if (leg == 2u)
        {
            q.TraceRayInline(scene1, s.far_flags, 0xA0u, ray);
        }
        else
        {
            q.TraceRayInline(scene0, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xE5u, ray);
        }
        while (q.Proceed())
        {
            if ((q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
                && sun_commits_fast(
                    v,
                    leg,
                    q.CandidateGeometryIndex() + (16383u & q.CandidateInstanceContributionToHitGroupIndex()),
                    q.CandidateInstanceID(),
                    q.CandidatePrimitiveIndex(),
                    q.CandidateTriangleBarycentrics(),
                    ray.Direction * q.CandidateTriangleRayT() + ray.Origin,
                    SUN_SAMPLER_ALPHA))
            {
                q.CommitNonOpaqueTriangleHit();
                break;
            }
        }
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            float t = q.CommittedRayT();
            uint record = q.CommittedGeometryIndex() + (16383u & q.CommittedInstanceContributionToHitGroupIndex());
            uint rec = record * 116u;
            uint rec0 = sun_load_fast(v.records_slot, v.records_shift, rec);
            if ((leg == 0u) && !q.CommittedTriangleFrontFace() && (0.4000000059604644775390625f > t) && ((rec0 & 8192u) != 0u))
            {
                ray.Origin = ray.Direction * (0.001000000047497451305389404296875f + t) + r.origin;
                leg = 1u;
                continue;
            }
            // Keep moving-blocker detection active for class-3 foliage/trees and far-TLAS hits:
            // raw shadows do not feed the console 1-spp denoiser, and hit_moved is what keeps
            // static receivers under swaying canopies out of eighth-rate / 4-spp.
            if (sun_load_fast(v.records_slot, v.records_shift, rec + 8u) == v.world_frame_id)
            {
                uint rec4 = sun_load_fast(v.records_slot, v.records_shift, rec + 4u);
                if (((rec4 & 8u) != 0u)
                    || (sun_load_fast(v.records_slot, v.records_shift, rec + 20u) != 0u)
                    || ((sun_load_fast(v.records_slot, v.records_shift, rec + 88u) & 0x07fbfdfeu) != 0u))
                {
                    res.hit_moved = true;
                }
            }
            break;
        }
        if (leg == 2u)
        {
            res.lit = true;
            break;
        }
        ray.Origin = r.origin;
        ray.TMin = min(max(s.tmin + ((0.20000000298023223876953125f * (1.0f / max(0.100000001490116119384765625f, abs(r.facing))) + s.bias) + s.far_step), 0.0f), 4096.0f);
        leg = 2u;
    }
    return res;
}

#endif
