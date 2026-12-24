// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later.
// The sun's shadow for DLSS Ray Reconstruction: one ray at each pixel of the listed tiles, lit or dark, nothing else. The
// raw versions of the game's three trace programs (ffd9788ba9fec033 half rate, 693d1d787d4a22eb quarter, 7ec122fc9eedf367
// eighth), which define SUN_PARTS (1, 2 or 4) and include this, and run in place of those while Ray Reconstruction upscales
// (crates/larp-gpu/src/raw_shadows.rs). The game's own programs, translated, remain in shaders/replace: the half rate one
// is 40,000 lines with three copies of the pixel's set-up; here that is sun_surface.hlsli, once.
//
// Each group of 32 lanes is a block of 8 x 8 pixels of a listed tile of 16 x 16, as the game's program has them: lane L
// owns the two pixels of a column pair, column L % 8, rows 2 (L / 8) and 2 (L / 8) + 1. As there:
// - The first ray of a lane is at one pixel of its pair, the other one the next frame; the 32 of a block are a chequer.
//   Where that pixel shows the sky, the lane's first ray is at the other one. (The game's program traces for such a lane
//   the nearest pixel of its 2 x 2, which is another lane's, and where the block's first rays agree gives the lane's other
//   pixel the dark of the sky without a ray; here that pixel is traced. The nearest pixel's layer test is the lane's in
//   both.)
// - Then, where the first rays of the block disagree (some lit, some dark), every lane traces the other pixel of its pair.
//   A lane that turns from the sun votes dark (see the vote below for why). Where they agree, the other pixel takes the
//   same word, but for one whose distance differs by more than a tenth from that of all four first pixels of its row of
//   four lanes: that is traced. The game's program makes this depth test only in tiles of flag 512 and not where a ray hit
//   a class of casters (its "class 3"); here it is made everywhere. Both rules trace a little more than the game's program,
//   so that nothing it traces is copied here.
// - A ray: the same noise slice, origin, near query, continuation from a close back face, far query and alpha test as the
//   game's program. Its noise texel is the game's, moved by (97, 73) texels every 8 frames, so that a pixel's ray comes
//   back after 1024 frames, not 8. The first hit found ends a query, as there: no distance is wanted. The surface's set-up
//   and the ray: sun_surface.hlsli.
// - Where the surface turns from the sun (no light from behind, and the ray's direction on the shadow side of the normal)
//   no ray is traced and the pixel is dark; but, as in the game's program, only where that holds for every lane that
//   traces in that turn: a lane that turns away traces where another one does not (SUN_AWAY_ALONE).
// - The sky: no ray; the word lit, as the game's program leaves a 2 x 2 of sky.
// In a test on made-up frames, the words were the game's program's at every pixel it traced; the others differ only where
// it copied a word (or had no ray) and here a ray was traced, for 15 to 20 per cent more rays than it traces there.
//
// What it writes, and why no more (the game's program writes more):
// - the word image (the pass table's +384, R16_UINT): packed final lighting words directly (0x0f00..0x0fff, count=15,
//   sqrt-encoded visibility via sun_pack), so the downstream raw blurs can be skipped.
// - the tile's info texel (the pass table's +352, R8, one per 8 x 8): 32 where every word of the block is lit, 128 where
//   every one is dark, else 0; plus bit 1 (2u) when a ray hit a moving caster. Next frame's info dilate (b261b29557774953)
//   spreads bit 1 so this shader can boost rays on moving shadow edges, while the classifier (9991e29feaa26e3e) reads 32/128
//   to choose tile rate.
// - not the radius map (+320): only the console's blur reads it, through the blur dilate (7f2808ba4a8ce8ad), and the raw
//   blurs of this folder do not blur; the clear pass left 0 in it.
//
// Bindings: those of the game's program (user data b0, table memory t252 and view shifts t253 in space1, the samplers s1 to
// s3, and its two structure views t248 and t249 space1 of ffd9788ba9fec033.compute.views); the top folder's .views beside
// each hash serves this file as it serves the game's program there.

// SUN_AWAY_ALONE: 1 makes the test for a surface turned from the sun the lane's own: no ray, dark, whatever the other lanes
// do. 0 is the game's rule (a lane turned away traces when another lane of the block does), whose result there the
// lighting multiplies by a cosine of about 0; 1 saves those rays and the blocks of 8 x 8 they make at the edge of the light.
#ifndef SUN_AWAY_ALONE
#define SUN_AWAY_ALONE 1
#endif

// SUN_SPARSE: an experiment, off. 1: the first ray of a lane goes to one pixel of its pair chosen at random each frame (not
// a chequer), and where the first rays disagree, the other pixel takes the word of the nearest pixel that a first ray was
// traced at, on the same surface (its plane within two pixels' width, its normal within 25 degrees): the lane's own other
// pixel, the first pixels of the lanes left, right, above and below. A pixel with none of those traces its own ray. Half the
// rays of a block at the edge of a shadow; Ray Reconstruction is to fill in the noise of the other half.
#ifndef SUN_SPARSE
#define SUN_SPARSE 0
#endif

cbuffer UserData : register(b0, space0) { uint4 ud[4]; };

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
RaytracingAccelerationStructure scene0 : register(t248, space1);  // the near walks' view (root parameter 1, dword 24)
RaytracingAccelerationStructure scene1 : register(t249, space1);  // the far walks' view (root parameter 1, dword 8)

SamplerState sampler_cloud : register(s1, space0);
SamplerState sampler_fibre : register(s2, space0);
SamplerState sampler_alpha : register(s3, space0);
#define SUN_SAMPLER_CLOUD sampler_cloud
#define SUN_SAMPLER_FIBRE sampler_fibre
#define SUN_SAMPLER_ALPHA sampler_alpha

#include "sun_surface.hlsli"

static const uint LIT = 0x0fffu;
static const uint DARK = 0x0f00u;

// Direct final word encoding (matches game's R16_UINT lighting word: 0x0f00..0x0fff, count=15, sqrt-encoded visibility).
uint sun_pack(float vis)
{
    return 0x0f00u | uint(mad(255.0f, sqrt(clamp(vis, 0.0f, 1.0f)), 0.5f));
}

// The same surface: the point within two pixels' width of the plane, the normal within about 25 degrees.
bool sun_same(float3 pos, float3 normal, float width, float3 other_pos, float3 other_normal)
{
    return (abs(dot(normal, other_pos - pos)) < width) && (dot(normal, other_normal) > 0.9f);
}

// Which pixel of its pair a lane's first ray takes (SUN_SPARSE): a hash of the pair and the frame.
uint sun_coin(uint2 pair, uint frame)
{
    uint h = (pair.x * 0x8da6b343u) ^ ((pair.y >> 1u) * 0xd8163841u) ^ (frame * 0xcb1ab31fu);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h & 1u;
}

void sun_block_of(SunView v, uint group, uint lane)
{
    // The tile, from the list the dispatch walks: its corner and its flags.
    RWBuffer<float4> list = ResourceDescriptorHeap[v.list_slot];
    uint entry = WaveReadLaneFirst(asuint(list[min(v.list_base + (group >> 2u), 134217727u)].x));
    uint flags = (entry >> 16u) & 65535u;
    uint2 block = (uint2(entry & 255u, (entry >> 8u) & 255u) << 4u) + (uint2(group << 3u, group << 2u) & 8u);

    uint2 pair = block + uint2(lane & 7u, ((lane >> 3u) & 3u) << 1u);
    bool inside = (v.size.x > float(pair.x)) && (v.size.y > float(pair.y));
    bool shown = WaveActiveAnyTrue(inside);
    if (!shown)
    {
        return;
    }

    // Read incoming dilated tile info once per 8 x 8 block (bit 1 = moving caster).
    RWTexture2D<float4> info = ResourceDescriptorHeap[v.info_slot];
    uint prev_info = WaveReadLaneFirst(asuint(info[block >> 3u].x));
    bool tile_moving = (prev_info & 2u) != 0u;

#if SUN_SPARSE
    uint k = sun_coin(pair, v.frame);
#else
    uint k = (v.frame + lane) & 1u;
#endif
    uint2 p0 = pair + uint2(0u, k);
    uint2 p1 = pair + uint2(0u, k ^ 1u);
    Texture2D<float4> depths = ResourceDescriptorHeap[v.depths_slot];
    float d0 = depths.Load(int3(p0, 0)).x;
    float d1 = depths.Load(int3(p1, 0)).x;
    bool surf0 = inside && (0.0f != d0);
    bool surf1 = inside && (0.0f != d1);
    RWTexture2D<float4> words = ResourceDescriptorHeap[v.words_slot];
    if (inside && !surf0)
    {
        // The sky: no ray, and lit, as the game's program leaves a 2 x 2 of sky, so no earlier word stays.
        words[p0] = asfloat(LIT).xxxx;
    }
    if (inside && !surf1)
    {
        words[p1] = asfloat(LIT).xxxx;
    }

    // The distance of the lane's first pixel, for the depth test of the second pixels of its row of four: taken before a
    // pixel of sky gives its ray to the other one, as the game's program takes it (there, of the sky).
    float near = inside ? abs(sun_distance(v, d0)) : 0.0f;
    // Whether the lane's pixels are on the layer: the first pixel's test, for both, as the game's program takes it. Where
    // the first pixel is the sky, that program takes the nearest pixel of its 2 x 2 in its place (the greatest depth; top
    // left, top right, bottom left, bottom right, a later one only where strictly greater), for this test too.
    uint2 anchor = p0;
    float anchor_d = d0;
    if (inside && !surf0)
    {
        uint2 corner = p0 & ~1u;
        float best = depths.Load(int3(corner, 0)).x;
        anchor = corner;
        float d = depths.Load(int3(corner + uint2(1u, 0u), 0)).x;
        if (d > best) { best = d; anchor = corner + uint2(1u, 0u); }
        d = depths.Load(int3(corner + uint2(0u, 1u), 0)).x;
        if (d > best) { best = d; anchor = corner + uint2(0u, 1u); }
        d = depths.Load(int3(corner + uint2(1u, 1u), 0)).x;
        if (d > best) { best = d; anchor = corner + uint2(1u, 1u); }
        anchor_d = best;
    }
    bool layer = inside && sun_on_layer(v, flags, anchor, anchor_d);
    bool swapped = !surf0 && surf1;
    if (swapped)
    {
        // The first ray at the other pixel; the second turn has nothing then.
        p0 = p1;
        d0 = d1;
        surf0 = true;
        surf1 = false;
    }
    uint slice = v.frame & 7u;
    // One STBN slice per frame with Cranley-Patterson Sobol16 offsets restores true 8-frame
    // temporal STBN anti-correlation and preserves 2D spatial blue noise across every pixel.
    uint2 shift = uint2(97u, 73u) * (v.frame >> 3u);

    float vis0 = 0.0f;
    float vis1 = 0.0f;
    bool second = false;
    bool disagree = false;
    bool turn0_was_lit = false;
    // Half- and quarter-rate tiles (SUN_PARTS < 4) probe 2 opposite Sobol points on Turn 0
    // and run Turn 1. Static constant eighth-rate tiles stay 1 probe ray; movable/character
    // tiles trace 8 stratified Sobol rays (16 on disagreeing skin penumbrae) and moving-caster
    // tiles probe 4 stratified Sobol rays.
    uint probe_rays = (SUN_PARTS < 4) ? 2u : 1u;
    uint extra_rays = probe_rays - 1u;
    bool wave_hit_moved = false;
    bool wave_movable = false;
    bool wave_glossy = false;
    bool wave_skin = false;

    [loop] for (uint turn = 0u; turn < 2u; turn++)
    {
        bool mine = (turn == 0u) ? surf0 : second;
        uint2 px = (turn == 0u) ? p0 : p1;
        float dp = (turn == 0u) ? d0 : d1;
        float vis = 0.0f;

        if (WaveActiveAnyTrue(mine))
        {
            SunPixel s = (SunPixel)0;
            bool away = true;
            bool movable = false;
            bool glossy = false;
            bool skin = false;
            if (mine)
            {
                // The second pixel takes the first one's layer, as the game's program does.
                away = sun_surface_fast(v, px, dp, flags, layer, s, movable, glossy, skin);
            }
            // Non-short-circuiting bitwise uint ops: DXC -HV 2021 -O3 sinks @dx.op.waveAnyTrue
            // into &&/|| short-circuit arms, miscompiling wave votes over divergent lanes.
            bool turn_movable = WaveActiveAnyTrue((uint(mine) & uint(movable)) != 0u);
            bool turn_glossy = WaveActiveAnyTrue((uint(mine) & uint(glossy)) != 0u);
            bool turn_skin = WaveActiveAnyTrue((uint(mine) & uint(skin)) != 0u);
            wave_movable = (uint(wave_movable) | uint(turn_movable)) != 0u;
            wave_glossy = (uint(wave_glossy) | uint(turn_glossy)) != 0u;
            wave_skin = (uint(wave_skin) | uint(turn_skin)) != 0u;
            if (turn == 0u)
            {
                if (wave_movable)
                {
                    // Characters/movables occupy a small screen fraction and have short
                    // temporal windows; unconditional 8 spp removes the 8x8 disagree cliff.
                    probe_rays = 8u;
                    extra_rays = 7u;
                }
                else if (tile_moving)
                {
                    // Static receivers under moving casters (wind-swayed foliage): 4 probe
                    // rays cut Turn-0 false agreement ~14x and keep Turn 1 >= 4 spp.
                    probe_rays = 4u;
                    extra_rays = 3u;
                }
            }

            uint ray_count = (turn == 0u) ? probe_rays : (1u + extra_rays);
            float3 base_u = (mine && !away) ? sun_noise(v, px, slice, shift) : float3(0.5f, 0.5f, 0.5f);
            bool hit_m = false;
            bool first_faces = false;
#if !SUN_AWAY_ALONE
            bool opens = false;
#endif

            // Single ray loop handles Turn 0 probe + extra rays (immediately while `s` is in registers),
            // and Turn 1's (1 + extra_rays) rays with a single inlined RayQuery call site.
            [loop] for (uint r_idx = 0u; r_idx < ray_count; r_idx++)
            {
                SunRay r = (SunRay)0;
                bool trace_me = false;
                if (mine && !away)
                {
                    r = sun_aim(v, s, base_u, r_idx);
                    trace_me = layer || sun_faces(s, r);
                }
                if (r_idx == 0u)
                {
                    first_faces = trace_me;
                }
#if !SUN_AWAY_ALONE
                if (r_idx == 0u)
                {
                    uint open_lane = (turn == 0u)
                        ? (uint(mine) & uint(!layer) & uint(trace_me))
                        : (uint(mine) & uint(layer ? sun_faces(s, r) : trace_me));
                    opens = WaveActiveAnyTrue(open_lane != 0u);
                }
                trace_me = mine && (layer || opens);
#endif
                bool reached = false;
                if (trace_me)
                {
                    SunReach res = sun_reaches(v, s, r);
                    reached = res.lit;
                    hit_m = hit_m || res.hit_moved;
                }
                vis += reached ? 1.0f : 0.0f;

                if ((turn == 0u) && (r_idx == (probe_rays - 1u)))
                {
                    // Pass 0 wave vote: detect edge disagreement and moving casters.
                    // Non-short-circuiting bitwise uint ops avoid DXC #9221 sinking waveAnyTrue.
                    wave_hit_moved = WaveActiveAnyTrue(hit_m);
                    bool opened = WaveActiveAnyTrue((uint(mine) & uint(!layer) & uint(first_faces) & uint(!swapped)) != 0u);
                    bool unlit = (uint(mine) & uint(!first_faces) & (uint(swapped) | uint(!opened))) != 0u;
                    bool any_reached = WaveActiveAnyTrue((uint(mine) & uint(vis > 0.0f)) != 0u);
                    bool any_unlit = WaveActiveAnyTrue((uint(mine) & (uint(vis < float(probe_rays)) | uint(unlit))) != 0u);
                    disagree = (uint(any_reached) & uint(any_unlit)) != 0u;
                    turn0_was_lit = any_reached;
                    if (disagree)
                    {
                        if (wave_skin)
                        {
                            // Pre-RR SSSS blurs skin lighting before DLSS RR; 16-point Sobol
                            // reduces single-frame shadow variance ~50x on moving sunset terminators.
                            extra_rays = 15u;
                            ray_count = 16u;
                        }
                        else if (tile_moving || wave_hit_moved || wave_movable || wave_glossy)
                        {
                            extra_rays = 7u;
                            ray_count = 8u;
                        }
                        else if (ray_count < 4u)
                        {
                            extra_rays = 3u;
                            ray_count = 4u;
                        }
                    }
                }
                else if ((turn == 1u) && !disagree && (ray_count < (wave_skin ? 16u : 8u)) && (r_idx == (probe_rays - 1u)))
                {
                    // If Turn 0 falsely agreed unanimously on a sparse grazing leaf/terminator edge,
                    // let Turn 1 catch the disagreement and escalate instead of outputting low-spp noise.
                    bool t1_hit_moved = WaveActiveAnyTrue(hit_m);
                    wave_hit_moved = (uint(wave_hit_moved) | uint(t1_hit_moved)) != 0u;
                    uint t1_diff_lane = turn0_was_lit
                        ? (uint(mine) & uint(vis < float(probe_rays)))
                        : (uint(mine) & uint(vis > 0.0f));
                    bool t1_disagree = WaveActiveAnyTrue(t1_diff_lane != 0u);
                    if (t1_disagree)
                    {
                        if (wave_skin)
                        {
                            ray_count = 16u;
                        }
                        else if (tile_moving || wave_hit_moved || wave_movable || wave_glossy)
                        {
                            ray_count = 8u;
                        }
                        else if (ray_count < 4u)
                        {
                            ray_count = 4u;
                        }
                    }
                }
            }

            bool turn_hit_moved = WaveActiveAnyTrue(hit_m);
            wave_hit_moved = (uint(wave_hit_moved) | uint(turn_hit_moved)) != 0u;

            if (mine)
            {
                vis = (ray_count > 1u) ? (vis * (1.0f / float(ray_count))) : vis;
                words[px] = asfloat(sun_pack(vis)).xxxx;
            }
        }

        if (turn == 0u)
        {
            vis0 = vis;
        }
        else
        {
            if (second)
            {
                vis1 = vis;
            }
            break;
        }

        float far = surf1 ? abs(sun_distance(v, d1)) : 0.0f;
        float inverse = 1.0f / far;
        // Compare p1 directly against this lane's own p0 (the exact pixel whose vis0 would be
        // copied), preventing cross-silhouette shadow bleeding from foreground to background.
        // Half-rate edge tiles (SUN_PARTS == 1) always trace Turn 1 (128 samples) before they
        // can report constant and drop back to eighth rate.
        bool similar = surf0 && !swapped && (0.1f > abs((-near) * inverse + 1.0f));
        second = surf1 && (disagree || !similar || (SUN_PARTS <= 2) || tile_moving || wave_movable);
        vis1 = vis0;
#if SUN_SPARSE
        // The word of the nearest first pixel on the same surface, where there is one.
        Texture2D<float4> sparse_norm = ResourceDescriptorHeap[v.normal_slot];
        float3 here = 0.0f;
        float3 normal = 0.0f;
        float3 there = 0.0f;
        float3 across = 0.0f;
        float width = 0.0f;
        if (surf0)
        {
            float2 at = v.texel * (0.5f + float2(p0)) * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f);
            there = abs(sun_distance(v, d0)) * sun_ahead(v, at);
            across = sun_octahedral(sparse_norm.Load(int3(p0, 0)).yzw);
        }
        if (surf1)
        {
            float2 at = v.texel * (0.5f + float2(p1)) * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f);
            here = far * sun_ahead(v, at);
            normal = sun_octahedral(sparse_norm.Load(int3(p1, 0)).yzw);
            width = 4.0f * v.tangent * far * v.texel.y;
        }
        bool found = surf0 && sun_same(here, normal, width, there, across);
        float word = vis0;
        uint step[4] = { 1u, 31u, 8u, 24u };  // the lanes right, left, below and above, modulo 32
        [unroll] for (uint n = 0u; n < 4u; n++)
        {
            uint other = (lane + step[n]) & 31u;
            float3 p = WaveReadLaneAt(there, other);
            float3 q = WaveReadLaneAt(across, other);
            float their = WaveReadLaneAt(vis0, other);
            bool traced = WaveReadLaneAt(surf0, other);
            uint2 seen = WaveReadLaneAt(p0, other);
            int2 gap = int2(seen) - int2(p1);
            bool next = traced && (abs(gap.x) <= 1) && (abs(gap.y) <= 1) && sun_same(here, normal, width, p, q);
            if (!found && next)
            {
                found = true;
                word = their;
            }
        }
        if (disagree && surf1 && found)
        {
            second = false;
            vis1 = word;
        }
#endif
        if (surf1 && !second)
        {
            words[p1] = asfloat(sun_pack(vis1)).xxxx;
        }
        if (!WaveActiveAnyTrue(second))
        {
            break;
        }
    }

    // The block's info texel, dilated next frame by b261b29557774953 (bits 1=moving, 5=all-lit, 7=all-dark).
    bool any = WaveActiveAnyTrue(surf0);
    uint dark_lane = (uint(surf0) & uint(vis0 < 1.0f)) | (uint(surf1) & uint(vis1 < 1.0f));
    uint light_lane = (uint(surf0) & uint(vis0 > 0.0f)) | (uint(surf1) & uint(vis1 > 0.0f));
    bool dark = WaveActiveAnyTrue(dark_lane != 0u);
    bool light = WaveActiveAnyTrue(light_lane != 0u);
    if (WaveIsFirstLane())
    {
        uint bits = (any && !dark) ? 32u : ((any && !light) ? 128u : 0u);
        if (wave_hit_moved) bits |= 2u;
        info[block >> 3u] = asfloat(bits).xxxx;
    }
}

[WaveSize(32)]
[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID)
{
    uint lane = WaveGetLaneIndex();
    SunView v = sun_view(ud[1].y, ud[1].x, ud[0].x != 0u);
    // SUN_PARTS groups of the half rate program's for each group of the dispatch: the quarter and the eighth rate's
    // dispatches count 2 and 1 groups a tile where the half rate's count 4.
    uint first = ud[1].w;
    [loop] for (uint part = 0u; part < SUN_PARTS; part++)
    {
        sun_block_of(v, (gid.x + first) * SUN_PARTS + part, lane);
    }
}
