// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later.
// Skin/SSS-only separable bilateral pre-filter + raw passthrough for the sun's shadows: the body
// of the raw versions of the game's two blurs (c256ba4a5ae07ebe, X, and 58eaf4a171102e0a, Y),
// which run in place of those while DLSS Ray Reconstruction upscales (crates/larp-gpu/src/raw_shadows.rs).
//
// Non-SSS surfaces (cloth, concrete, foliage, vehicles, etc.) pass through completely untouched
// so DLSS Ray Reconstruction receives raw 1 px MC shadow samples.
//
// SSS surfaces (human skin kind 19, plus SSS kinds 7, 18, 20) run through the game's Screen-Space
// Subsurface Scattering (SSSS) pass BEFORE DLSS RR; SSSS smears any residual per-pixel white noise
// (e.g. from high-frequency alpha-tested palm needles under 16-spp Sobol) into correlated 4-8 px
// blotches that DLSS RR preserves as scene detail. Filtering ONLY SSS pixels here with a tight
// separable depth+normal+material bilateral kernel (+/-4 px, sigma 2.2 -> ~48x 2D variance
// reduction) cleans skin shadows before SSSS while leaving 95%+ of tiles on a 1-load/1-store fast
// path and keeping all non-SSS pixels 100% raw.
#include "neat_sun_blur.hlsli"

// Decode a word left by the traces:
// - 0x0f00..0x0fff: already a final packed word from the raw sun traces (including multi-spp fractional visibility);
//   pass through unchanged.
// - bit 15 set (0xffff / 0x8000): legacy raw binary markers; map to 0x0fff / 0x0f00.
// - anything else: the game's own word (e.g. far-cascade shadow map from eab96ed5 or non-raw trace); keep unchanged.
uint raw_sun_word(uint word)
{
    if ((word & 0xff00u) == 0x0f00u)
    {
        return word;
    }
    if ((word & 0x8000u) != 0u)
    {
        return (word == 0xffffu) ? 0x0fffu : 0x0f00u;
    }
    return word;
}

float raw_sun_vis(uint word)
{
    uint rw = raw_sun_word(word);
    float root = float(rw & 255u) * asfloat(0x3b808081u);  // 1 / 255
    return root * root;
}

bool is_sss_kind(uint kind)
{
    // SSS bit-3 materials in MAT_FLAGS: 7 (generic SSS), 18 (aniso+SSS), 19 (human skin), 20 (SSS cloth/skin).
    return ((0x001c0080u >> kind) & 1u) != 0u;
}

[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
#if SUN_BLUR_AXIS == 0
    const int2 axis = int2(1, 0);
#else
    const int2 axis = int2(0, 1);
#endif
    uint2 pixel = group.xy * 8u + uint2(lane & 7u, lane >> 3u);
    uint view_table = ud[1].x;
    uint pass_table = ud[1].y;

    Texture2D<uint4> words = ResourceDescriptorHeap[table_slot(pass_table, 0x40u)];
    RWTexture2D<float4> words_out = ResourceDescriptorHeap[table_slot(pass_table, 0xa0u)];
    uint word = words.Load(int3(pixel, 0)).x;  // 0 past the picture's edge, where the store does nothing

    Constants pass = constants_of(table_entry(pass_table, 0x00u), true);
    int2 size = int2(constant2(pass, 0x44u));
    bool on_screen = (int(pixel.x) < size.x) && (int(pixel.y) < size.y);

    Texture2D<float4> kind_tex = ResourceDescriptorHeap[table_slot(view_table, 0x3c0u)];
    uint kind = on_screen ? (31u & uint(255.0f * kind_tex.Load(int3(pixel, 0)).w)) : 0u;
    bool is_sss = on_screen && is_sss_kind(kind);

    // Unconditional wave ballot (DXC #9221 safe): 95%+ of screen waves have no SSS pixels and exit immediately.
    bool wave_has_sss = WaveActiveAnyTrue(is_sss);
    if (!wave_has_sss)
    {
#if SUN_BLUR_AXIS == 1
        word = raw_sun_word(word);
#endif
        words_out[pixel] = asfloat(word).xxxx;
        return;
    }

    if (!is_sss)
    {
#if SUN_BLUR_AXIS == 1
        word = raw_sun_word(word);
#endif
        words_out[pixel] = asfloat(word).xxxx;
        return;
    }

    Texture2D<float4> depths = ResourceDescriptorHeap[table_slot(pass_table, 0x60u)];
    float center_depth = depths.Load(int3(pixel, 0)).x;
    if (center_depth == 0.0f)
    {
#if SUN_BLUR_AXIS == 1
        word = raw_sun_word(word);
#endif
        words_out[pixel] = asfloat(word).xxxx;
        return;
    }

    float depth_base = constant(pass, 0x0cu) + 1.0f;
    float inv0 = abs(depth_base - center_depth);
    float to_relative = (inv0 > 1.0e-12f) ? rcp(inv0) : 0.0f;

    Texture2D<float4> normals = ResourceDescriptorHeap[table_slot(view_table, 0x680u)];
    float3 n0 = decode_normal(normals.Load(int3(pixel, 0)));
    Constants view = constants_of(table_entry(pass_table, 0xc0u), false);
    float facing = abs(dot(n0, constant3(view, 0xa0u)));
    // Match sun_blur.hlsli's depth tolerance per pixel (0.0625% facing, 0.5% grazing) with a small floor for curved skin.
    float tolerance = max(mad(1.0f - facing, asfloat(0x3b8f5c29u), asfloat(0x3a23d70au)), 0.0015f);

    // Estimate local linear inverse-depth slope along the axis so curved arms/cheeks stay in-plane
    // while depth silhouettes (arm over torso/ground) are rejected.
    int2 p = int2(pixel);
    int2 last = max(size - int2(1, 1), int2(0, 0));
    float b1 = inverse_distance(depths, depth_base, clamp(p - axis, int2(0, 0), last)) * to_relative - 1.0f;
    float b2 = inverse_distance(depths, depth_base, clamp(p - 2 * axis, int2(0, 0), last)) * to_relative - 1.0f;
    float a1 = inverse_distance(depths, depth_base, clamp(p + axis, int2(0, 0), last)) * to_relative - 1.0f;
    float a2 = inverse_distance(depths, depth_base, clamp(p + 2 * axis, int2(0, 0), last)) * to_relative - 1.0f;
    bool b_plane = abs(b2 - 2.0f * b1) < tolerance;
    bool a_plane = abs(a2 - 2.0f * a1) < tolerance;
    float slope_b = -0.5f * b2;
    float slope_a = 0.5f * a2;
    float slope = (a_plane && (!b_plane || abs(slope_a) < abs(slope_b))) ? slope_a : (b_plane ? slope_b : 0.0f);

    // +/-4 px Gaussian (sigma = 2.2) separable bilateral filter (~48x 2D variance reduction on skin).
    static const float GAUSS[4] = { 0.90184999f, 0.66151464f, 0.39464787f, 0.19152915f };
    float sum_vis = raw_sun_vis(word);
    float sum_w = 1.0f;

    [unroll]
    for (int dist = 1; dist <= 4; dist++)
    {
        float limit = float(dist) * tolerance;
        float gw = GAUSS[dist - 1];
        [unroll]
        for (int side = -1; side <= 1; side += 2)
        {
            int2 at = p + side * dist * axis;
            if (at.x >= 0 && at.x < size.x && at.y >= 0 && at.y < size.y)
            {
                uint tap_kind = 31u & uint(255.0f * kind_tex.Load(int3(at, 0)).w);
                if (tap_kind == kind)
                {
                    float tap_depth = depths.Load(int3(at, 0)).x;
                    if (tap_depth != 0.0f)
                    {
                        float change = abs(depth_base - tap_depth) * to_relative - 1.0f;
                        float err = min(abs(change), abs(change - float(side * dist) * slope));
                        if (err < limit)
                        {
                            float3 tap_n = decode_normal(normals.Load(int3(at, 0)));
                            float nw = saturate((dot(n0, tap_n) - 0.70f) * 3.3333333f);
                            float w = gw * nw;
                            if (w > 0.0f)
                            {
                                sum_vis = mad(raw_sun_vis(words.Load(int3(at, 0)).x), w, sum_vis);
                                sum_w += w;
                            }
                        }
                    }
                }
            }
        }
    }

    float out_vis = sum_vis / sum_w;
    uint out_word = 0x0f00u | uint(mad(255.0f, sqrt(saturate(out_vis)), 0.5f));
    words_out[pixel] = asfloat(out_word).xxxx;
}
