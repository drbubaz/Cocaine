// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later.
// Raw lamp shadows, for DLSS Ray Reconstruction to clean with the rest of the picture: the switches and helpers of the
// lamp-shadow traces (96ccb14ef981fd85, 0e64f14fae060d04, 002e93a6cc2aa355, dbdbf36298727135). Ours, not the console's.
// Ray Reconstruction wants each pixel's own noisy sample, so with LAMP_RAW the traces store this frame's ray, 0 or 1, in
// every pixel, with no history blend, no mean of rays and no fill from other lanes, and the blur after them
// (b1eb5db361c10621, c07823591d4c66c0) passes each pixel on as it is. Without LAMP_RAW every program is as before.
//
// LAMP_EVERY, with LAMP_RAW:
//   1  every pixel of a traced tile traces its own ray each frame, at every rate (the default);
//   0  a lane traces one pixel of its cell, as the program chooses it, and the cell's other pixels copy that ray;
//   2  as 1, but where a tile's first rays (one a lane) all agree, each lane traces one more pixel, its program's own,
//      and its cell's other pixels copy that ray.
//
// Include after reset_rays.hlsli (reset_slot, reset_load).
#ifndef RAW_LAMPS_HLSLI
#define RAW_LAMPS_HLSLI

#ifndef LAMP_RAW
#define LAMP_RAW 0
#endif
#ifndef LAMP_EVERY
#define LAMP_EVERY 1
#endif

// The programs' changes, as macros that leave the program's own expression where LAMP_RAW is off.
// LAMP_NOISE: the light-sample noise index (lamp_noise_index). LAMP_SPREAD: the test that makes a tile constant when its
// values spread less than a threshold; a tile whose values differ always gets a page, so no shadow edge is made flat.
// LAMP_CONST: the word of a constant tile (lamp_constant). LAMP_PIXEL: pixel p's value, its own ray where it traced one
// (the loop at the traced pixel), else the lane's ray. LAMP_COUNT: how many of its pixels a lane traced.
#if LAMP_RAW
#define LAMP_NOISE(old, pixel, light, frame) lamp_noise_index(pixel, light, frame)
#define LAMP_SPREAD(same, old) ((!(same)) || (old))
#define LAMP_CONST(agree, value, mean, prev, rays) lamp_constant(agree, value, mean, prev, rays)
#else
#define LAMP_NOISE(old, pixel, light, frame) (old)
#define LAMP_SPREAD(same, old) (old)
#define LAMP_CONST(agree, value, mean, prev, rays) (value)
#endif
#if LAMP_RAW && LAMP_EVERY
#define LAMP_PIXEL(p, own) ((((lamp_done >> (p)) & 1u) != 0u) ? ((((lamp_rays >> (p)) & 1u) != 0u) ? 1065353216u : 0u) : (own))
#define LAMP_COUNT countbits(lamp_done)
#else
#define LAMP_PIXEL(p, own) (own)
#define LAMP_COUNT 1u
#endif

// The index of a pixel's light-sample noise word, in the table the programs read it from (table 0 +1312: 8 slices of
// 128 x 128 words). The programs take a slice for 2, 4 or 8 frames running, and frame 0's slice in a tile that came in
// flagged; that is fine for one traced pixel in a cell whose choice of pixel moves, but a pixel that traces every frame
// would take the same sample frame after frame. Here the slice is the frame's own (frame mod 8), and every 8 frames the
// whole table moves by an odd step on each axis, so a pixel's sample comes back after 8 x 128 = 1024 frames. The light
// moves it by another odd step, so two lights at one pixel take different samples unless their record numbers differ by
// a multiple of 128. Pixels of one cell take their own coordinates, so they never share a word within 128 pixels.
uint lamp_noise_index(uint2 pixel, uint light, uint frame)
{
    uint k = frame >> 3u;
    uint x = (pixel.x + k * 97u + light * 59u) & 127u;
    uint y = (pixel.y + k * 73u + light * 37u) & 127u;
    return ((frame & 7u) << 14u) | (y << 7u) | x;
}

// The tile's word in last frame's table (table 1 +320), at the place the light's tile had last frame, as the history reads
// it but without motion: the light's last slot `slot` (record +52), its last offsets (table 1 +160) and its last range of
// columns (table 1 +128). 0xFFFFFFFF where the light casts no traced shadow, had no slot, or the tile was outside it.
uint lamp_prev_value(uint table1, bool casts, uint slot, uint2 tile)
{
    if (!casts || (slot >= 511u))
    {
        return 4294967295u;
    }
    uint bounds = reset_slot(table1, 128u);
    uint offsets = reset_slot(table1, 160u);
    uint x = tile.x << 3u;
    if ((reset_load(bounds, slot << 3u) > x) || (reset_load(bounds, (slot << 3u) + 4u) < x))
    {
        return 4294967295u;
    }
    int px = int(reset_load(offsets, slot << 3u) + x);
    int py = int(reset_load(offsets, (slot << 3u) + 4u) + (tile.y << 3u));
    Texture2D<float4> last = ResourceDescriptorHeap[min(reset_slot(table1, 320u), 999999u)];
    uint w, h;
    last.GetDimensions(w, h);
    int tx = px / 8;
    int ty = py / 8;
    if ((px < 0) || (py < 0) || (uint(tx) >= w) || (uint(ty) >= h))
    {
        return 4294967295u;
    }
    return asuint(last.Load(int3(tx, ty, 0)).x);
}

// The word a tile stores when the program makes it constant. The programs make a tile constant when its 64 values are
// equal, or when their spread is below a threshold, or when no page is left; with raw rays the threshold is 0 (the
// callers), so `agree` says the tile's rays this frame all agreed on 0 or 1.
//
// When `agree` is true, return `value` (0u or 255u) directly without encoding a multi-frame counter into vtable_out
// (any non-zero value 1..15 is read by lighting as real shadow visibility, leaking up to 15/255 linear across newly
// shadowed 8x8 tiles during camera motion). Premature false-0 on soft penumbra edges is prevented at the caller by
// running Pass 1 (all 64 rays) whenever the tile was paged last frame.
//
// Where `agree` is false the tile was made constant for want of a page: it stores its mean clamped to 1..254 so
// overflowed mixed tiles stay off constant 0 and 255.
uint lamp_constant(bool agree, uint value, float mean, uint prev, uint rays)
{
    if (!agree)
    {
        return clamp(uint(mad(mean, 255.0f, 0.5f)), 1u, 254u);
    }
    return value;
}

#endif
