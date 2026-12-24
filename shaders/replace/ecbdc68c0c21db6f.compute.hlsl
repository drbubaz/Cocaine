// ecbdc68c0c21db6f, compute: the BoundsCheck variant of CS_ClassifyTilesOptimised_v2 (d3c330847c597f3c), the
// classifier of 16x16 screen tiles against the water volumes' records that feeds the underwater mask
// (pass_water_underwater_mask_build_b_q 0x14291D3A0). Its console code is d3c330847c597f3c's but for the far
// pixel edges, bounded by the target (0x174-0x178), and the counters' bytes, 32 further on (0xfac). The addresses
// below are d3c330847c597f3c's: in this program those from 0x174 on lie 0x10 further on. One thread a
// tile, 32 a group (0x84: t = (g << 5) + the thread's index, g = SV_GroupID.x + ud[6]). c0 to c7: table +0x60's
// constants, dwords 0 to 7 (0x90, 0xb4). Threads t >= c3 * c2 (0x9c-0xa4) do nothing.
//
// The tile. Tile x = c0 + t % c2, y = c1 + t / c2 (0xa8-0x148). Its pixel edges x << 4, min((x << 4) | 15, c4 - 1)
// and the same in y with c5 become clip coordinates through 1 / c4 and 1 / c5 (2 u - 1 and 1 - 2 v, 0x154-0x1a0);
// each of the four corners
// through table +0x80's rows 0 to 2 (x = r0.x nx + r0.y ny + r0.z, ...) and then r3.w * that + r3.xyz (0x1a8-0x2cc)
// is a point in the world; the tile's box is the min and max of the four in x, y and z (0x25c-0x2fc).
//
// The header of table +0x0's buffer (the volumes' records, 44 bytes each, record r at byte 44 r, the header record
// 0): dword 0 the count of records, dwords 6, 3, 4, 2 four heights H0 to H3 (0x3c-0x70; a z is tested against
// them nested: <= H2, then <= H3, then <= H0, then > H1). A record's dwords hold five planes: A, B, C in x and y
// (x coefficient the high half of dwords 5, 7, 9, y the low half, the constant dwords 6, 8, 10) and D, E in x, y, z
// (D: the high halves of dwords 0, 1, 2 and dword 3; E: the low halves of dwords 0, 1, 2 and dword 4); halves are
// 16-bit floats (0x4bc-0x4f4, 0xb28-0xb80). A box corner is inside a record's volume when every plane's value
// there has its sign bit set (an AND of the values' bits, >> 31: 0x6d8-0x77c, 0xc6c-0xcdc).
//
// Mode c7 == 1 (0x308-0xa28, 0xd40-0xdd0): the bands of max z and min z (0x308-0x404); a box whose max z lies in
// the band (H3, H2] or (H1, H0], or whose two bands differ, is tested against every record at its eight corners
// (z = min z, or min z + (max z - min z), 0x30c, 0x650): class 1 when each corner is inside some volume, 0 when
// none is, else 2; any other box takes 1 in (H0, H3], 0 above H2 or at or below H1. Mode c7 != 1 (0xa2c-0xf5c): a
// box with min z > H2 or max z < H1 is class 0; any other is tested at its four corners in x and y against the
// planes A, B, C of every record: 0 when no corner is inside, 2 when some are, and when all are, the bands of its
// max z and min z decide: the same band gives that band's class (1 in (H0, H3], 2 in (H3, H2] or (H1, H0], 0 at
// or below H1), different bands 2.
//
// The append (0xf68-0xfb0): an atomic add of 1 at byte class * 64 + 32 of table +0x20's buffer, the old value o; the
// word (y << 16) | x stored at element c6 * class + o of table +0x40's typed buffer (all four channels).
//
// Lanes. No group-shared memory. The group is one console wave of 32 (0x84; wave32: exec_lo,
// vcc_lo), so the console lane is the thread's index in its group, and nothing here depends on how the host makes
// waves. What the console moves between lanes, each lane loads for itself: the header's heights, which thread 0
// loads by scalar loads at fixed bytes (0x3c, 0x48) and writes to LDS dwords 0 to 3 (0x5c, 0x70) for every lane
// to read (0x314 on); the reciprocal's first-lane read (0xec), of a value made by per-lane arithmetic from c2
// alone (0xa8-0xd0) under the exec it runs under; and the record of each pass of the two record loops, which the
// wave's first active lane (v_mbcnt of exec == 0, 0x460, 0xaa8) loads and writes to LDS dwords 4 to 20 for the
// others to read (0x500-0x5a0, 0xb88-0xc10). In mode 1 that lane loads by scalar loads at (s25 + 1) * 44 (0x488,
// 0x490), s25 the loop's scalar count. In mode 2 it loads by its own v17 (0xacc); every lane of the loop holds
// the same v17: each sets it to 0 on entry (0xa70), each adds 1 once a pass (the first lane at 0xac0, the others
// at 0xbe4, under exec = the loop's lanes without it, 0xbd8), and all leave at the same pass, at v17 == the
// count, a scalar (0xd00). So every lane's record is record v17 of that pass, and a lane's own load gives what
// the console's lanes read from LDS (the 16-bit halves converted alike, v_cvt_f32_f16).
//
// Loops. Both modes visit records 1 through count when count is nonzero (0x434-0x438,
// 0xa68-0xa6c). Coverage accumulates by OR, so the wave can stop once every active
// lane has covered all its corners. Mode 1 tests both z faces of each xy corner
// together, equivalent to the two console passes of four corners (0x9c0-0xa0c).
//
// Tile x and y take t / c2 and t % c2, the console's (0xa8-0x148: the reciprocal of c2 scaled by 2^32 - 512, one
// Newton step, the high product and two corrections): for every c2 from 1 to 2^32 - 1 and every float reciprocal
// within 1 ulp of 1 / c2 the step gives an e with c2 e <= 2^32 < c2 (e + 2), so the first quotient is at most 2
// below t / c2 and the corrections make it exact (enumerated over every c2). c2 = 0 runs no thread (0xa0).
//
// Each slot is read from the table's list once, where the console loads its descriptor (0x28 +0x0, 0x7c +0x60,
// 0xac +0x80, 0xf68 +0x20, 0xf78 +0x40).
//
// Bounds: the reads of the table's list, none; a slot from the list, min 999999; the
// shift's index into t253, min 2097151 alone; the header's dwords, at bytes 0 to 24 (0x3c, 0x48, 0x420, 0xa58,
// offsets in the code), none; a record's dwords, at 44 r + 4 i with r up to the count, a dword of title memory
// the listing does not bound: the wrap test and min 2147483584; the constant views' bytes, min 2147483584 alone, as
// the translation has it; the counters' byte, class * 64 (+ 32 in the BoundsCheck variant) with class 0, 1 or 2
// (each value it is given: 0x308, 0x33c, 0x350, 0x384, 0xa2c, 0xdc8-0xdd0, 0xe88, 0xefc-0xf04, 0xf5c), none; the
// list's element c6 * class + o, which the listing does not bound: min 134217727.
//
// Floats: the translation's exact forms, but where the plain one gives the same. The far edges' multiplies by the
// reciprocals (0x184, 0x188, v_mul_legacy_f32) are plain: the reciprocal of a float made from an integer is never
// 0 and never NaN, and the edge, min((x << 4) | 15, c4 - 1), is 0 only where c4 is 1 and its reciprocal 1, a
// finite factor for which the plain product is the legacy +0.
// The min and max of the first pair with FLT_MAX or -FLT_MAX (v_min3 / v_max3, 0x25c-0x2c8) are plain: the two
// operands are never zeros of opposite sign. Every other legacy multiply and -0-ordering min and max stays: their
// operands can be 0, infinite or NaN (a constant, a 16-bit float of title memory, a reciprocal of 0, a corner
// at 0), and the sign of a zero reaches the corners' sign tests.
//
// Starting text: written by hand from the console code (its disassembly; the
// addresses are the console program's), with the translation
// the cross-check.
//
// The interface is the translation's: user data b0 space0, 8 dwords (5: the table, root parameter 1; 6: the first
// group, Other(260)); t252, t253 space1; views from the heap at the slots the table's list gives:
// table +0x0 a raw SRV, +0x20 a raw UAV, +0x40 RWBuffer<float4>, +0x60 and +0x80 constant views read as raw bytes
// (README "Descriptors"). Record r of table +0x0 is read at byte 44 r in both modes: mode 1's offset is the
// console's (s25 + 1) * 44 (0x478-0x480); mode 2's load is by index (0xacc, idxen) and takes the stride the
// translation takes, the console container's used-resource entry's 44.
//
// Not established:
// - the console's reciprocals of c4 and c5 are v_rcp_iflag_f32 (0xf0, 0xf4), an approximation; the translation's
//   form, kept, is the host's division;
// - the stride of table +0x0's view the console's indexed loads use in mode 2 (the view's own; the translation
//   takes the used-resource entry's 44).
// - the order of the tiles within a class's list: that of the atomic adds (0xf9c), which nothing in the program
//   fixes, on the console or here.
//
// Names are from what the console code does with each value; what the title calls them is not known.

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint NULL_SLOT = 999999u;
static const uint HEAP_VIEW_SLOT = 606783u;
static const uint MAX_BYTE = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;
static const uint RECORD_BYTES = 44u;

uint table_entry(uint b) { return table_lists.Load(((ud[1].y + b) >> 5u) << 2u); }
uint view_shift(uint e) { return view_shifts.Load(min(e, 2097151u) << 2u); }
// Record offsets and raw view shifts (0, 4, 8, 12) are dword aligned. If off + shift
// would wrap, off already exceeds MAX_BYTE, so the original fallback also clamps to MAX_BYTE.
uint shifted(uint off, uint2 window) { return min(off, window.y) + window.x; }

// A constant view of the table: its view and the byte of its first row.
uint cbv_slot(uint e) { return min((e >> 31u) != 0u ? HEAP_VIEW_SLOT : e, NULL_SLOT); }
uint cbv_byte(uint e) { return (e >> 31u) != 0u ? e << 4u : 0u; }

// v_mul_legacy_f32: 0 times anything is +0.
float legacy(float a, float b) { float p = a * b; return (a == 0.0f || b == 0.0f) ? 0.0f : p; }
// v_min_f32 / v_max_f32 with -0 below +0. Only a zero pair containing -0
// needs a correction. Two +0 inputs already give +0.
float min0(float a, float b) { uint o = asuint(a) | asuint(b); return select(o == 0x80000000u, asfloat(o), min(a, b)); }
float max0(float a, float b)
{
    uint o = asuint(a) | asuint(b);
    return select(o == 0x80000000u, asfloat(asuint(a) & asuint(b)), max(a, b));
}

// A clip-space point through table +0x80's rows (0x1a8-0x2cc).
float3 to_world(float nx, float ny, float3 r0, float3 r1, float3 r2, float4 r3)
{
    float x = r0.z + mad(r0.x, nx, legacy(r0.y, ny));
    float y = r1.z + mad(r1.x, nx, legacy(r1.y, ny));
    float z = r2.z + mad(r2.x, nx, legacy(r2.y, ny));
    return float3(mad(r3.w, x, r3.x), mad(r3.w, y, r3.y), mad(r3.w, z, r3.z));
}

float lo16(uint w) { return f16tof32(w); }
float hi16(uint w) { return f16tof32(w >> 16u); }

// Keep the per-word shift and clamp for the unbounded record index.
float3 load_plane(ByteAddressBuffer records, uint2 window, uint off)
{
    uint w = records.Load(shifted(off, window));
    return float3(hi16(w), lo16(w), asfloat(records.Load(shifted(off + 4u, window))));
}

// A plane in x and y at (x, y): fma(a, x, legacy(b, y)) + c (0x5a8-0x638, 0xc18-0xcac).
float plane2(float3 p, float x, float y) { float s = mad(p.x, x, legacy(p.y, y)) + p.z; return s; }
// A plane in x, y and z: fma(a, x, legacy(b, y)) + fma(c, z, d) (0x644-0x6c0).
float plane3(float4 p, float x, float y, float z) { float s = mad(p.x, x, legacy(p.y, y)) + mad(p.z, z, p.w); return s; }

// One bit per xy corner. Keep the sign-bit test, including the sign of zero.
uint inside_xy(float3 a, float3 b, float3 c, float x, float y)
{
    return (asuint(plane2(a, x, y)) & asuint(plane2(b, x, y)) & asuint(plane2(c, x, y))) >> 31u;
}

uint xy_corners(ByteAddressBuffer records, uint2 window, uint base, float2 x, float2 y)
{
    float3 a = load_plane(records, window, base + 20u);
    float3 b = load_plane(records, window, base + 28u);
    float3 c = load_plane(records, window, base + 36u);
    return inside_xy(a, b, c, x.x, y.x)
         | (inside_xy(a, b, c, x.y, y.x) << 1u)
         | (inside_xy(a, b, c, x.x, y.y) << 2u)
         | (inside_xy(a, b, c, x.y, y.y) << 3u);
}

[numthreads(32, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    uint t = ((group.x + ud[1].z) << 5u) + index;               // v7, 0x84
    uint ke = table_entry(0x60u);                                // 0x7c
    ByteAddressBuffer consts = ResourceDescriptorHeap[cbv_slot(ke)];
    uint4 cb0 = consts.Load4(min(cbv_byte(ke), MAX_BYTE));       // 0x90
    if (cb0.w * cb0.z <= t) return;                               // 0x9c-0xa4
    uint4 cb1 = consts.Load4(min(cbv_byte(ke) + 16u, MAX_BYTE)); // 0xb4

    uint ty = cb0.y + t / cb0.z;                                 // v0, 0xa8-0x144
    uint tx = cb0.x + t % cb0.z;                                 // v1, 0xa8-0x148

    // 0x14c-0x1a0: the tile's edges in clip space.
    float rw = 1.0f / float(cb1.x);
    float rh = 1.0f / float(cb1.y);
    uint px = tx << 4u, py = ty << 4u;
    float fx0 = float(px), fy0 = float(py);
    float fx1 = float(min(px | 15u, cb1.x - 1u)), fy1 = float(min(py | 15u, cb1.y - 1u));   // this program's 0x174-0x178
    // The reciprocal of a uint dimension is nonzero (even for zero); keep legacy +0 at the origin.
    float xl = mad(px == 0u ? 0.0f : fx0 * rw, 2.0f, -1.0f);
    float yt = mad(py == 0u ? 0.0f : fy0 * rh, -2.0f, 1.0f);
    float sx1 = fx1 * rw, sy1 = fy1 * rh;               // 0x184, 0x188: legacy multiplies, see the header
    float xr = mad(sx1, 2.0f, -1.0f);
    float yb = mad(sy1, -2.0f, 1.0f);

    uint me = table_entry(0x80u);                                // 0xac
    ByteAddressBuffer matrix_buf = ResourceDescriptorHeap[cbv_slot(me)];
    uint mb = cbv_byte(me);
    float3 r0 = asfloat(matrix_buf.Load3(min(mb, MAX_BYTE)));        // 0xd8
    float3 r1 = asfloat(matrix_buf.Load3(min(mb + 16u, MAX_BYTE)));
    float3 r2 = asfloat(matrix_buf.Load3(min(mb + 32u, MAX_BYTE)));
    float4 r3 = asfloat(matrix_buf.Load4(min(mb + 48u, MAX_BYTE)));
    float3 lt = to_world(xl, yt, r0, r1, r2, r3);
    float3 rt = to_world(xr, yt, r0, r1, r2, r3);
    float3 rb = to_world(xr, yb, r0, r1, r2, r3);
    float3 lb = to_world(xl, yb, r0, r1, r2, r3);

    // 0x25c-0x2fc: the box.
    const float BIG = 3.4028234663852886e+38f;
    float minx = min0(min0(lb.x, rb.x), min(min0(rt.x, lt.x), BIG));
    float miny = min0(min0(lb.y, rb.y), min(min0(rt.y, lt.y), BIG));
    float minz = min0(min0(lb.z, rb.z), min(min0(rt.z, lt.z), BIG));
    float maxx = max0(max0(lb.x, rb.x), max(max0(rt.x, lt.x), -BIG));
    float maxy = max0(max0(lb.y, rb.y), max(max0(rt.y, lt.y), -BIG));
    float maxz = max0(max0(lb.z, rb.z), max(max0(rt.z, lt.z), -BIG));

    uint re = table_entry(0x0u);                                 // 0x28
    ByteAddressBuffer records = ResourceDescriptorHeap[min(re, NULL_SLOT)];
    uint rs = view_shift(re);
    uint2 window = uint2(rs, MAX_BYTE - rs);

    // 0x3c-0x48: the header's heights.
    float3 heights = asfloat(records.Load3(8u + rs));
    float H0 = asfloat(records.Load(24u + rs)), H1 = heights.y;
    float H2 = heights.z, H3 = heights.x;

    uint cls;
    if (cb1.w != 1u)                                             // 0x104, 0x304
    {
        // Mode c7 != 1 (0xa2c-0xf5c).
        if (minz > H2 || maxz < H1)                             // 0xa3c-0xa54
        {
            cls = 0u;
        }
        else
        {
            uint count = records.Load(rs);                      // 0xa58
            uint covered = 0u;
            if (count != 0u)
            {
                for (uint rec = 0u;;)
                {
                    ++rec;                                      // 0xac0, 0xbe4
                    covered |= xy_corners(records, window, rec * RECORD_BYTES, float2(minx, maxx), float2(miny, maxy));
                    if (rec == count) break;                    // 0xd00
                    if (WaveActiveAllTrue(covered == 0xfu)) break;
                }
            }
            bool all = covered == 0xfu;
            bool none = covered == 0u;
            cls = none ? 0u : 2u;                               // 0xe88
            if (all)                                            // 0xe90
            {
                // 0xe98-0xf0c: max z's band.
                uint c = 0u, bm = 1u;
                if (maxz <= H2)
                {
                    c = 2u; bm = 2u;
                    if (maxz <= H3)
                    {
                        bool g1 = maxz > H1, g0 = maxz > H0;
                        c = g0 ? 1u : (g1 ? 2u : 0u);
                        bm = g0 ? 4u : (g1 ? 8u : 16u);
                    }
                }
                // 0xf10-0xf54: min z's band (min z <= H2 here).
                uint bn = 2u;
                if (minz <= H3) bn = (minz <= H0) ? ((minz > H1) ? 8u : 16u) : 4u;
                cls = (bm == bn) ? c : 2u;                      // 0xf58-0xf5c
            }
        }
    }
    else
    {
        // Mode c7 == 1 (0x308-0xa28, 0xd40-0xdd0). 0x308-0x394: max z's band.
        uint c = 0u, bm = 1u;
        if (maxz <= H2)
        {
            c = 2u; bm = 2u;
            if (maxz <= H3)
            {
                c = 1u; bm = 4u;
                if (maxz <= H0)
                {
                    bool g = maxz > H1;
                    c = g ? 2u : 0u; bm = g ? 8u : 16u;
                }
            }
        }
        // 0x398-0x404: min z's band.
        uint bn = 1u;
        if (minz <= H2)
        {
            bn = 2u;
            if (minz <= H3)
            {
                bn = 4u;
                if (minz <= H0) bn = (minz > H1) ? 8u : 16u;
            }
        }
        cls = c;
        if (c == 2u || bm != bn)                                // 0x408-0x41c
        {
            float dz = maxz - minz;                     // 0x30c
            uint count = records.Load(rs);                      // 0x420
            uint covered = 0u;
            if (count != 0u)
            {
                for (uint rec = 0u;;)
                {
                    uint base = (rec + 1u) * RECORD_BYTES;
                    uint mask = xy_corners(records, window, base, float2(minx, maxx), float2(miny, maxy));
                    // D and E can only reject more corners. Avoid both planes on an xy miss.
                    [branch] if (mask != 0u)
                    {
                        uint w0 = records.Load(shifted(base, window));
                        uint w1 = records.Load(shifted(base + 4u, window));
                        uint w2 = records.Load(shifted(base + 8u, window));
                        float4 d = float4(hi16(w0), hi16(w1), hi16(w2), asfloat(records.Load(shifted(base + 12u, window))));
                        float4 e = float4(lo16(w0), lo16(w1), lo16(w2), asfloat(records.Load(shifted(base + 16u, window))));
                        uint volumeMask = 0u;
                        [unroll] for (uint k = 0u; k < 4u; ++k)
                        {
                            float x = (k & 1u) != 0u ? maxx : minx;
                            float y = (k & 2u) != 0u ? maxy : miny;
                            [unroll] for (uint face = 0u; face < 2u; ++face)
                            {
                                float z = (face != 0u ? dz : 0.0f) + minz;
                                uint in3 = (asuint(plane3(d, x, y, z)) & asuint(plane3(e, x, y, z))) >> 31u;
                                volumeMask |= in3 << (k + 4u * face);
                            }
                        }
                        covered |= volumeMask & (mask | (mask << 4u));
                    }
                    ++rec;                                      // 0xa10
                    if (rec == count) break;                    // 0xa14
                    if (WaveActiveAllTrue(covered == 0xffu)) break;
                }
            }
            bool all = covered == 0xffu, none = covered == 0u;
            cls = all ? 1u : (none ? 0u : 2u);                  // 0xd40-0xdd0
        }
    }

    // 0xf68-0xfb0: the append.
    uint ae = table_entry(0x20u);                                // 0xf68
    RWByteAddressBuffer args = ResourceDescriptorHeap[min(ae, NULL_SLOT)];
    uint old;
    args.InterlockedAdd((cls << 6u) + 32u + view_shift(ae), 1u, old);
    RWBuffer<float4> list = ResourceDescriptorHeap[min(table_entry(0x40u), NULL_SLOT)];   // 0xf78
    list[min(cb1.z * cls + old, MAX_ELEMENT)] = asfloat((ty << 16u) | tx).xxxx;
}
