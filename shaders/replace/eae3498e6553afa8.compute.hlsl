// eae3498e6553afa8, compute: CS_CalcRasterClassificationListCounts.
// Counts how many 16x16 tiles in each 1024-tile chunk belong to each of 25 raster classification bins.
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (8 dwords): ud[1].x = tab0, ud[1].y = tab1, ud[1].z = USER_GROUP_BASE
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - ResourceDescriptorHeap: CBV (tab1 + 96), raw SRV (tab1 + 0), RWBuffer<float4> (tab0 + 1920),
//   RWByteAddressBuffer (tab1 + 64)
//
// Optimizations vs translated DXIL (2,331 IR lines, WaveSize=64 emulated -> ~120 IR lines, native WaveSize=32):
// - Switches to native [WaveSize(32)] on Ampere SM86 (eliminating Wave64 emulation overhead).
// - Eliminates 800 serial single-thread LDS stores (25-thread parallel init of 100-byte groupshared histogram).
// - Eliminates 400-iteration single-thread serial reduction loop (uses WaveActiveBitOr sparse wave ballot + InterlockedAdd).
// - Eliminates 25 serial single-thread global UAV stores (25-thread coalesced parallel write).
// - Eliminates 30-op 64-bit software division/modulo for tile (x, y) coordinates.
//
// Group liveness (the native fix of larp-more-better v0.6.3, GPL-3.0-or-later, by_hash CODE and
// shadow_classifier_tests): the console stores the group's 25 counts only when thread 0's own
// tile is live. Under a padded tile-row pitch (dynamic resolution inside a wider tile buffer)
// thread 0 can lie in the right-margin padding while hundreds of later threads wrap onto live
// rows: such a group's counts were never stored, the prefix sums over the groups took the
// stale counts, and CS_WriteRasterClassificationResults (b8f3f7979d6bbc50) put that group's
// tiles at the wrong list slots (16 x 16 blocks of shadow lost or doubled). Here, as in the
// native fix, the counts are stored for every group with any live tile (g_counts[LIVE], marked by
// each wave that has one) and for no other.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint HEAP_VIEW_SLOT = 606783u;
static const uint NULL_VIEW_SLOT = 999999u;
static const uint SHIFT_MAX_SLOT = 2097151u;
static const uint RAW_MAX_OFFSET = 2147483584u;

uint table_word(uint table_base, uint byte_off)
{
    return t_tables.Load(((table_base + byte_off) >> 5u) << 2u);
}

ByteAddressBuffer open_cbv(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

ByteAddressBuffer open_raw(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

RWByteAddressBuffer open_rw_raw(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    uint slot = min(w, NULL_VIEW_SLOT);
    RWByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

uint raw_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min((sum < base_off) ? off : sum, RAW_MAX_OFFSET);
}

static const uint LIVE = 25u;
groupshared uint g_counts[26];

[WaveSize(32)]
[numthreads(1024, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint groupId = gid.x + ud[1].z;
    const uint tab0    = ud[1].x;
    const uint tab1    = ud[1].y;

    // Load uniform dispatch constants (flags, totalTiles, tilesX).
    uint cbBase;
    ByteAddressBuffer cb = open_cbv(tab1, 96u, cbBase);
    uint3 c0 = cb.Load3(cbBase);
    const uint flags      = c0.x;
    const uint totalTiles = c0.y;
    const uint tilesX     = max(c0.z, 1u);

    // Uniform early-out if the entire 1024-tile group is beyond totalTiles.
    if ((groupId << 10u) >= totalTiles)
    {
        return;
    }

    // Parallel clear of the 25-bin groupshared histogram and of the group's live mark.
    if (tid <= LIVE)
    {
        g_counts[tid] = 0u;
    }

    uint dimBase;
    ByteAddressBuffer dimBuf = open_raw(tab1, 0u, dimBase);
    float2 screenSize = asfloat(dimBuf.Load2(raw_off(dimBase, 68u)));

    const uint tileIdx = (groupId << 10u) + tid;
    const uint tileY   = tileIdx / tilesX;
    const uint tileX   = tileIdx - tileY * tilesX;

    const bool valid =
        (tileIdx < totalTiles) &&
        (screenSize.x > (float)(tileX << 4u)) &&
        (screenSize.y > (float)(tileY << 4u));

    // Classify this tile into up to two bins (0..15 and 18..21).
    uint mask = 0u;
    if (valid)
    {
        uint classSlot = min(table_word(tab0, 1920u), NULL_VIEW_SLOT);
        RWBuffer<float4> classBuf = ResourceDescriptorHeap[classSlot];
        uint bufIdx = min((totalTiles << 1u) + tileIdx, 134217727u);
        uint val = asuint(classBuf[bufIdx].x);

        if ((val & 1u) != 0u)
        {
            const uint flag8 = (flags >> 4u) & 16u;
            const bool b11   = ((val >> 11u) & 1u) != 0u;
            const bool condX = ((val | flag8) & 528u) == 16u;

            // Bin numbers in nibbles indexed by (bit10, bit1), low nibble first.
            uint shift = ((val >> 7u) & 8u) | ((val & 2u) << 1u);
            uint bin = ((condX ? 0x5623u : 0x4601u) >> shift) & 7u;
            mask = 1u << (bin + (b11 ? 9u : 0u));

            if ((val & 8196u) != 0u)
            {
                uint clsB = (((val >> 13u) & 1u) != 0u ? 20u : 18u) + ((val >> 6u) & 1u);
                mask |= (1u << clsB);
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // The group is live if any of its tiles is (written after the barrier that orders the clear).
    const bool leader = WaveIsFirstLane();
    if (WaveActiveAnyTrue(valid) && leader)
    {
        g_counts[LIVE] = 1u;
    }

    // Sparse wave-level ballot reduction: iterate ONLY over bins active in this 32-lane wave.
    uint waveMask = WaveActiveBitOr(mask);
    while (waveMask != 0u)
    {
        uint bit = waveMask & (0u - waveMask);
        waveMask ^= bit;
        uint cnt = WaveActiveCountBits((mask & bit) != 0u);
        if (leader)
        {
            InterlockedAdd(g_counts[firstbitlow(bit)], cnt);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // Coalesced 25-thread parallel write of the group's 25 bin counts, for a live group only.
    if (tid < 25u && g_counts[LIVE] != 0u)
    {
        uint outBase;
        RWByteAddressBuffer outBuf = open_rw_raw(tab1, 64u, outBase);
        uint byteOff = groupId * 100u + (tid << 2u);
        outBuf.Store(raw_off(outBase, byteOff), g_counts[tid]);
    }
}
