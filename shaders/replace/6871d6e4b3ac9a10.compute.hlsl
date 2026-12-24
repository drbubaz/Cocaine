// Ported from VODKA v0.7.7 (b487da3), GPL-3.0-or-later.
// 6871d6e4b3ac9a10, CS_TransmissionVolumetrics. One group per 8 x 8 block of the half-size image.
// Keep the common march, including the two alternating sets of wave partials.
#define main water_generic_main
#include "water_transmission.hlsli"
#undef main

// A table entry is one scratch dword per 32-byte descriptor. Decode only
// the depth, image size and clear targets before testing for an empty tile.
void grid_views(uint aBase, uint bBase)
{
    uint2 a0 = table_lists.Load2(aBase);
    rA_0 = raw(a0.x);
    rA_20 = raw(a0.y);
    uint3 a80Slots = table_lists.Load3(aBase + (0x80u >> 3));
    rA_80 = raw(a80Slots.x);
    sA_c0 = min(a80Slots.z, NULL_SLOT);
    uint4 a120Slots = table_lists.Load4(aBase + (0x120u >> 3));
    rA_120 = raw(a120Slots.x);
    rA_180 = raw(a120Slots.w);
    uint4 a1e0 = table_lists.Load4(aBase + (0x1e0u >> 3));
    rA_1e0 = raw(a1e0.x);
    rA_200 = raw(a1e0.y);
    rA_220 = raw(a1e0.z);
    rA_240 = raw(a1e0.w);
    uint4 a980 = table_lists.Load4(aBase + (0x980u >> 3));
    cA_980 = cbv(a980.x);
    cA_9a0 = cbv(a980.y);
    cA_9c0 = cbv(a980.z);
    cA_9e0 = cbv(a980.w);

    uint2 a2c0 = min(table_lists.Load2(aBase + (0x2c0u >> 3)), NULL_SLOT);
    sA_2c0 = a2c0.x;
    sA_2e0 = a2c0.y;
    uint4 a3e0Slots = table_lists.Load4(aBase + (0x3e0u >> 3));
    sA_3e0 = min(a3e0Slots.x, NULL_SLOT);
    sA_440 = min(a3e0Slots.w, NULL_SLOT);
    uint3 a4a0Slots = table_lists.Load3(aBase + (0x4a0u >> 3));
    sA_4a0 = min(a4a0Slots.x, NULL_SLOT);
    sA_4e0 = min(a4a0Slots.z, NULL_SLOT);
    sA_5a0 = min(table_lists.Load(aBase + (0x5a0u >> 3)), NULL_SLOT);
    uint2 a660 = min(table_lists.Load2(aBase + (0x660u >> 3)), NULL_SLOT);
    sA_660 = a660.x;
    sA_680 = a660.y;
    sA_700 = min(table_lists.Load(aBase + (0x700u >> 3)), NULL_SLOT);
    sA_780 = min(table_lists.Load(aBase + (0x780u >> 3)), NULL_SLOT);
    sA_800 = min(table_lists.Load(aBase + (0x800u >> 3)), NULL_SLOT);
    uint4 a880 = min(table_lists.Load4(aBase + (0x880u >> 3)), NULL_SLOT);
    sA_880 = a880.x;
    sA_8a0 = a880.y;
    sA_8c0 = a880.z;
    sA_8e0 = a880.w;
    uint2 a900 = min(table_lists.Load2(aBase + (0x900u >> 3)), NULL_SLOT);
    sA_900 = a900.x;
    sA_920 = a900.y;

    rB_0 = raw(table_lists.Load(bBase));
    uint4 b40 = table_lists.Load4(bBase + (0x40u >> 3));
    rB_40 = raw(b40.x);
    sB_60 = min(b40.y, NULL_SLOT);
    sB_80 = min(b40.z, NULL_SLOT);
    sB_a0 = min(b40.w, NULL_SLOT);
    uint2 bc0 = min(table_lists.Load2(bBase + (0xc0u >> 3)), NULL_SLOT);
    sB_c0 = bc0.x;
    sB_e0 = bc0.y;
    uint4 b1a0 = min(table_lists.Load4(bBase + (0x1a0u >> 3)), NULL_SLOT);
    sB_1a0 = b1a0.x;
    sB_1c0 = b1a0.y;
    sB_1e0 = b1a0.z;
    sB_200 = b1a0.w;
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint idx : SV_GroupIndex)
{
    uint lx = idx & 7u, ly = (idx >> 3u) & 7u;                    // console thread
    if (idx == 0u) g_count = 0u;
    GroupMemoryBarrierWithGroupSync();
    // Each host wave's own dword of the meetings: its number in the order the waves take one.
    uint first = 0u;
    if (WaveIsFirstLane()) InterlockedAdd(g_count, 1u, first);
    wave_id = WaveReadLaneFirst(first);
    // DX wave widths are powers of two. Count the wave containing lane 63 too.
    wave_n = 1u + (63u >> firstbithigh(WaveGetLaneCount()));
    meet_set = 0u;

    tables = ud[1].xyz;
    uint bBase = (tables.y >> 5u) << 2u;
    uint2 outputs = min(table_lists.Load2(bBase + (0x240u >> 3)), NULL_SLOT);
    sB_240 = outputs.x;
    sB_260 = outputs.y;
    uint4 depths = table_lists.Load4(bBase + (0x100u >> 3));
    sB_100 = min(depths.x, NULL_SLOT);
    sB_160 = min(depths.w, NULL_SLOT);
    uint4 frameSlots = table_lists.Load4(bBase + (0x280u >> 3));
    cB_2c0 = cbv(frameSlots.z);

    uint2 p = (gid.xy << 3u) + uint2(lx, ly);
    float4 dimensions = cbv_row(cB_2c0, 0x10u);
    bool live = all(p < uint2(dimensions.xy));
    P float2 uv = (float2(p) + 0.5f) * dimensions.zw;
    Texture2D<float4> t160 = ResourceDescriptorHeap[sB_160];
    Texture2D<float4> t100 = ResourceDescriptorHeap[sB_100];
    float4 g160 = t160.GatherRed(samp_a, uv);
    float4 g100 = t100.GatherRed(samp_a, uv);
    bool dry160 = all(g160 == 0.0f);
    bool dry = dry160 && all(g100 == 0.0f);
    if (live && dry) {
        RWTexture2D<float4> scatter = ResourceDescriptorHeap[sB_260];
        RWTexture2D<float4> transmittance = ResourceDescriptorHeap[sB_240];
        scatter[p] = 0.0f;
        transmittance[p] = float4(1.0f, 1.0f, 1.0f, 0.0f);
    }

    uint own = live ? (dry160 ? (dry ? 0u : 1u) : 2u) : 0u;
    uint copies = group_or(WaveActiveBitOr(own));
    if (copies == 0u) return;

    sB_140 = min(depths.z, NULL_SLOT);
    cB_280 = cbv(frameSlots.x);
    cB_2a0 = cbv(frameSlots.y);
    cB_2e0 = cbv(frameSlots.w);
    grid_views((tables.x >> 5u) << 2u, bBase);
    // Only comparisons consume these maxima. Both signs of zero compare equal.
    P float m18 = max(max(max(g160.x, g160.y), g160.z), g160.w);
    P float m19 = max(max(max(g100.x, g100.y), g100.z), g100.w);
    bool front = m18 > m19;
    K = setup(p, uv, g160, front ? g160 : g100, m18, front);

    // Visit occupied copies in order, with all 64 lanes at every barrier.
    [loop] while (copies != 0u) {
        // Only mask 3 needs a second pass, always for copy 2.
        uint copy = copies == 3u ? 1u : copies;
        run_copy(own == copy, lx, ly);
        copies = copies == 3u ? 2u : 0u;
    }
}
