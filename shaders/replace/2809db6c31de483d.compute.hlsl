// 2809db6c31de483d, compute: CS_GenerateRayBinOffsets for the rays of a whole picture. What it does and why it is
// replaced: ray_bin_offsets.hlsli.
//
// Table 1 (user-data dword 5): +0x0 the rays of each bin, a typed SRV; +0x20 the list of chunks, a typed UAV;
// +0x40 the counter, a raw UAV; +0x60 the rays before each bin, a typed UAV; +0x80 the constants: tiles across
// and down at 0x90 and 0x94, the places a tile has in the sorted list, over 32768, at 0x1f4. Dword 6 is
// Other(260), the first group of this part of the dispatch.

#include "ray_bin_offsets.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

[numthreads(1024, 1, 1)]
void main(uint3 gid : SV_GroupID, uint t : SV_GroupIndex)
{
    uint table = ud[1].y;
    uint constants = entry(table, 0x80u);
    uint tiles = cbv_u(constants, 0x90u) * cbv_u(constants, 0x94u);
    uint tile_rays = cbv_u(constants, 0x1f4u) << 15u;
    bin_offsets(gid.x + ud[1].z, t, tiles, tile_rays, view_slot(table, 0x0u), view_slot(table, 0x60u),
                view_slot(table, 0x20u), view_slot(table, 0x40u));
}
