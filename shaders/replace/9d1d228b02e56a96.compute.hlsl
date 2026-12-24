// 9d1d228b02e56a96, compute: CS_GenerateRayBinOffsets for the rays that are left of a pass. What it does and why it
// is replaced: ray_bin_offsets.hlsli.
//
// Table 1 (user-data dword 5): +0x0 the rays of each bin, a typed SRV; +0x20 the counter, a raw UAV; +0x40 the
// rays before each bin, a typed UAV; +0x60 the list of chunks, a typed UAV. Table 0 (dword 4) +0x1020 the
// constants: at 0xb4 the side of a tile, whose square is the places it has in the sorted list, and from 0x318 on,
// 16 bytes apart, the tiles of each pass, dword 6 the pass. Dword 10 is Other(260), the first group of this part
// of the dispatch.

#include "ray_bin_offsets.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[3]; };

[numthreads(1024, 1, 1)]
void main(uint3 gid : SV_GroupID, uint t : SV_GroupIndex)
{
    uint table = ud[1].y;
    uint constants = entry(ud[1].x, 0x1020u);
    uint tiles = cbv_u(constants, ((ud[1].z + 49u) << 4u) + 8u);
    uint side = cbv_u(constants, 0xb4u);
    bin_offsets(gid.x + ud[2].z, t, tiles, side * side, view_slot(table, 0x0u), view_slot(table, 0x40u),
                view_slot(table, 0x60u), view_slot(table, 0x20u));
}
