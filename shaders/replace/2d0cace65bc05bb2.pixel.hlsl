// 2d0cace65bc05bb2, pixel: PS_HairStrandVBuffer (hair visibility-buffer rasterizer).
// Runs in 20/33 Prologue windows (0.124 ms avg / 0.394 ms max).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (16 dwords): ud[2].x = tab0, ud[2].z = flagBits, ud[3].y = hairInstIdx
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - Inputs: SV_Position (xyz), nointerpolation uint TEXCOORD0, float TEXCOORD6, SV_Barycentrics
// - Output: uint2 SV_Target0
//
// Optimizations vs translated DXIL (321 lines -> ~145 lines):
// - Immediate early discard on 2x2 pixel mask before loading frame-noise buffer or running IGN.
// - Eliminates all 64-bit integer (i64) bit-packing shifts and dead SV_Barycentrics.z packing
//   (pure 32-bit bit-packing; removes 64-bit integer shader requirement completely).

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4];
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

ByteAddressBuffer open_raw(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    return ResourceDescriptorHeap[slot];
}

uint raw_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min(max(off, sum), RAW_MAX_OFFSET);
}

struct PSIn
{
    float4 pos  : SV_Position;
    nointerpolation uint tc0 : TEXCOORD0;
    float  tc6  : TEXCOORD6;
    float3 bary : SV_Barycentrics;
};

uint2 main(PSIn inp) : SV_Target0
{
    const uint tab0        = ud[2].x;
    const uint flagBits    = ud[2].z;
    const uint hairInstIdx = ud[3].y;

    uint hairMetaBase;
    ByteAddressBuffer hairMetaBuf = open_raw(tab0, 672u, hairMetaBase);
    // Both buffer addresses are draw-uniform. Keep pixel parity and IGN lane-local.
    uint maskWord = WaveReadLaneFirst(hairMetaBuf.Load(raw_off(hairMetaBase, mad(hairInstIdx, 336u, 140u))));
    uint px = uint(inp.pos.x);
    uint py = uint(inp.pos.y);
    uint quadBit = 0x01000000u << ((px & 1u) | ((py & 1u) << 1u));

    [branch]
    if ((maskWord & quadBit) == 0u)
    {
        discard;
        return uint2(0u, 0u);
    }

    uint frameBase;
    ByteAddressBuffer frameBuf = open_raw(tab0, 416u, frameBase);
    uint frameIdx = WaveReadLaneFirst(frameBuf.Load(frameBase + 1520u));

    uint seed = ((inp.tc0 >> 23u) + frameIdx + 37u) & 63u;
    float fseed = float(seed);
    float sx = mad(5.588238f, fseed, inp.pos.x);
    float sy = mad(5.588238f, fseed, inp.pos.y);
    float ign = frac(52.982918f * frac(mad(0.06711056f, sx, 0.00583715f * sy)));

    if (inp.tc6 < ign)
        discard;

    // Pure 32-bit packing identical to the 64-bit shift chain:
    // bits 40..63 = depth24, 27..39 = hairInstIdx, 4..26 = tc0[22:0], 1..3 = flagBits, 0 = 0.
    uint depth24 = uint(mad(16777215.0f, saturate(inp.pos.z), 0.5f));
    // Preserve the original OR chain even for out-of-field instance or flag bits.
    uint out_lo = (hairInstIdx << 27u) | ((inp.tc0 & 0x7FFFFFu) << 4u) | (flagBits << 1u);
    uint out_hi = (depth24 << 8u) | (hairInstIdx >> 5u) | (flagBits >> 31u);
    return uint2(out_lo, out_hi);
}
