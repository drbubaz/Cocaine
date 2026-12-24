// 6539386abadf88c7, pixel: PS_PropFoliageDeferredTo_GBuffer_33e09f97_Wrapped
// Paired with 89a622617919c92a. Specialize only this permutation of
// prop_foliage_gbuffer. The loader's retirement list is independent of DXC.
// b0: table A/B/C in row 2, material offset in row 3.z.
// t252/t253: descriptor table entries and raw view byte shifts.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[5];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint TITLE_VIEW_LIMIT = 606782u;
static const uint HEAP_VIEW_SLOT   = 606783u;
static const uint NULL_VIEW_SLOT   = 999999u;
static const uint SHIFT_MAX_SLOT   = 2097151u;
static const uint RAW_MAX_OFFSET   = 2147483584u;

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

uint raw_slot(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    return min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
}

ByteAddressBuffer open_raw(uint table_base, uint byte_off, out uint base_off)
{
    uint slot = raw_slot(table_base, byte_off, base_off);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

uint raw_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    // A wrapped sum is smaller than either addend.
    return min(max(off, sum), RAW_MAX_OFFSET);
}

uint title_slot(uint idx)
{
    return min(idx & 0x07ffffffu, TITLE_VIEW_LIMIT);
}

float3 safe_normalize(float3 v)
{
    float l2 = dot(v, v);
    return select(l2 > 0.0f, v * rsqrt(l2), float3(0.0f, 0.0f, 0.0f));
}

float rdn_frac(float x)
{
    float r = frac(x);
    return (r >= 1.0f) ? asfloat(0x3f7fffffu) : r;
}

struct PSInput
{
    noperspective float4 svPos        : SV_Position;   // reg 0: xyzw
    linear float4        tc0          : TEXCOORD0;     // reg 1: xyzw
    linear float3        tc1          : TEXCOORD1;     // reg 2: xyz
    linear float         color3       : COLOR3;        // reg 2: w
    linear float3        tc11         : TEXCOORD11;    // reg 3: xyz
    linear float3        tc2          : TEXCOORD2;     // reg 4: xyz
    linear float3        tc3          : TEXCOORD3;     // reg 5: xyz
    linear float3        tc4          : TEXCOORD4;     // reg 6: xyz
    nointerpolation uint tc5          : TEXCOORD5;     // reg 7: x
    nointerpolation uint isFrontFace  : SV_IsFrontFace;// reg 7: y
    linear float4        color1       : COLOR1;        // reg 8: xyzw
    linear float4        tc6          : TEXCOORD6;     // reg 9: xyzw
};

struct PSOutput
{
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float2 rt2 : SV_Target2;
};

float filter_voxels(ByteAddressBuffer matBuf, uint matBase, uint foundBfOff,
                    uint3 foundDims, float3 foundGridPos, float falloffExp)
{
    const bool positive = falloffExp > 0.0f;
    const uint sliceStride = foundDims.x * foundDims.y;
    int3 baseCell = int3(floor(foundGridPos));
    float3 fracOff = 0.5f - foundGridPos;
    const float NEG_TWO_THIRDS = asfloat(0xbf2aaaabu);

    float occSum = 0.0f;
    float wSum = 0.0f;

    // Positive falloff has compact support. The zero and negative
    // cases still visit all 27 taps, in the same x/y/z order.
    for (int ox = -1; ox <= 1; ++ox)
    {
        int cx = baseCell.x + ox;
        bool inX = (uint(cx) < foundDims.x);
        float dx = fracOff.x + float(cx);
        float dx2 = dx * dx;

        for (int oy = -1; oy <= 1; ++oy)
        {
            int cy = baseCell.y + oy;
            bool inXY = inX && (uint(cy) < foundDims.y);
            float dy = fracOff.y + float(cy);
            float dxy2 = mad(dy, dy, dx2);
            if (positive & (dxy2 >= 2.25f)) continue;
            uint rowBit = uint(cy) * foundDims.x + uint(cx);

            for (int oz = -1; oz <= 1; ++oz)
            {
                int cz = baseCell.z + oz;
                float w = 1.0f;
                [branch]
                if (falloffExp != 0.0f)
                {
                    float dz = fracOff.z + float(cz);
                    float d2 = mad(dz, dz, dxy2);
                    if (positive & (d2 >= 2.25f)) continue;
                    float t = saturate((sqrt(d2) - 1.5f) * NEG_TWO_THIRDS);
                    bool linearWeight = falloffExp == 1.0f;
                    [branch]
                    if (linearWeight | (falloffExp == 2.0f))
                        w = select(linearWeight, t, t * t);
                    else
                        w = exp2(falloffExp * log2(t));
                }

                if (inXY & (uint(cz) < foundDims.z))
                {
                    uint bitIdx = uint(cz) * sliceStride + rowBit;
                    uint wordOff = (bitIdx >> 5u) << 2u;
                    uint bits = matBuf.Load(raw_off(matBase, foundBfOff + wordOff));
                    if ((bits & (1u << (bitIdx & 31u))) != 0u)
                        occSum += w;
                }
                wSum += w;
            }
        }
    }

    return mad(-occSum, rcp(wSum), 1.0f);
}

float voxel_visibility(uint tabA, uint tabB, ByteAddressBuffer matBuf, uint matBase,
                       float3 position, ByteAddressBuffer voxCfgBuf, uint voxCfgBase, float maxDist,
                       ByteAddressBuffer objVoxBuf, uint objVoxBase, uint objOff)
{
    uint volCount = min(objVoxBuf.Load(raw_off(objVoxBase, objOff)), 128u);
    [branch]
    if (volCount == 0u)
        return 1.0f;

    uint camBase;
    ByteAddressBuffer camCb = open_cbv(tabB, 384u, camBase);
    float3 camOrigin = camCb.Load<float3>(min(camBase + 192u, RAW_MAX_OFFSET));
    float3 relPos = position - camOrigin;

    uint voxDescBase;
    ByteAddressBuffer voxDescBuf = open_raw(tabA, 2272u, voxDescBase);

    for (uint vi = 0u; vi < volCount; ++vi)
    {
        uint volIdx = objVoxBuf.Load(raw_off(objVoxBase, objOff + 4u + (vi << 2u)));
        uint volOff = volIdx * 84u;

        uint bfByteOff = voxDescBuf.Load(raw_off(voxDescBase, volOff));
        if (bfByteOff == 0xffffffffu) continue;

        // Consume each transform row before fetching the next.
        float4 r0 = voxDescBuf.Load<float4>(raw_off(voxDescBase, volOff + 4u));
        float3 local = (relPos.x - r0.w) * r0.xyz;
        float4 r1 = voxDescBuf.Load<float4>(raw_off(voxDescBase, volOff + 20u));
        local += (relPos.y - r1.w) * r1.xyz;
        float4 r2 = voxDescBuf.Load<float4>(raw_off(voxDescBase, volOff + 36u));
        local += (relPos.z - r2.w) * r2.xyz;

        uint4 dMin = voxDescBuf.Load4(raw_off(voxDescBase, volOff + 52u));
        float3 bMax = voxDescBuf.Load<float3>(raw_off(voxDescBase, volOff + 68u));

        uint dimsPacked = dMin.x;
        float3 bMin = asfloat(dMin.yzw);
        uint3 dims = uint3(dimsPacked & 1023u, (dimsPacked >> 10u) & 1023u, (dimsPacked >> 20u) & 1023u);
        float3 fDims = float3(dims);
        float3 localOffset = local - bMin;
        float3 voxelSize = (bMax - bMin) * rcp(fDims);

        float3 gridPos = localOffset * rcp(voxelSize);

        float sdf;
        if (all(gridPos >= 0.0f) & all(gridPos < fDims))
        {
            float3 edgeDist = min(fDims - gridPos, gridPos) * voxelSize;
            sdf = -min(edgeDist.x, min(edgeDist.y, edgeDist.z));
        }
        else
        {
            float3 delta = (gridPos - clamp(gridPos, 0.0f, fDims)) * voxelSize;
            sdf = length(delta);
        }

        // First hit wins, including a point just outside the volume.
        if (!(sdf <= maxDist)) continue;
        if (!(sdf <= 0.0f)) return 1.0f;

        // All exponents use the same tap order and bit address. Keep the
        // draw-uniform power selection separate from the bounds check.
        float falloffExp = voxCfgBuf.Load<float>(raw_off(voxCfgBase, 12u));
        // Ten-bit dimensions round-trip exactly. Avoid carrying both
        // representations through the distance test.
        return filter_voxels(matBuf, matBase, bfByteOff, uint3(fDims), gridPos, falloffExp);
    }
    return 1.0f;
}

PSOutput main(PSInput inp)
{
    // Keep only the facing predicate live through the cutoff.
    const bool front = inp.isFrontFace != 0u;
    // Match the NVIDIA translation. Dword 17 is USER_ZERO (#2811).
    const uint rowBias = ud[4].y;
    const uint tabC = ud[2 + rowBias].z;

    // Open material CBV (table C + 0x000) and resolve the grazing-angle cutoff.
    uint cbCBase;
    ByteAddressBuffer cbC = open_cbv(tabC, 0u, cbCBase);
    // At 16-byte-aligned CBV bases +152/+156 wrap together, and
    // clamp to the same dword. +160 can wrap independently.
    uint fadeAddr = min(cbCBase + 152u, RAW_MAX_OFFSET);
    uint2 fadeCutoff = cbC.Load2(fadeAddr);
    const bool fadeEnabled = fadeCutoff.x != 0u;
    const float baseCutoff = asfloat(fadeAddr == RAW_MAX_OFFSET ? fadeCutoff.x : fadeCutoff.y);
    float2 grazing = cbC.Load<float2>(min(cbCBase + 160u, RAW_MAX_OFFSET));
    const float grazingExp = grazing.x;
    const float maxCutoff = grazing.y;
    float threshold;

    [branch]
    if (grazingExp != 0.0f)
    {
        // Same cross(ddx, ddy), scheduled so the six partial derivatives
        // need not all be live alongside both products of a component.
        float yz = ddx_coarse(inp.tc11.y) * ddy_coarse(inp.tc11.z);
        float xz = ddx_coarse(inp.tc11.x) * ddy_coarse(inp.tc11.z);
        float xy = ddx_coarse(inp.tc11.x) * ddy_coarse(inp.tc11.y);
        float cx = yz - ddx_coarse(inp.tc11.z) * ddy_coarse(inp.tc11.y);
        float cy = ddx_coarse(inp.tc11.z) * ddy_coarse(inp.tc11.x) - xz;
        float cz = xy - ddx_coarse(inp.tc11.y) * ddy_coarse(inp.tc11.x);
        float3 faceN = safe_normalize(float3(cx, cy, cz));
        float3 viewN = safe_normalize(inp.tc11);
        float ndotv = abs(dot(viewN, faceN));
        threshold = min(maxCutoff, baseCutoff + (1.0f - exp2(grazingExp * log2(ndotv))));
    }
    else
    {
        threshold = select(baseCutoff != 0.0f, min(maxCutoff, baseCutoff), 0.0f);
    }

    const uint tabA = ud[2 + rowBias].x;
    const uint tabB = ud[2 + rowBias].y;
    const uint matByteOff = ud[3 + rowBias].z;

    const float2 uv = inp.tc0.xy;

    // Bindless texture indices from buffer at table A + 0xac0 (2752), also used as voxel bitfield buffer.
    uint matBase;
    ByteAddressBuffer matBuf = open_raw(tabA, 2752u, matBase);
    uint3 texIndices = matBuf.Load3(raw_off(matBase, matByteOff));
    const uint albedoSlot = title_slot(texIndices.x);
    Texture2D<float4> albedoTex = ResourceDescriptorHeap[albedoSlot];
    SamplerState sampAlbedo = SamplerDescriptorHeap[82];

    float4 albedo = albedoTex.Sample(sampAlbedo, uv);
    bool alphaRejected = threshold > saturate(albedo.a);

    // Specular AA needs rejected neighbors too. Clip only entire quads
    // here, leaving mixed quads intact for implicit LOD and normal derivatives.
    uint reject = uint(alphaRejected | IsHelperLane());
    uint rowRejected = reject & QuadReadAcrossX(reject);
    clip(-int(rowRejected & QuadReadAcrossY(rowRejected)));

    const uint normSlot = title_slot(texIndices.z);
    Texture2D<float4> normTex = ResourceDescriptorHeap[normSlot];
    SamplerState sampNorm = SamplerDescriptorHeap[75];

    float2 normRG = normTex.Sample(sampNorm, uv).xy;
    float3 c84 = cbC.Load<float3>(min(cbCBase + 132u, RAW_MAX_OFFSET)); // normalScale, grazingRoughScale, alphaScale
    float scaledAlpha = c84.z * albedo.a;

    // Keeping c84 above the unpack preserves DXC's (T*x + B*y) + N*z
    // evaluation order for the coarse normal derivatives.
    float2 nTS_xy = mad(normRG, 2.0f, -1.0f);
    float nTS_z = sqrt(max(asfloat(0x38d1b717u), mad(-nTS_xy.x, nTS_xy.x, mad(-nTS_xy.y, nTS_xy.y, 1.0f))));

    nTS_xy *= c84.x;

    const float faceSign = front ? 1.0f : -1.0f;
    float3 vtxN = inp.tc1 * faceSign;
    float3 N_ws = safe_normalize(inp.tc2 * nTS_xy.x + inp.tc3 * nTS_xy.y + vtxN * nTS_z);

    // Keep implicit LOD in the same intact quad as the normal derivatives.
    const uint specSlot = title_slot(texIndices.y);
    Texture2D<float4> specTex = ResourceDescriptorHeap[specSlot];
    SamplerState sampSpec = SamplerDescriptorHeap[67];
    float4 specSample = specTex.Sample(sampSpec, uv);

    // Specular anti-aliasing from coarse normal derivatives + grazing roughness boost.
    float3 dNdx = ddx_coarse(N_ws);
    float3 dNdy = ddy_coarse(N_ws);
    // Finish the alpha test now that mixed quads have supplied all derivatives.
    [branch]
    if (reject != 0u)
    {
        discard;
        return (PSOutput)0;
    }

    // Reduce six derivative components to one scalar before the voxel loop.
    float normVar = dot(dNdy, dNdy) + dot(dNdx, dNdx);

    // Consume vertex tint, specular map and tangent frame before the volume walk.
    float2 c20 = cbC.Load<float2>(min(cbCBase + 32u, RAW_MAX_OFFSET));  // 0x20: tintStrength, lumaScale
    float luma = mad(asfloat(0x3d93a92au), albedo.b, mad(asfloat(0x3e59999au), albedo.r, asfloat(0x3f372474u) * albedo.g));
    float tintLuma = c20.y * luma;
    float tintMask = c20.x * (specSample.a * inp.color1.w);
    float3 tintedAlbedo = mad(mad(tintLuma, inp.color1.rgb, -albedo.rgb), tintMask, albedo.rgb);

    float3 viewDir = safe_normalize(inp.tc4);
    float fres1 = saturate(1.0f + dot(N_ws, viewDir));
    float fres2 = fres1 * fres1;
    float fres4 = fres2 * fres2;
    float fres10 = (fres4 * fres4) * fres2;
    float baseRough = mad(fres10, mad(c84.y + 1.0f, specSample.g, -specSample.g), specSample.g);

    // Octahedral normal encoding.
    float invL1 = rcp(abs(N_ws.y) + abs(N_ws.x) + abs(N_ws.z));
    float nx = N_ws.x * invL1;
    float ny = N_ws.y * invL1;
    float negNz = saturate(N_ws.z * (-invL1));
    float encX = mad(mad(N_ws.x, invL1, (nx >= 0.0f) ? negNz : -negNz), 0.5f, 0.5f);
    float encY = mad(mad(N_ws.y, invL1, (ny >= 0.0f) ? negNz : -negNz), 0.5f, 0.5f);

    // Resolve the draw-wide flags. Finish fade, motion, noise and
    // roughness before the volume walk so their inputs die outside the loops.
    uint voxCfgBase;
    ByteAddressBuffer voxCfgBuf = open_raw(tabA, 288u, voxCfgBase);
    // +32 and +40 share a 16-byte block for heap bases. A wrapped
    // address falls back to its own offset, a clamped one repeats X.
    uint cfgAddr = raw_off(voxCfgBase, 32u);
    uint3 cfg = voxCfgBuf.Load3(cfgAddr);
    uint voxGlobalFlags = select(cfgAddr == RAW_MAX_OFFSET, cfg.x, cfg.z);
    bool useVolumes = (voxGlobalFlags & 1u) != 0u;

    // Only voxel tests and distance fade use the object record. Both
    // switches are draw constants, so the entire draw can bypass the chain.
    uint objFlags = 0u;
    uint objOff = 0u;
    uint objVoxBase = 0u;
    // Carry the slot across the optional lookup. A resource handle merged
    // with an unopened one here produced incorrect coverage on the 4080.
    uint objSlot = 0u;
    [branch]
    if (useVolumes | fadeEnabled)
    {
        uint propBase;
        ByteAddressBuffer propBuf = open_raw(tabB, 96u, propBase);
        uint propIdx = propBuf.Load(raw_off(propBase, 20u));
        uint objTblBase;
        ByteAddressBuffer objTblBuf = open_raw(tabA, 2848u, objTblBase);
        uint objPacked = objTblBuf.Load(raw_off(objTblBase, propIdx * 48u + 36u));
        objOff = (objPacked & 0xffffu) * 76u;
        objSlot = raw_slot(tabA, 800u, objVoxBase);
        ByteAddressBuffer objVoxBuf = ResourceDescriptorHeap[objSlot];
        objFlags = objVoxBuf.Load(raw_off(objVoxBase, objOff + 72u));
    }

    uint frmBase;
    ByteAddressBuffer frmBuf = open_raw(tabA, 1760u, frmBase); // 0x6e0
    float motionFade = 1.0f;
    int uvInt = int(10.0f * uv.y);
    float opacityFade = 1.0f;
    const bool applyFade = (objFlags & 2u) == 0u && fadeEnabled;

    [branch]
    if (applyFade)
    {
        float2 fadeRange = frmBuf.Load<float2>(raw_off(frmBase, 1512u)); // 0x5e8, 0x5ec
        float fadeT = saturate(fadeRange.y * (inp.svPos.w - fadeRange.x));
        float fadeT3 = (fadeT * fadeT) * fadeT;
        opacityFade = fadeT;
        motionFade = fadeT3;
        uvInt = int(fadeT3 * float(uvInt));
    }

    // Interleaved Gradient Noise dither test.
    uint frameIdx = frmBuf.Load(raw_off(frmBase, 1520u)); // 0x5f0
    uint seed = (((uint(uvInt) << 4u) | 9u) + frameIdx) & 63u;
    float2 ignPos = mad(asfloat(0x40b2d2d8u), float(seed), inp.svPos.xy);
    float ign = rdn_frac(mad(asfloat(0x3d897143u), ignPos.x, asfloat(0x3bbf4590u) * ignPos.y));
    ign = rdn_frac(asfloat(0x4253ee82u) * ign);

    float roughMipBias = frmBuf.Load<float>(raw_off(frmBase, 1568u)); // 0x620

    const float INV_TWO_PI = asfloat(0x3e22f983u);
    float specAA = sqrt(min(asfloat(0x3e3851ecu), (INV_TWO_PI * normVar) * (roughMipBias + 1.0f)));

    float roughness = saturate(baseRough + specAA);

    // Motion vectors and the same cubic distance fade used for the dither seed.
    uint jitterBase;
    ByteAddressBuffer jitterBuf = open_raw(tabB, 224u, jitterBase);
    float2 jitterDelta = jitterBuf.Load<float2>(raw_off(jitterBase, 68u)); // 0x44, 0x48

    float invPrevW = rcp(inp.tc6.w);
    float2 mv = mad(jitterDelta, 0.5f, mad(inp.tc6.xy, invPrevW, -inp.svPos.xy));
    mv *= motionFade;

    uint ditherInvBase;
    ByteAddressBuffer ditherInvBuf = open_raw(tabB, 32u, ditherInvBase); // 0x20
    bool invert = ditherInvBuf.Load(raw_off(ditherInvBase, 32u)) != 0u;

    uint ditherCfgBase;
    ByteAddressBuffer ditherCfgBuf = open_raw(tabA, 1600u, ditherCfgBase); // 0x640
    // Raw bases are either a 0..12 byte shift or a multiple of 16.
    // +608 and +620 thus wrap together and either both clamp or neither.
    uint fadeOffset = raw_off(ditherCfgBase, 608u);
    float2 dither = asfloat(ditherCfgBuf.Load4(fadeOffset).xw);
    float ditherFadeW = dither.x;
    float alphaMul = fadeOffset == RAW_MAX_OFFSET ? dither.x : dither.y;
    float alphaVal = saturate(scaledAlpha * alphaMul);

    float voxOcc = 1.0f;
    [branch]
    if (useVolumes && (objFlags & 16u) == 0u)
    {
        ByteAddressBuffer objVoxBuf = ResourceDescriptorHeap[objSlot];
        voxOcc = voxel_visibility(tabA, tabB, matBuf, matBase, inp.tc4, voxCfgBuf, voxCfgBase,
                                  max(asfloat(cfg.x), 0.0f), objVoxBuf, objVoxBase, objOff);
    }

    float opacity = voxOcc * inp.color3;
    if (applyFade)
        opacity *= opacityFade;
    float invOp = 1.0f - opacity;
    float fadeFactor = select(invert, ditherFadeW * invOp, mad(-ditherFadeW, invOp, 1.0f));
    clip(-int(ign > alphaVal * fadeFactor));

    float invSpecR = 1.0f - specSample.r;

    PSOutput outp;
    outp.rt0 = float4(tintedAlbedo, 1.0f - roughness);
    outp.rt1 = float4(encX, encY, invSpecR, invSpecR);
    outp.rt2 = mv;
    return outp;
}
