// 5630e9f88a7bf24d, PS_BreakableGlassNoCrack_05c15857_Wrapped
// Native SM 6.6 reconstruction of the Wave 6 Wave32 translation.
// Numbered temporaries refer to SSA definitions in the non-quad-masked
// cache entry. Keep the material, shadow and lighting calculations in
// source order, including the legacy multiply guards and half unpacking.
// Only the frequently used raw tables get dedicated slots. The other
// views use the heaps to leave room for the paired mesh stage.

cbuffer UserData : register(b0) { uint4 ud[5]; }
cbuffer Camera : register(b128, space1) { float4 cameraRows[4096]; }
cbuffer Material : register(b129, space1) { float4 materialRows[4096]; }
ByteAddressBuffer tables : register(t252, space1);
ByteAddressBuffer shifts : register(t253, space1);

uint viewSlot(uint tableBase, uint entry)
{
    return min(tables.Load(((tableBase >> 5u) + entry) << 2u), 999999u);
}

ByteAddressBuffer rawView(uint tableBase, uint entry, out uint bias)
{
    uint slot = tables.Load(((tableBase >> 5u) + entry) << 2u);
    bias = shifts.Load(min(slot, 2097151u) << 2u);
    ByteAddressBuffer buf = ResourceDescriptorHeap[min(slot, 999999u)];
    return buf;
}

// Preserve the two rounding steps of the console cube projection.
// Resolve equal axes in Z, Y, X order and keep the original signs for
// zero and unordered comparisons. No intermediate face index is needed.
float3 cubeDirection(float3 d)
{
    float3 a = abs(d);
    bool z = (a.z >= a.x) & (a.z >= a.y);
    bool y = a.y >= a.x;
    bool nx = d.x < 0.0f;
    bool ny = d.y < 0.0f;
    bool nz = d.z < 0.0f;
    float major = select(z, d.z, select(y, d.y, d.x));
    float u = select(z, select(nz, -d.x, d.x), select(y, d.x, select(nx, d.z, -d.z)));
    float v = select(z, -d.y, select(y, select(ny, -d.z, d.z), -d.y));
    precise float scale = rcp(abs(major * 2.0f));
    precise float2 projected = float2(u, v) * scale;
    precise float2 uv = mad(projected + 1.5f, 2.0f, -3.0f);
    float3 xFace = float3(select(nx, -1.0f, 1.0f), -uv.y, select(nx, uv.x, -uv.x));
    float3 yFace = float3(uv.x, select(ny, -1.0f, 1.0f), select(ny, -uv.y, uv.y));
    float3 zFace = float3(select(nz, -uv.x, uv.x), -uv.y, select(nz, -1.0f, 1.0f));
    return select(z, zFace, select(y, yFace, xFace));
}

bool anyCovered(bool covered)
{
    uint live = uint(covered & !IsHelperLane());
    uint row = live | QuadReadAcrossX(live);
    return (row | QuadReadAcrossY(row)) != 0u;
}

// Match the area light's polynomial and its handling of the sign of
// the dot product. Do not clamp the square root or substitute acos.
float edgeAngle(float cosine)
{
    float x = abs(cosine);
    float p = mad(mad(asfloat(0xbb8edf71u), x, asfloat(0x3c9f7a3du)), x, asfloat(0xbd38da84u));
    p = mad(mad(p, x, asfloat(0x3db42b3cu)), x, asfloat(0xbe5bae85u));
    precise float angle = mad(p, x, asfloat(0x3fc90fdbu));
    float scale = sqrt(1.0f - x);
    return select(-0.0f > cosine, angle * scale, mad(-angle, scale, asfloat(0x40490fdbu)));
}

uint mulHigh(uint a, uint b)
{
    return uint((uint64_t(a) * uint64_t(b)) >> 32);
}

struct Pixel
{
    noperspective float4 position : SV_Position;
    float4 uv : TEXCOORD0;
    float3 world : TEXCOORD5;
    float4 color0 : COLOR0;
    float4 color1 : COLOR1;
    float4 basis0 : TEXCOORD1;
    float4 basis1 : TEXCOORD2;
    float4 basis2 : TEXCOORD3;
    float4 aux : TEXCOORD6;
    float3 view : TEXCOORD7;
    nointerpolation uint front : SV_IsFrontFace;
    float3 bary : SV_Barycentrics;
};

struct Targets
{
    float4 color : SV_Target0;
    float4 blend : SV_Target1;
};

ByteAddressBuffer frameData : register(t6, space2);
ByteAddressBuffer depthData : register(t7, space2);
ByteAddressBuffer exposureData : register(t8, space2);
ByteAddressBuffer passFlags : register(t9, space2);
ByteAddressBuffer raw0 : register(t0, space2);
ByteAddressBuffer raw1 : register(t1, space2);
ByteAddressBuffer raw2 : register(t2, space2);
ByteAddressBuffer raw3 : register(t3, space2);
ByteAddressBuffer raw4 : register(t4, space2);
ByteAddressBuffer raw5 : register(t5, space2);
SamplerComparisonState samp1 : register(s1);
SamplerState samp0 : register(s0);
SamplerState samp2 : register(s2);
SamplerState samp3 : register(s3);
SamplerState samp4 : register(s4);
SamplerState samp5 : register(s5);

Targets main(Pixel input)
{
    Targets output;

    // Select the pixel within its quad. Helpers still provide neighboring values.
    // NVIDIA USER_ZERO keeps the title's constants dynamically addressed.
    uint userZero = ud[4].y;
    uint4 drawTables = ud[2u + userZero];
    uint pixelY = uint(input.position.y);
    uint pixelX = uint(input.position.x);
    uint quadIndex = (((pixelY << 1u) & 2u) | (1u & pixelX));
    uint passShift;
    ByteAddressBuffer passData = rawView(drawTables.y, 0u, passShift);
    uint packedShifts = ud[4u + userZero].z;
    float4 coverage = passData.Load<float4>((16u + passShift));
    // Avoid dynamically indexing the vector (DXC spills that to an alloca).
    float2 pair = select(quadIndex >= 2u, coverage.zw, coverage.xy);
    bool rejected = 1.0f > select((quadIndex & 1u) != 0u, pair.y, pair.x);
    if (!anyCovered(!rejected)) discard;

    // Material lookup and depth rejection.
    uint materialOffset = ud[3u + userZero].z;
    uint materialShift;
    ByteAddressBuffer materials = rawView(drawTables.x, 84u, materialShift);
    uint materialLimit = (2147483584u - materialShift);
    uint tintMap = materials.Load((min((materialOffset + 4u), materialLimit) + materialShift));
    uint maskMap = materials.Load((min((materialOffset + 12u), materialLimit) + materialShift));
    uint baseMap = materials.Load((min(materialOffset, materialLimit) + materialShift));
    uint normalMap = materials.Load((min((materialOffset + 20u), materialLimit) + materialShift));
    uint depthMode = passData.Load((108u + passShift));
    bool skipDepth = (depthMode == 0u);
    bool depthVisible;
    if (skipDepth)
    {
        bool v128 = !rejected;
        depthVisible = v128;
    }
    else
    {
        Texture2D<float4> sceneDepth = ResourceDescriptorHeap[viewSlot(drawTables.x, 173u)];
        float4 depthSample = sceneDepth.Load(int3(pixelX, pixelY, 0u));
        bool behind = (asfloat((20u + asuint(input.position.z))) >= depthSample.x);
        bool occluded = (((0.0f < depthSample.x) | (0.0f > depthSample.x)) | rejected);
        depthVisible = select(behind, !occluded, !rejected);
        if (!anyCovered(depthVisible)) discard;
    }

    // The two coverage tests use the same read-only frame flag, width and
    // pixel bit. The shifted word address fits in 29 bits before the bias,
    // so the second test's address clamp cannot change it for a live lane.
    bool masked = false;
    bool visible = depthVisible;
    if (frameData.Load(1324u + ((packedShifts >> 16u) & 12u)) != 0x3f800000u)
    {
        uint bias;
        ByteAddressBuffer pixelBits = rawView(drawTables.x, 86u, bias);
        uint width = uint(depthData.Load<float>(68u + ((packedShifts >> 14u) & 12u)));
        uint bit = width * pixelY + pixelX;
        uint word = pixelBits.Load(((bit >> 5u) << 2u) + bias);
        masked = (word & (1u << (bit & 31u))) != 0u;
        if (masked)
        {
            float2 projection = depthData.Load<float2>(8u + ((packedShifts >> 14u) & 12u));
            uint enabled = passFlags.Load(16u + ((packedShifts >> 10u) & 12u));
            precise float limit = 0.0f;
            if (projection.x != 0.0f)
            {
                Texture2D<float4> depth = ResourceDescriptorHeap[viewSlot(drawTables.x, 104u)];
                float z = depth.Load(int3(pixelX, pixelY, 0u)).x;
                limit = projection.x * rcp((projection.y + 1.0f) - z);
            }
            visible &= !((input.position.w > limit) | (enabled == 0u));
        }
    }

    // Glass textures and tangent basis. Keep implicit samples in the live quad.
    uint4 v209 = asuint(materialRows[0u]);
    float4 v211 = materialRows[1u];
    uint v214 = min((tintMap & 134217727u), 606782u);
    Texture2D<float4> tintTexture = ResourceDescriptorHeap[v214];
    SamplerState surfaceSampler = SamplerDescriptorHeap[67u];
    float4 tintSample = tintTexture.Sample(surfaceSampler, float2(input.uv.x, input.uv.y));
    uint v222 = min((maskMap & 134217727u), 606782u);
    Texture2D<float4> maskTexture = ResourceDescriptorHeap[v222];
    float4 maskSample = maskTexture.Sample(surfaceSampler, float2(input.uv.x, input.uv.y));
    float4 v228 = materialRows[7u];
    float v231 = mad(input.basis0.x, input.basis0.x, (input.basis0.y * input.basis0.y));
    bool v232 = (v211.x == 0.0f);
    float v234 = ((1.0f - v228.x) - tintSample.w);
    float v243 = mad(input.basis1.x, input.basis1.x, (input.basis1.y * input.basis1.y));
    float v245 = mad(input.basis2.x, input.basis2.x, (input.basis2.y * input.basis2.y));
    float v251 = rsqrt(max(mad(input.basis1.z, input.basis1.z, v243), asfloat(0x00800000u)));
    float v255 = rsqrt(max(mad(input.basis2.z, input.basis2.z, v245), asfloat(0x00800000u)));
    float v257 = rsqrt(max(mad(input.basis0.z, input.basis0.z, v231), asfloat(0x00800000u)));
    float v258 = (v251 * input.basis1.x);
    float v259 = (v251 * input.basis1.y);
    float v260 = (v251 * input.basis1.z);
    float v261 = (v255 * input.basis2.x);
    float v262 = (v255 * input.basis2.y);
    float v263 = (v255 * input.basis2.z);
    float v264 = (v257 * input.basis0.x);
    float v265 = (v257 * input.basis0.y);
    float v266 = (v257 * input.basis0.z);
    uint v301;
    if (v232)
    {
        v301 = v209.w;
    }
    else
    {
        float v268 = asfloat(v209.w);
        float v269 = (1.0f - v268);
        float2 v273 = raw2.Load<float2>((988u + ((packedShifts >> 24u) & 12u)));
        precise float v276 = (-v273.x);
        precise float v277 = rcp(v276);
        float v278 = (maskSample.y - v273.x);
        precise float v279 = rcp(v273.y);
        precise float v280 = (v278 * v277);
        bool v281 = (v278 == 0.0f);
        float v283 = saturate(select(v281, 0.0f, v280));
        precise float v284 = (v278 * v279);
        float v286 = saturate(select(v281, 0.0f, v284));
        precise float v296 = (-max(((v283 * v283) * mad(-2.0f, v283, 3.0f)), ((v286 * v286) * mad(v286, -2.0f, 3.0f))));
        uint v298 = asuint(mad(v296, (v211.x * v269), mad(v211.x, v269, v268)));
        v301 = v298;
    }
    float4 v302 = materialRows[6u];
    uint v305 = min((normalMap & 134217727u), 606782u);
    Texture2D<float4> normalTexture = ResourceDescriptorHeap[v305];
    SamplerState normalSampler = SamplerDescriptorHeap[75u];
    float4 normalSample = normalTexture.Sample(normalSampler, float2(input.uv.x, input.uv.y));
    bool v315 = ((v302.x < 1.0f) | (v302.x > 1.0f));
    uint tileMode = passData.Load((124u + passShift));
    uint v322 = min((baseMap & 134217727u), 606782u);
    Texture2D<float4> baseTexture = ResourceDescriptorHeap[v322];
    SamplerState baseSampler = SamplerDescriptorHeap[82u];
    float4 baseSample = baseTexture.Sample(baseSampler, float2(input.uv.x, input.uv.y));
    float v333 = mad(normalSample.y, 2.0f, -1.0f);
    float v334 = mad(normalSample.x, 2.0f, -1.0f);
    precise float v337 = (-v333);
    precise float v339 = (-v334);
    float v342 = sqrt(max(asfloat(0x38d1b717u), mad(v339, v334, mad(v337, v333, 1.0f))));
    float v344 = select(v315, (v302.x * v333), v333);
    float v346 = select(v315, (v302.x * v334), v334);
    float v347 = mad(v258, v346, mad(v261, v344, (v342 * v264)));
    float v351 = mad(v259, v346, mad(v262, v344, (v342 * v265)));
    float v354 = mad(v260, v346, mad(v263, v344, (v342 * v266)));
    float v358 = rsqrt(max(mad(v354, v354, mad(v347, v347, (v351 * v351))), asfloat(0x00800000u)));
    float normalX = (v347 * v358);
    float normalY = (v351 * v358);
    float normalZ = (v354 * v358);
    // A marked tile switches the depth policy for modes 1 and 3.
    bool covered = visible;
    if (tileMode != 0u)
    {
        bool marked = false;
        if ((frameData.Load(1804u + ((packedShifts >> 16u) & 12u)) & 0x800000u) != 0u)
        {
            Texture2D<uint4> tileMask = ResourceDescriptorHeap[viewSlot(drawTables.x, 179u)];
            uint2 size = frameData.Load2(900u + ((packedShifts >> 16u) & 12u));
            uint2 tile = min(size - 1u, uint2(pixelX, pixelY >> 4u));
            marked = (tileMask.Load(int3(tile, 0)).x & (1u << (pixelY & 15u))) != 0u;
        }
        if (((tileMode == 1u) & !marked) | ((tileMode == 3u) & marked))
        {
            Texture2D<float4> depth = ResourceDescriptorHeap[viewSlot(drawTables.x, 180u)];
            float z = depth.Load(int3(input.position.xy, 0)).x;
            covered &= (input.position.z <= z) & ((0.0f < z) | (0.0f > z));
        }
        else if (tileMode == 2u)
            covered &= marked;
        else if (tileMode == 1u)
            covered = false;
    }
    if (!anyCovered(covered))
    {
        discard;
        return (Targets)0;
    }

    // Decode the normal and reconstruct the view direction.
    float4 v471 = materialRows[12u];
    float v474 = saturate(v234);
    float4 v478 = materialRows[8u];
    float4 v483 = materialRows[9u];
    float4 v488 = materialRows[10u];
    float4 v492 = materialRows[11u];
    precise float v497 = (-maskSample.y);
    bool v499 = (v302.w <= 0.0f);
    float v505 = mad(input.world.z, input.world.z, mad(input.world.x, input.world.x, (input.world.y * input.world.y)));
    float v509 = rsqrt(v505);
    float v516 = passFlags.Load<float>(((packedShifts >> 10u) & 12u));
    precise float v518 = (input.world.y * v509);
    float v520 = select((input.world.y == 0.0f), 0.0f, v518);
    precise float v522 = (input.world.x * v509);
    float v524 = select((input.world.x == 0.0f), 0.0f, v522);
    precise float v526 = (input.world.z * v509);
    float v528 = select((input.world.z == 0.0f), 0.0f, v526);
    float v530 = (v488.y * v474);
    float v532 = max(asfloat(0x38d1b717u), abs(mad(v266, v528, mad(v264, v524, (v265 * v520)))));
    precise float v533 = rcp(v532);
    float v536 = max(0.0f, mad(v488.w, v474, v488.x));
    bool v541 = (v471.x < 0.0f);
    float v545 = select(v541, v536, mad((v536 - v471.x), input.basis0.w, v471.x));
    precise float v546 = (select((v492.y > 0.0f), v533, v532) * v545);
    float v550 = mad(abs(v492.y), (min(v492.x, v546) - v545), v545);
    precise float v551 = (1.0f - v492.w);
    precise float v552 = rcp(v551);
    uint v553 = asuint(v552);
    float v558 = select(v541, (baseSample.w * input.basis0.w), baseSample.w);
    float v561 = (asfloat(select(isinf(v552), (2147483647u & v553), v553)) * (v558 - v492.w));
    float v564 = ((v478.x * input.aux.w) * mad(v478.w, (-1.0f + baseSample.x), 1.0f));
    precise float v565 = (-v483.w);
    float v567 = mad((v483.x * input.view.x), mad(v565, baseSample.x, 1.0f), v564);
    float v570 = ((v478.y * input.aux.w) * mad(v478.w, (-1.0f + baseSample.y), 1.0f));
    float v572 = mad((v483.y * input.view.y), mad(v565, baseSample.y, 1.0f), v570);
    float v575 = ((v478.z * input.aux.w) * mad(v478.w, (-1.0f + baseSample.z), 1.0f));
    float v577 = mad((v483.z * input.view.z), mad(v565, baseSample.z, 1.0f), v575);
    precise float v578 = rcp(v492.z);
    uint v579 = asuint(v578);
    float v583 = (v520 * normalY);
    float v587 = select((v558 == 0.0f), 0.0f, (asfloat(select(isinf(v578), (2147483647u & v579), v579)) * v558));
    precise float v588 = (-v524);
    precise float v589 = (-v583);
    precise float v592 = (-normalZ);
    float v593 = mad(v592, v528, mad(normalX, v588, v589));
    float v595 = (mad(v528, normalZ, mad(v524, normalX, v583)) * 2.0f);
    float v597 = saturate((1.0f - v593));
    float v598 = (v597 * v597);
    float v599 = (v598 * v598);
    float v602 = mad(((v599 * v599) * v598), mad((asfloat(v209.z) + 1.0f), maskSample.y, v497), maskSample.y);
    precise float v604 = (-(v595 * normalX));
    float v605 = mad(input.world.x, v509, v604);
    precise float v607 = (-(v595 * normalY));
    float v608 = mad(input.world.y, v509, v607);
    precise float v610 = (-(v595 * normalZ));
    float v611 = mad(input.world.z, v509, v610);
    float v662;
    if (v499)
    {
        v662 = v602;
    }
    else
    {
        uint v613 = asuint(normalZ);
        uint v614 = asuint(normalX);
        uint v615 = asuint(normalY);
        uint v616 = QuadReadLaneAt(v615, 0u);
        uint v617 = QuadReadLaneAt(v615, 1u);
        uint v618 = QuadReadLaneAt(v615, 2u);
        uint v619 = QuadReadLaneAt(v614, 0u);
        uint v620 = QuadReadLaneAt(v614, 1u);
        uint v621 = QuadReadLaneAt(v614, 2u);
        uint v622 = QuadReadLaneAt(v613, 0u);
        uint v623 = QuadReadLaneAt(v613, 1u);
        uint v624 = QuadReadLaneAt(v613, 2u);
        float v626 = asfloat(v616);
        float v627 = (asfloat(v617) - v626);
        float v629 = (asfloat(v618) - v626);
        float v633 = frameData.Load<float>((1568u + ((packedShifts >> 16u) & 12u)));
        float v636 = asfloat(v619);
        float v637 = (asfloat(v620) - v636);
        float v640 = (asfloat(v621) - v636);
        float v643 = asfloat(v622);
        float v644 = (asfloat(v623) - v643);
        float v646 = (asfloat(v624) - v643);
        float v651 = (mad(v646, v646, mad(v640, v640, (v629 * v629))) + mad(v644, v644, mad(v637, v637, (v627 * v627))));
        float v658 = (sqrt(min(asfloat(0x3e3851ecu), (((v302.w * asfloat(0x3e22f983u)) * v651) * (v633 + 1.0f)))) + v602);
        float v659 = saturate(v658);
        v662 = v659;
    }
    bool v663 = (0.0f < v530);
    float v666 = saturate(mad(asfloat(0x3d23d70au), asfloat(v301), asfloat(0x3d23d70au)));
    float v668 = saturate((1.0f - maskSample.x));
    float v670 = mad((baseSample.x - v666), maskSample.x, v666);
    float v672 = mad((baseSample.y - v666), maskSample.x, v666);
    float v674 = mad((baseSample.z - v666), maskSample.x, v666);
    float v675 = (v668 * baseSample.x);
    float v676 = (v668 * baseSample.y);
    float v677 = (v668 * baseSample.z);
    float v702;
    float v703;
    uint v704;
    if (v663)
    {
        float v680 = saturate(v530);
        float v681 = (asfloat(0x3e4ccccdu) * v680);
        float v683 = saturate((v680 + v680));
        precise float v687 = rcp(max(asfloat(0x38d1b717u), v681));
        float v690 = exp2((v687 * mad((v683 * v683), asfloat(0x3dbb208eu), asfloat(0xbdc4f9d9u))));
        precise float v691 = (0.25f * v690);
        uint v695 = asuint(select((0.0f < v681), (v691 * mad(v690, v690, 3.0f)), 0.0f));
        float v699 = mad(asfloat(0xbf19999au), v683, 1.0f);
        float v700 = (asfloat(0x3f666666u) * saturate(((v680 + -0.5f) * 2.0f)));
        v702 = v699;
        v703 = v700;
        v704 = v695;
    }
    else
    {
        v702 = 1.0f;
        v703 = 0.0f;
        v704 = 0u;
    }
    Texture2D<float4> v709 = ResourceDescriptorHeap[viewSlot(drawTables.x, 172u)];
    float v710 = max(asfloat(0x38d1b717u), abs(v593));
    float4 v711 = cameraRows[33u];
    float4 v716 = cameraRows[34u];
    float4 v721 = cameraRows[35u];
    float v727 = (v710 * v710);
    float v729 = max(asfloat(0x3a83126fu), (v662 * v662));
    float v731 = saturate((asfloat(0x3f8b2164u) * (asfloat(0xbda3d70au) + v662)));
    precise float v733 = (-v729);
    float v735 = mad(v727, mad(v733, v729, 1.0f), (v729 * v729));
    float3 v742 = raw2.Load<float3>((576u + ((packedShifts >> 24u) & 12u)));
    float v752 = (v711.w + mad(v711.z, input.world.z, mad(v711.y, input.world.y, (v711.x * input.world.x))));
    float v753 = (v716.w + mad(v716.z, input.world.z, mad(v716.y, input.world.y, (v716.x * input.world.x))));
    float v754 = (v721.w + mad(v721.z, input.world.z, mad(v721.y, input.world.y, (v721.x * input.world.x))));
    float v755 = mad(v752, 2.0f, -1.0f);
    float v757 = mad(v753, 2.0f, -1.0f);
    uint v763 = (2147483647u & asuint(v755));
    uint v764 = (2147483647u & asuint(v757));
    bool v765 = ((abs(v757) > 1.0f) | (abs(v755) > 1.0f));
    float v781;
    float v782;
    float v783;
    float v784;
    if (v765)
    {
        v781 = 1.0f;
        v782 = 0.0f;
        v783 = 0.0f;
        v784 = 0.0f;
    }
    else
    {
        float4 v769 = v709.SampleLevel(samp0, float2(v752, v753), 1.0f);
        float v778 = saturate((10.0f * (asfloat(0xbf666666u) + max(asfloat(v763), asfloat(v764)))));
        v781 = v778;
        v782 = v769.x;
        v783 = v769.y;
        v784 = v769.z;
    }

    // Directional lighting and comparison-filtered shadow taps.
    uint viewShift;
    ByteAddressBuffer viewData = rawView(drawTables.y, 1u, viewShift);
    precise float v787 = (-v782);
    uint4 v789 = asuint(cameraRows[3u]);
    uint v797 = frameData.Load((1520u + ((packedShifts >> 16u) & 12u)));
    precise float v800 = (exp2((asfloat(0xbfb8aa3bu) * min(v784, max(0.0f, mad(v783, v754, v787))))) + v742.z);
    float v801 = saturate(v800);
    float v804 = mad((v742.y - v801), v781, v801);
    bool v806 = (v789.w == 0u);
    float v808 = (asfloat(0x40b2d2d8u) * float(((v797 + 1u) & 63u)));
    float v1050;
    uint v1051;
    if (v806)
    {
        v1050 = 0.0f;
        v1051 = 0u;
    }
    else
    {
        float4 v810 = cameraRows[0u];
        float4 v814 = cameraRows[1u];
        float2 v821 = depthData.Load<float2>((68u + ((packedShifts >> 14u) & 12u)));
        float4 v824 = cameraRows[2u];
        float4 v837 = cameraRows[13u];
        float4 v841 = cameraRows[23u];
        float4 v843 = cameraRows[9u];
        float v849 = mad(v824.x, input.world.z, mad(v814.x, input.world.y, (v810.x * input.world.x)));
        float v850 = mad(v824.y, input.world.z, mad(v814.y, input.world.y, (v810.y * input.world.x)));
        float v851 = mad(v824.z, input.world.z, mad(v814.z, input.world.y, (v810.z * input.world.x)));
        float v856 = (asfloat(0x3bbf4590u) * (v808 + float(int(uint(int((v821.y * input.position.y)))))));
        float v858 = mad(v843.y, v850, v837.y);
        float v860 = mad(v843.x, v849, v837.x);
        float v861 = mad(v843.z, v851, v837.z);
        float v862 = frac(mad(asfloat(0x3d897143u), (v808 + float(int(uint(int((v821.x * input.position.x)))))), v856));
        float v866 = frac((asfloat(0x4253ee82u) * select((v862 >= 1.0f), asfloat(0x3f7fffffu), v862)));
        float v871 = max(abs(v860), abs(v858));
        precise float v872 = (-v824.w);
        float v873 = mad(v872, select((v866 >= 1.0f), asfloat(0x3f7fffffu), v866), mad(-1.5f, v841.z, 0.5f));
        bool v874 = (v871 < v873);
        uint v885;
        if (v874)
        {
            uint v880 = frameData.Load((1324u + ((packedShifts >> 16u) & 12u)));
            uint v883 = select((v880 == 1065353216u), 9u, 8u);
            v885 = v883;
        }
        else
        {
            v885 = 8u;
        }
        float4 v886 = cameraRows[14u];
        float4 v887 = cameraRows[15u];
        float4 v888 = cameraRows[16u];
        float4 v889 = cameraRows[10u];
        float4 v890 = cameraRows[11u];
        float4 v891 = cameraRows[12u];
        float v910 = mad(v889.x, v849, v886.x);
        float v911 = mad(v889.y, v850, v886.y);
        float3 v916 = viewData.Load<float3>((272u + viewShift));
        float v920 = mad(v890.x, v849, v887.x);
        float v921 = mad(v890.y, v850, v887.y);
        float v924 = max(abs(v910), abs(v911));
        uint4 v925 = asuint(cameraRows[19u]);
        uint4 v930 = asuint(cameraRows[17u]);
        uint4 v935 = asuint(cameraRows[18u]);
        float v940 = mad(v891.x, v849, v888.x);
        float v944 = mad(v891.y, v850, v888.y);
        uint v945 = select((v924 < v873), (2u | v885), v885);
        float v948 = max(abs(v920), abs(v921));
        float v951 = max(abs(v940), abs(v944));
        uint v958 = firstbitlow(select((v948 < v873), (4u | v945), v945));
        float v959 = mad(v916.z, normalZ, mad(v916.x, normalX, (v916.y * normalY)));
        bool v960 = (1u == v958);
        bool v961 = (2u == v958);
        bool v962 = (3u == v958);
        float v973 = select(v961, mad(v890.z, v851, v887.z), select(v960, mad(v889.z, v851, v886.z), v861));
        float v978 = select(v962, v940, select(v961, v920, select(v960, v910, v860)));
        float v979 = ((0.5f + float(int(v958))) + select(v962, v944, select(v961, v921, select(v960, v911, v858))));
        float v980 = select(v962, mad(v891.z, v851, v888.z), v973);
        uint v981 = select(v962, v930.w, select(v961, v930.z, select(v960, v930.y, v930.x)));
        uint v982 = select(v962, v935.w, select(v961, v935.z, select(v960, v935.y, v935.x)));
        uint v983 = select(v962, v925.w, select(v961, v925.z, select(v960, v925.y, v925.x)));
        uint v995;
        uint v996;
        if (v962)
        {
            float4 v986 = cameraRows[28u];
            uint v990 = asuint((v986.x * asfloat(v982)));
            uint v993 = asuint((v986.x * asfloat(v981)));
            v995 = v993;
            v996 = v990;
        }
        else
        {
            v995 = v981;
            v996 = v982;
        }
        float4 v998 = cameraRows[21u];
        Texture2D<float4> v999 = ResourceDescriptorHeap[viewSlot(drawTables.x, 109u)];
        uint v1003 = asuint(v921);
        float v1004 = (0.5f + v978);
        float v1005 = (0.25f * v979);
        precise float v1006 = rcp(v998.x);
        float v1008 = saturate((v959 + 1.0f));
        float v1009 = asfloat(v995);
        precise float v1015 = (v1008 * v1006);
        float v1018 = min(1.0f, min(min(v871, v924), v948));
        float v1021 = mad(-0.5f, v998.z, v1004);
        float v1022 = mad(0.125f, v998.w, v1005);
        float v1023 = mad(v998.z, 0.5f, v1004);
        float v1025 = min(mad(select((v1008 == 0.0f), 0.0f, v1015), asfloat(v996), v1009), asfloat(v983));
        float v1026 = mad(-0.125f, v998.w, v1005);
        float v1028 = mad(-0.5f, v1025, (v980 - v1009));
        float v1031 = v999.SampleCmpLevelZero(samp1, float2(v1023, v1026), v1028);
        float v1033 = v999.SampleCmpLevelZero(samp1, float2(v1021, v1026), v1028);
        float v1035 = v999.SampleCmpLevelZero(samp1, float2(v1023, v1022), v1028);
        float v1037 = v999.SampleCmpLevelZero(samp1, float2(v1021, v1022), v1028);
        float v1041 = saturate(mad(select((3.0f == asfloat(v789.w)), v1018, min(v1018, v951)), asfloat(0x41855556u), -7.0f));
        float v1047 = saturate(mad(v1041, v1041, (0.25f * ((v1033 + v1031) + (v1037 + v1035)))));
        v1050 = v1047;
        v1051 = v1003;
    }
    float v1052 = (v1050 * v804);
    float v1068;
    float v1069;
    float v1070;
    float v1071;
    if (v765)
    {
        v1068 = 1.0f;
        v1069 = 0.0f;
        v1070 = 0.0f;
        v1071 = 0.0f;
    }
    else
    {
        float4 v1056 = v709.SampleLevel(samp0, float2(v752, v753), 1.0f);
        float v1065 = saturate((10.0f * (asfloat(0xbf666666u) + max(asfloat(v763), asfloat(v764)))));
        v1068 = v1065;
        v1069 = v1056.x;
        v1070 = v1056.y;
        v1071 = v1056.z;
    }

    // Environment and material terms.

    Texture2DArray<float4> v1079 = ResourceDescriptorHeap[viewSlot(drawTables.x, 129u)];
    Texture2D<float4> v1080 = ResourceDescriptorHeap[viewSlot(drawTables.x, 162u)];
    float v1081 = max(0.0f, v550);
    float v1082 = saturate(v587);
    float v1083 = saturate(mad(16.5f, v674, mad(16.5f, v670, (16.5f * v672))));
    float v1084 = sqrt(v735);
    SamplerState linearSampler = SamplerDescriptorHeap[65u];
    precise float v1087 = (-v1069);
    precise float v1093 = (exp2((asfloat(0xbfb8aa3bu) * min(v1071, max(0.0f, mad(v1070, v754, v1087))))) + v742.z);
    float v1094 = saturate(v1093);
    float v1096 = mad((v742.y - v1094), v1068, v1094);
    bool v1097 = (0.0f < v1052);
    float v1548;
    float v1549;
    float v1550;
    float v1551;
    float v1552;
    float v1553;
    float v1554;
    float v1555;
    float v1556;
    uint v1557;
    if (v1097)
    {
        uint bias1105;
        ByteAddressBuffer v1105 = rawView(drawTables.x, 61u, bias1105);
        Texture1D<float4> v1106 = ResourceDescriptorHeap[viewSlot(drawTables.x, 212u)];
        uint v1108 = viewShift;
        float3 v1110 = viewData.Load<float3>((272u + v1108));
        float3 v1115 = viewData.Load<float3>((300u + v1108));
        precise float v1120 = rcp(max(asfloat(0x3a83126fu), v1096));
        uint v1124 = tables.Load((((drawTables.y >> 5u) << 2u) + 28u));
        bool v1126 = (int(v1124) < int(0u));
        uint v1131 = min(select(v1126, 606783u, (v1124 & 268435455u)), 999999u);
        ByteAddressBuffer v1133 = ResourceDescriptorHeap[v1131];
        float3 v1135 = v1133.Load<float3>((select(v1126, (v1124 << 4u), 0u) + 192u));
        uint v1138 = ((packedShifts >> 24u) & 12u);
        float4 v1140 = raw2.Load<float4>((264u + v1138));
        float2 v1146 = raw2.Load<float2>((280u + v1138));
        float3 v1150 = raw2.Load<float3>((1996u + v1138));
        float v1157 = v1105.Load<float>((84u + bias1105));
        float v1161 = exposureData.Load<float>((8u + ((packedShifts >> 12u) & 12u)));
        float3 v1164 = raw2.Load<float3>((236u + v1138));
        float3 v1169 = viewData.Load<float3>((328u + v1108));
        float v1174 = mad(v1150.z, input.world.x, v1150.x);
        float v1175 = mad(v1150.z, input.world.y, v1150.y);
        float v1176 = (asfloat(0x3f82fc67u) * v1164.z);
        float v1177 = (asfloat(0x3f82fc67u) * v1164.y);
        float4 v1180 = v1079.SampleLevel(samp0, float3(v1174, v1175, 0.0f), 0.0f);
        float4 v1185 = v1079.SampleLevel(samp0, float3(v1174, v1175, 2.0f), 0.0f);
        float4 v1190 = v1079.SampleLevel(samp0, float3(v1174, v1175, 1.0f), 0.0f);
        float4 v1195 = v1079.SampleLevel(samp0, float3(v1174, v1175, 4.0f), 0.0f);
        float4 v1201 = v1079.SampleLevel(samp0, float3(v1174, v1175, 3.0f), 0.0f);
        float4 v1206 = v1079.SampleLevel(samp0, float3(v1174, v1175, 5.0f), 0.0f);
        float4 v1211 = v1079.SampleLevel(samp0, float3(v1174, v1175, 6.0f), 0.0f);
        precise float v1218 = (0.25f * log2((asfloat(0x3903126fu) * (input.world.z - v1135.z))));
        precise float v1221 = (-v1110.x);
        precise float v1222 = (-(v1110.y * normalY));
        float4 v1224 = v1106.SampleLevel(linearSampler, exp2(v1218), 0.0f);
        precise float v1228 = (-v1110.z);
        float v1229 = mad(v1228, normalZ, mad(v1221, normalX, v1222));
        uint v1232 = asuint(sqrt(abs(v1229)));
        float v1237 = mad(asfloat(select((0.0f > v1229), (v1232 ^ 2147483648u), v1232)), 0.5f, 0.5f);
        float4 v1238 = v1080.SampleLevel(linearSampler, float2(v1237, 1.0f), 0.0f);
        float v1249 = (asfloat(0x3f82fc67u) * v1164.x);
        float v1250 = (asfloat(0x3f5bab79u) * v1164.y);
        float v1255 = (v1164.z * v1250);
        float v1256 = mad(v1249, v1180.w, mad(v1177, v1190.x, mad(v1176, v1185.x, (asfloat(0x3f62dfcfu) * v1180.x))));
        float v1257 = mad(v1249, v1190.w, mad(v1177, v1190.y, mad(v1176, v1185.y, (asfloat(0x3f62dfcfu) * v1180.y))));
        float v1258 = mad(v1249, v1185.w, mad(v1177, v1190.z, mad(v1176, v1185.z, (asfloat(0x3f62dfcfu) * v1180.z))));
        float v1259 = (v1164.z * (asfloat(0x3f5bab79u) * v1164.x));
        float v1265 = (v1164.x * v1250);
        precise float v1269 = (-(v1164.y * v1164.y));
        float v1271 = mad((v1164.z * v1164.z), asfloat(0x3f3e3d6fu), asfloat(0xbe7da73eu));
        float v1275 = (asfloat(0x3edbab79u) * mad(v1164.x, v1164.x, v1269));
        float v1276 = (v1140.w * (1.0f - v1096));
        float v1277 = mad(v1271, v1211.x, mad(v1265, v1206.x, mad(v1259, v1201.x, mad(v1255, v1195.x, v1256))));
        float v1278 = mad(v1271, v1211.y, mad(v1265, v1206.y, mad(v1259, v1201.y, mad(v1255, v1195.y, v1257))));
        float v1279 = mad(v1271, v1211.z, mad(v1265, v1206.z, mad(v1259, v1201.z, mad(v1255, v1195.z, v1258))));
        float v1281 = (v1157 * v1115.z);
        precise float v1285 = (-(v1110.y * v608));
        float v1291 = (v1157 * v1115.x);
        float v1292 = (v1157 * v1115.y);
        float v1307 = saturate(mad(v1228, v611, mad(v1221, v605, v1285)));
        precise float v1308 = (-v1291);
        float v1309 = mad(v1308, v1224.x, ((v1140.z * max(0.0f, (v1161 * mad(v1275, v1201.w, v1277)))) * v1120));
        precise float v1310 = (-v1292);
        float v1311 = mad(v1310, v1224.y, ((v1140.z * max(0.0f, (v1161 * mad(v1275, v1195.w, v1278)))) * v1120));
        precise float v1312 = (-v1281);
        float v1313 = mad(v1312, v1224.z, ((v1140.z * max(0.0f, (v1161 * mad(v1275, v1206.w, v1279)))) * v1120));
        float v1316 = mad(v1276, v1311, (v1292 * v1224.y));
        float v1322 = mad((v1140.x - v1140.y), v1096, v1140.y);
        float v1323 = ((mad(v1276, v1309, (v1291 * v1224.x)) * v1052) * mad((v1169.x + -1.0f), v516, 1.0f));
        float v1324 = ((v1316 * v1052) * mad((v1169.y + -1.0f), v516, 1.0f));
        float v1325 = ((mad(v1276, v1313, (v1281 * v1224.z)) * v1052) * mad((v1169.z + -1.0f), v516, 1.0f));
        bool v1326 = (v1146.y > v1307);
        float v1354;
        float v1355;
        float v1356;
        if (v1326)
        {
            precise float v1329 = (-v1110.x);
            precise float v1330 = (-v1110.z);
            float v1331 = mad(v1110.x, v1307, v605);
            float v1332 = mad(v1110.y, v1307, v608);
            float v1333 = mad(v1110.z, v1307, v611);
            float v1340 = rsqrt(mad(v1333, v1333, mad(v1331, v1331, (v1332 * v1332))));
            precise float v1341 = (-v1110.y);
            float v1342 = mad((v1146.x * v1332), v1340, v1341);
            float v1343 = mad((v1146.x * v1331), v1340, v1329);
            float v1344 = mad((v1146.x * v1333), v1340, v1330);
            float v1349 = rsqrt(max(mad(v1344, v1344, mad(v1343, v1343, (v1342 * v1342))), asfloat(0x00800000u)));
            float v1350 = (v1343 * v1349);
            float v1351 = (v1342 * v1349);
            float v1352 = (v1344 * v1349);
            v1354 = v1352;
            v1355 = v1351;
            v1356 = v1350;
        }
        else
        {
            v1354 = v611;
            v1355 = v608;
            v1356 = v605;
        }
        precise float v1357 = (-v1110.x);
        precise float v1358 = (-v1110.z);
        float v1359 = (v1355 - v520);
        float v1360 = (v1356 - v524);
        float v1361 = (v1354 - v528);
        float v1366 = rsqrt(max(mad(v1361, v1361, mad(v1360, v1360, (v1359 * v1359))), asfloat(0x00800000u)));
        float v1367 = (v1366 * v1361);
        precise float v1368 = (-v1110.y);
        float v1369 = (v1368 - v520);
        float v1370 = (v1366 * v1360);
        float v1371 = (v1357 - v524);
        float v1372 = (v1366 * v1359);
        float v1373 = (v1358 - v528);
        float v1378 = rsqrt(max(mad(v1373, v1373, mad(v1371, v1371, (v1369 * v1369))), asfloat(0x00800000u)));
        precise float v1385 = (-v520);
        float v1393 = mad(normalZ, v1354, mad(normalX, v1356, (normalY * v1355)));
        float v1395 = saturate(mad(v1358, (v1378 * v1373), mad((v1378 * v1371), v1357, ((v1378 * v1369) * v1368))));
        float v1397 = mad(v528, v1110.z, mad(v524, v1110.x, (v1385 * v1368)));
        float v1398 = mad(v1354, v1367, mad(v1356, v1370, (v1355 * v1372)));
        float v1399 = mad(normalZ, v1367, mad(normalX, v1370, (normalY * v1372)));
        bool v1400 = (0.0f < v1322);
        float v1402 = mad(v1322, (1.0f - v662), v662);
        float v1405 = select(v1400, max(asfloat(0x3a83126fu), (v1402 * v1402)), v729);
        precise float v1407 = (-v1405);
        float v1408 = mad(v1407, v1405, 1.0f);
        float v1411 = select(v1400, sqrt(mad(v727, v1408, (v1405 * v1405))), v1084);
        float v1412 = (1.0f - v710);
        float v1413 = (1.0f - saturate(v1229));
        float v1414 = asfloat(v704);
        float v1416 = (v1412 * v1412);
        float v1417 = (v1413 * v1413);
        float v1419 = (v1417 * v1417);
        float v1420 = ((v1416 * v1416) * v1412);
        float v1422 = (v1419 * v1413);
        float v1424 = mad(v1395, v1395, (v1395 * v1395));
        float v1431 = select((0.0f == v1414), mad(v1405, 0.5f, -1.0f), -0.5f);
        float v1434 = (mad(v1431, v1422, 1.0f) * mad(v1431, v1420, 1.0f));
        float v1435 = mad(mad((v1422 * v1420), mad(v1424, v1405, -1.0f), mad(v1419, v1413, v1420)), (v1424 * v1405), v1434);
        float v1437 = (mad(asfloat(0xbddc2d7du), v1405, asfloat(0x3ea2f983u)) * v1435);
        bool v1438 = ((0.0f < v1414) & v663);
        float v1477;
        float v1478;
        float v1479;
        float v1480;
        if (v1438)
        {
            float v1447 = (v1437 * v702);
            precise float v1452 = (-v703);
            precise float v1460 = (1.5f * log2(mad((v703 + v703), v1397, mad(v703, v703, 1.0f))));
            precise float v1462 = (-1.0f + exp2(((asfloat(0xbfb8aa3bu) * v577) * v1081)));
            precise float v1466 = (-1.0f + exp2(((asfloat(0xbfb8aa3bu) * v567) * v1081)));
            precise float v1467 = rcp(exp2(v1460));
            precise float v1469 = (-1.0f + exp2(((asfloat(0xbfb8aa3bu) * v572) * v1081)));
            float v1470 = mad(mad(v1452, v703, 1.0f), v1467, 2.0f);
            float v1471 = ((((asfloat(0x3ea2f983u) * asfloat(v704)) * mad(asfloat(0xbf6ba0d0u), v703, 1.0f)) * v1434) * v1470);
            float v1473 = (v1471 * mad(v1466, v1082, 1.0f));
            float v1474 = (v1471 * mad(v1469, v1082, 1.0f));
            float v1475 = (v1471 * mad(v1462, v1082, 1.0f));
            v1477 = v1447;
            v1478 = v1475;
            v1479 = v1474;
            v1480 = v1473;
        }
        else
        {
            v1477 = v1437;
            v1478 = 0.0f;
            v1479 = 0.0f;
            v1480 = 0.0f;
        }
        float v1481 = (v1405 * v1405);
        uint v1482 = asuint(v1316);
        float v1483 = saturate(v1393);
        float v1484 = saturate(v1398);
        float v1485 = saturate(v1399);
        float v1486 = (1.0f - v1484);
        float v1488 = (v1486 * v1486);
        float v1492 = (v1481 * (asfloat(0x3a83126fu) + v1484));
        float v1493 = ((v1488 * v1488) * v1486);
        float v1495 = mad(v1493, (v1083 - v670), v670);
        float v1499 = (mad(((1.0f - v1495) * v1238.x), v1477, (v1480 * v1238.y)) * v1323);
        float v1501 = (v1405 * v1485);
        precise float v1502 = (-v1485);
        precise float v1506 = rcp(mad(v1501, v1501, mad(v1502, v1485, 1.0f)));
        precise float v1507 = (v1405 * v1506);
        precise float v1517 = rcp(mad(sqrt(mad((v1483 * v1483), v1408, v1481)), v710, (v1411 * v1483)));
        precise float v1518 = (v1517 * 0.5f);
        precise float v1522 = rcp(mad((0.25f * v1146.x), mad(3.0f, v1405, v1146.x), v1492));
        precise float v1523 = (v1492 * v1522);
        float v1526 = ((((v1507 * v1507) * (asfloat(0x3ea2f983u) * v1483)) * v1518) * select((v1492 == 0.0f), 0.0f, v1523));
        float v1528 = ((v1495 * v1323) * v1526);
        float v1529 = mad(v1493, (v1083 - v672), v672);
        float v1533 = ((v1529 * v1324) * v1526);
        float v1535 = (mad(((1.0f - v1529) * v1238.x), v1477, (v1479 * v1238.y)) * v1324);
        float v1537 = (asfloat(0x3da2f983u) * v1324);
        float v1538 = mad(v1493, (v1083 - v674), v674);
        float v1543 = (mad(((1.0f - v1538) * v1238.x), v1477, (v1478 * v1238.y)) * v1325);
        float v1544 = ((v1538 * v1325) * v1526);
        float v1545 = (asfloat(0x3da2f983u) * v1323);
        float v1546 = (asfloat(0x3da2f983u) * v1325);
        v1548 = v1499;
        v1549 = v1528;
        v1550 = v1533;
        v1551 = v1535;
        v1552 = v1544;
        v1553 = v1543;
        v1554 = v1546;
        v1555 = v1537;
        v1556 = v1545;
        v1557 = v1482;
    }
    else
    {
        v1548 = 0.0f;
        v1549 = 0.0f;
        v1550 = 0.0f;
        v1551 = 0.0f;
        v1552 = 0.0f;
        v1553 = 0.0f;
        v1554 = 0.0f;
        v1555 = 0.0f;
        v1556 = 0.0f;
        v1557 = v1051;
    }

    // Tile bounds and per-wave light range.
    Buffer<float4> v1559 = ResourceDescriptorHeap[viewSlot(drawTables.x, 18u)];
    float4 v1560 = v1559.Load(1024u);
    float v1563 = f16tof32(asuint(v1560.x));
    bool v1564 = (input.position.w <= v1563);
    float v4549;
    float v4550;
    float v4551;
    float v4552;
    float v4553;
    float v4554;
    float v4555;
    float v4556;
    float v4557;
    uint v4558;
    uint v4559;
    if (v1564)
    {
        Texture2D<float4> v1569 = ResourceDescriptorHeap[viewSlot(drawTables.x, 157u)];
        Buffer<float4> v1570 = ResourceDescriptorHeap[viewSlot(drawTables.x, 78u)];
        uint3 tileLayout = frameData.Load3((1296u + ((packedShifts >> 16u) & 12u)));
        precise float v1580 = rcp(float(tileLayout.z));
        precise float v1581 = (asfloat(0x4f7ffffeu) * v1580);
        uint v1582 = uint(v1581);
        uint v1584 = mulHigh(v1582, ((0u - tileLayout.z) * v1582));
        uint v1586 = (v1582 + v1584);
        uint v1587 = mulHigh(pixelX, v1586);
        uint v1589 = mulHigh(pixelY, v1586);
        uint v1595 = (pixelX - (v1587 * tileLayout.z));
        uint v1596 = (pixelY - (v1589 * tileLayout.z));
        bool v1597 = (tileLayout.z <= v1595);
        bool v1599 = (tileLayout.z <= v1596);
        uint v1600 = select(v1597, (1u + v1587), v1587);
        uint v1603 = select(v1599, (1u + v1589), v1589);
        uint v1608 = select((tileLayout.z <= select(v1597, (v1595 - tileLayout.z), v1595)), (1u + v1600), v1600);
        precise float v1610 = rcp(v1563);
        uint v1611 = select((tileLayout.z <= select(v1599, (v1596 - tileLayout.z), v1596)), (1u + v1603), v1603);
        float4 v1612 = v1569.Load(int3(v1608, v1611, 0u));
        precise float v1614 = (input.position.w * v1610);
        bool v1615 = (input.position.w == 0.0f);
        float4 v1624 = v1559.Load(min(1023u, uint((1024.0f * saturate(select(v1615, 0.0f, v1614))))));
        float v1632 = depthData.Load<float>((52u + ((packedShifts >> 14u) & 12u)));
        precise float v1640 = rcp(max(min(v1612.y, v1632), min(max(v1612.y, v1632), v1563)));
        precise float v1641 = (input.position.w * v1640);
        uint v1646 = min((tileLayout.y + 4294967295u), uint((float(tileLayout.y) * saturate(select(v1615, 0.0f, v1641)))));
        uint v1648 = (((tileLayout.y * v1611) + v1646) + ((tileLayout.y * v1608) * tileLayout.x));
        uint v1652 = ((v1648 << 3u) + ((v1648 << 2u) + v1648));
        uint firstLight = WaveActiveMin(select(covered, asuint(v1624.x), 4294967295u));
        uint lastLight = WaveActiveMax(select(covered, asuint(v1624.y), 0u));
        float4 v1658 = v1570.Load(min(v1652, 134217727u));
        uint v1660 = asuint(v1658.x);
        uint lastWord = (lastLight >> 5u);
        uint v1662 = (firstLight >> 5u);
        bool v1665 = ((0u != v1660) & (v1662 <= lastWord));
        if (v1665)
        {
            float v1668 = (1.0f - v710);
            float v1672 = (1.0f - v516);
            float v1673 = (v1668 * v1668);
            float v1674 = asfloat(v704);
            bool v1677 = (0.0f < v1674);
            bool v1679 = (0.0f != v1674);
            float v1680 = ((asfloat(0x3ea2f983u) * v1674) * mad(asfloat(0xbf6ba0d0u), v703, 1.0f));
            float v1681 = ((asfloat(0xbfb8aa3bu) * v577) * v1081);
            float v1682 = ((asfloat(0xbfb8aa3bu) * v572) * v1081);
            float v1683 = ((asfloat(0xbfb8aa3bu) * v567) * v1081);
            float v1684 = (v1083 - v674);
            float v1685 = (v1083 - v672);
            float v1686 = (v1083 - v670);
            float v1687 = (v703 + v703);
            float v1688 = mad(v703, v703, 1.0f);
            precise float v1689 = (-v703);
            float v1690 = mad(v1689, v703, 1.0f);
            float v1691 = (1.0f - v662);
            uint v1692 = (1u + v1652);
            float v1693 = ((v1673 * v1673) * v1668);
            uint v1695 = ((1u - firstLight) + lastLight);
            uint lightIteration;
            float v1698;
            float v1699;
            float v1700;
            float v1701;
            float v1702;
            float v1703;
            float v1704;
            float v1705;
            float v1706;
            uint lightWord;
            lightIteration = 0u;
            v1698 = v1548;
            v1699 = v1549;
            v1700 = v1550;
            v1701 = v1551;
            v1702 = v1552;
            v1703 = v1553;
            v1704 = v1554;
            v1705 = v1555;
            v1706 = v1556;
            lightWord = v1662;
            float v4529;
            float v4530;
            float v4531;
            float v4532;
            float v4533;
            float v4534;
            float v4535;
            float v4536;
            float v4537;
            [loop]
            while (true)
            {

                // Walk the light lists in wave order.
                bool v1711 = (0u != ((1u << (lightWord & 31u)) & v1660));
                uint v1720;
                if (v1711)
                {
                    float4 v1716 = v1570.Load(min((lightWord + v1692), 134217727u));
                    uint v1718 = asuint(v1716.x);
                    v1720 = v1718;
                }
                else
                {
                    v1720 = 0u;
                }
                uint v1722 = WaveActiveBitOr(select(covered, v1720, 0u));
                uint v1726 = uint(max(int(0u), int(uint(min(int(31u), int((firstLight - (lightWord << 5u))))))));
                uint v1728 = uint(min(int(v1695), int((32u - v1726))));
                uint v1736 = (select((32u != v1728), (((1u << (v1728 & 31u)) - 1u) << (v1726 & 31u)), 4294967295u) & v1722);
                bool v1737 = (v1736 == 0u);
                if (v1737)
                {
                    v4529 = v1698;
                    v4530 = v1699;
                    v4531 = v1700;
                    v4532 = v1701;
                    v4533 = v1702;
                    v4534 = v1703;
                    v4535 = v1704;
                    v4536 = v1705;
                    v4537 = v1706;
                }
                else
                {
                    uint v1740;
                    uint lightMask;
                    float v1742;
                    float v1743;
                    float v1744;
                    float v1745;
                    float v1746;
                    float v1747;
                    float v1748;
                    float v1749;
                    float v1750;
                    v1740 = 0u;
                    lightMask = v1736;
                    v1742 = v1698;
                    v1743 = v1699;
                    v1744 = v1700;
                    v1745 = v1701;
                    v1746 = v1702;
                    v1747 = v1703;
                    v1748 = v1704;
                    v1749 = v1705;
                    v1750 = v1706;
                    float v4512;
                    float v4513;
                    float v4514;
                    float v4515;
                    float v4516;
                    float v4517;
                    float v4518;
                    float v4519;
                    float v4520;
                    [loop]
                    while (true)
                    {

                        // Accumulate each set bit in the active mask.
                        uint v1751 = firstbitlow(lightMask);
                        uint v1753 = (1u << (v1751 & 31u));
                        bool v1755 = (0u != (v1753 & v1720));
                        if (v1755)
                        {
                            uint v1759 = (v1751 + (lightWord << 5u));
                            uint v1760 = (v1759 << 9u);
                            uint v1763 = ((packedShifts >> 28u) & 12u);
                            uint4 v1767 = raw0.Load4((min((v1760 | 64u), (2147483584u - v1763)) + v1763));
                            float v1774 = (asfloat(0x3b808081u) * float((v1767.w >> 24u)));
                            bool v1775 = (0.0f >= v1774);
                            float v1790;
                            float v1791;
                            float v1792;
                            float v1793;
                            if (v1775)
                            {
                                v1790 = v729;
                                v1791 = v1084;
                                v1792 = v731;
                                v1793 = v662;
                            }
                            else
                            {
                                float v1777 = mad(v1774, v1691, v662);
                                float v1779 = max(asfloat(0x3a83126fu), (v1777 * v1777));
                                precise float v1781 = (-v1779);
                                float v1785 = sqrt(mad(v727, mad(v1781, v1779, 1.0f), (v1779 * v1779)));
                                float v1787 = saturate((asfloat(0x3f8b2164u) * (asfloat(0xbda3d70au) + v1777)));
                                v1790 = v1779;
                                v1791 = v1785;
                                v1792 = v1787;
                                v1793 = v1777;
                            }
                            uint v1795 = ((packedShifts >> 28u) & 12u);
                            float3 v1798 = raw0.Load<float3>(min((v1760 + v1795), 2147483584u));
                            uint3 v1805 = raw0.Load3(min(((v1760 + 16u) + v1795), 2147483584u));
                            uint4 v1811 = raw0.Load4(min(((v1760 + 32u) + v1795), 2147483584u));
                            float v1817 = f16tof32((v1805.y >> 16u));
                            float v1819 = (v1798.y - input.world.y);
                            float v1820 = (v1798.x - input.world.x);
                            float v1821 = (v1798.z - input.world.z);
                            bool v1823 = ((33685504u & v1805.z) != 0u);
                            float v1824 = f16tof32(v1805.y);
                            float v1827 = f16tof32(v1805.z);
                            float v1829 = mad(v1820, v1820, (v1819 * v1819));
                            float v1831 = rsqrt(max(mad(v1827, v1827, mad(v1824, v1824, (v1817 * v1817))), asfloat(0x00800000u)));
                            float v1833 = f16tof32((v1811.x >> 16u));
                            float v1835 = f16tof32(v1811.x);
                            float v1837 = (v1831 * v1824);
                            float v1838 = (v1831 * v1817);
                            float v1839 = (v1831 * v1827);
                            float v1840 = f16tof32(v1811.y);
                            float v1843 = rsqrt(max(mad(v1840, v1840, mad(v1835, v1835, (v1833 * v1833))), asfloat(0x00800000u)));
                            float v1844 = (v1843 * v1833);
                            float v1845 = (v1843 * v1840);
                            float v1846 = (v1843 * v1835);
                            float v1927;
                            if (v1823)
                            {
                                v1927 = 0.0f;
                            }
                            else
                            {
                                uint v1853 = raw0.Load(min(((v1760 + 24u) + ((packedShifts >> 28u) & 12u)), 2147483584u));
                                bool v1856 = ((16777216u & v1853) == 0u);
                                float v1860 = select((1u == ((v1853 >> 20u) & 1u)), v516, 1.0f);
                                float v1863 = select((1u == ((v1853 >> 21u) & 1u)), (v1672 * v1860), v1860);
                                if (v1856)
                                {
                                    v1927 = v1863;
                                }
                                else
                                {
                                    uint v1870 = raw0.Load(min(((v1760 + 60u) + ((packedShifts >> 28u) & 12u)), 2147483584u));
                                    bool v1872 = (v1870 < 16777216u);
                                    float v1911;
                                    if (v1872)
                                    {
                                        v1911 = 1.0f;
                                    }
                                    else
                                    {
                                        uint v1874 = (v1870 >> 24u);
                                        uint v1876;
                                        uint v1877;
                                        float v1878;
                                        v1876 = 0u;
                                        v1877 = 0u;
                                        v1878 = 1.0f;
                                        float v1904;
                                        [loop]
                                        while (true)
                                        {
                                            uint v1880 = (v1877 + 1u);
                                            uint v1886 = ((packedShifts >> 28u) & 12u);
                                            float4 v1890 = raw0.Load<float4>((min((v1760 + (((v1877 << 5u) | 16u) + 144u)), (2147483584u - v1886)) + v1886));
                                            precise float v1895 = (-v1819);
                                            precise float v1897 = (-v1820);
                                            precise float v1899 = (-v1821);
                                            float v1902 = saturate((mad(v1899, v1890.z, mad(v1897, v1890.x, (v1895 * v1890.y))) + v1890.w));
                                            v1904 = ((v1902 * v1902) * v1878);
                                            uint v1905 = (v1876 + 1u);
                                            bool v1907 = ((v1880 >= v1874) | (v1905 >= 128u));
                                            if (v1907)
                                            {
                                                break;
                                            }
                                            v1876 = v1905;
                                            v1877 = v1880;
                                            v1878 = v1904;
                                        }
                                        v1911 = v1904;
                                    }
                                    uint v1918 = raw0.Load(min(((v1760 + 24u) + ((packedShifts >> 28u) & 12u)), 2147483584u));
                                    float v1923 = (select((1u == ((v1918 >> 27u) & 1u)), (1.0f - v1911), v1911) * v1863);
                                    v1927 = v1923;
                                }
                            }
                            bool v1930 = ((0.0f < v1927) | (0.0f > v1927));
                            float v4378;
                            float v4379;
                            float v4380;
                            float v4381;
                            float v4382;
                            float v4383;
                            float v4384;
                            float v4385;
                            float v4386;
                            float v4387;
                            float v4388;
                            float v4389;
                            float v4390;
                            float v4391;
                            float v4392;
                            float v4393;
                            float v4394;
                            if (v1930)
                            {

                                // Evaluate the light and its shadow projection.
                                float v1933 = mad(v1821, v1821, v1829);
                                float v1935 = rsqrt(max(v1933, asfloat(0x00800000u)));
                                float v1936 = (v1935 * v1821);
                                float v1937 = (v1935 * v1820);
                                float v1938 = (v1935 * v1819);
                                uint v1944 = raw0.Load(min(((v1760 + 16u) + ((packedShifts >> 28u) & 12u)), 2147483584u));
                                uint v1946 = ((v1944 >> 9u) & 511u);
                                bool v1947 = (511u != v1946);
                                float v2335;
                                uint v2336;
                                if (v1947)
                                {
                                    uint v1956 = (v1946 * 136u);
                                    float v1961 = mad(normalZ, v1936, mad(normalX, v1937, (normalY * v1938)));
                                    float v1962 = frac(mad(asfloat(0x3d897143u), (v808 + float(pixelX)), (asfloat(0x3bbf4590u) * (v808 + float(pixelY)))));
                                    uint v1968 = ((packedShifts >> 26u) & 12u);
                                    uint v1970 = raw1.Load((v1956 + v1968));
                                    float v1973 = raw1.Load<float>(((v1956 + 96u) + v1968));
                                    float v1975 = frac((asfloat(0x4253ee82u) * select((v1962 >= 1.0f), asfloat(0x3f7fffffu), v1962)));
                                    float v1977 = select((v1975 >= 1.0f), asfloat(0x3f7fffffu), v1975);
                                    bool v1978 = ((0.0f >= v1961) & v663);
                                    float v1980 = (v1977 - trunc(v1977));
                                    float v1983 = ((v1980 - round(v1980)) * asfloat(0x40c90fdbu));
                                    float v1984 = sin(v1983);
                                    bool v1986 = ((v1970 & 3u) == 3u);
                                    float v1987 = cos(v1983);
                                    float v2321;
                                    if (v1986)
                                    {
                                        uint v2221 = ((packedShifts >> 26u) & 12u);
                                        uint v2262 = raw1.Load(((v1956 + 4u) + v2221));
                                        uint v2313 = min((v2262 & 134217727u), 606782u);
                                        Texture2D<float4> v2315 = ResourceDescriptorHeap[v2313];
                                        float2 v2244 = raw1.Load<float2>(((v1956 + 24u) + v2221));
                                        float3 v2234 = raw2.Load<float3>((220u + ((packedShifts >> 24u) & 12u)));
                                        float2 v2228 = raw1.Load<float2>(((v1956 + 56u) + v2221));
                                        float v2266 = (v2234.z + (v2228.y + input.world.z));
                                        float2 v2239 = raw1.Load<float2>(((v1956 + 16u) + v2221));
                                        float2 v2223 = raw1.Load<float2>(((v1956 + 48u) + v2221));
                                        float v2265 = (v2234.x + (v2223.y + input.world.x));
                                        float v2264 = (v2234.y + (v2228.x + input.world.y));
                                        float v2293 = mad(v2244.x, v2266, mad(v2239.x, v2265, (v2239.y * v2264)));
                                        float2 v2254 = raw1.Load<float2>(((v1956 + 40u) + v2221));
                                        precise float v2286 = rcp(mad(v2223.x, v2266, mad(v2254.x, v2265, (v2254.y * v2264))));
                                        precise float v2299 = (v2293 * v2286);
                                        float v2308 = mad(-0.5f, select((v2293 == 0.0f), 0.0f, v2299), mad(v1973, v1984, 0.5f));
                                        float v2295 = float((((v1970 >> 8u) & 255u) << 7u));
                                        precise float v2289 = rcp(float((((v1970 >> 16u) & 255u) << 7u)));
                                        precise float v2304 = (v2295 * v2289);
                                        float2 v2249 = raw1.Load<float2>(((v1956 + 32u) + v2221));
                                        float v2291 = mad(v2249.y, v2266, mad(v2244.y, v2265, (v2249.x * v2264)));
                                        precise float v2296 = (v2291 * v2286);
                                        float v2307 = mad(select((v2291 == 0.0f), 0.0f, v2296), 0.5f, 0.5f);
                                        float v2309 = mad((v1973 * v1987), select((v2295 == 0.0f), 0.0f, v2304), v2307);
                                        float v2279 = raw1.Load<float>(((v1956 + 92u) + v2221));
                                        float v2302 = select(v1978, asfloat(0x3d99999au), 0.0f);
                                        float v2282 = raw1.Load<float>(((v1956 + 100u) + v2221));
                                        precise float v2310 = (-v2282);
                                        float v2311 = mad(v2279, (sqrt(mad(v2266, v2266, mad(v2265, v2265, (v2264 * v2264)))) - v2302), v2310);
                                        float v2318 = v2315.SampleCmpLevelZero(samp1, float2(v2308, v2309), v2311);
                                        v2321 = v2318;
                                    }
                                    else
                                    {
                                        uint v1991 = ((packedShifts >> 26u) & 12u);
                                        float v1993 = raw1.Load<float>(((v1956 + 100u) + v1991));
                                        float2 v1997 = raw1.Load<float2>(((v1956 + 48u) + v1991));
                                        float2 v2002 = raw1.Load<float2>(((v1956 + 56u) + v1991));
                                        float3 v2008 = raw2.Load<float3>((220u + ((packedShifts >> 24u) & 12u)));
                                        float2 v2016 = raw1.Load<float2>(((v1956 + 16u) + v1991));
                                        float2 v2021 = raw1.Load<float2>(((v1956 + 24u) + v1991));
                                        float2 v2026 = raw1.Load<float2>(((v1956 + 32u) + v1991));
                                        float2 v2031 = raw1.Load<float2>(((v1956 + 40u) + v1991));
                                        float v2035 = (v2008.x + (v1997.y + input.world.x));
                                        float v2036 = (v2008.y + (v2002.x + input.world.y));
                                        float v2037 = (v2008.z + (v2002.y + input.world.z));
                                        float v2046 = mad(v2021.x, v2037, mad(v2016.x, v2035, (v2016.y * v2036)));
                                        float v2047 = mad(v2026.y, v2037, mad(v2021.y, v2035, (v2026.x * v2036)));
                                        float v2048 = mad(v1997.x, v2037, mad(v2031.x, v2035, (v2031.y * v2036)));
                                        float v2050 = raw1.Load<float>(((v1956 + 92u) + v1991));
                                        uint v2053 = raw1.Load(((v1956 + 4u) + v1991));
                                        float v2057 = mad(v2048, v2048, mad(v2047, v2047, (v2046 * v2046)));
                                        float v2059 = rsqrt(max(v2057, asfloat(0x00800000u)));
                                        precise float v2061 = (-v2046);
                                        float v2062 = (v2061 * v2059);
                                        precise float v2064 = (-v2047);
                                        float v2065 = (v2064 * v2059);
                                        precise float v2067 = (-v2048);
                                        float v2068 = (v2067 * v2059);
                                        float v2071 = abs(v2068);
                                        uint v2077 = (1065353216u | (2147483648u & asuint(v2062)));
                                        uint v2079 = (1065353216u | (2147483648u & asuint(v2065)));
                                        precise float v2080 = (-v1993);
                                        float v2081 = mad(v2050, (sqrt(v2057) - select(v1978, asfloat(0x3d99999au), 0.0f)), v2080);
                                        bool v2082 = ((v2071 < abs(v2065)) | (v2071 < abs(v2062)));
                                        uint v2113;
                                        uint v2114;
                                        if (v2082)
                                        {
                                            float v2093 = asfloat((2147483647u & asuint(v2065)));
                                            bool v2098 = ((v2093 < asfloat((2147483647u & asuint(v2068)))) | (v2093 < asfloat((2147483647u & asuint(v2062)))));
                                            precise float v2101 = (0.0f - asfloat(select((0.0f == v2062), 0u, v2077)));
                                            uint v2107 = select(v2098, asuint(v2101), 0u);
                                            float v2108 = asfloat(select(((!v2098 & (0.0f == v2065)) | v2098), 0u, v2079));
                                            precise float v2109 = (0.0f - v2108);
                                            uint v2111 = asuint(select(v2098, v2108, v2109));
                                            v2113 = v2111;
                                            v2114 = v2107;
                                        }
                                        else
                                        {
                                            v2113 = v2079;
                                            v2114 = v2077;
                                        }
                                        uint v2208 = min((v2053 & 134217727u), 606782u);
                                        Texture2DArray<float4> v2210 = ResourceDescriptorHeap[v2208];
                                        float v2149 = (asfloat(0x3fcccccdu) * abs(v1973));
                                        float v2154 = (v2149 * v1987);
                                        uint v2128 = select(((0.0f < v2068) | (0.0f > v2068)), (1065353216u | (2147483648u & asuint(v2068))), 0u);
                                        float v2130 = asfloat(select(v2082, v2113, v2128));
                                        precise float v2131 = (0.0f - v2130);
                                        float v2132 = select(v2082, v2130, v2131);
                                        float v2138 = (v2065 * v2132);
                                        float v2133 = asfloat(select(v2082, v2114, 0u));
                                        float v2135 = (v2133 * v2065);
                                        precise float v2136 = (-(v2133 * v2062));
                                        float v2137 = mad(v2132, v2068, v2136);
                                        float v2143 = rsqrt(max(mad(v2138, v2138, mad(v2135, v2135, (v2137 * v2137))), asfloat(0x00800000u)));
                                        precise float v2144 = (-v2138);
                                        float v2145 = (v2143 * v2144);
                                        float v2153 = (v2149 * v1984);
                                        float v2146 = (v2143 * v2135);
                                        float v2147 = (v2137 * v2143);
                                        precise float v2159 = (-(v2147 * v2062));
                                        float v2168 = mad(v2154, v2145, mad(v2153, mad(v2146, v2065, v2159), v2068));
                                        float v2173 = abs(v2168);
                                        precise float v2155 = (-(v2145 * v2065));
                                        float v2166 = mad(v2154, v2146, mad(v2153, mad(v2147, v2068, v2155), v2062));
                                        float v2171 = abs(v2166);
                                        precise float v2157 = (-(v2146 * v2068));
                                        float v2167 = mad(v2154, v2147, mad(v2153, mad(v2145, v2062, v2157), v2065));
                                        float v2172 = abs(v2167);
                                        bool v2176 = ((v2173 >= v2171) & (v2173 >= v2172));
                                        bool v2177 = (v2172 >= v2171);
                                        precise float v2200 = rcp(abs((select(v2176, v2168, select(v2177, v2167, v2166)) * 2.0f)));
                                        bool v2181 = (v2168 < 0.0f);
                                        precise float v2189 = (-v2166);
                                        bool v2183 = (v2166 < 0.0f);
                                        precise float v2190 = (-v2168);
                                        float v2194 = select(v2176, select(v2181, v2189, v2166), select(v2177, v2166, select(v2183, v2168, v2190)));
                                        precise float v2195 = (-v2167);
                                        bool v2182 = (v2167 < 0.0f);
                                        float v2205 = mad(v2200, select(v2176, v2195, select(v2177, select(v2182, v2190, v2168), v2195)), 0.5f);
                                        float v2187 = select(v2177, select(v2182, 3.0f, 2.0f), select(v2183, 1.0f, 0.0f));
                                        uint v2203 = (uint(select(v2176, select(v2181, 5.0f, 4.0f), v2187)) >> select((((v1970 >> 6u) & 1u) != 0u), 1u, 0u));
                                        float v2202 = mad(((saturate(abs(v1961)) + -1.0f) * 0.5f), sqrt(mad(v2153, v2153, (v2154 * v2154))), v2081);
                                        float v2213 = v2210.SampleCmpLevelZero(samp1, float3(mad(v2200, v2194, 0.5f), v2205, float(v2203)), v2202);
                                        v2321 = v2213;
                                    }
                                    uint v2323 = (v1760 + 96u);
                                    uint v2329 = raw0.Load(min((v2323 + ((packedShifts >> 28u) & 12u)), 2147483584u));
                                    float v2333 = mad((asfloat(0x3b808081u) * (-1.0f + v2321)), float((v2329 >> 24u)), 1.0f);
                                    v2335 = v2333;
                                    v2336 = v2323;
                                }
                                else
                                {
                                    uint v1949 = (v1760 + 96u);
                                    v2335 = 1.0f;
                                    v2336 = v1949;
                                }
                                uint v2340 = ((packedShifts >> 28u) & 12u);
                                uint v2343 = raw0.Load(min((v2336 + v2340), 2147483584u));
                                float v2348 = raw0.Load<float>(min(((v2336 + 4u) + v2340), 2147483584u));
                                float v2353 = (mad((asfloat(0x3b808081u) * (-1.0f + v2335)), float((v2343 >> 24u)), 1.0f) * v1927);
                                bool v2356 = ((0.0f < v2353) | (0.0f > v2353));
                                if (v2356)
                                {
                                    float v2359 = f16tof32(v1811.w);
                                    uint v2360 = (v1805.z >> 30u);
                                    bool v2363 = (1u != v2360);
                                    uint v2365 = ((packedShifts >> 28u) & 12u);
                                    float4 v2368 = raw0.Load<float4>(min(((v1760 + 48u) + v2365), 2147483584u));
                                    float4 v2375 = raw0.Load<float4>(min(((v1760 + 80u) + v2365), 2147483584u));
                                    uint3 v2384 = raw0.Load3(min(((v1760 + 112u) + v2365), 2147483584u));
                                    uint v2390 = raw0.Load(min(((v1760 + 16u) + v2365), 2147483584u));
                                    float v2408;
                                    if (v2363)
                                    {
                                        v2408 = v1792;
                                    }
                                    else
                                    {
                                        float v2393 = sqrt(v1792);
                                        uint v2398 = frameData.Load((2044u + ((packedShifts >> 16u) & 12u)));
                                        float v2405 = mad((v1792 - v2393), saturate(mad(f16tof32((v2398 >> 16u)), v2359, f16tof32(v2398))), v2393);
                                        v2408 = v2405;
                                    }

                                    // Select the light shape and evaluate its angular response.
                                    uint v2414 = asuint(v2368.x);
                                    precise float v2415 = (-(v1839 * v1844));
                                    precise float v2416 = (-(v1837 * v1845));
                                    precise float v2417 = (-(v1838 * v1846));
                                    float v2418 = f16tof32(v1811.w);
                                    float v2419 = mad(v1839, v1821, mad(v1837, v1820, (v1838 * v1819)));
                                    uint v2420 = asuint(v2375.x);
                                    uint v2421 = (v2414 & 16777215u);
                                    uint v2422 = (v1767.w & 16777215u);
                                    float v2426 = mad(v1845, v1838, v2415);
                                    float v2427 = mad(v1846, v1839, v2416);
                                    float v2428 = mad(v1844, v1837, v2417);
                                    uint v2429 = asuint(v2368.w);
                                    bool v2430 = (v2421 != 0u);
                                    bool v2431 = (v2422 != 0u);
                                    float v2432 = f16tof32(v2384.z);
                                    float v2433 = float(((v2390 >> 18u) & 15u));
                                    bool v2434 = (1u == v2360);
                                    float v2435 = f16tof32((v2384.z >> 16u));
                                    float v2436 = f16tof32(v2384.y);
                                    float v2437 = f16tof32((v2384.y >> 16u));
                                    float v2439 = (v2408 * v2433);
                                    float v2440 = f16tof32(v2429);
                                    float v2442 = mad(normalZ, v1936, mad(normalX, v1937, (normalY * v1938)));
                                    float v4196;
                                    float v4197;
                                    float v4198;
                                    float v4199;
                                    float v4200;
                                    float v4201;
                                    float v4202;
                                    float v4203;
                                    float v4204;
                                    float v4205;
                                    float v4206;
                                    float v4207;
                                    float v4208;
                                    float v4209;
                                    float v4210;
                                    float v4211;
                                    float v4212;
                                    float v4213;
                                    float v4214;
                                    float v4215;
                                    float v4216;
                                    float v4217;
                                    float v4218;
                                    float v4219;
                                    if (v2434)
                                    {
                                        float v3972 = float((v1767.x >> 24u));
                                        precise float v3874 = (0.0f - v2419);
                                        float v3976 = mad(asfloat(0xbb808081u), v3972, v3874);
                                        float v3973 = (asfloat(0x3b808081u) * v3972);
                                        uint v3903 = ((packedShifts >> 28u) & 12u);
                                        float4 v3906 = raw0.Load<float4>(min((v1760 + v3903), 2147483584u));
                                        float v3978 = mad(v3973, v1837, v3906.x);
                                        float v3985 = (input.world.x - v3978);
                                        float v3977 = mad(v3973, v1838, v3906.y);
                                        float v3986 = (input.world.y - v3977);
                                        float v3979 = mad(v3973, v1839, v3906.z);
                                        float v3995 = (input.world.z - v3979);
                                        float v3873 = (v2418 * v2418);
                                        float v3984 = (v3979 - input.world.z);
                                        float v3983 = (v3978 - input.world.x);
                                        float v3982 = (v3977 - input.world.y);
                                        float v3989 = mad(v3984, v3984, mad(v3983, v3983, (v3982 * v3982)));
                                        precise float v3991 = rcp((v3989 + v3873));
                                        precise float v3992 = (v3873 * v3991);
                                        float v3994 = select((v3873 == 0.0f), 0.0f, v3992);
                                        float v3930 = (f16tof32(asuint(v3906.w)) * v1933);
                                        precise float v3935 = (-v3930);
                                        float v3937 = saturate(mad(v3935, v3930, 1.0f));
                                        uint v3896 = ((packedShifts >> 22u) & 12u);
                                        float v3900 = raw3.Load<float>((min((v1759 << 3u), (2147483584u - v3896)) + v3896));
                                        float v3963 = ((v3937 * v3937) * (select((v3900 >= v3874), 1.0f, 0.0f) * v2353));
                                        precise float v3881 = (-v1839);
                                        precise float v3917 = (-v1937);
                                        float v3894 = (v1838 * v1938);
                                        precise float v3918 = (-v3894);
                                        uint4 v3915 = raw0.Load4(min(((v1760 + 16u) + v3903), 2147483584u));
                                        float v3926 = f16tof32((v3915.w >> 16u));
                                        float v3928 = saturate(mad(saturate(mad(v3881, v1936, mad(v1837, v3917, v3918))), f16tof32(v3915.w), v3926));
                                        float v3965 = ((v3963 * saturate(mad(v2440, v1933, v2368.z))) * v3928);
                                        float v3931 = (v3928 * v3928);
                                        precise float v3932 = (-v3928);
                                        float v3966 = (v3965 * mad((v3931 * v3931), mad(v3932, v3928, mad(v3932, v3928, 3.0f)), mad(v3928, v3932, v3928)));
                                        uint v3875 = asuint(v2375.w);
                                        precise float v3944 = (-f16tof32((v3875 >> 16u)));
                                        float v3949 = saturate((max(0.0f, (v3874 + v3944)) * f16tof32(v3875)));
                                        float v3886 = f16tof32((v1767.y >> 16u));
                                        precise float v3887 = (-v3886);
                                        float v3953 = mad(((v3949 * v3949) * (f16tof32(v1767.y) + v3887)), mad(v3949, -2.0f, 3.0f), v3886);
                                        precise float v3882 = (-v1821);
                                        float v3883 = mad(v1839, v2419, v3882);
                                        precise float v3879 = (-v1820);
                                        float v3880 = mad(v1837, v2419, v3879);
                                        precise float v3877 = (-v1819);
                                        float v3878 = mad(v1838, v2419, v3877);
                                        float v3955 = saturate((v3953 * sqrt(mad(v3883, v3883, mad(v3880, v3880, (v3878 * v3878))))));
                                        precise float v3958 = (-(v3955 * v3955));
                                        float v3970 = (v3966 * mad(v3958, mad(v3955, -2.0f, 3.0f), 1.0f));
                                        float v3998 = ((v2375.z * v3994) * v3970);
                                        uint v3969 = asuint(sqrt(abs(v2442)));
                                        float v3981 = mad(asfloat(select((0.0f > v2442), (v3969 ^ 2147483648u), v3969)), 0.5f, 0.5f);
                                        float v4001 = sqrt(saturate(mad(asfloat(0x3c257eb5u), rsqrt(v3994), asfloat(0xbc257eb5u))));
                                        float4 v4002 = v1080.SampleLevel(linearSampler, float2(v3981, v4001), 0.0f);
                                        float v4049;
                                        float v4050;
                                        float v4051;
                                        if (v663)
                                        {
                                            float v4010 = mad(asfloat(0x3f8ccccdu), mad(v1839, v528, mad(v1837, v524, (v1838 * v520))), asfloat(0x3e4ccccdu));
                                            precise float v4013 = (-(asfloat(0x3a83126fu) + saturate(v4010)));
                                            float v4014 = mad(v1838, v4013, v520);
                                            float v4015 = mad(v1837, v4013, v524);
                                            float v4016 = mad(v1839, v4013, v528);
                                            precise float v4020 = rcp(mad(v1839, v4016, mad(v1837, v4015, (v1838 * v4014))));
                                            precise float v4021 = (v3976 * v4020);
                                            float v4023 = select((v3976 == 0.0f), 0.0f, v4021);
                                            float v4024 = mad(v4014, v4023, v3986);
                                            float v4025 = mad(v4015, v4023, v3985);
                                            float v4026 = mad(v4016, v4023, v3995);
                                            precise float v4031 = (rsqrt(mad(v4026, v4026, mad(v4025, v4025, (v4024 * v4024)))) * v2418);
                                            float v4032 = saturate(v4031);
                                            float v4033 = mad(v4024, v4032, v3982);
                                            float v4034 = mad(v4025, v4032, v3983);
                                            float v4035 = mad(v4026, v4032, v3984);
                                            float v4038 = mad(v4035, v4035, mad(v4034, v4034, (v4033 * v4033)));
                                            bool v4039 = (asfloat(0x38d1b717u) < v4038);
                                            float v4041 = rsqrt(max(v4038, asfloat(0x00800000u)));
                                            float v4043 = select(v4039, (v4041 * v4034), v1937);
                                            float v4045 = select(v4039, (v4041 * v4033), v1938);
                                            float v4047 = select(v4039, (v4041 * v4035), v1936);
                                            v4049 = v4047;
                                            v4050 = v4043;
                                            v4051 = v4045;
                                        }
                                        else
                                        {
                                            v4049 = v1936;
                                            v4050 = v1937;
                                            v4051 = v1938;
                                        }
                                        float v4058 = mad(v1839, v3984, mad(v1837, v3983, (v1838 * v3982)));
                                        precise float v4060 = (-(asfloat(0x3a83126fu) + saturate(mad(v611, v1839, mad(v1837, v605, (v1838 * v608))))));
                                        float v4061 = mad(v1838, v4060, v608);
                                        float v4062 = mad(v1837, v4060, v605);
                                        float v4063 = mad(v1839, v4060, v611);
                                        precise float v4067 = rcp(mad(v1839, v4063, mad(v1837, v4062, (v1838 * v4061))));
                                        precise float v4068 = (v4058 * v4067);
                                        float v4070 = select((v4058 == 0.0f), 0.0f, v4068);
                                        float v4071 = mad(v4061, v4070, v3986);
                                        float v4072 = mad(v4063, v4070, v3995);
                                        float v4073 = mad(v4062, v4070, v3985);
                                        precise float v4078 = (rsqrt(mad(v4072, v4072, mad(v4073, v4073, (v4071 * v4071)))) * v2418);
                                        float v4079 = saturate(v4078);
                                        float v4080 = mad(v4079, v4071, v3982);
                                        float v4081 = mad(v4079, v4073, v3983);
                                        float v4082 = mad(v4079, v4072, v3984);
                                        float v4087 = rsqrt((asfloat(0x358637bdu) + mad(v4082, v4082, mad(v4081, v4081, (v4080 * v4080)))));
                                        precise float v4088 = (v4081 * v4087);
                                        float v4090 = select((v4081 == 0.0f), 0.0f, v4088);
                                        precise float v4091 = (v4082 * v4087);
                                        float v4093 = select((v4082 == 0.0f), 0.0f, v4091);
                                        precise float v4094 = (v4087 * v4087);
                                        precise float v4095 = (v4080 * v4087);
                                        float v4097 = select((v4080 == 0.0f), 0.0f, v4095);
                                        float v4098 = (v4094 * v3970);
                                        float v4139;
                                        float v4140;
                                        float v4141;
                                        if (v2430)
                                        {
                                            float v4114 = f16tof32(v1811.z);
                                            float v4115 = (mad(v1845, v1936, mad(v1846, v1937, (v1844 * v1938))) * v4114);
                                            float v4116 = (v4114 * mad(v2428, v1936, mad(v2426, v1937, (v2427 * v1938))));
                                            precise float v4119 = rcp((f16tof32((v1811.z >> 16u)) * mad(v1839, v1936, mad(v1837, v1937, v3894))));
                                            precise float v4120 = (v4115 * v4119);
                                            precise float v4123 = (v4116 * v4119);
                                            float v4127 = mad(mad(f16tof32((v2384.x >> 16u)), -0.5f, -0.0f), select((v4115 == 0.0f), 0.0f, v4120), 0.5f);
                                            float v4128 = mad((f16tof32(v2384.x) * 0.5f), select((v4116 == 0.0f), 0.0f, v4123), 0.5f);
                                            uint v4129 = min(v2421, 606782u);
                                            Texture2D<float4> v4131 = ResourceDescriptorHeap[v4129];
                                            float4 v4134 = v4131.SampleLevel(samp2, float2(v4128, v4127), 0.0f);
                                            v4139 = v4134.x;
                                            v4140 = v4134.y;
                                            v4141 = v4134.z;
                                        }
                                        else
                                        {
                                            v4139 = 1.0f;
                                            v4140 = 1.0f;
                                            v4141 = 1.0f;
                                        }
                                        float v4143 = rsqrt(max(v3989, asfloat(0x00800000u)));
                                        float v4144 = (v3983 * v4143);
                                        float v4145 = (v3982 * v4143);
                                        float v4146 = (v3984 * v4143);
                                        float v4147 = (v3998 * v4002.x);
                                        float v4148 = (v3998 * v4002.y);
                                        if (v2431)
                                        {
                                            precise float v4155 = (-v3983);
                                            precise float v4156 = (-(v2427 * v3982));
                                            precise float v4158 = (-(v1844 * v3982));
                                            precise float v4162 = (-v3984);
                                            precise float v4166 = rcp((1.0f + v3976));
                                            float v4176 = mad((mad(v4162, v2428, mad(v4155, v2426, v4156)) * f16tof32(v2384.y)), v4166, v2432);
                                            precise float v4177 = (-(mad(v4162, v1845, mad(v4155, v1846, v4158)) * v2437));
                                            float v4178 = mad(v4166, v4177, v2435);
                                            float v4179 = mad(mad(v2428, v4072, mad(v2426, v4073, (v2427 * v4071))), v2436, v2432);
                                            precise float v4180 = (-mad(v1845, v4072, mad(v1846, v4073, (v1844 * v4071))));
                                            uint v4182 = min(v2422, 606782u);
                                            Texture2D<float4> v4184 = ResourceDescriptorHeap[v4182];
                                            float4 v4187 = v4184.SampleLevel(samp3, float2(v4176, v4178), (saturate((f16tof32(v2420) * v3976)) * v2433));
                                            float4 v4191 = v4184.SampleLevel(samp3, float2(v4179, mad(v4180, v2437, v2435)), v2439);
                                            v4196 = v1933;
                                            v4197 = v4144;
                                            v4198 = v4146;
                                            v4199 = v4145;
                                            v4200 = v3998;
                                            v4201 = v4147;
                                            v4202 = v4148;
                                            v4203 = v4049;
                                            v4204 = v4050;
                                            v4205 = v4098;
                                            v4206 = v4051;
                                            v4207 = v4090;
                                            v4208 = v4093;
                                            v4209 = v4097;
                                            v4210 = v4087;
                                            v4211 = v4139;
                                            v4212 = v4140;
                                            v4213 = v4141;
                                            v4214 = v4191.x;
                                            v4215 = v4191.y;
                                            v4216 = v4191.z;
                                            v4217 = v4187.x;
                                            v4218 = v4187.y;
                                            v4219 = v4187.z;
                                        }
                                        else
                                        {
                                            v4196 = v1933;
                                            v4197 = v4144;
                                            v4198 = v4146;
                                            v4199 = v4145;
                                            v4200 = v3998;
                                            v4201 = v4147;
                                            v4202 = v4148;
                                            v4203 = v4049;
                                            v4204 = v4050;
                                            v4205 = v4098;
                                            v4206 = v4051;
                                            v4207 = v4090;
                                            v4208 = v4093;
                                            v4209 = v4097;
                                            v4210 = v4087;
                                            v4211 = v4139;
                                            v4212 = v4140;
                                            v4213 = v4141;
                                            v4214 = 1.0f;
                                            v4215 = 1.0f;
                                            v4216 = 1.0f;
                                            v4217 = 1.0f;
                                            v4218 = 1.0f;
                                            v4219 = 1.0f;
                                        }
                                    }
                                    else
                                    {
                                        bool v2444 = (0u != v2360);
                                        float v3852;
                                        float v3853;
                                        float v3854;
                                        float v3855;
                                        float v3856;
                                        float v3857;
                                        float v3858;
                                        float v3859;
                                        float v3860;
                                        float v3861;
                                        float v3862;
                                        float v3863;
                                        float v3864;
                                        float v3865;
                                        float v3866;
                                        float v3867;
                                        float v3868;
                                        float v3869;
                                        float v3870;
                                        float v3871;
                                        if (v2444)
                                        {
                                            float v2800 = f16tof32((v1811.w >> 16u));
                                            bool v2801 = (2u != v2360);
                                            if (v2801)
                                            {
                                                bool v3293 = (-0.0f > v2419);
                                                float v3831;
                                                float v3832;
                                                float v3833;
                                                float v3834;
                                                float v3835;
                                                float v3836;
                                                float v3837;
                                                float v3838;
                                                float v3839;
                                                float v3840;
                                                float v3841;
                                                float v3842;
                                                float v3843;
                                                float v3844;
                                                float v3845;
                                                float v3846;
                                                float v3847;
                                                float v3848;
                                                float v3849;
                                                float v3850;
                                                if (v3293)
                                                {
                                                    uint v3429 = ((packedShifts >> 28u) & 12u);
                                                    float4 v3432 = raw0.Load<float4>(min((v1760 + v3429), 2147483584u));
                                                    precise float v3314 = (-v1821);
                                                    precise float v3304 = (-v1820);
                                                    precise float v3305 = (-(v1844 * v1819));
                                                    float v3315 = mad(v3314, v1845, mad(v3304, v1846, v3305));
                                                    bool v3322 = (0.0f <= v3315);
                                                    uint v3296 = asuint(v2359);
                                                    precise float v3338 = (-asfloat(select(v3322, v3296, (v3296 ^ 2147483648u))));
                                                    precise float v3307 = (-(v2427 * v1819));
                                                    float v3316 = mad(v3314, v2428, mad(v3304, v2426, v3307));
                                                    precise float v3324 = (-v3316);
                                                    float v3341 = mad(v3338, v1845, mad(v3324, v2428, v3314));
                                                    float v3340 = mad(v3338, v1846, mad(v3324, v2426, v3304));
                                                    precise float v3325 = (-v1819);
                                                    float v3339 = mad(v3338, v1844, mad(v3324, v2427, v3325));
                                                    float v3364 = rsqrt(max(mad(v3341, v3341, mad(v3340, v3340, (v3339 * v3339))), asfloat(0x00800000u)));
                                                    uint v3396 = asuint(mad(v1845, (v3364 * v3341), mad(v1846, (v3364 * v3340), (v1844 * (v3364 * v3339)))));
                                                    uint4 v3441 = raw0.Load4(min(((v1760 + 16u) + v3429), 2147483584u));
                                                    float v3502 = f16tof32((v3441.w >> 16u));
                                                    float v3504 = saturate(mad(asfloat(select(v3322, (v3396 ^ 2147483648u), v3396)), f16tof32(v3441.w), v3502));
                                                    bool v3323 = (0.0f <= v3316);
                                                    uint v3297 = asuint(v2800);
                                                    precise float v3344 = (-asfloat(select(v3323, v3297, (v3297 ^ 2147483648u))));
                                                    precise float v3331 = (-v3315);
                                                    float v3347 = mad(v3344, v2428, mad(v3331, v1845, v3314));
                                                    float v3350 = mad(v3344, v2426, mad(v3331, v1846, v3304));
                                                    float v3345 = mad(v3344, v2427, mad(v3331, v1844, v3325));
                                                    float v3372 = rsqrt(max(mad(v3347, v3347, mad(v3350, v3350, (v3345 * v3345))), asfloat(0x00800000u)));
                                                    uint v3414 = asuint(mad(v2428, (v3372 * v3347), mad(v2426, (v3372 * v3350), (v2427 * (v3372 * v3345)))));
                                                    float v3512 = f16tof32((v1811.z >> 16u));
                                                    float v3514 = saturate(mad(asfloat(select(v3323, (v3414 ^ 2147483648u), v3414)), f16tof32(v1811.z), v3512));
                                                    float v3549 = (((saturate(mad(v2440, v1933, v2368.z)) * v2353) * mad(-2.0f, v3504, 3.0f)) * mad(v3514, -2.0f, 3.0f));
                                                    float v3482 = (f16tof32(asuint(v3432.w)) * v1933);
                                                    precise float v3495 = (-v3482);
                                                    float v3523 = ((saturate(mad(v3495, v3482, 1.0f)) * v3504) * v3514);
                                                    float v3616 = (v3549 * (v3523 * v3523));
                                                    precise float v3320 = (-(v2428 * v2800));
                                                    float v3321 = mad(v1845, v2359, v3320);
                                                    float v3361 = (v3321 + v1821);
                                                    precise float v3310 = (-(v2426 * v2800));
                                                    float v3311 = mad(v1846, v2359, v3310);
                                                    float v3336 = (v3311 + v1820);
                                                    precise float v3317 = (-(v2427 * v2800));
                                                    float v3318 = mad(v1844, v2359, v3317);
                                                    float v3353 = (v3318 + v1819);
                                                    float v3388 = rsqrt(max(mad(v3361, v3361, mad(v3336, v3336, (v3353 * v3353))), asfloat(0x00800000u)));
                                                    float v3407 = (v3388 * v3353);
                                                    precise float v3378 = (-v2428);
                                                    precise float v3366 = (-v1845);
                                                    float v3379 = mad(v3378, v2800, mad(v2359, v3366, v1821));
                                                    precise float v3369 = (-v2426);
                                                    precise float v3348 = (-v1846);
                                                    float v3370 = mad(v3369, v2800, mad(v2359, v3348, v1820));
                                                    precise float v3355 = (-v2427);
                                                    precise float v3312 = (-v1844);
                                                    float v3356 = mad(v3355, v2800, mad(v2359, v3312, v1819));
                                                    float v3398 = rsqrt(max(mad(v3379, v3379, mad(v3370, v3370, (v3356 * v3356))), asfloat(0x00800000u)));
                                                    float v3409 = (v3398 * v3370);
                                                    float v3408 = (v3388 * v3336);
                                                    float v3412 = (v3398 * v3356);
                                                    precise float v3455 = (-(v3408 * v3412));
                                                    float v3456 = mad(v3407, v3409, v3455);
                                                    float v3401 = (v3388 * v3361);
                                                    float v3411 = (v3398 * v3379);
                                                    precise float v3445 = (-(v3407 * v3411));
                                                    float v3446 = mad(v3401, v3412, v3445);
                                                    precise float v3424 = (-(v3401 * v3409));
                                                    float v3425 = mad(v3408, v3411, v3424);
                                                    float v3470 = rsqrt(max(mad(v3456, v3456, mad(v3446, v3446, (v3425 * v3425))), asfloat(0x00800000u)));
                                                    float v3520 = (v3470 * v3456);
                                                    float v3381 = mad(v2428, v2800, mad(v1845, v2359, v1821));
                                                    float v3374 = mad(v2426, v2800, mad(v1846, v2359, v1820));
                                                    float v3360 = mad(v2427, v2800, mad(v1844, v2359, v1819));
                                                    float v3404 = rsqrt(max(mad(v3381, v3381, mad(v3374, v3374, (v3360 * v3360))), asfloat(0x00800000u)));
                                                    float v3418 = (v3404 * v3360);
                                                    float v3419 = (v3404 * v3374);
                                                    float v3609 = mad(normalZ, v3401, mad(normalX, v3408, (normalY * v3407)));
                                                    precise float v3459 = (-(v3419 * v3407));
                                                    float v3460 = mad(v3418, v3408, v3459);
                                                    float v3415 = (v3404 * v3381);
                                                    precise float v3448 = (-(v3418 * v3401));
                                                    float v3449 = mad(v3415, v3407, v3448);
                                                    precise float v3443 = (-(v3415 * v3408));
                                                    float v3444 = mad(v3419, v3401, v3443);
                                                    float v3478 = rsqrt(max(mad(v3460, v3460, mad(v3449, v3449, (v3444 * v3444))), asfloat(0x00800000u)));
                                                    float v3521 = (v3478 * v3460);
                                                    float v3516 = (v3470 * v3446);
                                                    float v3517 = (v3478 * v3449);
                                                    float v3505 = (v3470 * v3425);
                                                    float v3506 = (v3478 * v3444);
                                                    float v3529 = mad(v3520, v3521, mad(v3516, v3517, (v3505 * v3506)));
                                                    float v3593 = edgeAngle(v3529);
                                                    float v3406 = (v1821 - v3321);
                                                    float v3402 = (v1820 - v3311);
                                                    float v3389 = (v1819 - v3318);
                                                    float v3422 = rsqrt(max(mad(v3406, v3406, mad(v3402, v3402, (v3389 * v3389))), asfloat(0x00800000u)));
                                                    float v3453 = (v3422 * v3389);
                                                    float v3454 = (v3422 * v3402);
                                                    float v3608 = mad(normalZ, v3415, mad(normalX, v3419, (normalY * v3418)));
                                                    precise float v3484 = (-(v3454 * v3418));
                                                    float v3485 = mad(v3453, v3419, v3484);
                                                    float v3452 = (v3422 * v3406);
                                                    precise float v3472 = (-(v3453 * v3415));
                                                    float v3473 = mad(v3452, v3418, v3472);
                                                    precise float v3465 = (-(v3452 * v3419));
                                                    float v3466 = mad(v3454, v3415, v3465);
                                                    float v3508 = rsqrt(max(mad(v3485, v3485, mad(v3473, v3473, (v3466 * v3466))), asfloat(0x00800000u)));
                                                    float v3533 = (v3508 * v3485);
                                                    float v3530 = (v3508 * v3473);
                                                    float v3528 = (v3508 * v3466);
                                                    float v3543 = mad(v3521, v3533, mad(v3517, v3530, (v3506 * v3528)));
                                                    float v3605 = edgeAngle(v3543);
                                                    float v3615 = mad(normalZ, v3452, mad(normalX, v3454, (normalY * v3453)));
                                                    float v3604 = mad(normalZ, v3411, mad(normalX, v3409, (normalY * v3412)));
                                                    precise float v3492 = (-(v3453 * v3409));
                                                    float v3493 = mad(v3454, v3412, v3492);
                                                    precise float v3487 = (-(v3452 * v3412));
                                                    float v3488 = mad(v3453, v3411, v3487);
                                                    precise float v3475 = (-(v3454 * v3411));
                                                    float v3476 = mad(v3452, v3409, v3475);
                                                    float v3527 = rsqrt(max(mad(v3493, v3493, mad(v3488, v3488, (v3476 * v3476))), asfloat(0x00800000u)));
                                                    float v3541 = (v3527 * v3493);
                                                    float v3539 = (v3527 * v3488);
                                                    float v3537 = (v3527 * v3476);
                                                    float v3553 = mad(v3533, v3541, mad(v3530, v3539, (v3528 * v3537)));
                                                    float v3612 = edgeAngle(v3553);
                                                    float v3560 = mad(v3541, v3520, mad(v3539, v3516, (v3537 * v3505)));
                                                    float v3618 = edgeAngle(v3560);
                                                    float v3639 = ((v2375.z * v3616) * max(0.0f, ((((asfloat(0xc0c90fdbu) + v3593) + v3605) + v3612) + v3618)));
                                                    float v3641 = mad(4.0f, saturate(v2442), (((saturate(v3609) + saturate(v3604)) + saturate(v3608)) + saturate(v3615)));
                                                    float v3645 = ((asfloat(0x3d22f983u) * v3639) * v3641);
                                                    float v3644 = (asfloat(0x3da2f983u) * v3639);
                                                    precise float v3623 = (-v3609);
                                                    precise float v3621 = (-v3604);
                                                    precise float v3630 = (-v3608);
                                                    precise float v3637 = (-v3615);
                                                    float v3632 = (input.world.y - v3432.y);
                                                    float v3633 = (input.world.z - v3432.z);
                                                    float v3640 = (input.world.x - v3432.x);
                                                    float v3646 = (v3644 * (((saturate(v3623) + saturate(v3621)) + saturate(v3630)) + saturate(v3637)));
                                                    float v3700;
                                                    float v3701;
                                                    float v3702;
                                                    if (v663)
                                                    {
                                                        float v3652 = mad(asfloat(0x3f8ccccdu), mad(v1839, v528, mad(v1837, v524, (v1838 * v520))), asfloat(0x3e4ccccdu));
                                                        precise float v3655 = (-(asfloat(0x3a83126fu) + saturate(v3652)));
                                                        float v3656 = mad(v1838, v3655, v520);
                                                        float v3657 = mad(v1837, v3655, v524);
                                                        float v3658 = mad(v1839, v3655, v528);
                                                        precise float v3662 = rcp(mad(v1839, v3658, mad(v1837, v3657, (v1838 * v3656))));
                                                        precise float v3663 = (v2419 * v3662);
                                                        float v3665 = select((v2419 == 0.0f), 0.0f, v3663);
                                                        float v3666 = mad(v3656, v3665, v3632);
                                                        float v3667 = mad(v3657, v3665, v3640);
                                                        float v3668 = mad(v3658, v3665, v3633);
                                                        float v3673 = mad(v1845, v3668, mad(v1846, v3667, (v1844 * v3666)));
                                                        float v3674 = mad(v2428, v3668, mad(v2426, v3667, (v2427 * v3666)));
                                                        precise float v3675 = (-v2359);
                                                        float v3679 = max(min(v3673, v3675), min(max(v3673, v3675), v2359));
                                                        precise float v3680 = (-v2800);
                                                        float v3684 = max(min(v3674, v3680), min(max(v3674, v3680), v2800));
                                                        float v3688 = mad(v2427, v3684, mad(v3679, v1844, v1819));
                                                        float v3689 = mad(v2426, v3684, mad(v3679, v1846, v1820));
                                                        float v3690 = mad(v2428, v3684, mad(v3679, v1845, v1821));
                                                        float v3695 = rsqrt(max(mad(v3690, v3690, mad(v3689, v3689, (v3688 * v3688))), asfloat(0x00800000u)));
                                                        float v3696 = (v3689 * v3695);
                                                        float v3697 = (v3688 * v3695);
                                                        float v3698 = (v3690 * v3695);
                                                        v3700 = v3698;
                                                        v3701 = v3696;
                                                        v3702 = v3697;
                                                    }
                                                    else
                                                    {
                                                        v3700 = v1936;
                                                        v3701 = v1937;
                                                        v3702 = v1938;
                                                    }
                                                    precise float v3708 = (-(asfloat(0x3a83126fu) + saturate(mad(v611, v1839, mad(v1837, v605, (v1838 * v608))))));
                                                    float v3709 = mad(v1838, v3708, v608);
                                                    float v3710 = mad(v1837, v3708, v605);
                                                    float v3711 = mad(v1839, v3708, v611);
                                                    precise float v3715 = rcp(mad(v1839, v3711, mad(v1837, v3710, (v1838 * v3709))));
                                                    precise float v3716 = (v2419 * v3715);
                                                    float v3718 = select((v2419 == 0.0f), 0.0f, v3716);
                                                    float v3719 = mad(v3709, v3718, v3632);
                                                    float v3720 = mad(v3710, v3718, v3640);
                                                    float v3721 = mad(v3711, v3718, v3633);
                                                    float v3726 = mad(v1845, v3721, mad(v1846, v3720, (v1844 * v3719)));
                                                    float v3727 = mad(v2428, v3721, mad(v2426, v3720, (v2427 * v3719)));
                                                    precise float v3728 = (-v2359);
                                                    float v3732 = max(min(v3726, v3728), min(max(v3726, v3728), v2359));
                                                    precise float v3733 = (-v2800);
                                                    float v3737 = max(min(v3727, v3733), min(max(v3727, v3733), v2800));
                                                    float v3741 = mad(v2427, v3737, mad(v1844, v3732, v1819));
                                                    float v3742 = mad(v2426, v3737, mad(v1846, v3732, v1820));
                                                    float v3743 = mad(v2428, v3737, mad(v1845, v3732, v1821));
                                                    float v3748 = rsqrt((asfloat(0x358637bdu) + mad(v3743, v3743, mad(v3742, v3742, (v3741 * v3741)))));
                                                    precise float v3749 = (v3741 * v3748);
                                                    float v3751 = select((v3741 == 0.0f), 0.0f, v3749);
                                                    precise float v3752 = (v3742 * v3748);
                                                    float v3754 = select((v3742 == 0.0f), 0.0f, v3752);
                                                    precise float v3755 = (v3743 * v3748);
                                                    float v3757 = select((v3743 == 0.0f), 0.0f, v3755);
                                                    precise float v3758 = (v3748 * v3748);
                                                    precise float v3762 = (-v3757);
                                                    precise float v3763 = (-mad(v1837, v3754, (v1838 * v3751)));
                                                    float v3766 = ((v3758 * v3616) * saturate(mad(v1839, v3762, v3763)));
                                                    float v3793;
                                                    float v3794;
                                                    float v3795;
                                                    if (v2430)
                                                    {
                                                        precise float v3775 = rcp((1.0f - v2419));
                                                        precise float v3776 = (v3775 * 0.5f);
                                                        float v3782 = mad(((v3316 * f16tof32((v2420 >> 16u))) * f16tof32(v2384.x)), v3776, 0.5f);
                                                        precise float v3783 = (-((v3315 * f16tof32(v2420)) * f16tof32((v2384.x >> 16u))));
                                                        uint v3785 = min(v2421, 606782u);
                                                        Texture2D<float4> v3787 = ResourceDescriptorHeap[v3785];
                                                        float4 v3788 = v3787.SampleLevel(linearSampler, float2(v3782, mad(v3783, v3776, 0.5f)), 0.0f);
                                                        v3793 = v3788.x;
                                                        v3794 = v3788.y;
                                                        v3795 = v3788.z;
                                                    }
                                                    else
                                                    {
                                                        v3793 = 1.0f;
                                                        v3794 = 1.0f;
                                                        v3795 = 1.0f;
                                                    }
                                                    if (v2431)
                                                    {
                                                        precise float v3803 = rcp((1.0f - v2419));
                                                        precise float v3804 = (-v3726);
                                                        precise float v3807 = (-(v3315 * v2437));
                                                        float v3808 = mad(v3803, v3807, v2435);
                                                        float v3816 = (saturate(((-0.5f * v2419) * (f16tof32((v2420 >> 16u)) + f16tof32(v2420)))) * v2433);
                                                        uint v3817 = min(v2422, 606782u);
                                                        Texture2D<float4> v3819 = ResourceDescriptorHeap[v3817];
                                                        float4 v3822 = v3819.SampleLevel(samp3, float2(mad((v3316 * f16tof32(v2384.y)), v3803, v2432), v3808), v3816);
                                                        float4 v3826 = v3819.SampleLevel(samp3, float2(mad(v3727, v2436, v2432), mad(v2437, v3804, v2435)), v2439);
                                                        v3831 = v3639;
                                                        v3832 = v3645;
                                                        v3833 = v3646;
                                                        v3834 = v3700;
                                                        v3835 = v3701;
                                                        v3836 = v3766;
                                                        v3837 = v3702;
                                                        v3838 = v3754;
                                                        v3839 = v3757;
                                                        v3840 = v3751;
                                                        v3841 = v3748;
                                                        v3842 = v3793;
                                                        v3843 = v3794;
                                                        v3844 = v3795;
                                                        v3845 = v3826.x;
                                                        v3846 = v3826.y;
                                                        v3847 = v3826.z;
                                                        v3848 = v3822.x;
                                                        v3849 = v3822.y;
                                                        v3850 = v3822.z;
                                                    }
                                                    else
                                                    {
                                                        v3831 = v3639;
                                                        v3832 = v3645;
                                                        v3833 = v3646;
                                                        v3834 = v3700;
                                                        v3835 = v3701;
                                                        v3836 = v3766;
                                                        v3837 = v3702;
                                                        v3838 = v3754;
                                                        v3839 = v3757;
                                                        v3840 = v3751;
                                                        v3841 = v3748;
                                                        v3842 = v3793;
                                                        v3843 = v3794;
                                                        v3844 = v3795;
                                                        v3845 = 1.0f;
                                                        v3846 = 1.0f;
                                                        v3847 = 1.0f;
                                                        v3848 = 1.0f;
                                                        v3849 = 1.0f;
                                                        v3850 = 1.0f;
                                                    }
                                                }
                                                else
                                                {
                                                    v3831 = 0.0f;
                                                    v3832 = 0.0f;
                                                    v3833 = 0.0f;
                                                    v3834 = v1936;
                                                    v3835 = v1937;
                                                    v3836 = 0.0f;
                                                    v3837 = v1938;
                                                    v3838 = v1937;
                                                    v3839 = v1936;
                                                    v3840 = v1938;
                                                    v3841 = 1.0f;
                                                    v3842 = 1.0f;
                                                    v3843 = 1.0f;
                                                    v3844 = 1.0f;
                                                    v3845 = 1.0f;
                                                    v3846 = 1.0f;
                                                    v3847 = 1.0f;
                                                    v3848 = 1.0f;
                                                    v3849 = 1.0f;
                                                    v3850 = 1.0f;
                                                }
                                                v3852 = v3831;
                                                v3853 = v3832;
                                                v3854 = v3833;
                                                v3855 = v3834;
                                                v3856 = v3835;
                                                v3857 = v3836;
                                                v3858 = v3837;
                                                v3859 = v3838;
                                                v3860 = v3839;
                                                v3861 = v3840;
                                                v3862 = v3841;
                                                v3863 = v3842;
                                                v3864 = v3843;
                                                v3865 = v3844;
                                                v3866 = v3845;
                                                v3867 = v3846;
                                                v3868 = v3847;
                                                v3869 = v3848;
                                                v3870 = v3849;
                                                v3871 = v3850;
                                                v4196 = v1933;
                                                v4197 = v1937;
                                                v4198 = v1936;
                                                v4199 = v1938;
                                                v4200 = v3852;
                                                v4201 = v3853;
                                                v4202 = v3854;
                                                v4203 = v3855;
                                                v4204 = v3856;
                                                v4205 = v3857;
                                                v4206 = v3858;
                                                v4207 = v3859;
                                                v4208 = v3860;
                                                v4209 = v3861;
                                                v4210 = v3862;
                                                v4211 = v3863;
                                                v4212 = v3864;
                                                v4213 = v3865;
                                                v4214 = v3866;
                                                v4215 = v3867;
                                                v4216 = v3868;
                                                v4217 = v3869;
                                                v4218 = v3870;
                                                v4219 = v3871;
                                            }
                                            else
                                            {
                                                float v2803 = (v2418 * v2418);
                                                float4 v2808 = raw0.Load<float4>(min((v1760 + ((packedShifts >> 28u) & 12u)), 2147483584u));
                                                float v2815 = (v2800 * v1838);
                                                float v2816 = (v2800 * v1837);
                                                float v2817 = (v2800 * v1839);
                                                float v2819 = (v2800 * v2800);
                                                precise float v2822 = (-(0.5f * v2800));
                                                float v2823 = mad(v1838, v2822, v2808.y);
                                                float v2824 = mad(v1837, v2822, v2808.x);
                                                float v2825 = mad(v1839, v2822, v2808.z);
                                                precise float v2826 = rcp(mad(v2817, v2817, mad(v2816, v2816, (v2815 * v2815))));
                                                float v2831 = mad((input.world.x - v2824), v2816, ((input.world.y - v2823) * v2815));
                                                float v2832 = mad((input.world.z - v2825), v2817, v2831);
                                                precise float v2833 = (v2832 * v2826);
                                                float v2836 = saturate(select((v2832 == 0.0f), 0.0f, v2833));
                                                float v2837 = mad(v2836, v2815, v2823);
                                                float v2838 = mad(v2836, v2816, v2824);
                                                float v2839 = mad(v2836, v2817, v2825);
                                                float v2840 = (v2837 - input.world.y);
                                                float v2841 = (v2838 - input.world.x);
                                                float v2842 = (v2839 - input.world.z);
                                                float v2845 = mad(v2842, v2842, mad(v2841, v2841, (v2840 * v2840)));
                                                float v2847 = rsqrt(max(v2845, asfloat(0x00800000u)));
                                                precise float v2848 = rcp(v2845);
                                                float v2849 = (v2840 * v2847);
                                                float v2850 = (v2841 * v2847);
                                                float v2851 = (v2842 * v2847);
                                                precise float v2853 = (v2803 * v2848);
                                                float v2855 = select((v2803 == 0.0f), 0.0f, v2853);
                                                float v2858 = mad(normalZ, v2851, mad(normalX, v2850, (normalY * v2849)));
                                                uint v2861 = asuint(sqrt(abs(v2858)));
                                                float v2865 = sqrt(saturate(mad(asfloat(0x3c257eb5u), rsqrt(v2855), asfloat(0xbc257eb5u))));
                                                float v2869 = mad(asfloat(select((0.0f > v2858), (v2861 ^ 2147483648u), v2861)), 0.5f, 0.5f);
                                                float4 v2870 = v1080.SampleLevel(linearSampler, float2(v2869, v2865), 0.0f);
                                                float v2874 = (v2845 * f16tof32(asuint(v2808.w)));
                                                precise float v2875 = (-v2874);
                                                float v2877 = saturate(mad(v2875, v2874, 1.0f));
                                                float v2879 = (v2823 - input.world.y);
                                                float v2884 = (v2824 - input.world.x);
                                                float v2885 = (((v2877 * v2877) * v2353) * saturate(mad(v2845, v2440, v2368.z)));
                                                float v2887 = (v2825 - input.world.z);
                                                float v2889 = ((v2375.z * v2855) * v2885);
                                                float v2890 = mad(v2887, v2817, mad(v2884, v2816, (v2879 * v2815)));
                                                float v2941;
                                                float v2942;
                                                float v2943;
                                                if (v663)
                                                {
                                                    precise float v2893 = (-v524);
                                                    precise float v2894 = (-v520);
                                                    precise float v2899 = (-v528);
                                                    float v2900 = mad(v2817, v2899, mad(v2816, v2893, (v2815 * v2894)));
                                                    precise float v2902 = (-v2900);
                                                    precise float v2904 = (-v2890);
                                                    float v2905 = mad(v2900, mad(v2887, v2899, mad(v2884, v2893, (v2879 * v2894))), v2904);
                                                    precise float v2906 = rcp(mad(v2900, v2902, v2819));
                                                    precise float v2907 = (v2905 * v2906);
                                                    float v2910 = saturate(select((v2905 == 0.0f), 0.0f, v2907));
                                                    float v2911 = mad(v2910, v2815, v2879);
                                                    float v2912 = mad(v2910, v2816, v2884);
                                                    float v2913 = mad(v2910, v2817, v2887);
                                                    float v2916 = mad(v2899, v2913, mad(v2893, v2912, (v2894 * v2911)));
                                                    precise float v2917 = (-v2911);
                                                    float v2918 = mad(v2916, v2894, v2917);
                                                    precise float v2919 = (-v2912);
                                                    float v2920 = mad(v2916, v2893, v2919);
                                                    precise float v2921 = (-v2913);
                                                    float v2922 = mad(v2916, v2899, v2921);
                                                    precise float v2927 = (v2418 * rsqrt(mad(v2922, v2922, mad(v2920, v2920, (v2918 * v2918)))));
                                                    float v2928 = saturate(v2927);
                                                    float v2929 = mad(v2928, v2918, v2911);
                                                    float v2930 = mad(v2928, v2920, v2912);
                                                    float v2931 = mad(v2928, v2922, v2913);
                                                    float v2936 = rsqrt(max(mad(v2931, v2931, mad(v2930, v2930, (v2929 * v2929))), asfloat(0x00800000u)));
                                                    float v2937 = (v2930 * v2936);
                                                    float v2938 = (v2929 * v2936);
                                                    float v2939 = (v2931 * v2936);
                                                    v2941 = v2937;
                                                    v2942 = v2938;
                                                    v2943 = v2939;
                                                }
                                                else
                                                {
                                                    v2941 = v1937;
                                                    v2942 = v1938;
                                                    v2943 = v1936;
                                                }
                                                float3 v2951 = raw0.Load<float3>(min((v1760 + ((packedShifts >> 28u) & 12u)), 2147483584u));
                                                float v2957 = (asfloat(0x3b808081u) * float((v2414 >> 24u)));
                                                float v2960 = mad(v2957, (v2951.x - v2838), (v2838 - input.world.x));
                                                float v2962 = mad(v2957, (v2951.z - v2839), (v2839 - input.world.z));
                                                float v2963 = mad(v2957, (v2951.y - v2837), (v2837 - input.world.y));
                                                float v2972 = (v1790 * v1790);
                                                float v2973 = mad(v2428, v2962, mad(v2426, v2960, (v2427 * v2963)));
                                                precise float v2974 = (-v1845);
                                                precise float v2975 = (-mad(v1846, v2960, (v1844 * v2963)));
                                                float v2976 = mad(v2974, v2962, v2975);
                                                float v2977 = mad(v1839, v2962, mad(v1837, v2960, (v1838 * v2963)));
                                                float v2979 = mad((v2850 - v605), v2972, v605);
                                                float v2980 = mad((v2849 - v608), v2972, v608);
                                                float v2981 = mad((v2851 - v611), v2972, v611);
                                                float v2986 = mad(v2981, v2817, mad(v2979, v2816, (v2980 * v2815)));
                                                precise float v2988 = (-v2986);
                                                precise float v2990 = (-v2890);
                                                float v2991 = mad(v2986, mad(v2981, v2887, mad(v2979, v2884, (v2980 * v2879))), v2990);
                                                precise float v2992 = rcp(mad(v2988, v2986, v2819));
                                                precise float v2993 = (v2991 * v2992);
                                                float v2996 = saturate(select((v2991 == 0.0f), 0.0f, v2993));
                                                float v2997 = mad(v2996, v2815, v2879);
                                                float v2998 = mad(v2996, v2816, v2884);
                                                float v2999 = mad(v2996, v2817, v2887);
                                                float v3002 = mad(v2999, v2981, mad(v2998, v2979, (v2997 * v2980)));
                                                precise float v3003 = (-v2997);
                                                float v3004 = mad(v3002, v2980, v3003);
                                                precise float v3005 = (-v2998);
                                                float v3006 = mad(v3002, v2979, v3005);
                                                precise float v3007 = (-v2999);
                                                float v3008 = mad(v3002, v2981, v3007);
                                                precise float v3014 = (v2418 * rsqrt((asfloat(0x38d1b717u) + mad(v3008, v3008, mad(v3006, v3006, (v3004 * v3004))))));
                                                float v3015 = saturate(v3014);
                                                float v3016 = mad(v3015, v3004, v2997);
                                                float v3017 = mad(v3015, v3006, v2998);
                                                float v3018 = mad(v3015, v3008, v2999);
                                                float v3019 = (v3015 * v3006);
                                                float v3020 = (v3015 * v3004);
                                                float v3022 = (v3015 * v3008);
                                                float v3026 = rsqrt((asfloat(0x38d1b717u) + mad(v3018, v3018, mad(v3017, v3017, (v3016 * v3016)))));
                                                precise float v3027 = (v3026 * v3026);
                                                precise float v3028 = (v3017 * v3026);
                                                float v3030 = select((v3017 == 0.0f), 0.0f, v3028);
                                                precise float v3031 = (v3018 * v3026);
                                                float v3033 = select((v3018 == 0.0f), 0.0f, v3031);
                                                float v3034 = (v3027 * v2885);
                                                precise float v3035 = (v3016 * v3026);
                                                float v3037 = select((v3016 == 0.0f), 0.0f, v3035);
                                                float v3106;
                                                float v3107;
                                                float v3108;
                                                if (v2430)
                                                {
                                                    uint v3074 = min(v2421, 606782u);
                                                    TextureCube<float4> v3076 = ResourceDescriptorHeap[v3074];
                                                    float4 v3101 = v3076.SampleLevel(linearSampler, cubeDirection(float3(v2973, v2976, v2977)), 0.0f);
                                                    v3106 = v3101.x;
                                                    v3107 = v3101.y;
                                                    v3108 = v3101.z;
                                                }
                                                else
                                                {
                                                    v3106 = 1.0f;
                                                    v3107 = 1.0f;
                                                    v3108 = 1.0f;
                                                }
                                                float v3109 = (v2889 * v2870.y);
                                                float v3110 = (v2889 * v2870.x);
                                                if (v2431)
                                                {
                                                    uint v3197 = min(v2422, 606782u);
                                                    TextureCube<float4> v3199 = ResourceDescriptorHeap[v3197];
                                                    float4 v3226 = v3199.SampleLevel(samp4, cubeDirection(float3(v2973, v2976, v2977)), (40.0f * v2418));
                                                    precise float v3119 = (-v3022);
                                                    float v3120 = mad(v3119, v1793, v3018);
                                                    precise float v3136 = (v3120 * v3026);
                                                    float v3138 = select((v3120 == 0.0f), 0.0f, v3136);
                                                    precise float v3117 = (-v3019);
                                                    float v3118 = mad(v3117, v1793, v3017);
                                                    precise float v3133 = (v3118 * v3026);
                                                    float v3135 = select((v3118 == 0.0f), 0.0f, v3133);
                                                    precise float v3114 = (-v3020);
                                                    float v3115 = mad(v3114, v1793, v3016);
                                                    precise float v3129 = (v3115 * v3026);
                                                    float v3131 = select((v3115 == 0.0f), 0.0f, v3129);
                                                    float v3156 = mad(v3138, v2999, mad(v3135, v2998, (v3131 * v2997)));
                                                    float v3165 = sqrt(mad(v3156, v3156, ((v2418 * v2418) - mad(v2999, v2999, mad(v2998, v2998, (v2997 * v2997))))));
                                                    float v3166 = (v3156 - v3165);
                                                    float3 v3125 = raw0.Load<float3>(min((v1760 + ((packedShifts >> 28u) & 12u)), 2147483584u));
                                                    float v3172 = mad(v3166, v3138, (input.world.z - v3125.z));
                                                    float v3168 = mad(v3166, v3135, (input.world.x - v3125.x));
                                                    float v3170 = mad(v3166, v3131, (input.world.y - v3125.y));
                                                    float v3187 = mad(v2428, v3172, mad(v2426, v3168, (v2427 * v3170)));
                                                    float v3188 = mad(v1845, v3172, mad(v1846, v3168, (v1844 * v3170)));
                                                    float v3191 = mad(v1839, v3172, mad(v1837, v3168, (v1838 * v3170)));
                                                    float4 v3288 = v3199.SampleLevel(samp4, cubeDirection(float3(-v3187, v3188, -v3191)), v2439);
                                                    v4196 = v2845;
                                                    v4197 = v2850;
                                                    v4198 = v2851;
                                                    v4199 = v2849;
                                                    v4200 = v2889;
                                                    v4201 = v3110;
                                                    v4202 = v3109;
                                                    v4203 = v2943;
                                                    v4204 = v2941;
                                                    v4205 = v3034;
                                                    v4206 = v2942;
                                                    v4207 = v3030;
                                                    v4208 = v3033;
                                                    v4209 = v3037;
                                                    v4210 = v3026;
                                                    v4211 = v3106;
                                                    v4212 = v3107;
                                                    v4213 = v3108;
                                                    v4214 = v3288.x;
                                                    v4215 = v3288.y;
                                                    v4216 = v3288.z;
                                                    v4217 = v3226.x;
                                                    v4218 = v3226.y;
                                                    v4219 = v3226.z;
                                                }
                                                else
                                                {
                                                    v4196 = v2845;
                                                    v4197 = v2850;
                                                    v4198 = v2851;
                                                    v4199 = v2849;
                                                    v4200 = v2889;
                                                    v4201 = v3110;
                                                    v4202 = v3109;
                                                    v4203 = v2943;
                                                    v4204 = v2941;
                                                    v4205 = v3034;
                                                    v4206 = v2942;
                                                    v4207 = v3030;
                                                    v4208 = v3033;
                                                    v4209 = v3037;
                                                    v4210 = v3026;
                                                    v4211 = v3106;
                                                    v4212 = v3107;
                                                    v4213 = v3108;
                                                    v4214 = 1.0f;
                                                    v4215 = 1.0f;
                                                    v4216 = 1.0f;
                                                    v4217 = 1.0f;
                                                    v4218 = 1.0f;
                                                    v4219 = 1.0f;
                                                }
                                            }
                                        }
                                        else
                                        {
                                            float v2446 = (v2418 * v2418);
                                            precise float v2447 = rcp(v1933);
                                            uint v2451 = asuint(sqrt(abs(v2442)));
                                            precise float v2452 = (v2447 * v2446);
                                            float v2454 = select((v2446 == 0.0f), 0.0f, v2452);
                                            float v2460 = mad(asfloat(select((0.0f > v2442), (v2451 ^ 2147483648u), v2451)), 0.5f, 0.5f);
                                            float v2463 = sqrt(saturate(mad(asfloat(0x3c257eb5u), rsqrt(v2454), asfloat(0xbc257eb5u))));
                                            float4 v2464 = v1080.SampleLevel(linearSampler, float2(v2460, v2463), 0.0f);
                                            uint v2474 = raw0.Load(min(((v1760 + 12u) + ((packedShifts >> 28u) & 12u)), 2147483584u));
                                            float v2477 = (f16tof32(v2474) * v1933);
                                            precise float v2478 = (-v2477);
                                            float v2480 = saturate(mad(v2478, v2477, 1.0f));
                                            float v2483 = (((v2480 * v2480) * v2353) * saturate(mad(v2440, v1933, v2368.z)));
                                            float v2484 = ((v2375.z * v2454) * v2483);
                                            float v2517;
                                            float v2518;
                                            float v2519;
                                            if (v663)
                                            {
                                                precise float v2487 = (-v524);
                                                precise float v2488 = (-v520);
                                                precise float v2491 = (-v528);
                                                float v2492 = mad(v2491, v1821, mad(v2487, v1820, (v2488 * v1819)));
                                                precise float v2493 = (-v1819);
                                                float v2494 = mad(v2492, v2488, v2493);
                                                precise float v2495 = (-v1820);
                                                float v2496 = mad(v2492, v2487, v2495);
                                                precise float v2497 = (-v1821);
                                                float v2498 = mad(v2492, v2491, v2497);
                                                precise float v2503 = (v2418 * rsqrt(mad(v2498, v2498, mad(v2496, v2496, (v2494 * v2494)))));
                                                float v2504 = saturate(v2503);
                                                float v2505 = mad(v2504, v2494, v1819);
                                                float v2506 = mad(v2504, v2496, v1820);
                                                float v2507 = mad(v2504, v2498, v1821);
                                                float v2512 = rsqrt(max(mad(v2507, v2507, mad(v2506, v2506, (v2505 * v2505))), asfloat(0x00800000u)));
                                                float v2513 = (v2505 * v2512);
                                                float v2514 = (v2506 * v2512);
                                                float v2515 = (v2507 * v2512);
                                                v2517 = v2515;
                                                v2518 = v2514;
                                                v2519 = v2513;
                                            }
                                            else
                                            {
                                                v2517 = v1936;
                                                v2518 = v1937;
                                                v2519 = v1938;
                                            }
                                            float v2522 = mad(v1821, v611, mad(v1820, v605, (v1819 * v608)));
                                            precise float v2523 = (-v1819);
                                            float v2524 = mad(v2522, v608, v2523);
                                            precise float v2525 = (-v1820);
                                            float v2526 = mad(v2522, v605, v2525);
                                            precise float v2527 = (-v1821);
                                            float v2528 = mad(v2522, v611, v2527);
                                            precise float v2533 = (v2418 * rsqrt(mad(v2528, v2528, mad(v2526, v2526, (v2524 * v2524)))));
                                            float v2534 = saturate(v2533);
                                            float v2535 = mad(v2534, v2524, v1819);
                                            float v2536 = mad(v2534, v2526, v1820);
                                            float v2537 = mad(v2534, v2528, v1821);
                                            float v2541 = rsqrt(mad(v2537, v2537, mad(v2536, v2536, (v2535 * v2535))));
                                            precise float v2542 = (v2537 * v2541);
                                            float v2544 = select((v2537 == 0.0f), 0.0f, v2542);
                                            precise float v2545 = (v2541 * v2541);
                                            precise float v2546 = (v2536 * v2541);
                                            float v2548 = select((v2536 == 0.0f), 0.0f, v2546);
                                            precise float v2549 = (v2535 * v2541);
                                            float v2551 = select((v2535 == 0.0f), 0.0f, v2549);
                                            float v2553 = (v2545 * v2483);
                                            float v2559 = mad(v1839, v1936, mad(v1837, v1937, (v1838 * v1938)));
                                            float v2560 = mad(v2428, v1936, mad(v2426, v1937, (v2427 * v1938)));
                                            precise float v2561 = (-v1845);
                                            precise float v2562 = (-mad(v1846, v1937, (v1844 * v1938)));
                                            float v2563 = mad(v2561, v1936, v2562);
                                            float v2632;
                                            float v2633;
                                            float v2634;
                                            if (v2430)
                                            {
                                                uint v2600 = min(v2421, 606782u);
                                                TextureCube<float4> v2602 = ResourceDescriptorHeap[v2600];
                                                float4 v2627 = v2602.SampleLevel(linearSampler, cubeDirection(float3(v2560, v2563, v2559)), 0.0f);
                                                v2632 = v2627.x;
                                                v2633 = v2627.y;
                                                v2634 = v2627.z;
                                            }
                                            else
                                            {
                                                v2632 = 1.0f;
                                                v2633 = 1.0f;
                                                v2634 = 1.0f;
                                            }
                                            float v2635 = (v2484 * v2464.y);
                                            float v2636 = (v2484 * v2464.x);
                                            if (v2431)
                                            {
                                                uint v2703 = min(v2422, 606782u);
                                                TextureCube<float4> v2705 = ResourceDescriptorHeap[v2703];
                                                float4 v2732 = v2705.SampleLevel(samp4, cubeDirection(float3(v2560, v2563, v2559)), (40.0f * v2418));
                                                float v2649 = mad((v1936 - v2544), v1793, v2544);
                                                float v2648 = mad((v1937 - v2548), v1793, v2548);
                                                float v2647 = mad((v1938 - v2551), v1793, v2551);
                                                float v2652 = mad(v2649, v1821, mad(v2648, v1820, (v2647 * v1819)));
                                                float v2655 = (v2652 - sqrt(mad(v2652, v2652, ((v2418 * v2418) - v1933))));
                                                precise float v2642 = (-v1821);
                                                float v2658 = mad(v2655, v2649, v2642);
                                                precise float v2641 = (-v1820);
                                                float v2657 = mad(v2655, v2648, v2641);
                                                precise float v2640 = (-v1819);
                                                float v2656 = mad(v2655, v2647, v2640);
                                                float v2693 = mad(v2428, v2658, mad(v2426, v2657, (v2427 * v2656)));
                                                float v2694 = mad(v1845, v2658, mad(v1846, v2657, (v1844 * v2656)));
                                                float v2697 = mad(v1839, v2658, mad(v1837, v2657, (v1838 * v2656)));
                                                float4 v2794 = v2705.SampleLevel(samp4, cubeDirection(float3(-v2693, v2694, -v2697)), v2439);
                                                v3852 = v2484;
                                                v3853 = v2636;
                                                v3854 = v2635;
                                                v3855 = v2517;
                                                v3856 = v2518;
                                                v3857 = v2553;
                                                v3858 = v2519;
                                                v3859 = v2548;
                                                v3860 = v2544;
                                                v3861 = v2551;
                                                v3862 = v2541;
                                                v3863 = v2632;
                                                v3864 = v2633;
                                                v3865 = v2634;
                                                v3866 = v2794.x;
                                                v3867 = v2794.y;
                                                v3868 = v2794.z;
                                                v3869 = v2732.x;
                                                v3870 = v2732.y;
                                                v3871 = v2732.z;
                                            }
                                            else
                                            {
                                                v3852 = v2484;
                                                v3853 = v2636;
                                                v3854 = v2635;
                                                v3855 = v2517;
                                                v3856 = v2518;
                                                v3857 = v2553;
                                                v3858 = v2519;
                                                v3859 = v2548;
                                                v3860 = v2544;
                                                v3861 = v2551;
                                                v3862 = v2541;
                                                v3863 = v2632;
                                                v3864 = v2633;
                                                v3865 = v2634;
                                                v3866 = 1.0f;
                                                v3867 = 1.0f;
                                                v3868 = 1.0f;
                                                v3869 = 1.0f;
                                                v3870 = 1.0f;
                                                v3871 = 1.0f;
                                            }
                                            v4196 = v1933;
                                            v4197 = v1937;
                                            v4198 = v1936;
                                            v4199 = v1938;
                                            v4200 = v3852;
                                            v4201 = v3853;
                                            v4202 = v3854;
                                            v4203 = v3855;
                                            v4204 = v3856;
                                            v4205 = v3857;
                                            v4206 = v3858;
                                            v4207 = v3859;
                                            v4208 = v3860;
                                            v4209 = v3861;
                                            v4210 = v3862;
                                            v4211 = v3863;
                                            v4212 = v3864;
                                            v4213 = v3865;
                                            v4214 = v3866;
                                            v4215 = v3867;
                                            v4216 = v3868;
                                            v4217 = v3869;
                                            v4218 = v3870;
                                            v4219 = v3871;
                                        }
                                    }

                                    // Apply attenuation before accumulating into the glass color.
                                    uint v4226 = raw0.Load(min(((v1760 + 16u) + ((packedShifts >> 28u) & 12u)), 2147483584u));
                                    float v4233 = (asfloat(0x3b808081u) * float(((asuint(v2375.y) >> 9u) & 255u)));
                                    float v4234 = mad(v4233, (-1.0f + v4217), 1.0f);
                                    float v4235 = mad(v4233, (-1.0f + v4218), 1.0f);
                                    float v4236 = mad(v4233, (-1.0f + v4219), 1.0f);
                                    float4 v4242 = raw4.Load<float4>((((511u & v4226) << 4u) + ((packedShifts >> 20u) & 12u)));
                                    float v4247 = (v4242.x * v4242.w);
                                    float v4248 = (v4242.y * v4242.w);
                                    float v4249 = (v4242.z * v4242.w);
                                    float v4291;
                                    float v4292;
                                    float v4293;
                                    if (v2430)
                                    {
                                        bool v4253 = ((v1767.x & 16777215u) == 0u);
                                        float v4274;
                                        float v4275;
                                        float v4276;
                                        if (v4253)
                                        {
                                            v4274 = v4211;
                                            v4275 = v4212;
                                            v4276 = v4213;
                                        }
                                        else
                                        {
                                            uint v4255 = (v1767.x & 16777215u);
                                            float v4256 = (1.0f - v4212);
                                            float v4269 = (saturate(mad(asfloat(0x3b808081u), float((v1767.x & 255u)), v4256)) * v4211);
                                            float v4270 = (saturate(mad(asfloat(0x3b808081u), float(((v4255 >> 8u) & 255u)), v4256)) * v4211);
                                            float v4271 = (saturate(mad(asfloat(0x3b808081u), float((v4255 >> 16u)), v4256)) * v4211);
                                            v4274 = v4269;
                                            v4275 = v4270;
                                            v4276 = v4271;
                                        }
                                        float v4280 = saturate(mad(f16tof32(asuint(v2368.y)), v4196, v2348));
                                        float v4287 = (mad(v4280, (1.0f - v4274), v4274) * v4247);
                                        float v4288 = (mad(v4280, (1.0f - v4275), v4275) * v4248);
                                        float v4289 = (mad(v4280, (1.0f - v4276), v4276) * v4249);
                                        v4291 = v4289;
                                        v4292 = v4288;
                                        v4293 = v4287;
                                    }
                                    else
                                    {
                                        v4291 = v4249;
                                        v4292 = v4248;
                                        v4293 = v4247;
                                    }
                                    uint v4299 = raw0.Load(min(((v1760 + 24u) + ((packedShifts >> 28u) & 12u)), 2147483584u));
                                    bool v4302 = ((262144u & v4299) == 0u);
                                    float v4310;
                                    if (v4302)
                                    {
                                        v4310 = 1.0f;
                                    }
                                    else
                                    {
                                        precise float v4304 = (-v1936);
                                        float v4305 = max(v4304, 0.0f);
                                        float v4307 = ((v4305 * v4305) * v4305);
                                        v4310 = v4307;
                                    }
                                    precise float v4311 = (-v524);
                                    float v4312 = (v4199 - v520);
                                    float v4313 = (v4209 - v520);
                                    float v4314 = (v4207 - v524);
                                    float v4315 = (v4197 - v524);
                                    float v4316 = (v4208 - v528);
                                    float v4319 = (v4198 - v528);
                                    float v4320 = (v4310 * v4293);
                                    float v4321 = (v4310 * v4292);
                                    float v4324 = (v4310 * v4291);
                                    precise float v4326 = (-v520);
                                    float v4334 = rsqrt(max(mad(v4319, v4319, mad(v4315, v4315, (v4312 * v4312))), asfloat(0x00800000u)));
                                    float v4337 = ((asfloat(0x3b808081u) * v4202) * float(((v2429 >> 16u) & 255u)));
                                    precise float v4340 = (f16tof32((v1767.z >> 16u)) * v4210);
                                    float v4342 = rsqrt(max(mad(v4316, v4316, mad(v4314, v4314, (v4313 * v4313))), asfloat(0x00800000u)));
                                    precise float v4345 = (-v528);
                                    float v4346 = mad(v4345, v4203, mad(v4311, v4204, (v4326 * v4206)));
                                    float v4349 = saturate(mad(normalZ, v4198, mad(normalX, v4197, (normalY * v4199))));
                                    float v4351 = saturate(mad(normalZ, v4208, mad(normalX, v4207, (normalY * v4209))));
                                    float v4352 = (v4342 * v4313);
                                    float v4353 = (v4342 * v4314);
                                    float v4356 = (v4342 * v4316);
                                    float v4364 = saturate(mad(v4198, (v4334 * v4319), mad(v4197, (v4334 * v4315), (v4199 * (v4334 * v4312)))));
                                    float v4366 = saturate(mad(normalZ, v4356, mad(normalX, v4353, (normalY * v4352))));
                                    float v4368 = saturate(mad(v4208, v4356, mad(v4207, v4353, (v4209 * v4352))));
                                    if (v2431)
                                    {
                                        float v4371 = (v4320 * v4234);
                                        float v4372 = (v4321 * v4235);
                                        float v4373 = (v4324 * v4236);
                                        float v4374 = (v4320 * v4214);
                                        float v4375 = (v4321 * v4215);
                                        float v4376 = (v4324 * v4216);
                                        v4378 = v4200;
                                        v4379 = v4201;
                                        v4380 = v4376;
                                        v4381 = v4373;
                                        v4382 = v4337;
                                        v4383 = v4205;
                                        v4384 = v4340;
                                        v4385 = v4372;
                                        v4386 = v4371;
                                        v4387 = v4375;
                                        v4388 = v4368;
                                        v4389 = v4366;
                                        v4390 = v4374;
                                        v4391 = v4351;
                                        v4392 = v4346;
                                        v4393 = v4349;
                                        v4394 = v4364;
                                    }
                                    else
                                    {
                                        v4378 = v4200;
                                        v4379 = v4201;
                                        v4380 = v4324;
                                        v4381 = v4324;
                                        v4382 = v4337;
                                        v4383 = v4205;
                                        v4384 = v4340;
                                        v4385 = v4321;
                                        v4386 = v4320;
                                        v4387 = v4321;
                                        v4388 = v4368;
                                        v4389 = v4366;
                                        v4390 = v4320;
                                        v4391 = v4351;
                                        v4392 = v4346;
                                        v4393 = v4349;
                                        v4394 = v4364;
                                    }
                                }
                                else
                                {
                                    v4378 = 0.0f;
                                    v4379 = 0.0f;
                                    v4380 = 0.0f;
                                    v4381 = 0.0f;
                                    v4382 = 0.0f;
                                    v4383 = 0.0f;
                                    v4384 = 0.0f;
                                    v4385 = 0.0f;
                                    v4386 = 0.0f;
                                    v4387 = 0.0f;
                                    v4388 = 0.0f;
                                    v4389 = 0.0f;
                                    v4390 = 0.0f;
                                    v4391 = 0.0f;
                                    v4392 = 0.0f;
                                    v4393 = 0.0f;
                                    v4394 = 0.0f;
                                }
                            }
                            else
                            {
                                v4378 = 0.0f;
                                v4379 = 0.0f;
                                v4380 = 0.0f;
                                v4381 = 0.0f;
                                v4382 = 0.0f;
                                v4383 = 0.0f;
                                v4384 = 0.0f;
                                v4385 = 0.0f;
                                v4386 = 0.0f;
                                v4387 = 0.0f;
                                v4388 = 0.0f;
                                v4389 = 0.0f;
                                v4390 = 0.0f;
                                v4391 = 0.0f;
                                v4392 = 0.0f;
                                v4393 = 0.0f;
                                v4394 = 0.0f;
                            }
                            bool v4395 = (0.0f < v4378);
                            if (v4395)
                            {
                                float v4398 = (1.0f - v4393);
                                float v4399 = (v1790 + v1790);
                                float v4400 = (v4394 * v4394);
                                float v4401 = (v4398 * v4398);
                                float v4403 = (v4401 * v4401);
                                float v4404 = (v4403 * v4398);
                                float v4410 = select(v1679, -0.5f, mad(v1790, 0.5f, -1.0f));
                                float v4413 = (mad(v4404, v4410, 1.0f) * mad(v4410, v1693, 1.0f));
                                float v4415 = mad(mad((mad(v4400, v4399, -1.0f) * v1693), v4404, mad(v4403, v4398, v1693)), (v4400 * v4399), v4413);
                                float v4416 = (mad(asfloat(0xbddc2d7du), v1790, asfloat(0x3ea2f983u)) * v4415);
                                bool v4417 = (v1677 & v663);
                                float v4442;
                                float v4443;
                                float v4444;
                                float v4445;
                                if (v4417)
                                {
                                    float v4423 = (v4416 * v702);
                                    precise float v4426 = (-1.0f + exp2(v1683));
                                    precise float v4427 = (1.5f * log2(mad(v1687, v4392, v1688)));
                                    precise float v4430 = (-1.0f + exp2(v1682));
                                    precise float v4432 = (-1.0f + exp2(v1681));
                                    precise float v4433 = rcp(exp2(v4427));
                                    float v4436 = ((v1680 * v4413) * mad(v1690, v4433, 2.0f));
                                    float v4438 = (v4436 * mad(v4426, v1082, 1.0f));
                                    float v4439 = (v4436 * mad(v4430, v1082, 1.0f));
                                    float v4440 = (v4436 * mad(v4432, v1082, 1.0f));
                                    v4442 = v4423;
                                    v4443 = v4440;
                                    v4444 = v4439;
                                    v4445 = v4438;
                                }
                                else
                                {
                                    v4442 = v4416;
                                    v4443 = 0.0f;
                                    v4444 = 0.0f;
                                    v4445 = 0.0f;
                                }
                                float v4446 = (v4389 * v1790);
                                precise float v4447 = (-v4389);
                                float v4449 = (v1790 * v1790);
                                precise float v4450 = (-v1790);
                                float v4458 = (1.0f - v4388);
                                precise float v4460 = rcp(mad(v4446, v4446, mad(v4447, v4389, 1.0f)));
                                float v4461 = (v4458 * v4458);
                                float v4462 = ((asfloat(0x3a83126fu) + v4388) * v4449);
                                precise float v4467 = (v1790 * v4460);
                                float v4470 = ((v4461 * v4461) * v4458);
                                precise float v4473 = rcp(mad((0.25f * v4384), mad(3.0f, v1790, v4384), v4462));
                                float v4474 = mad(v4470, v1686, v670);
                                float v4475 = mad(v4470, v1685, v672);
                                float v4476 = mad(v4470, v1684, v674);
                                precise float v4478 = rcp(mad(sqrt(mad((v4391 * v4391), mad(v4450, v1790, 1.0f), v4449)), v710, (v4391 * v1791)));
                                precise float v4479 = (v4478 * 0.5f);
                                precise float v4482 = (v4462 * v4473);
                                float v4492 = ((((v4467 * v4467) * (asfloat(0x3ea2f983u) * v4391)) * v4479) * select((v4462 == 0.0f), 0.0f, v4482));
                                float v4495 = mad(mad(((1.0f - v4474) * v4379), v4442, (v4445 * v4382)), v4386, v1742);
                                float v4499 = mad(mad(((1.0f - v4475) * v4379), v4442, (v4444 * v4382)), v4385, v1745);
                                float v4502 = (asfloat(0x3da2f983u) * v4378);
                                float v4504 = mad(mad(((1.0f - v4476) * v4379), v4442, (v4443 * v4382)), v4381, v1747);
                                float v4505 = mad(((v4474 * v4383) * v4390), v4492, v1743);
                                float v4506 = mad(((v4475 * v4383) * v4387), v4492, v1744);
                                float v4507 = mad(v4502, v4386, v1750);
                                float v4508 = mad(((v4476 * v4383) * v4380), v4492, v1746);
                                float v4509 = mad(v4502, v4385, v1749);
                                float v4510 = mad(v4502, v4381, v1748);
                                v4512 = v4495;
                                v4513 = v4505;
                                v4514 = v4506;
                                v4515 = v4499;
                                v4516 = v4508;
                                v4517 = v4504;
                                v4518 = v4510;
                                v4519 = v4509;
                                v4520 = v4507;
                            }
                            else
                            {
                                v4512 = v1742;
                                v4513 = v1743;
                                v4514 = v1744;
                                v4515 = v1745;
                                v4516 = v1746;
                                v4517 = v1747;
                                v4518 = v1748;
                                v4519 = v1749;
                                v4520 = v1750;
                            }
                        }
                        else
                        {
                            v4512 = v1742;
                            v4513 = v1743;
                            v4514 = v1744;
                            v4515 = v1745;
                            v4516 = v1746;
                            v4517 = v1747;
                            v4518 = v1748;
                            v4519 = v1749;
                            v4520 = v1750;
                        }
                        uint v4521 = (v1753 ^ lightMask);
                        uint v4523 = (v1740 + 1u);
                        bool v4525 = ((lightMask == v1753) | (v4523 >= 128u));
                        if (v4525)
                        {
                            break;
                        }
                        v1740 = v4523;
                        lightMask = v4521;
                        v1742 = v4512;
                        v1743 = v4513;
                        v1744 = v4514;
                        v1745 = v4515;
                        v1746 = v4516;
                        v1747 = v4517;
                        v1748 = v4518;
                        v1749 = v4519;
                        v1750 = v4520;
                    }
                    v4529 = v4512;
                    v4530 = v4513;
                    v4531 = v4514;
                    v4532 = v4515;
                    v4533 = v4516;
                    v4534 = v4517;
                    v4535 = v4518;
                    v4536 = v4519;
                    v4537 = v4520;
                }
                bool v4538 = (lightWord == lastWord);
                if (v4538)
                {
                    break;
                }
                uint v4540 = (lightWord + 1u);
                uint v4541 = (lightIteration + 1u);
                bool v4542 = (v4541 < 128u);
                if (!(v4542))
                {
                    discard;
                    return (Targets)0;
                }
                lightIteration = v4541;
                v1698 = v4529;
                v1699 = v4530;
                v1700 = v4531;
                v1701 = v4532;
                v1702 = v4533;
                v1703 = v4534;
                v1704 = v4535;
                v1705 = v4536;
                v1706 = v4537;
                lightWord = v4540;
            }
            uint v4546 = asuint(float(pixelX));
            uint v4547 = asuint(float(pixelY));
            v4549 = v4529;
            v4550 = v4530;
            v4551 = v4531;
            v4552 = v4532;
            v4553 = v4533;
            v4554 = v4534;
            v4555 = v4535;
            v4556 = v4536;
            v4557 = v4537;
            v4558 = v4546;
            v4559 = v4547;
        }
        else
        {
            v4549 = v1548;
            v4550 = v1549;
            v4551 = v1550;
            v4552 = v1551;
            v4553 = v1552;
            v4554 = v1553;
            v4555 = v1554;
            v4556 = v1555;
            v4557 = v1556;
            v4558 = v704;
            v4559 = v1557;
        }
    }
    else
    {
        v4549 = v1548;
        v4550 = v1549;
        v4551 = v1550;
        v4552 = v1551;
        v4553 = v1552;
        v4554 = v1553;
        v4555 = v1554;
        v4556 = v1555;
        v4557 = v1556;
        v4558 = v704;
        v4559 = v1557;
    }

    // Initialize the probe search and per-pixel noise.
    Texture2D<float4> v4561 = ResourceDescriptorHeap[viewSlot(drawTables.x, 186u)];
    SamplerState probeSampler = SamplerDescriptorHeap[64u];
    uint v4565 = asuint((v1083 - v674));
    float v4566 = (v1083 - v672);
    uint v4567 = asuint(v4566);
    uint v4571 = passFlags.Load((52u + ((packedShifts >> 10u) & 12u)));
    uint v4574 = ((packedShifts >> 24u) & 12u);
    float v4576 = raw2.Load<float>((1000u + v4574));
    float4 v4578 = v4561.SampleLevel(probeSampler, float2(v710, v662), 0.0f);
    uint v4584 = (12616645u * (pixelY & 16777215u) + 1013904223u);
    uint2 v4589 = raw2.Load2((1032u + v4574));
    uint v4592 = (1013904223u + ((v797 & 16777215u) * 12616645u));
    uint v4594 = (v4592 & 16777215u);
    uint v4595 = ((v4584 & 16777215u) * v4594 + (12616645u * (pixelX & 16777215u) + 1013904223u));
    uint v4596 = (v4595 & 16777215u);
    uint v4597 = (v4596 * v4594 + v4584);
    uint v4600 = (v4596 * (v4597 & 16777215u) + v4592);
    float v4604 = raw2.Load<float>((1292u + v4574));
    float4 v4607 = raw2.Load<float4>((1200u + v4574));
    uint v4613 = ((v4597 >> 12u) ^ v4597);
    uint v4614 = ((v4600 >> 12u) ^ v4600);
    uint v4616 = (v4614 & 16777215u);
    uint v4618 = (((v4613 & 16777215u) * v4616 + ((v4595 >> 12u) ^ v4595)) & 16777215u);
    uint v4621 = asuint(mad(v4607.w, input.world.x, v4607.x));
    uint v4622 = ((v4618 * v4616 + v4613) & 16777215u);
    uint v4627 = asuint(mad(v4604, input.world.z, v4607.z));
    precise float v4631 = rcp(float(v4589.x));
    precise float v4634 = rcp(float(v4589.y));
    float v4635 = (asfloat(0x33000000u) * float(v4622));
    uint v4636 = asuint(v4635);
    uint v4638 = asuint(mad(v4607.w, input.world.y, v4607.y));
    precise float v4640 = (-(asfloat(0x33000000u) * float(v4618)));
    float v4641 = mad(v4640, v4631, 1.0f);
    precise float v4642 = (-v4635);
    float v4643 = mad(v4642, v4631, 1.0f);
    precise float v4644 = (-(asfloat(0x33000000u) * float((16777215u & (v4618 * v4622 + v4614)))));
    float v4645 = mad(v4644, v4634, 1.0f);
    float v4647 = mad(v4578.x, v4566, (v4578.y * v672));
    uint probeIteration;
    uint v4650;
    uint v4651;
    uint v4652;
    uint v4653;
    uint v4654;
    uint v4655;
    uint v4656;
    uint v4657;
    uint v4658;
    bool v4659;
    bool v4660;
    probeIteration = 0u;
    v4650 = 0u;
    v4651 = v4621;
    v4652 = v4638;
    v4653 = v4627;
    v4654 = v4565;
    v4655 = v4567;
    v4656 = v4636;
    v4657 = v4558;
    v4658 = v4559;
    v4659 = true;
    v4660 = true;
    float v4661;
    float v4664;
    float v4667;
    uint v4671;
    uint v4673;
    uint v4675;
    uint v4694;
    [loop]
    while (true)
    {

        // Advance the probe search, retaining the 128-iteration cap.
        v4661 = asfloat(v4651);
        v4664 = asfloat(v4652);
        v4667 = asfloat(v4653);
        v4671 = select(v4659, (2147483647u & v4651), v4655);
        v4673 = select(v4659, (2147483647u & v4652), v4656);
        v4675 = select(v4659, (2147483647u & v4653), v4657);
        bool v4680 = select(((abs(v4667) > v4645) | (abs(v4664) > v4643)), !v4659, !((abs(v4661) > v4641) & v4659));
        uint v4693;
        if (v4680)
        {
            uint v4691 = select(v4659, 0u, v4658);
            v4693 = v4691;
        }
        else
        {
            uint v4685 = raw2.Load((1836u + ((packedShifts >> 24u) & 12u)));
            uint v4689 = select(((v4685 + 4294967295u) > v4650), 4294967295u, 0u);
            v4693 = v4689;
        }
        v4694 = select(v4659, v4650, v4654);
        bool v4695 = (4294967295u == v4693);
        bool v4698 = (v4660 & (v4695 | !v4659));
        if (!(v4698))
        {
            break;
        }
        uint v6467 = (v4650 + 1u);
        uint v6468 = (v6467 << 4u);
        uint v6472 = ((packedShifts >> 24u) & 12u);
        uint v6473 = (2147483584u - v6472);
        float4 v6476 = raw2.Load<float4>((min((v6468 + 1200u), v6473) + v6472));
        float v6483 = raw2.Load<float>((min((v6468 + 1292u), v6473) + v6472));
        bool v6485 = (v4695 & v4659);
        uint v6488 = asuint(select(v6485, mad(v6476.w, input.world.x, v6476.x), v4661));
        uint v6491 = asuint(select(v6485, mad(v6476.w, input.world.y, v6476.y), v4664));
        uint v6494 = asuint(select(v6485, mad(v6483, input.world.z, v6476.z), v4667));
        uint v6495 = (probeIteration + 1u);
        bool v6496 = (v6495 < 128u);
        bool v6498 = (v4695 | !v4659);
        if (!(v6496))
        {
            discard;
            return (Targets)0;
        }
        probeIteration = v6495;
        v4650 = v6467;
        v4651 = v6488;
        v4652 = v6491;
        v4653 = v6494;
        v4654 = v4694;
        v4655 = v4671;
        v4656 = v4673;
        v4657 = v4675;
        v4658 = v4693;
        v4659 = v6485;
        v4660 = v6498;
    }
    float v4701 = float(v4589.x);
    Buffer<float4> v4706 = ResourceDescriptorHeap[viewSlot(drawTables.x, 90u)];
    Texture2D<float4> v4707 = ResourceDescriptorHeap[viewSlot(drawTables.x, 105u)];
    float v4709 = (v4576 * (normalY - v520));
    float v4716 = ((v4578.x * (v1083 - v674)) + (v4578.y * v674));
    float v4717 = (v4576 * (normalZ - v528));
    float v4721 = mad(v4578.x, (v1083 - v670), (v4578.y * v670));
    float v4722 = mad(v4701, mad(v4661, 0.5f, 0.5f), -0.5f);
    float v4723 = mad(float(v4589.y), mad(v4667, 0.5f, 0.5f), -0.5f);
    float v4724 = (v4576 * (normalX - v524));
    float v4725 = mad(v4701, mad(v4664, 0.5f, 0.5f), -0.5f);
    uint v4726 = uint(float(v4694));
    bool v4734 = ((v516 < 0.0f) | (v516 > 0.0f));
    float v4735 = frac(v4722);
    float v4737 = select((v4735 >= 1.0f), asfloat(0x3f7fffffu), v4735);
    uint v4741 = raw2.Load((1836u + ((packedShifts >> 24u) & 12u)));
    float v4743 = frac(v4725);
    float v4745 = select((v4743 >= 1.0f), asfloat(0x3f7fffffu), v4743);
    float v4746 = frac(v4723);
    float v4748 = select((v4746 >= 1.0f), asfloat(0x3f7fffffu), v4746);
    float v4749 = (1.0f - v4748);
    uint v4750 = (v4571 & 8191u);
    uint v4751 = (v4741 + 4294967295u);
    float v4753 = select((v4751 == v4726), max(max(asfloat(v4671), asfloat(v4673)), asfloat(v4675)), 0.0f);
    bool v4754 = (1.0f > v4753);
    uint v5202;
    uint v5203;
    uint v5204;
    uint v5205;
    uint v5206;
    uint v5207;
    uint v5208;
    if (v4754)
    {
        uint v4762 = WaveGetLaneIndex();
        float v4767 = (asfloat(0x3f5bab79u) * normalX);
        precise float v4768 = (-(normalY * normalY));
        bool v4770 = (8191u == v4750);
        uint v4771 = (v797 + v4762);
        float v4772 = ((asfloat(0x3f5bab79u) * normalY) * normalZ);
        precise float v4773 = (-input.world.z);
        float v4774 = (v4773 - v4717);
        precise float v4775 = (-input.world.y);
        float v4776 = (v4775 - v4709);
        precise float v4777 = (-input.world.x);
        float v4778 = (v4777 - v4724);
        uint v4779 = (1u & v4771);
        uint v4780 = ((v4771 >> 1u) & 1u);
        float v4781 = (asfloat(0x3f82fc67u) * normalX);
        uint v4782 = (v4779 + uint(int(floor(v4722))));
        uint v4783 = (v4780 + uint(int(floor(v4725))));
        float v4789 = (v4767 * normalY);
        float v4790 = mad((normalZ * normalZ), asfloat(0x3f3e3d6fu), asfloat(0xbe7da73eu));
        float v4791 = (v4767 * normalZ);
        float v4792 = select(v4734, 1.0f, 0.0f);
        float v4793 = (1.0f - v4792);
        float v4794 = (asfloat(0x3f82fc67u) * normalZ);
        float v4795 = (asfloat(0x3f82fc67u) * normalY);
        uint v4796 = uint(int(floor(v4723)));
        float v4797 = (asfloat(0x3edbab79u) * mad(normalX, normalX, v4768));
        uint v4798 = (v4783 | v4782);
        float v4801 = (select((1u == v4780), v4745, (1.0f - v4745)) * select((1u == v4779), v4737, (1.0f - v4737)));
        float v4802 = (0.5f + float(v4783));
        float v4803 = (0.5f + float(v4782));
        bool v4804 = (v4750 == 8190u);
        uint v4806;
        uint v4807;
        uint v4808;
        uint v4809;
        uint v4810;
        uint v4811;
        uint v4812;
        uint v4813;
        v4806 = 0u;
        v4807 = 0u;
        v4808 = 0u;
        v4809 = 0u;
        v4810 = 0u;
        v4811 = 0u;
        v4812 = 0u;
        v4813 = 0u;
        uint v5191;
        uint v5192;
        uint v5193;
        uint v5194;
        uint v5195;
        uint v5196;
        uint v5197;
        [loop]
        while (true)
        {

            // Resolve candidates in quad order.
            bool v4816 = (int(4294967295u) < int((v4798 | (v4806 + v4796))));
            if (v4816)
            {
                uint2 v4823 = raw2.Load2((1420u + ((packedShifts >> 24u) & 12u)));
                bool v4829 = ((int(v4823.x) <= int(v4783)) | (int(v4823.x) <= int(v4782)));
                bool v4830 = ((int(v4823.y) <= int((v4806 + v4796))) | v4829);
                if (v4830)
                {
                    v5191 = v4807;
                    v5192 = v4808;
                    v5193 = v4809;
                    v5194 = v4810;
                    v5195 = v4811;
                    v5196 = v4812;
                    v5197 = v4813;
                }
                else
                {
                    uint v4840 = (((v4589.y * v4783) + (v4806 + v4796)) + ((v4589.y * v4782) * v4589.x));
                    float4 v4843 = v4706.Load(min((v4840 + (((v4589.x * v4726) * v4589.x) * v4589.y)), 134217727u));
                    uint v4845 = asuint(v4843.x);
                    bool v4849 = ((1u == ((v4845 >> 29u) & 1u)) | (4294967295u == v4845));
                    float v5157;
                    float v5158;
                    float v5159;
                    float v5160;
                    float v5161;
                    float v5162;
                    float v5163;
                    if (v4849)
                    {
                        v5157 = 0.0f;
                        v5158 = 0.0f;
                        v5159 = 0.0f;
                        v5160 = 0.0f;
                        v5161 = 0.0f;
                        v5162 = 0.0f;
                        v5163 = 0.0f;
                    }
                    else
                    {
                        uint v4852 = (v4726 << 4u);
                        uint v4855 = (131071u & v4845);
                        precise float v4859 = (v4802 * v4631);
                        precise float v4860 = (v4803 * v4631);
                        precise float v4862 = ((0.5f + float((v4806 + v4796))) * v4634);
                        uint v4865 = ((packedShifts >> 24u) & 12u);
                        uint v4866 = (2147483584u - v4865);
                        float4 v4869 = raw2.Load<float4>((min((1040u + v4852), v4866) + v4865));
                        float v4877 = raw2.Load<float>((min((v4852 + 1132u), v4866) + v4865));
                        float v4882 = exposureData.Load<float>((8u + ((packedShifts >> 12u) & 12u)));
                        float2 v4885 = raw2.Load<float2>((1360u + v4865));
                        uint v4889 = raw2.Load((1416u + v4865));
                        uint v4891 = (v4855 * 56u);
                        uint v4893 = ((packedShifts >> 18u) & 12u);
                        uint4 v4895 = raw5.Load4((v4891 + v4893));
                        uint v4900 = (v4889 + 2u);
                        float v4901 = float(v4889);
                        float v4904 = mad(v4869.w, mad(v4859, 2.0f, -1.0f), v4869.y);
                        float v4906 = mad(v4869.w, mad(v4860, 2.0f, -1.0f), v4869.x);
                        float v4907 = (v4776 + v4904);
                        float v4908 = mad(v4877, mad(v4862, 2.0f, -1.0f), v4869.z);
                        float v4909 = (v4778 + v4906);
                        float v4912 = (f16tof32((v4895.x >> 16u)) * asfloat(0x3f62dfcfu));
                        float v4914 = (f16tof32(v4895.x) * asfloat(0x3f62dfcfu));
                        float v4916 = (v4774 + v4908);
                        float v4917 = (v4904 - input.world.y);
                        float v4924 = mad(v4916, v4916, mad(v4909, v4909, (v4907 * v4907)));
                        float v4925 = rsqrt(v4924);
                        precise float v4926 = (-v4925);
                        precise float v4927 = (v4907 * v4926);
                        float v4929 = select((v4907 == 0.0f), 0.0f, v4927);
                        precise float v4931 = (v4909 * v4926);
                        float v4933 = select((v4909 == 0.0f), 0.0f, v4931);
                        precise float v4935 = (v4916 * v4925);
                        float v4937 = select((v4916 == 0.0f), 0.0f, v4935);
                        float v4938 = abs(v4933);
                        float v4939 = abs(v4929);
                        float v4941 = min(v4938, v4939);
                        float v4948 = sqrt((1.0f - abs(v4937)));
                        precise float v4949 = rcp((asfloat(0x1f800000u) + max(v4938, v4939)));
                        precise float v4950 = (v4941 * v4949);
                        float v4952 = select((v4941 == 0.0f), 0.0f, v4950);
                        float v4954 = mad(mad(v4952, asfloat(0xbccdf082u), asfloat(0x3d2ba368u)), v4952, asfloat(0x3db4962eu));
                        float v4956 = mad(mad(v4954, v4952, asfloat(0xbe7d450eu)), v4952, asfloat(0x3bc9c25au));
                        float v4957 = mad(v4956, v4952, asfloat(0x3f22dfbeu));
                        precise float v4958 = (-v4957);
                        float v4960 = mad(v4957, v4952, asfloat(0x36887c4bu));
                        bool v4963 = (-0.0f < v4937);
                        float v4965 = select((v4938 < v4939), mad(v4958, v4952, asfloat(0x3f7fffbcu)), v4960);
                        precise float v4966 = (-v4965);
                        float v4967 = mad(v4948, v4966, v4948);
                        uint4 v4975 = raw5.Load4(((v4891 + 16u) + v4893));
                        uint v4985 = (select(v4963, asuint(mad(v4966, v4948, 1.0f)), asuint(v4967)) ^ (2147483648u & asuint(v4933)));
                        uint v4987 = (select(v4963, asuint((1.0f - v4967)), asuint((v4965 * v4948))) ^ (2147483648u & asuint(v4929)));
                        float v4990 = mad(asfloat(v4985), 0.5f, 0.5f);
                        float v4992 = mad(asfloat(v4987), 0.5f, 0.5f);
                        uint4 v4995 = raw5.Load4(((v4891 + 32u) + v4893));
                        float v5002 = (v4885.x * mad(v4990, v4901, float((1u + (v4900 * (127u & v4845))))));
                        float v5003 = (v4885.y * mad(v4992, v4901, float((1u + (v4900 * (v4855 >> 7u))))));
                        float4 v5004 = v4707.GatherRed(probeSampler, float2(v5002, v5003));
                        uint2 v5011 = raw5.Load2(((v4891 + 48u) + v4893));
                        float v5015 = (f16tof32(v4895.y) * asfloat(0x3f62dfcfu));
                        float v5019 = (v4906 - input.world.x);
                        float v5020 = (v4908 - input.world.z);
                        float v5025 = mad(f16tof32((v4895.w >> 16u)), v4781, mad(f16tof32((v4895.z >> 16u)), v4795, v4912));
                        float v5031 = f16tof32(v4975.x);
                        float v5032 = mad(v5031, v4794, mad(f16tof32(v4895.z), v4795, mad(f16tof32((v4895.y >> 16u)), v4781, v4914)));
                        float v5037 = f16tof32((v4975.y >> 16u));
                        float v5038 = mad(v5037, v4781, mad(f16tof32(v4975.y), v4794, mad(f16tof32(v4895.w), v4795, v5015)));
                        float v5041 = mad(f16tof32((v4975.z >> 16u)), v4791, mad(f16tof32((v4975.x >> 16u)), v4794, v5025));
                        float v5045 = rsqrt(max(mad(v5020, v5020, mad(v5019, v5019, (v4917 * v4917))), asfloat(0x00800000u)));
                        float v5051 = sqrt(v4924);
                        float v5055 = f16tof32(v4995.x);
                        float v5056 = mad(v5055, v4772, mad(f16tof32((v4975.w >> 16u)), v4797, mad(f16tof32(v4975.z), v4791, v5032)));
                        float v5062 = mad(f16tof32((v4995.y >> 16u)), v4797, mad(f16tof32((v4995.x >> 16u)), v4772, v5041));
                        float v5066 = mad(f16tof32(v4995.w), v4789, mad(f16tof32(v4995.y), v4772, mad(f16tof32(v4975.w), v4791, v5038)));
                        float v5092 = max(0.0f, mad(f16tof32((v5011.x >> 16u)), v4790, mad(f16tof32((v4995.z >> 16u)), v4789, v5062)));
                        float v5096 = frac(mad(v4990, v4901, -0.5f));
                        float v5098 = select((v5096 >= 1.0f), asfloat(0x3f7fffffu), v5096);
                        float v5100 = select((max(0.0f, v5004.x) >= v5051), 1.0f, 0.0f);
                        float v5103 = select((max(0.0f, v5004.w) >= v5051), 1.0f, 0.0f);
                        float v5105 = (v4882 * max(0.0f, mad(f16tof32(v5011.x), v4790, mad(f16tof32(v4995.z), v4789, v5056))));
                        float v5107 = (v4882 * max(0.0f, mad(f16tof32(v5011.y), v4790, mad(f16tof32((v4995.w >> 16u)), v4797, v5066))));
                        float v5108 = (v4882 * v5092);
                        float v5110 = mad((select((max(0.0f, v5004.z) >= v5051), 1.0f, 0.0f) - v5103), v5098, v5103);
                        float v5112 = (0.25f + mad((v5045 * v5020), normalZ, mad((v5045 * v5019), normalX, ((v5045 * v4917) * normalY))));
                        uint v5115 = select((0u == (4u & (v4845 >> 29u))), ((v4845 >> 17u) & 4095u), 8189u);
                        float v5117 = frac(mad(v4992, v4901, -0.5f));
                        float v5120 = (mad(v5098, (select((max(0.0f, v5004.y) >= v5051), 1.0f, 0.0f) - v5100), v5100) - v5110);
                        float v5121 = (v4882 * v5015);
                        float v5123 = (v4882 * v4912);
                        float v5124 = (v4882 * v4914);
                        float v5125 = max(0.0f, mad(v5120, select((v5117 >= 1.0f), asfloat(0x3f7fffffu), v5117), v5110));
                        float v5126 = (v5125 * max(0.0f, (asfloat(0x3f4ccccdu) * v5112)));
                        float v5140;
                        if (v4770)
                        {
                            float v5138 = select(((8189u != v5115) & (0u != v5115)), (v5126 * v4792), (v5126 * v4793));
                            v5140 = v5138;
                        }
                        else
                        {
                            float v5131 = select(v4804, v5126, (v5126 * select((v4750 == v5115), 1.0f, 0.0f)));
                            v5140 = v5131;
                        }
                        precise float v5144 = (log2(v5105) * 0.5f);
                        precise float v5145 = (log2(v5108) * 0.5f);
                        precise float v5146 = (log2(v5107) * 0.5f);
                        float v5147 = exp2(v5144);
                        float v5148 = exp2(v5145);
                        float v5149 = exp2(v5146);
                        float v5154 = select((asfloat(0x3e4ccccdu) > v5140), ((asfloat(0x41c7ffffu) * (v5140 * v5140)) * v5140), v5140);
                        v5157 = v5149;
                        v5158 = v5148;
                        v5159 = v5147;
                        v5160 = v5121;
                        v5161 = v5123;
                        v5162 = v5124;
                        v5163 = v5154;
                    }
                    float v5166 = (v4801 * select((v4806 != 0u), v4748, v4749));
                    float v5167 = (v5166 * v5163);
                    uint v5170 = asuint(mad(v5166, v5163, asfloat(v4807)));
                    uint v5173 = asuint(mad(v5167, v5159, asfloat(v4813)));
                    uint v5176 = asuint(mad(v5167, v5158, asfloat(v4812)));
                    uint v5179 = asuint(mad(v5167, v5157, asfloat(v4811)));
                    uint v5182 = asuint(mad(v5167, v5162, asfloat(v4810)));
                    uint v5185 = asuint(mad(v5167, v5161, asfloat(v4809)));
                    uint v5188 = asuint(mad(v5167, v5160, asfloat(v4808)));
                    v5191 = v5170;
                    v5192 = v5188;
                    v5193 = v5185;
                    v5194 = v5182;
                    v5195 = v5179;
                    v5196 = v5176;
                    v5197 = v5173;
                }
            }
            else
            {
                v5191 = v4807;
                v5192 = v4808;
                v5193 = v4809;
                v5194 = v4810;
                v5195 = v4811;
                v5196 = v4812;
                v5197 = v4813;
            }
            uint v5198 = (v4806 + 1u);
            bool v5199 = (v5198 == 2u);
            if (v5199)
            {
                break;
            }
            v4806 = v5198;
            v4807 = v5191;
            v4808 = v5192;
            v4809 = v5193;
            v4810 = v5194;
            v4811 = v5195;
            v4812 = v5196;
            v4813 = v5197;
        }
        v5202 = v5191;
        v5203 = v5192;
        v5204 = v5193;
        v5205 = v5194;
        v5206 = v5195;
        v5207 = v5196;
        v5208 = v5197;
    }
    else
    {
        v5202 = 0u;
        v5203 = 0u;
        v5204 = 0u;
        v5205 = 0u;
        v5206 = 0u;
        v5207 = 0u;
        v5208 = 0u;
    }
    uint v5210 = QuadReadAcrossX(v5208);
    uint v5211 = QuadReadAcrossX(v5207);
    uint v5212 = QuadReadAcrossX(v5206);
    uint v5213 = QuadReadAcrossX(v5205);
    uint v5214 = QuadReadAcrossX(v5204);
    float v5217 = (asfloat(v5210) + asfloat(v5208));
    float v5221 = (asfloat(v5211) + asfloat(v5207));
    float v5225 = (asfloat(v5212) + asfloat(v5206));
    uint v5227 = QuadReadAcrossX(v5203);
    float v5230 = (asfloat(v5213) + asfloat(v5205));
    uint v5232 = QuadReadAcrossX(v5202);
    float v5235 = (asfloat(v5214) + asfloat(v5204));
    uint v5237 = QuadReadAcrossY(asuint(v5217));
    float v5240 = (asfloat(v5227) + asfloat(v5203));
    uint v5242 = QuadReadAcrossY(asuint(v5221));
    float v5245 = (asfloat(v5232) + asfloat(v5202));
    uint v5247 = QuadReadAcrossY(asuint(v5225));
    float v5249 = (asfloat(v5237) + v5217);
    uint v5250 = QuadReadAcrossY(asuint(v5235));
    float v5252 = (asfloat(v5242) + v5221);
    uint v5253 = QuadReadAcrossY(asuint(v5230));
    uint v5254 = QuadReadAcrossY(asuint(v5245));
    uint v5255 = QuadReadAcrossY(asuint(v5240));
    float v5257 = (asfloat(v5247) + v5225);
    float v5259 = (asfloat(v5250) + v5235);
    float v5261 = (asfloat(v5253) + v5230);
    float v5263 = (asfloat(v5254) + v5245);
    float v5265 = (asfloat(v5255) + v5240);
    bool v5266 = (0.0f < v5263);
    precise float v5267 = rcp(v5263);
    precise float v5268 = (v5267 * v5249);
    float v5271 = select(v5266, select((v5249 == 0.0f), 0.0f, v5268), v5249);
    precise float v5272 = (v5267 * v5252);
    float v5275 = select(v5266, select((v5252 == 0.0f), 0.0f, v5272), v5252);
    precise float v5276 = (v5267 * v5257);
    float v5279 = select(v5266, select((v5257 == 0.0f), 0.0f, v5276), v5257);
    precise float v5280 = (v5267 * v5261);
    float v5283 = select(v5266, select((v5261 == 0.0f), 0.0f, v5280), v5261);
    precise float v5284 = (v5267 * v5259);
    float v5287 = select(v5266, select((v5259 == 0.0f), 0.0f, v5284), v5259);
    precise float v5288 = (v5267 * v5265);
    float v5291 = select(v5266, select((v5265 == 0.0f), 0.0f, v5288), v5265);
    float v5293 = (v5275 * v5275);
    float v5294 = (v5271 * v5271);
    float v5295 = (v5279 * v5279);
    float v5297 = saturate((asfloat(0x419ffffeu) * (asfloat(0xbf733333u) + v4753)));
    bool v5300 = ((v4750 != 0u) | (!(0.0f < v5297) | v4734));
    float v5420;
    float v5421;
    float v5422;
    float v5423;
    float v5424;
    float v5425;
    float v5426;
    if (v5300)
    {
        v5420 = v5294;
        v5421 = v5295;
        v5422 = v5293;
        v5423 = v5283;
        v5424 = v5287;
        v5425 = v5291;
        v5426 = v5240;
    }
    else
    {
        float v5302 = (asfloat(0x3f82fc67u) * normalY);
        float v5303 = (asfloat(0x3f82fc67u) * normalX);
        float v5304 = (asfloat(0x3f82fc67u) * normalZ);
        float v5306 = (asfloat(0x3f5bab79u) * normalX);
        float v5309 = exposureData.Load<float>((8u + ((packedShifts >> 12u) & 12u)));
        float3 v5314 = raw2.Load<float3>((1996u + ((packedShifts >> 24u) & 12u)));
        float v5318 = mad(v5314.z, input.world.x, v5314.x);
        float v5319 = mad(v5314.z, input.world.y, v5314.y);
        float4 v5322 = v1079.SampleLevel(samp0, float3(v5318, v5319, 0.0f), 0.0f);
        float4 v5327 = v1079.SampleLevel(samp0, float3(v5318, v5319, 1.0f), 0.0f);
        float4 v5332 = v1079.SampleLevel(samp0, float3(v5318, v5319, 2.0f), 0.0f);
        float4 v5337 = v1079.SampleLevel(samp0, float3(v5318, v5319, 3.0f), 0.0f);
        float4 v5342 = v1079.SampleLevel(samp0, float3(v5318, v5319, 4.0f), 0.0f);
        float4 v5347 = v1079.SampleLevel(samp0, float3(v5318, v5319, 5.0f), 0.0f);
        float4 v5352 = v1079.SampleLevel(samp0, float3(v5318, v5319, 6.0f), 0.0f);
        float v5356 = (asfloat(0x3f62dfcfu) * v5322.z);
        float v5357 = (asfloat(0x3f62dfcfu) * v5322.y);
        float v5358 = (asfloat(0x3f62dfcfu) * v5322.x);
        precise float v5367 = (-(normalY * normalY));
        float v5369 = (v5306 * normalZ);
        float v5374 = (asfloat(0x3edbab79u) * mad(normalX, normalX, v5367));
        float v5375 = mad(v5337.z, v5369, mad(v5332.w, v5303, mad(v5332.z, v5304, mad(v5327.z, v5302, v5356))));
        float v5376 = mad(v5337.y, v5369, mad(v5332.y, v5304, mad(v5327.w, v5303, mad(v5327.y, v5302, v5357))));
        float v5377 = mad(v5337.x, v5369, mad(v5332.x, v5304, mad(v5327.x, v5302, mad(v5322.w, v5303, v5358))));
        float v5378 = ((asfloat(0x3f5bab79u) * normalY) * normalZ);
        float v5379 = (v5306 * normalY);
        precise float v5384 = (-v5287);
        float v5385 = mad(select((v5357 == 0.0f), 0.0f, v5357), v5309, v5384);
        precise float v5386 = (-v5283);
        float v5391 = mad((normalZ * normalZ), asfloat(0x3f3e3d6fu), asfloat(0xbe7da73eu));
        precise float v5392 = (-v5291);
        float v5397 = mad(v5385, v5297, v5287);
        float v5398 = mad(mad(v5356, v5309, v5392), v5297, v5291);
        float v5402 = mad(mad(v5358, v5309, v5386), v5297, v5283);
        float v5403 = (v5309 * mad(v5352.x, v5391, mad(v5347.x, v5379, mad(v5342.x, v5378, mad(v5337.w, v5374, v5377)))));
        float v5404 = (v5309 * mad(v5352.y, v5391, mad(v5347.y, v5379, mad(v5342.w, v5374, mad(v5342.y, v5378, v5376)))));
        float v5405 = (v5309 * mad(v5352.z, v5391, mad(v5347.w, v5374, mad(v5347.z, v5379, mad(v5342.z, v5378, v5375)))));
        precise float v5409 = (-v5294);
        precise float v5411 = (-v5293);
        precise float v5413 = (-v5295);
        float v5415 = mad((max(0.0f, v5403) + v5409), v5297, v5294);
        float v5416 = mad((max(0.0f, v5404) + v5411), v5297, v5293);
        float v5417 = mad((max(0.0f, v5405) + v5413), v5297, v5295);
        v5420 = v5415;
        v5421 = v5417;
        v5422 = v5416;
        v5423 = v5402;
        v5424 = v5397;
        v5425 = v5398;
        v5426 = v5385;
    }
    // This depth comparison is first needed by reflection. Keep its result
    // out of the light and probe loops.
    Texture2D<float4> surfaceDepth = ResourceDescriptorHeap[viewSlot(drawTables.x, 209u)];
    float layerDepth = surfaceDepth.Load(int3(pixelX, pixelY, 0u)).y;
    bool sameLayer = false;
    if (asuint(layerDepth) != 0u)
    {
        float2 projection = depthData.Load<float2>(8u + ((packedShifts >> 14u) & 12u));
        precise float invDepth = rcp((projection.y + 1.0f) - layerDepth);
        precise float tolerance = asfloat(0x3c23d70au) * input.position.w;
        sameLayer = abs(mad(invDepth, -projection.x, input.position.w)) <= tolerance;
    }
    float v5436;
    if (sameLayer)
    {
        v5436 = 1.0f;
    }
    else
    {
        float v5432 = raw2.Load<float>((2008u + ((packedShifts >> 24u) & 12u)));
        v5436 = v5432;
    }
    uint v5437 = select(sameLayer, 1u, 0u);
    uint v5438 = QuadReadAcrossX(v5437);
    uint v5439 = (v5438 & v5437);
    uint v5440 = QuadReadAcrossY(v5439);
    bool v5442 = (0u == (v5439 & v5440));
    float v6118;
    float v6119;
    float v6120;
    uint v6121;
    uint v6122;
    float v6123;
    if (v5442)
    {

        // Trace the reflected direction.
        precise float v5446 = (-v524);
        Texture2DArray<float4> v5448 = ResourceDescriptorHeap[viewSlot(drawTables.x, 192u)];
        bool v5453 = (asfloat(0x3f7d70a4u) > asfloat((2147483647u & asuint(normalZ))));
        float4 v5456 = v5448.Load(int4((63u & uint(int(input.position.x))), (63u & uint(int(input.position.y))), 0u, 0u));
        float v5458 = select(v5453, 0.0f, 1.0f);
        float v5460 = (v5458 * normalY);
        float v5461 = select(v5453, 1.0f, 0.0f);
        float v5462 = (normalY * v5461);
        precise float v5463 = (-(v5458 * normalZ));
        float v5464 = mad(v5461, normalX, v5463);
        float v5469 = rsqrt(max(mad(v5460, v5460, mad(v5464, v5464, (v5462 * v5462))), asfloat(0x00800000u)));
        float v5470 = (v5464 * v5469);
        float v5471 = (v5460 * v5469);
        precise float v5472 = (-v5462);
        float v5473 = (v5469 * v5472);
        precise float v5477 = (-(v5470 * normalZ));
        float v5478 = mad(v5471, normalY, v5477);
        precise float v5480 = (-(v5471 * normalX));
        float v5481 = mad(v5473, normalZ, v5480);
        precise float v5482 = (-v520);
        precise float v5485 = (-(v5473 * normalY));
        float v5486 = mad(v5470, normalX, v5485);
        precise float v5487 = (-v528);
        float v5488 = mad(v5471, v5487, mad(v5470, v5482, (v5446 * v5473)));
        float v5490 = mad(v5486, v5487, mad(v5481, v5482, (v5446 * v5478)));
        float v5492 = (v5490 * v729);
        float v5494 = (v5488 * v729);
        float v5496 = rsqrt(mad(v593, v593, mad(v5488, v5488, (v5490 * v5490))));
        precise float v5497 = (v5492 * v5496);
        float v5499 = select((v5492 == 0.0f), 0.0f, v5497);
        precise float v5500 = (v5494 * v5496);
        float v5502 = select((v5494 == 0.0f), 0.0f, v5500);
        precise float v5503 = (v5496 * v593);
        float v5505 = select((v593 == 0.0f), 0.0f, v5503);
        float v5511 = rsqrt(max(mad(v5505, v5505, mad(v5502, v5502, (v5499 * v5499))), asfloat(0x00800000u)));
        float v5512 = frac(v5456.x);
        float v5516 = (v5502 * v5511);
        uint v5518 = (15u & uint(mad(16.0f, select((v5512 >= 1.0f), asfloat(0x3f7fffffu), v5512), float(v797))));
        float v5519 = (v5499 * v5511);
        float v5524 = mad(v5516, v5516, (v5519 * v5519));
        float v5525 = float(reversebits(v5518));
        float v5527 = (v5511 * v5505);
        bool v5528 = (0.0f < v5524);
        float v5529 = rsqrt(v5524);
        precise float v5530 = (-v5529);
        precise float v5531 = (v5519 * v5530);
        float v5534 = select(v5528, select((v5519 == 0.0f), 0.0f, v5531), 1.0f);
        precise float v5535 = (v5529 * v5516);
        float v5538 = select(v5528, select((v5516 == 0.0f), 0.0f, v5535), 0.0f);
        float v5540 = sqrt((0.0625f * (0.5f + float(v5518))));
        float v5541 = (1.0f + v5527);
        precise float v5545 = (-trunc((asfloat(0x2f800000u) * v5525)));
        float v5546 = mad(asfloat(0x2f800000u), v5525, v5545);
        float v5549 = ((v5546 - round(v5546)) * asfloat(0x40c90fdbu));
        float v5552 = (cos(v5549) * v5540);
        precise float v5554 = (-v5552);
        float v5555 = mad(v5554, v5552, 1.0f);
        float v5559 = mad(sqrt(v5555), mad(v5541, -0.5f, 1.0f), ((v5540 * (0.5f * v5541)) * sin(v5549)));
        precise float v5561 = (-v5559);
        precise float v5566 = (-((v5538 * v5527) * v5559));
        float v5569 = sqrt(max(0.0f, mad(v5561, v5559, v5555)));
        precise float v5571 = (-(v5534 * v5519));
        float v5576 = (mad(v5569, v5516, mad(v5552, v5534, v5566)) * v729);
        float v5578 = (mad(v5569, v5519, mad((v5534 * v5527), v5559, (v5552 * v5538))) * v729);
        float v5581 = max(0.0f, mad(v5559, mad(v5538, v5516, v5571), (v5569 * v5527)));
        float v5586 = mad(v5581, normalY, mad(v5578, v5481, (v5576 * v5470)));
        float v5587 = mad(v5581, normalX, mad(v5578, v5478, (v5576 * v5473)));
        float v5588 = mad(v5581, normalZ, mad(v5578, v5486, (v5576 * v5471)));
        float v5593 = rsqrt(max(mad(v5588, v5588, mad(v5587, v5587, (v5586 * v5586))), asfloat(0x00800000u)));
        float v5594 = (v5593 * v5586);
        float v5595 = (v5593 * v5587);
        float v5596 = (v5593 * v5588);
        float v5600 = mad(mad(v528, v5596, mad(v524, v5595, (v520 * v5594))), -2.0f, -0.0f);
        float v5601 = mad(v5600, v5594, v520);
        float v5602 = mad(v5600, v5595, v524);
        float v5603 = mad(v5600, v5596, v528);
        float v5608 = rsqrt(max(mad(v5603, v5603, mad(v5602, v5602, (v5601 * v5601))), asfloat(0x00800000u)));
        float v5609 = (v5602 * v5608);
        float v5611 = (v5601 * v5608);
        float v5612 = (v5603 * v5608);
        float v5613 = abs(v5609);
        float v5614 = abs(v5611);
        float v5616 = min(v5613, v5614);
        precise float v5620 = rcp((asfloat(0x1f800000u) + max(v5613, v5614)));
        precise float v5621 = (v5616 * v5620);
        float v5623 = select((v5616 == 0.0f), 0.0f, v5621);
        float v5625 = mad(mad(v5623, asfloat(0xbccdf082u), asfloat(0x3d2ba368u)), v5623, asfloat(0x3db4962eu));
        float v5627 = mad(mad(v5625, v5623, asfloat(0xbe7d450eu)), v5623, asfloat(0x3bc9c25au));
        float v5630 = mad(v5627, v5623, asfloat(0x3f22dfbeu));
        float v5631 = sqrt((1.0f - abs(v5612)));
        precise float v5633 = (-v5630);
        float v5634 = mad(v5633, v5623, asfloat(0x3f7fffbcu));
        bool v5635 = (0.0f > v5612);
        float v5636 = select((v5613 < v5614), v5634, mad(v5630, v5623, asfloat(0x36887c4bu)));
        precise float v5637 = (-v5636);
        float v5638 = mad(v5631, v5637, v5631);
        float v5642 = (v5636 * v5631);
        uint v5644 = (select(v5635, asuint(mad(v5637, v5631, 1.0f)), asuint(v5638)) ^ (2147483648u & asuint(v5609)));
        float v5646 = mad(asfloat(v5644), 0.5f, 0.5f);
        uint reflectionIteration;
        uint v5649;
        uint v5650;
        uint v5651;
        uint v5652;
        reflectionIteration = 0u;
        v5649 = 0u;
        v5650 = v4627;
        v5651 = v4638;
        v5652 = v4621;
        [loop]
        while (true)
        {
            bool v5664 = ((abs(asfloat(v5650)) <= 1.0f) & ((abs(asfloat(v5651)) <= 1.0f) & (abs(asfloat(v5652)) <= 1.0f)));
            bool v5665 = ((v4751 <= v5649) | v5664);
            if (v5665)
            {
                break;
            }
            uint v5667 = (v5649 + 1u);
            uint v5668 = (v5667 << 4u);
            uint v5672 = ((packedShifts >> 24u) & 12u);
            uint v5673 = (2147483584u - v5672);
            float4 v5676 = raw2.Load<float4>((min((v5668 + 1200u), v5673) + v5672));
            float v5683 = raw2.Load<float>((min((v5668 + 1292u), v5673) + v5672));
            uint v5686 = asuint(mad(v5676.w, input.world.x, v5676.x));
            uint v5688 = asuint(mad(v5676.w, input.world.y, v5676.y));
            uint v5690 = asuint(mad(v5683, input.world.z, v5676.z));
            uint v5691 = (reflectionIteration + 1u);
            bool v5692 = (v5691 < 128u);
            if (!(v5692))
            {
                discard;
                return (Targets)0;
            }
            reflectionIteration = v5691;
            v5649 = v5667;
            v5650 = v5690;
            v5651 = v5688;
            v5652 = v5686;
        }
        float v5694 = float(v4589.x);
        float v5710 = asfloat((select(v5635, asuint((1.0f - v5638)), asuint(v5642)) ^ (2147483648u & asuint(v5611))));
        float v5711 = mad(v5710, 0.5f, 0.5f);
        float v5712 = mad(v5694, mad(asfloat(v5652), 0.5f, 0.5f), -0.5f);
        float v5713 = frac(v5712);
        float v5715 = select((v5713 >= 1.0f), asfloat(0x3f7fffffu), v5713);
        float v5720 = max(asfloat((2147483647u & v5652)), asfloat((2147483647u & v5651)));
        float v5722 = mad(v5694, mad(asfloat(v5651), 0.5f, 0.5f), -0.5f);
        float v5724 = frac(v5722);
        float v5726 = select((v5724 >= 1.0f), asfloat(0x3f7fffffu), v5724);
        float v5728 = mad(float(v4589.y), mad(asfloat(v5650), 0.5f, 0.5f), -0.5f);
        float v5729 = frac(v5728);
        float v5731 = select((v5729 >= 1.0f), asfloat(0x3f7fffffu), v5729);
        float v5733 = (1.0f - v5731);
        uint v5734 = uint(float(v5649));
        bool v5736 = ((v4751 != v5734) | (1.0f > max(v5720, asfloat((2147483647u & v5650)))));
        uint v6055;
        uint v6056;
        uint v6057;
        uint v6058;
        if (v5736)
        {
            uint v5744 = WaveGetLaneIndex();
            bool v5747 = (v4750 == 8191u);
            precise float v5748 = (-input.world.z);
            float v5749 = (v5748 - v4717);
            precise float v5750 = (-input.world.y);
            float v5751 = (v5750 - v4709);
            precise float v5752 = (-input.world.x);
            float v5753 = (v5752 - v4724);
            uint v5754 = uint(int(floor(v5728)));
            uint v5755 = (v797 + v5744);
            bool v5756 = (v4750 == 8190u);
            uint v5757 = (1u & v5755);
            uint v5758 = ((v5755 >> 1u) & 1u);
            uint v5759 = (v5757 + uint(int(floor(v5712))));
            uint v5760 = (v5758 + uint(int(floor(v5722))));
            float v5765 = (1.0f - v516);
            uint v5766 = (v5760 | v5759);
            float v5769 = (select((1u == v5758), v5726, (1.0f - v5726)) * select((1u == v5757), v5715, (1.0f - v5715)));
            float v5770 = (0.5f + float(v5760));
            float v5771 = (0.5f + float(v5759));
            uint v5773;
            uint v5774;
            uint v5775;
            uint v5776;
            uint v5777;
            v5773 = 0u;
            v5774 = 0u;
            v5775 = 0u;
            v5776 = 0u;
            v5777 = 0u;
            uint v6047;
            uint v6048;
            uint v6049;
            uint v6050;
            [loop]
            while (true)
            {

                // Second filtered lookup.
                bool v5780 = (int(4294967295u) < int((v5766 | (v5773 + v5754))));
                if (v5780)
                {
                    uint2 v5787 = raw2.Load2((1420u + ((packedShifts >> 24u) & 12u)));
                    bool v5793 = ((int(v5787.x) <= int(v5760)) | (int(v5787.x) <= int(v5759)));
                    bool v5794 = ((int(v5787.y) <= int((v5773 + v5754))) | v5793);
                    if (v5794)
                    {
                        v6047 = v5774;
                        v6048 = v5775;
                        v6049 = v5776;
                        v6050 = v5777;
                    }
                    else
                    {
                        uint v5804 = (((v4589.y * v5760) + (v5773 + v5754)) + ((v4589.y * v5759) * v4589.x));
                        float4 v5807 = v4706.Load(min((v5804 + (((v4589.x * v5734) * v4589.x) * v4589.y)), 134217727u));
                        uint v5809 = asuint(v5807.x);
                        bool v5813 = ((1u == ((v5809 >> 29u) & 1u)) | (4294967295u == v5809));
                        float v6025;
                        float v6026;
                        float v6027;
                        float v6028;
                        if (v5813)
                        {
                            v6025 = 0.0f;
                            v6026 = 0.0f;
                            v6027 = 0.0f;
                            v6028 = 0.0f;
                        }
                        else
                        {
                            uint v5816 = (v5734 << 4u);
                            precise float v5824 = (v5770 * v4631);
                            precise float v5825 = (v5771 * v4631);
                            precise float v5827 = ((0.5f + float((v5773 + v5754))) * v4634);
                            float v5831 = exposureData.Load<float>((8u + ((packedShifts >> 12u) & 12u)));
                            uint v5834 = ((packedShifts >> 24u) & 12u);
                            uint v5835 = (2147483584u - v5834);
                            float4 v5838 = raw2.Load<float4>((min((1040u + v5816), v5835) + v5834));
                            float v5846 = raw2.Load<float>((min((v5816 + 1132u), v5835) + v5834));
                            uint v5850 = raw2.Load((1384u + v5834));
                            float2 v5853 = raw2.Load<float2>((1360u + v5834));
                            uint v5857 = raw2.Load((1416u + v5834));
                            float v5862 = float((1u + ((v5857 + 2u) * ((131071u & v5809) >> 7u))));
                            float v5863 = mad(v5838.w, mad(v5824, 2.0f, -1.0f), v5838.y);
                            float v5864 = mad(v5838.w, mad(v5825, 2.0f, -1.0f), v5838.x);
                            float v5865 = mad(v5846, mad(v5827, 2.0f, -1.0f), v5838.z);
                            float v5866 = (v5751 + v5863);
                            float v5867 = (v5753 + v5864);
                            float v5868 = (v5749 + v5865);
                            float v5869 = (v5863 - input.world.y);
                            float v5870 = (v5864 - input.world.x);
                            float v5872 = (v5865 - input.world.z);
                            float v5876 = mad(v5868, v5868, mad(v5867, v5867, (v5866 * v5866)));
                            float v5878 = rsqrt(v5876);
                            float v5879 = sqrt(v5876);
                            precise float v5880 = (-v5878);
                            precise float v5881 = (v5866 * v5880);
                            float v5883 = select((v5866 == 0.0f), 0.0f, v5881);
                            precise float v5885 = (v5867 * v5880);
                            float v5887 = select((v5867 == 0.0f), 0.0f, v5885);
                            precise float v5889 = (v5868 * v5878);
                            float v5891 = select((v5868 == 0.0f), 0.0f, v5889);
                            float v5893 = rsqrt(max(mad(v5872, v5872, mad(v5870, v5870, (v5869 * v5869))), asfloat(0x00800000u)));
                            float v5894 = abs(v5887);
                            float v5895 = abs(v5883);
                            float v5897 = min(v5894, v5895);
                            precise float v5904 = rcp((asfloat(0x1f800000u) + max(v5894, v5895)));
                            precise float v5907 = (v5897 * v5904);
                            float v5909 = select((v5897 == 0.0f), 0.0f, v5907);
                            float v5911 = mad(mad(v5909, asfloat(0xbccdf082u), asfloat(0x3d2ba368u)), v5909, asfloat(0x3db4962eu));
                            float v5913 = mad(mad(v5911, v5909, asfloat(0xbe7d450eu)), v5909, asfloat(0x3bc9c25au));
                            float v5916 = mad(v5913, v5909, asfloat(0x3f22dfbeu));
                            float v5917 = sqrt((1.0f - abs(v5891)));
                            precise float v5918 = (-v5916);
                            float v5920 = mad(v5916, v5909, asfloat(0x36887c4bu));
                            bool v5922 = (-0.0f < v5891);
                            float v5924 = select((v5894 < v5895), mad(v5918, v5909, asfloat(0x3f7fffbcu)), v5920);
                            precise float v5925 = (-v5924);
                            float v5926 = mad(v5917, v5925, v5917);
                            uint v5939 = (select(v5922, asuint(mad(v5925, v5917, 1.0f)), asuint(v5926)) ^ (2147483648u & asuint(v5887)));
                            float v5940 = float(v5857);
                            uint v5941 = (select(v5922, asuint((1.0f - v5926)), asuint((v5924 * v5917))) ^ (2147483648u & asuint(v5883)));
                            float v5942 = float((1u + ((v5857 + 2u) * (127u & v5809))));
                            float v5944 = mad(asfloat(v5939), 0.5f, 0.5f);
                            float v5947 = mad(asfloat(v5941), 0.5f, 0.5f);
                            float v5952 = (v5853.x * mad(v5940, v5646, v5942));
                            float v5954 = (v5853.y * mad(v5947, v5940, v5862));
                            float4 v5955 = v4707.GatherRed(probeSampler, float2((v5853.x * mad(v5944, v5940, v5942)), v5954));
                            uint v5961 = min((v5850 & 134217727u), 606782u);
                            Texture2D<float4> v5963 = ResourceDescriptorHeap[v5961];
                            float4 v5964 = v5963.SampleLevel(linearSampler, float2(v5952, (v5853.y * mad(v5940, v5711, v5862))), 0.0f);
                            float v5977 = frac(mad(v5944, v5940, -0.5f));
                            float v5979 = select((v5977 >= 1.0f), asfloat(0x3f7fffffu), v5977);
                            float v5982 = select((max(0.0f, v5955.w) >= v5879), 1.0f, 0.0f);
                            float v5986 = select((max(0.0f, v5955.x) >= v5879), 1.0f, 0.0f);
                            float v5988 = mad((select((max(0.0f, v5955.z) >= v5879), 1.0f, 0.0f) - v5982), v5979, v5982);
                            float v5989 = frac(mad(v5947, v5940, -0.5f));
                            uint v5994 = select((0u == (4u & (v5809 >> 29u))), ((v5809 >> 17u) & 4095u), 8189u);
                            float v5995 = (mad(v5979, (select((max(0.0f, v5955.y) >= v5879), 1.0f, 0.0f) - v5986), v5986) - v5988);
                            float v5997 = (v5831 * v5964.z);
                            float v6000 = (v5831 * v5964.x);
                            float v6001 = max(0.0f, mad(v5995, select((v5989 >= 1.0f), asfloat(0x3f7fffffu), v5989), v5988));
                            float v6002 = (v5831 * v5964.y);
                            float v6003 = (v6001 * max(0.0f, mad((v5893 * v5872), normalZ, mad((v5893 * v5870), normalX, ((v5893 * v5869) * normalY)))));
                            float v6017;
                            if (v5747)
                            {
                                float v6015 = select(((8189u != v5994) & (0u != v5994)), (v516 * v6003), (v6003 * v5765));
                                v6017 = v6015;
                            }
                            else
                            {
                                float v6008 = select(v5756, v6003, (v6003 * select((v4750 == v5994), 1.0f, 0.0f)));
                                v6017 = v6008;
                            }
                            float v6022 = select((asfloat(0x3e4ccccdu) > v6017), ((asfloat(0x41c7ffffu) * (v6017 * v6017)) * v6017), v6017);
                            v6025 = v5997;
                            v6026 = v6002;
                            v6027 = v6000;
                            v6028 = v6022;
                        }
                        float v6031 = (v5769 * select((v5773 != 0u), v5731, v5733));
                        float v6032 = (v6031 * v6028);
                        uint v6035 = asuint(mad(v6031, v6028, asfloat(v5774)));
                        uint v6038 = asuint(mad(v6032, v6027, asfloat(v5777)));
                        uint v6041 = asuint(mad(v6032, v6026, asfloat(v5776)));
                        uint v6044 = asuint(mad(v6032, v6025, asfloat(v5775)));
                        v6047 = v6035;
                        v6048 = v6044;
                        v6049 = v6041;
                        v6050 = v6038;
                    }
                }
                else
                {
                    v6047 = v5774;
                    v6048 = v5775;
                    v6049 = v5776;
                    v6050 = v5777;
                }
                uint v6051 = (v5773 + 1u);
                bool v6052 = (v6051 == 2u);
                if (v6052)
                {
                    break;
                }
                v5773 = v6051;
                v5774 = v6047;
                v5775 = v6048;
                v5776 = v6049;
                v5777 = v6050;
            }
            v6055 = v6047;
            v6056 = v6048;
            v6057 = v6049;
            v6058 = v6050;
        }
        else
        {
            v6055 = 0u;
            v6056 = 0u;
            v6057 = 0u;
            v6058 = 0u;
        }
        uint v6059 = QuadReadAcrossX(v6058);
        uint v6060 = QuadReadAcrossX(v6055);
        uint v6061 = QuadReadAcrossX(v6057);
        uint v6062 = QuadReadAcrossX(v6056);
        float v6065 = (asfloat(v6059) + asfloat(v6058));
        float v6069 = (asfloat(v6060) + asfloat(v6055));
        float v6073 = (asfloat(v6061) + asfloat(v6057));
        float v6077 = (asfloat(v6062) + asfloat(v6056));
        uint v6079 = QuadReadAcrossY(asuint(v6065));
        uint v6080 = QuadReadAcrossY(asuint(v6069));
        uint v6081 = QuadReadAcrossY(asuint(v6073));
        uint v6082 = QuadReadAcrossY(asuint(v6077));
        float v6084 = (asfloat(v6079) + v6065);
        float v6086 = (asfloat(v6081) + v6073);
        float v6088 = (asfloat(v6080) + v6069);
        float v6090 = (asfloat(v6082) + v6077);
        bool v6091 = (0.0f < v6088);
        precise float v6092 = rcp(v6088);
        precise float v6093 = (v6092 * v6084);
        precise float v6097 = (v6092 * v6086);
        float v6100 = select(v6091, select((v6086 == 0.0f), 0.0f, v6097), v6086);
        precise float v6101 = (v6092 * v6090);
        float v6104 = select(v6091, select((v6090 == 0.0f), 0.0f, v6101), v6090);
        float v6108 = passFlags.Load<float>((8u + ((packedShifts >> 10u) & 12u)));
        float v6111 = (v5436 * mad(asfloat(0xbf666666u), v6108, 1.0f));
        uint v6113 = asuint((v6111 * select(v6091, select((v6084 == 0.0f), 0.0f, v6093), v6084)));
        float v6114 = (v6111 * v6100);
        uint v6116 = asuint((v6111 * v6104));
        v6118 = v6100;
        v6119 = v6104;
        v6120 = v6111;
        v6121 = v6113;
        v6122 = v6116;
        v6123 = v6114;
    }
    else
    {
        v6118 = normalX;
        v6119 = normalZ;
        v6120 = input.world.z;
        v6121 = v5439;
        v6122 = v5440;
        v6123 = v5426;
    }

    // The last quad exchange has completed. No remaining sample uses
    // implicit gradients. Only surviving lanes contribute to either target.
    if (!covered) discard;
    float v6152;
    float v6153;
    uint v6154;
    uint v6155;
    float v6156;
    if (sameLayer)
    {
        Texture2D<float4> v6128 = ResourceDescriptorHeap[viewSlot(drawTables.x, 154u)];
        float2 v6132 = depthData.Load<float2>((76u + ((packedShifts >> 14u) & 12u)));
        float v6136 = exposureData.Load<float>(((packedShifts >> 12u) & 12u));
        float4 v6142 = v6128.SampleLevel(samp5, float2((v6132.x * input.position.x), (v6132.y * input.position.y)), 0.0f);
        uint v6147 = asuint((v6136 * v6142.x));
        float v6148 = (v6136 * v6142.y);
        uint v6150 = asuint((v6136 * v6142.z));
        v6152 = v6142.x;
        v6153 = v6142.z;
        v6154 = v6147;
        v6155 = v6150;
        v6156 = v6148;
    }
    else
    {
        v6152 = v6118;
        v6153 = v6119;
        v6154 = v6121;
        v6155 = v6122;
        v6156 = v6123;
    }
    Texture2D<float4> v6161 = ResourceDescriptorHeap[viewSlot(drawTables.x, 214u)];
    Texture3D<float4> v6162 = ResourceDescriptorHeap[viewSlot(drawTables.x, 134u)];
    Texture3D<float4> v6163 = ResourceDescriptorHeap[viewSlot(drawTables.x, 195u)];
    float v6164 = (saturate(v561) * input.basis1.w);
    float4 v6168 = materialRows[10u];
    precise float v6170 = rcp(v742.x);
    float v6172 = (asfloat(0x3ea2f983u) * v4578.z);
    precise float v6178 = (input.position.w * v6170);
    float v6183 = mad((v6172 * (1.0f - v4721)), v5420, v4549);
    float v6184 = mad((v6172 * (1.0f - v4716)), v5421, v4554);
    float2 v6188 = depthData.Load<float2>((76u + ((packedShifts >> 14u) & 12u)));
    uint v6192 = ((packedShifts >> 24u) & 12u);
    float2 v6194 = raw2.Load<float2>((592u + v6192));
    float4 v6198 = raw2.Load<float4>((1872u + v6192));
    float v6203 = mad((v6172 * (1.0f - v4647)), v5422, v4552);
    float v6204 = ((asfloat(0x3da2f983u) * v5424) + v4556);
    float v6205 = ((asfloat(0x3da2f983u) * v5425) + v4555);
    float v6209 = ((asfloat(0x3da2f983u) * v5423) + v4557);
    float v6215 = (1.0f - v6164);
    float v6216 = exp2(((asfloat(0xbfb8aa3bu) * v567) * v1081));
    precise float v6220 = (v6188.x * input.position.x);
    float v6221 = v6220;
    precise float v6223 = (v6188.y * input.position.y);
    float v6224 = v6223;
    float v6225 = exp2(((asfloat(0xbfb8aa3bu) * v572) * v1081));
    float v6226 = ((1.0f - v6168.z) * v6215);
    float4 v6231 = v6161.SampleLevel(samp5, float2(v6221, v6224), 0.0f);
    precise float v6236 = (1.0f - v6216);
    float v6238 = exp2(((asfloat(0xbfb8aa3bu) * v577) * v1081));
    precise float v6239 = (1.0f - v6225);
    precise float v6243 = (v6194.x * log2(mad(saturate(select((input.position.w == 0.0f), 0.0f, v6178)), v6194.y, 1.0f)));
    float v6246 = select((v6194.x == 0.0f), 0.0f, v6243);
    precise float v6247 = rcp(max(asfloat(0x358637bdu), v567));
    precise float v6250 = (-v4721);
    float4 v6252 = v6162.SampleLevel(probeSampler, float3(v6221, v6224, v6246), 0.0f);
    float v6256 = v6252.x;
    float v6257 = v6252.z;
    float4 v6258 = v6163.SampleLevel(probeSampler, float3(v6221, v6224, v6246), 0.0f);
    precise float v6262 = rcp(max(asfloat(0x358637bdu), v572));
    precise float v6263 = (1.0f - v6238);
    precise float v6264 = (-v4647);
    float v6266 = (mad(v6226, (v6205 - v6184), v6184) * v6164);
    float v6267 = (((v6209 * v564) * v6236) * v6247);
    precise float v6268 = rcp(max(asfloat(0x358637bdu), v577));
    float v6275 = (((v6204 * v570) * v6239) * v6262);
    precise float v6276 = (-v4716);
    float v6280 = (mad(v6226, (v6204 - v6203), v6203) * v6164);
    float v6281 = (((v6205 * v575) * v6263) * v6268);
    float v6287 = (mad(v6226, (v6209 - v6183), v6183) * v6164);
    float v6288 = (v6215 * v1082);
    float v6290 = mad(v6198.z, saturate(mad(input.position.w, v6198.x, v6198.y)), v6198.w);
    float v6291 = (mad(v6156, v4647, v4551) * v1082);
    float v6295 = (mad(asfloat(v6154), v4721, v4550) * v1082);
    float v6300 = (mad(asfloat(v6155), v4716, v4553) * v1082);
    float v6306 = mad(v6291, v6290, mad(v6288, v6275, (v6280 * v676)));
    float v6307 = mad(mad(mad(v6216, mad(v6250, v1082, 1.0f), -1.0f), v1082, 1.0f), v6215, -1.0f);
    float v6308 = mad(mad(mad(v6225, mad(v6264, v1082, 1.0f), -1.0f), v1082, 1.0f), v6215, -1.0f);
    float v6309 = mad(mad(mad(v6238, mad(v6276, v1082, 1.0f), -1.0f), v1082, 1.0f), v6215, -1.0f);
    float v6310 = (asfloat(0x3f372474u) * (mad(v6291, v6290, mad(v6288, v6275, v6280)) * input.basis1.w));
    float v6311 = mad(v6295, v6290, mad(v6288, v6267, (v6287 * v675)));
    float v6312 = mad(v6300, v6290, mad(v6288, v6281, (v6266 * v677)));
    float v6315 = mad(v6307, input.basis1.w, 1.0f);
    float v6316 = v6315;
    float v6317 = mad(v6308, input.basis1.w, 1.0f);
    float v6318 = v6317;
    float v6319 = mad(v6309, input.basis1.w, 1.0f);
    float v6320 = v6319;
    float v6321 = mad(asfloat(0x3e59999au), (mad(v6295, v6290, mad(v6288, v6267, v6287)) * input.basis1.w), v6310);
    float v6323 = mad(asfloat(0x3d93a92au), (mad(v6300, v6290, mad(v6288, v6281, v6266)) * input.basis1.w), v6321);
    float v6325 = max(max(v6315, v6317), v6319);
    float v6326 = v6231.x;
    bool v6328 = isfinite(v6231.x);
    float v6372;
    float v6373;
    float v6374;
    float v6375;
    float v6376;
    float v6377;
    if (v6328)
    {
        Texture2D<float4> v6333 = ResourceDescriptorHeap[viewSlot(drawTables.x, 194u)];
        Texture2D<float4> v6334 = ResourceDescriptorHeap[viewSlot(drawTables.x, 144u)];
        float4 v6336 = v6333.SampleLevel(linearSampler, float2(v6221, v6224), 0.0f);
        float v6341 = exposureData.Load<float>(((packedShifts >> 12u) & 12u));
        float4 v6343 = v6334.SampleLevel(linearSampler, float2(v6221, v6224), 0.0f);
        precise float v6347 = rcp(input.position.w);
        float v6348 = abs((v6326 - input.position.w));
        precise float v6349 = (v6348 * v6347);
        float v6353 = saturate((10.0f * select((v6348 == 0.0f), 0.0f, v6349)));
        precise float v6354 = (-v6341);
        float v6361 = mad(v6353, mad(v6336.x, v6354, v6258.x), (v6341 * v6336.x));
        float v6363 = mad(v6353, mad(v6336.y, v6354, v6258.y), (v6341 * v6336.y));
        float v6365 = mad(v6353, mad(v6354, v6336.z, v6258.z), (v6341 * v6336.z));
        float v6367 = mad((v6252.z - v6343.z), v6353, v6343.z);
        float v6368 = mad((v6252.y - v6343.y), v6353, v6343.y);
        float v6369 = mad((v6252.x - v6343.x), v6353, v6343.x);
        v6372 = v6369;
        v6373 = v6368;
        v6374 = v6367;
        v6375 = v6361;
        v6376 = v6363;
        v6377 = v6365;
    }
    else
    {
        v6372 = v6256;
        v6373 = v6252.y;
        v6374 = v6257;
        v6375 = v6258.x;
        v6376 = v6258.y;
        v6377 = v6258.z;
    }
    precise float v6394 = (-(v6375 * (v6307 * input.basis1.w)));
    float v6396 = mad((v6311 * input.basis1.w), v6372, v6394);
    precise float v6397 = (-(v6376 * (v6308 * input.basis1.w)));
    float v6399 = mad((v6306 * input.basis1.w), v6373, v6397);
    float v6400 = mad(asfloat(0x3d93a92au), v6377, mad(asfloat(0x3e59999au), v6375, (asfloat(0x3f372474u) * v6376)));
    precise float v6402 = (-(v6377 * (v6309 * input.basis1.w)));
    float v6403 = mad((v6312 * input.basis1.w), v6374, v6402);
    float v6409 = mad(max(max(v6372, v6373), v6374), v6323, (v6400 * (1.0f - v6325)));
    float exposure = exposureData.Load<float>(4u + ((packedShifts >> 12u) & 12u));
    // Mask before multiply, preserving the result for exceptional exposure.
    output.color = exposure * select(masked, float4(0, 0, 0, 0), float4(v6396, v6399, v6403, v6409));
    output.blend = select(masked, float4(1, 1, 1, 1), float4(v6316, v6318, v6320, v6325));
    return output;
}
