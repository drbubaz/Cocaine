// Classified volumetric gather, 90f66a7ce8cd6085. Block and scalar numbers
// retain the translated DXIL IDs for cross-checking the nested marches.
// 64 DWORDs: 8 constants, 4 root CBVs, 4 root SRVs, t252, 38 tables and one UAV bundle.
// ud[4:5] table bases, ud[6] raw view shifts, ud[7] dispatch base. No USER_ZERO.
// Shift fields 0..3 are t128..131, fields 15 and 14 are table t0 and t1.
// Keep CBV (0,100) on the heap path for computed offsets, and (1,16:17)
// there because all eight promoted UAV slots are occupied.

Buffer<float4> srv2 : register(t2, space2);
Buffer<float4> srv34 : register(t34, space2);
ByteAddressBuffer sceneData : register(t128, space1);
ByteAddressBuffer skyData : register(t129, space1);
ByteAddressBuffer exposureData : register(t130, space1);
ByteAddressBuffer materialData : register(t0, space2);
ByteAddressBuffer frameData : register(t1, space2);
ByteAddressBuffer cameraData : register(t131, space1);
ByteAddressBuffer tables : register(t252, space1);
RWTexture2D<float4> uav2 : register(u2, space2);
RWTexture2D<float4> uav3 : register(u3, space2);
RWTexture2D<float4> uav4 : register(u4, space2);
RWTexture2D<float4> uav5 : register(u5, space2);
RWTexture2D<float4> uav6 : register(u6, space2);
RWTexture2D<float4> uav7 : register(u7, space2);
RWTexture3D<float4> uav0 : register(u0, space2);
RWTexture3D<float4> uav1 : register(u1, space2);
SamplerComparisonState smp7 : register(s7, space0);
SamplerState smp0 : register(s0, space0);
SamplerState smp1 : register(s1, space0);
SamplerState smp2 : register(s2, space0);
SamplerState smp3 : register(s3, space0);
SamplerState smp4 : register(s4, space0);
SamplerState smp5 : register(s5, space0);
SamplerState smp6 : register(s6, space0);
Texture1D<float4> srv26 : register(t26, space2);
Texture2D<float4> srv12 : register(t12, space2);
Texture2D<float4> srv14 : register(t14, space2);
Texture2D<float4> srv19 : register(t19, space2);
Texture2D<float4> srv20 : register(t20, space2);
Texture2D<float4> srv21 : register(t21, space2);
Texture2D<float4> srv27 : register(t27, space2);
Texture2D<float4> srv30 : register(t30, space2);
Texture2D<float4> srv31 : register(t31, space2);
Texture2D<float4> srv5 : register(t5, space2);
Texture2D<float4> srv35 : register(t35, space2);
Texture2D<float4> srv36 : register(t36, space2);
Texture2D<float4> srv37 : register(t37, space2);
Texture2D<float4> srv8 : register(t8, space2);
Texture2D<float4> srv9 : register(t9, space2);
Texture2D<float4> srv10 : register(t10, space2);
Texture2D<float4> srv11 : register(t11, space2);
Texture2D<uint4> srv32 : register(t32, space2);
Texture2DArray<float4> srv13 : register(t13, space2);
Texture2DArray<float4> srv16 : register(t16, space2);
Texture2DArray<float4> srv33 : register(t33, space2);
Texture3D<float4> srv3 : register(t3, space2);
Texture3D<float4> srv15 : register(t15, space2);
Texture3D<float4> srv17 : register(t17, space2);
Texture3D<float4> srv18 : register(t18, space2);
Texture3D<float4> srv4 : register(t4, space2);
Texture3D<float4> srv22 : register(t22, space2);
Texture3D<float4> srv23 : register(t23, space2);
Texture3D<float4> srv24 : register(t24, space2);
Texture3D<float4> srv25 : register(t25, space2);
Texture3D<float4> srv28 : register(t28, space2);
Texture3D<float4> srv29 : register(t29, space2);
Texture3D<float4> srv6 : register(t6, space2);
Texture3D<uint4> srv7 : register(t7, space2);
cbuffer CB0 : register(b0, space0) { float4 cb0[2]; };
cbuffer CB128 : register(b128, space1) { float4 cb128[4096]; };
cbuffer CB129 : register(b129, space1) { float4 cb129[4096]; };
cbuffer CB130 : register(b130, space1) { float4 cb130[4096]; };
cbuffer CB131 : register(b131, space1) { float4 cb131[4096]; };
// The source repeats word 32 through word 64.
static const uint codeWords[33] = {
    0u, 2u, 1u, 3u, 0u, 0u, 0u, 1056964608u,
    0u, 0u, 0u, 1056964608u, 0u, 0u, 0u, 1056964608u,
    1056964608u, 1056964608u, 0u, 1056964608u, 0u, 1056964608u, 0u, 1056964608u,
    1056964608u, 1056964608u, 1056964608u, 1056964608u, 0u, 0u, 0u, 3212902400u,
    3214868480u
};

// The source clamps each dword independently. Aligned addresses at or above
// the limit read the same first word for all components, including at uint wrap.
uint4 lightRow(ByteAddressBuffer lights, uint address)
{
    const uint limit = 0x7fffffc0u;
    uint4 row = lights.Load4(min(address, limit));
    return address >= limit ? row.xxxx : row;
}

// Keep the translated zero guards and operation order, including for depth zero.
uint volumeSlice(precise float depth, precise float invRange, precise float scale, precise float bias)
{
    precise float normalized = depth == 0.0f ? 0.0f : depth * invRange;
    precise float logDepth = log2(mad(saturate(normalized), bias, 1.0f));
    precise float slice = scale == 0.0f ? 0.0f : scale * logDepth;
    return uint(int(slice));
}

[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    precise float v261 = 0.0f;
    precise float v392 = 0.0f;
    precise float v479 = 0.0f;
    precise float v673 = 0.0f, v674 = 0.0f, v675 = 0.0f, v676 = 0.0f, v677 = 0.0f, v678 = 0.0f, v679 = 0.0f, v680 = 0.0f;
    precise float v681 = 0.0f, v682 = 0.0f, v683 = 0.0f, v684 = 0.0f, v686 = 0.0f, v687 = 0.0f, v688 = 0.0f, v689 = 0.0f, v690 = 0.0f, v691 = 0.0f, v693 = 0.0f;
    precise float v694 = 0.0f, v695 = 0.0f, v696 = 0.0f, v698 = 0.0f, v699 = 0.0f;
    precise float v752 = 0.0f, v753 = 0.0f, v754 = 0.0f;
    precise float v940 = 0.0f, v941 = 0.0f;
    precise float v988 = 0.0f, v989 = 0.0f;
    precise float v1064 = 0.0f;
    precise float v1133 = 0.0f;
    precise float v1202 = 0.0f;
    precise float v1271 = 0.0f;
    precise float v1315 = 0.0f, v1316 = 0.0f, v1317 = 0.0f, v1318 = 0.0f, v1319 = 0.0f, v1320 = 0.0f, v1321 = 0.0f, v1322 = 0.0f, v1323 = 0.0f, v1324 = 0.0f, v1325 = 0.0f;
    precise float v1326 = 0.0f, v1327 = 0.0f, v1328 = 0.0f, v1329 = 0.0f;
    precise float v1364 = 0.0f, v1365 = 0.0f;
    precise float v1439 = 0.0f, v1440 = 0.0f, v1441 = 0.0f, v1442 = 0.0f, v1443 = 0.0f, v1444 = 0.0f;
    precise float v1445 = 0.0f, v1446 = 0.0f, v1447 = 0.0f, v1448 = 0.0f, v1449 = 0.0f, v1450 = 0.0f, v1451 = 0.0f, v1452 = 0.0f;
    precise float v1508 = 0.0f, v1509 = 0.0f;
    precise float v1575 = 0.0f, v1580 = 0.0f;
    precise float v1656 = 0.0f, v1657 = 0.0f, v1658 = 0.0f, v1659 = 0.0f, v1660 = 0.0f, v1661 = 0.0f, v1662 = 0.0f, v1663 = 0.0f, v1664 = 0.0f;
    precise float v1665 = 0.0f, v1666 = 0.0f, v1667 = 0.0f, v1668 = 0.0f, v1669 = 0.0f, v1670 = 0.0f, v1671 = 0.0f, v1672 = 0.0f, v1673 = 0.0f, v1674 = 0.0f, v1675 = 0.0f, v1676 = 0.0f;
    precise float v1677 = 0.0f, v1687 = 0.0f, v1688 = 0.0f, v1689 = 0.0f, v1690 = 0.0f, v1691 = 0.0f, v1692 = 0.0f, v1693 = 0.0f, v1694 = 0.0f, v1695 = 0.0f, v1696 = 0.0f, v1697 = 0.0f;
    precise float v1698 = 0.0f, v1699 = 0.0f, v1700 = 0.0f, v1701 = 0.0f, v1702 = 0.0f, v1703 = 0.0f, v1704 = 0.0f, v1705 = 0.0f, v1706 = 0.0f, v1707 = 0.0f, v1708 = 0.0f;
    precise float v2003 = 0.0f;
    precise float v2085 = 0.0f;
    precise float v2086 = 0.0f, v2087 = 0.0f, v2088 = 0.0f, v2089 = 0.0f, v2090 = 0.0f, v2091 = 0.0f, v2092 = 0.0f, v2093 = 0.0f, v2094 = 0.0f, v2095 = 0.0f, v2096 = 0.0f, v2097 = 0.0f;
    precise float v2098 = 0.0f, v2099 = 0.0f, v2100 = 0.0f, v2101 = 0.0f, v2102 = 0.0f, v2103 = 0.0f, v2104 = 0.0f, v2105 = 0.0f;
    precise float v2112 = 0.0f, v2113 = 0.0f, v2116 = 0.0f, v2117 = 0.0f, v2118 = 0.0f, v2119 = 0.0f, v2121 = 0.0f, v2122 = 0.0f, v2123 = 0.0f;
    precise float v2124 = 0.0f, v2125 = 0.0f, v2126 = 0.0f, v2127 = 0.0f, v2128 = 0.0f, v2129 = 0.0f, v2137 = 0.0f, v2138 = 0.0f, v2139 = 0.0f, v2140 = 0.0f, v2141 = 0.0f, v2142 = 0.0f;
    precise float v2143 = 0.0f, v2144 = 0.0f, v2145 = 0.0f, v2146 = 0.0f, v2147 = 0.0f, v2148 = 0.0f, v2149 = 0.0f, v2150 = 0.0f, v2151 = 0.0f, v2152 = 0.0f, v2153 = 0.0f, v2154 = 0.0f;
    precise float v2155 = 0.0f, v2156 = 0.0f, v2157 = 0.0f, v2158 = 0.0f, v2168 = 0.0f, v2169 = 0.0f, v2170 = 0.0f, v2171 = 0.0f, v2172 = 0.0f, v2173 = 0.0f, v2174 = 0.0f, v2175 = 0.0f;
    precise float v2176 = 0.0f, v2177 = 0.0f, v2178 = 0.0f, v2179 = 0.0f, v2180 = 0.0f, v2181 = 0.0f, v2182 = 0.0f, v2183 = 0.0f, v2184 = 0.0f, v2185 = 0.0f, v2186 = 0.0f, v2187 = 0.0f;
    precise float v2188 = 0.0f, v2189 = 0.0f;
    precise float v2399 = 0.0f, v2400 = 0.0f, v2401 = 0.0f, v2402 = 0.0f, v2403 = 0.0f, v2404 = 0.0f;
    precise float v2456 = 0.0f, v2457 = 0.0f, v2458 = 0.0f, v2459 = 0.0f;
    precise float v2766 = 0.0f;
    precise float v2792 = 0.0f;
    precise float v2809 = 0.0f;
    precise float v2826 = 0.0f;
    precise float v2862 = 0.0f;
    precise float v2888 = 0.0f;
    precise float v2905 = 0.0f;
    precise float v2953 = 0.0f, v2954 = 0.0f, v2955 = 0.0f;
    precise float v2976 = 0.0f, v2977 = 0.0f, v2981 = 0.0f, v2982 = 0.0f;
    precise float v2983 = 0.0f, v2987 = 0.0f, v2998 = 0.0f, v2999 = 0.0f, v3000 = 0.0f, v3009 = 0.0f, v3010 = 0.0f, v3011 = 0.0f;
    precise float v3026 = 0.0f, v3027 = 0.0f;
    precise float v3049 = 0.0f;
    precise float v3075 = 0.0f;
    precise float v3092 = 0.0f;
    precise float v3121 = 0.0f, v3122 = 0.0f, v3130 = 0.0f, v3139 = 0.0f;
    precise float v3153 = 0.0f, v3154 = 0.0f, v3167 = 0.0f, v3168 = 0.0f;
    precise float v3397 = 0.0f, v3398 = 0.0f, v3399 = 0.0f;
    precise float v3419 = 0.0f, v3420 = 0.0f, v3421 = 0.0f;
    precise float v3455 = 0.0f, v3456 = 0.0f, v3457 = 0.0f;
    precise float v3660 = 0.0f, v3661 = 0.0f, v3662 = 0.0f;
    precise float v3663 = 0.0f;
    precise float v3758 = 0.0f;
    precise float v3789 = 0.0f;
    precise float v3820 = 0.0f;
    precise float v3851 = 0.0f;
    precise float v3857 = 0.0f, v3858 = 0.0f, v3859 = 0.0f;
    precise float v3891 = 0.0f, v3892 = 0.0f, v3893 = 0.0f;
    precise float v3982 = 0.0f, v3983 = 0.0f, v3984 = 0.0f;
    precise float v4080 = 0.0f;
    precise float v4142 = 0.0f;
    precise float v4194 = 0.0f, v4195 = 0.0f, v4196 = 0.0f, v4197 = 0.0f, v4198 = 0.0f, v4199 = 0.0f;
    precise float v4230 = 0.0f;
    precise float v4233 = 0.0f, v4236 = 0.0f, v4239 = 0.0f, v4243 = 0.0f;
    precise float v4251 = 0.0f, v4253 = 0.0f, v4254 = 0.0f, v4256 = 0.0f, v4258 = 0.0f;
    precise float v4260 = 0.0f, v4261 = 0.0f, v4262 = 0.0f;
    precise float v4346 = 0.0f;
    precise float v4390 = 0.0f, v4402 = 0.0f, v4414 = 0.0f, v4415 = 0.0f, v4416 = 0.0f, v4417 = 0.0f, v4418 = 0.0f, v4419 = 0.0f;
    precise float v4420 = 0.0f, v4421 = 0.0f, v4422 = 0.0f, v4423 = 0.0f, v4424 = 0.0f, v4426 = 0.0f, v4427 = 0.0f, v4428 = 0.0f, v4429 = 0.0f, v4430 = 0.0f, v4431 = 0.0f, v4432 = 0.0f;
    precise float v4433 = 0.0f, v4434 = 0.0f, v4435 = 0.0f, v4436 = 0.0f, v4437 = 0.0f;
    precise float v4577 = 0.0f;
    precise float v4578 = 0.0f, v4579 = 0.0f, v4580 = 0.0f, v4581 = 0.0f, v4582 = 0.0f, v4583 = 0.0f, v4584 = 0.0f, v4585 = 0.0f;
    precise float v4617 = 0.0f, v4618 = 0.0f, v4619 = 0.0f;
    uint v393 = 0u;
    uint v480 = 0u;
    uint v671 = 0u, v685 = 0u, v697 = 0u;
    uint v1576 = 0u, v1577 = 0u, v1581 = 0u;
    uint v1582 = 0u;
    uint v1678 = 0u, v1709 = 0u;
    uint v1898 = 0u;
    uint v1899 = 0u, v1900 = 0u;
    uint v2572 = 0u, v2587 = 0u;
    uint v2614 = 0u, v2642 = 0u, v2670 = 0u;
    uint v2776 = 0u;
    uint v2872 = 0u;
    uint v2975 = 0u, v2996 = 0u, v2997 = 0u, v3006 = 0u, v3007 = 0u, v3008 = 0u;
    uint v3025 = 0u, v3059 = 0u;
    uint v3131 = 0u, v3138 = 0u, v3140 = 0u, v3150 = 0u, v3151 = 0u, v3152 = 0u, v3155 = 0u;
    uint v3159 = 0u, v3160 = 0u, v3161 = 0u, v3162 = 0u, v3163 = 0u, v3164 = 0u, v3165 = 0u, v3166 = 0u, v3169 = 0u;
    uint v3204 = 0u, v3205 = 0u, v3206 = 0u, v3222 = 0u, v3223 = 0u;
    uint v3224 = 0u, v3226 = 0u, v3227 = 0u, v3228 = 0u, v3231 = 0u, v3232 = 0u, v3233 = 0u, v3234 = 0u, v3235 = 0u, v3236 = 0u, v3240 = 0u;
    uint v3241 = 0u, v3242 = 0u, v3243 = 0u, v3244 = 0u, v3245 = 0u;
    uint v3659 = 0u, v4193 = 0u;
    uint v4345 = 0u, v4381 = 0u, v4382 = 0u;
    uint v4425 = 0u, v4476 = 0u, v4477 = 0u;

    // Dispatch one 8 by 4 tile per group.
    uint v1 = gid.x;
    uint4 v4 = asuint(cb0[1u]);
    uint v5 = v4.w;
    uint v6 = v1 + v5;
    uint v10 = gi;
    uint v11 = gi;
    uint v12 = v10 & 7u;
    uint v13 = (v11 >> 3u) & 0x3u;
    precise float4 v16 = cb128[27u];
    precise float v17 = v16.x;
    precise float v18 = v16.y;
    uint4 v19 = asuint(cb128[151u]);
    uint v20 = v19.x;
    uint v21 = v19.y;
    uint v25 = v4.z; // Root constants are already wave-uniform.
    uint v27 = (v25 >> 4u) & 12u;
    uint v40 = (v25 & 3u) << 2u;
    uint v62 = min(v20 * v21 * 7u + v6, 134217727u);
    precise float4 v63 = srv34.Load(v62);
    precise float3 cameraZ = cameraData.Load<float3>(40u + v27);
    precise float2 cameraSize = cameraData.Load<float2>(68u + v27);
    uint2 sceneSize = sceneData.Load2(900u + v40);
    precise float3 cameraX = cameraData.Load<float3>(16u + v27);
    precise float3 cameraY = cameraData.Load<float3>(28u + v27);
    precise float v64 = WaveReadLaneFirst(v63.x);
    uint v65 = asuint(v64);
    uint v66 = v65 << 3u;
    uint v67 = (v65 >> 8u) & 0xffu;
    uint v68 = v66 & 2040u;
    uint v69 = v67 << 2u;
    uint v70 = v69 + v13;
    uint v71 = v68 + v12;
    uint v72 = v70 << 1u;
    precise float4 v75 = srv10.Load(int3(v71, v70, 0u));
    precise float v76 = v75.x;
    precise float v77 = v75.y;
    uint v78 = v71 << 1u;
    uint v80 = (v71 / 3u) << 1u;
    uint v82 = (v70 / 3u) << 1u;
    uint v83 = 1u | v72;
    uint v84 = 1u | v78;
    uint v85 = v80 >> 1u;
    uint v86 = v82 >> 1u;
    uint v87 = v80;
    uint v88 = v87 + v85;
    uint v89 = v82;
    uint v90 = v89 + v86;
    precise float4 v91 = srv10.Load(int3(v88, v90, 0u));
    uint v92 = 1u + v88;
    precise float v93 = v91.y;
    precise float4 v94 = srv10.Load(int3(v92, v90, 0u));
    uint v95 = 2u + v88;
    uint v96 = 1u + v90;
    uint v97 = 2u + v90;
    precise float v98 = v94.y;
    precise float4 v99 = srv10.Load(int3(v95, v90, 0u));
    precise float v100 = v99.y;
    precise float4 v101 = srv10.Load(int3(v88, v96, 0u));
    precise float v102 = v101.y;
    precise float4 v103 = srv10.Load(int3(v92, v96, 0u));
    precise float v104 = v103.y;
    precise float4 v105 = srv10.Load(int3(v88, v97, 0u));
    uint v106 = uint(v76);
    bool v107 = 1u == v106;
    bool v108 = 2u == v106;
    bool v109 = 3u == v106;
    bool v110 = v108 || v107;
    uint v111 = v110 ? v84 : v78;
    bool v112 = v109 || v108;
    uint v113 = v112 ? v83 : v72;
    precise float v114 = v105.y;
    precise float4 v115 = srv10.Load(int3(v95, v96, 0u));
    precise float v116 = v115.y;
    precise float4 v117 = srv10.Load(int3(v92, v97, 0u));
    precise float v118 = v117.y;
    precise float4 v119 = srv10.Load(int3(v95, v97, 0u));
    precise float2 v34 = WaveReadLaneFirst(cameraSize);
    precise float v35 = v34.x;
    precise float v36 = v34.y;
    uint2 v42 = WaveReadLaneFirst(sceneSize);
    uint v57 = v42.x - 1u;
    uint v59 = v42.y - 1u;
    uint v120 = v111; // v109 excludes both cases that select v84.
    precise float v121 = float(v113);
    precise float v122 = v119.y;
    precise float v123 = max(0.0f, v93);
    precise float v124 = float(v120);
    precise float v125 = 0.5f + v121;
    precise float v126 = max(v123, v98);
    precise float v127 = max(v126, v100);
    precise float v128 = 0.5f + v124;
    precise float v129 = v18 * v125;
    precise float v130 = max(v127, v102);
    precise float v131 = max(v130, v104);
    precise float v132 = v17 * v128;
    precise float v133 = v36 * v129;
    precise float v134 = v35 * v132;
    uint v135 = uint(v133);
    precise float v136 = mad(v132, 2.0f, -1.0f);
    uint v137 = uint(v134);
    uint v138 = v135 >> 4u;
    uint v139 = 15u & v135;
    uint v140 = min(v57, v137);
    uint v141 = min(v59, v138);
    uint4 v144 = srv32.Load(int3(v140, v141, 0u));
    precise float3 v29 = WaveReadLaneFirst(cameraZ);
    precise float v30 = v29.x;
    precise float v31 = v29.y;
    precise float v32 = v29.z;
    precise float3 v46 = WaveReadLaneFirst(cameraX);
    precise float v47 = v46.x;
    precise float v48 = v46.y;
    precise float v49 = v46.z;
    precise float3 v51 = WaveReadLaneFirst(cameraY);
    precise float v52 = v51.x;
    precise float v53 = v51.y;
    precise float v54 = v51.z;
    uint v145 = v144.x;
    precise float v146 = max(v131, v116);
    precise float v147 = max(v146, v114);
    precise float v148 = mad(v129, -2.0f, 1.0f);
    precise float v149 = max(v147, v118);
    precise float v150 = max(v149, v122);
    precise float v151 = mad(v148, v48, v49);
    precise float v152 = mad(v148, v53, v54);
    precise float v153 = mad(v148, v31, v32);
    uint v154 = 1u << v139;
    precise float v155 = mad(v47, v136, v151);
    precise float v156 = mad(v52, v136, v152);
    precise float v157 = mad(v30, v136, v153);
    uint v158 = v145 & v154;
    bool v159 = 0u != v158;
    if (v159)
    {
        // block 235
        precise float4 v238 = srv35.GatherRed(smp0, float2(v132, v129));
        precise float v239 = v238.x;
        precise float v240 = v238.y;
        precise float v241 = v238.z;
        precise float v242 = v238.w;
        precise float v243 = min(v239, v240);
        precise float v244 = min(v243, v241);
        precise float v245 = min(v244, v242);
        bool v246 = 0.0f < v245;
        if (v246)
        {
            // block 248
            uint v249 = 8u + v27;
            precise float4 v250 = float4(WaveReadLaneFirst(cameraData.Load<float2>(v249)), 0.0f, 0.0f);
            precise float v251 = v250.x;
            precise float v252 = v250.y;
            precise float v253 = v252 + 1.0f;
            precise float v254 = v253 - v245;
            precise float v255 = 1.0f / v254;
            precise float v256 = v251 * v255;
            bool v257 = v251 == 0.0f;
            precise float v258 = v257 ? 0.0f : v256;
            precise float v259 = max(0.0f, v258);
            v261 = v259;
        }
        else
        {
            // block 247
            v261 = 0.0f;
        }
    }
    else
    {
        // block 234
        v261 = 0.0f;
    }
    // block 260
    precise float v268 = v156 * v156;
    precise float v269 = mad(v155, v155, v268);
    precise float v270 = mad(v157, v157, v269);
    precise float v271 = 4.0f * v270;
    bool v272 = 0.0f == v270;
    precise float4 v273 = cb131[12u];
    precise float v274 = v273.x;
    precise float v275 = v273.y;
    precise float v276 = v273.z;
    uint v277 = v25;
    uint v278 = v277 & 12u;
    uint v279 = 600u + v278;
    precise float4 v280 = float4(WaveReadLaneFirst(skyData.Load<float2>(v279)), 0.0f, 0.0f);
    precise float v281 = v280.x;
    precise float v282 = v280.y;
    precise float4 v283 = cb128[62u];
    precise float v284 = v283.x;
    precise float v285 = v283.y;
    precise float v286 = v283.z;
    uint4 v287 = asuint(cb128[145u]);
    uint v288 = v287.z;
    precise float v289 = 0.0f - v274;
    precise float v290 = -v275;
    precise float v291 = v290 - v282;
    precise float v292 = -v274;
    precise float v293 = v292 - v281;
    precise float v294 = asfloat(v288);
    precise float v295 = v294 - v276;
    precise float v296 = v285 + v294;
    precise float v297 = v291 * v291;
    precise float v298 = v293 * v293;
    precise float v299 = v295 * v295;
    precise float v300 = v291 * v156;
    precise float v301 = v296 * v296;
    precise float v302 = 0.0f - v276;
    precise float v303 = v297 + v298;
    precise float v304 = 0.0f - v275;
    precise float v305 = mad(v293, v155, v300);
    precise float v306 = v299 + v303;
    precise float v307 = mad(v295, v157, v305);
    precise float v308 = v307 * 2.0f;
    precise float v309 = v306 - v301;
    precise float v310 = v309 * v271;
    precise float v311 = -v310;
    precise float v312 = mad(v308, v308, v311);
    bool v313 = 0.0f > v312;
    bool v314 = v313 || v272;
    precise float v315 = sqrt(v312);
    precise float v316 = v270 + v270;
    precise float v317 = 1.0f / v316;
    precise float v318 = -v308;
    precise float v319 = v318 - v315;
    precise float v320 = v315 - v308;
    precise float v321 = v319 * v317;
    bool v322 = v319 == 0.0f;
    precise float v323 = v322 ? 0.0f : v321;
    precise float v324 = v314 ? -1.0f : v323;
    precise float v325 = v320 * v317;
    bool v326 = v320 == 0.0f;
    precise float v327 = v326 ? 0.0f : v325;
    precise float v328 = v314 ? -1.0f : v327;
    precise float v329 = asfloat(0xba83126fu) * v276;
    bool v330 = v302 == 0.0f;
    precise float v331 = v330 ? 0.0f : v329;
    precise float v332 = asfloat(0xba83126fu) * v274;
    bool v333 = v289 == 0.0f;
    precise float v334 = v333 ? 0.0f : v332;
    precise float v335 = asfloat(0xba83126fu) * v275;
    bool v336 = v304 == 0.0f;
    precise float v337 = v336 ? 0.0f : v335;
    precise float4 v338 = cb130[2u];
    precise float v339 = v338.x;
    precise float v340 = v338.y;
    precise float v341 = v338.z;
    precise float v342 = v338.w;
    precise float v343 = v331 - v342;
    precise float v344 = v334 - v340;
    precise float v345 = v337 - v341;
    precise float v346 = v339 + v343;
    precise float v347 = v344 * v344;
    precise float v348 = v345 * v345;
    precise float v349 = v345 * v156;
    precise float v350 = v346 * v346;
    precise float v351 = v348 + v347;
    precise float v352 = v339 * v339;
    precise float v353 = mad(v344, v155, v349);
    precise float v354 = v350 + v351;
    precise float v355 = mad(v346, v157, v353);
    precise float v356 = v355 * 2.0f;
    precise float v357 = v354 - v352;
    precise float v358 = v357 * v271;
    precise float v359 = -v358;
    precise float v360 = mad(v356, v356, v359);
    bool v361 = 0.0f > v360;
    bool v362 = v361 || v272;
    precise float v363 = sqrt(v360);
    precise float v364 = -v356;
    precise float v365 = v364 - v363;
    precise float v366 = v363 - v356;
    precise float v367 = v366 * v317;
    bool v368 = v366 == 0.0f;
    precise float v369 = v368 ? 0.0f : v367;
    precise float v370 = v365 * v317;
    bool v371 = v365 == 0.0f;
    precise float v372 = v371 ? 0.0f : v370;
    precise float v373 = 1000.0f * v369;
    precise float v374 = v362 ? -1000.0f : v373;
    precise float v375 = 1000.0f * v372;
    precise float v376 = v362 ? -1000.0f : v375;
    bool v377 = 0.0f < v376;
    bool v378 = 0.0f < v374;
    bool v379 = v378 && v377;
    if (v379)
    {
        // block 382
        uint v383 = 56u + v27;
        precise float4 v384 = float4(WaveReadLaneFirst(cameraData.Load<float>(v383)), 0.0f, 0.0f, 0.0f);
        precise float v385 = v384.x;
        bool v386 = v385 < v77;
        precise float v387 = min(v77, v376);
        precise float v388 = min(v387, v374);
        precise float v389 = v386 ? v388 : v374;
        uint v390 = v386 ? 0u : 1u;
        v392 = v389;
        v393 = v390;
    }
    else
    {
        // block 380
        uint v381 = asuint(v376);
        v392 = v374;
        v393 = v381;
    }
    // block 391
    uint4 v394 = asuint(cb128[150u]);
    uint v398 = v394.w;
    uint v400 = v4.x;
    uint v403 = v379 ? v393 : 1u;
    bool v404 = 0u != v403;
    precise float v405 = max(v324, v328);
    bool v406 = 0.0f < v328;
    bool v407 = 0.0f < v324;
    precise float v408 = min(v77, v405);
    bool v409 = v407 || v406;
    precise float v410 = v409 ? v408 : 0.0f;
    precise float v411 = v404 ? v410 : v392;
    uint v412 = 63u & v113;
    uint v413 = 63u & v120;
    precise float4 v414 = srv33.Load(int4(v413, v412, 0u, 0u));
    precise float v415 = v414.x;
    uint v416 = v400 >> 5u;
    uint v417 = v416 << 2u;
    uint v418 = v417 + 400u;
    // Table 0 entry 100 can encode a heap-relative byte address.
    uint4 v419 = uint4(tables.Load(v418), 0u, 0u, 0u);
    uint v420 = v419.x;
    bool v421 = int(v420) < int(0u);
    uint v422 = v420 & 268435455u;
    uint v423 = v421 ? 606783u : v422;
    uint v424 = v420 << 4u;
    uint v425 = v421 ? v424 : 0u;
    uint v426 = min(v423, 999999u);
    ByteAddressBuffer lights = ResourceDescriptorHeap[v426];
    uint v429 = v425 + 8u;
    precise float4 v430 = float4(lights.Load<float2>(v429), 0.0f, 0.0f);
    precise float v431 = v430.x;
    precise float v432 = v430.y;
    precise float4 v433 = cb128[75u];
    precise float v434 = v433.x;
    precise float4 v435 = cb128[128u];
    precise float v436 = v435.y;
    precise float v437 = v435.z;
    precise float v438 = v435.w;
    precise float v439 = v431 * v132;
    precise float v440 = v432 * v129;
    precise float v441 = min(v437, v411);
    uint v442 = uint(v439);
    uint v443 = uint(v440);
    uint v444 = uint(int(v434));
    precise float4 v445 = srv36.Load(int3(v442, v443, 0u));
    precise float v446 = v445.x;
    uint v453 = v444 << 2u;
    uint v454 = v453 >> 2u;
    uint v456 = min(v454, 32u);
    uint v458 = codeWords[v456];
    uint v459 = v398 & 512u;
    precise float v460 = float(int(v458));
    uint v461 = (v398 >> 9u) & 0x1u;
    bool v462 = v459 == 0u;
    precise float v463 = 0.25f * v460;
    precise float v464 = v463 + v415;
    precise float v465 = frac(v464);
    bool v466 = v465 >= 1.0f;
    precise float v467 = v466 ? asfloat(0x3f7fffffu) : v465;
    if (v462)
    {
        // block 477
        v479 = asfloat(0xffffffffu);
        v480 = v461;
    }
    else
    {
        // block 468
        precise float4 v471 = srv37.Load(int3(v71, v70, 0u));
        precise float v472 = v471.x;
        uint v473 = asuint(v472);
        bool v474 = 4294967295u != v473;
        uint v475 = v474 ? 1u : 0u;
        uint v476 = v461 & v475;
        v479 = v472;
        v480 = v476;
    }
    // block 478
    bool v484 = v77 == v150;
    bool v488 = v261 <= v441;
    precise float4 v489 = cb128[65u];
    precise float v490 = v489.z;
    precise float v491 = v489.w;
    bool v492 = v490 < 1.0f;
    bool v493 = v492 && v488;
    // Only tile maxima write slices. Each step starts at the previous end,
    // including when the interval was empty or the march exits immediately.
    precise float invRange = 0.0f, sliceScale = 0.0f, sliceBias = 0.0f;
    uint sliceIndex = 0u;
    if (v484)
    {
        precise float rangeData = skyData.Load<float>(576u + v278);
        precise float2 sliceData = skyData.Load<float2>(592u + v278);
        invRange = 1.0f / WaveReadLaneFirst(rangeData);
        precise float2 params = WaveReadLaneFirst(sliceData);
        sliceScale = 68.0f * params.x;
        sliceBias = params.y;
        sliceIndex = volumeSlice(0.0f, invRange, sliceScale, sliceBias);
    }
    if (v493)
    {
        // block 495
        uint v500 = v287.y;
        precise float v501 = max(v270, asfloat(0x00800000u));
        precise float v502 = rsqrt(v501);
        precise float v503 = v502 * v156;
        precise float v504 = v502 * v155;
        precise float v505 = v502 * v157;
        precise float4 v506 = cb128[73u];
        precise float v507 = v506.x;
        precise float v508 = v506.y;
        precise float v509 = v506.z;
        precise float4 v510 = cb128[126u];
        precise float v511 = v510.x;
        precise float v512 = v510.y;
        precise float v513 = v510.z;
        precise float v514 = v510.w;
        precise float4 v515 = srv31.Load(int3(v442, v443, 0u));
        precise float v516 = v515.y;
        precise float4 v517 = cb128[160u];
        precise float v518 = v517.x;
        precise float v519 = v517.y;
        precise float v520 = v517.z;
        precise float v521 = v517.w;
        uint4 v522 = asuint(cb128[71u]);
        uint v523 = v522.x;
        uint v524 = v522.y;
        precise float4 v525 = cb128[178u];
        precise float v526 = v525.x;
        precise float v527 = v525.y;
        precise float4 v528 = cb128[153u];
        precise float v529 = v528.x;
        precise float v530 = v528.y;
        precise float v531 = v528.z;
        precise float4 v532 = cb130[6u];
        precise float v533 = v532.w;
        precise float v534 = v508 * v503;
        precise float v535 = asfloat(0x407a4231u) + v514;
        precise float v536 = asfloat(0xbfd5f506u) + v514;
        precise float v537 = asfloat(0x40b0e76du) + v514;
        precise float v538 = asfloat(0xbf243ec9u) + v514;
        precise float v539 = mad(v507, v504, v534);
        precise float v540 = 1.0f / v535;
        precise float v541 = v518 * v518;
        precise float v542 = mad(v509, v505, v539);
        precise float v543 = 1.0f / v536;
        precise float v544 = v533 * v533;
        precise float v545 = 1.0f - v541;
        precise float v546 = 1.0f + v541;
        precise float v547 = max(v542, -1.0f);
        precise float v548 = min(v547, 1.0f);
        precise float v549 = asfloat(0x404bc226u) * v540;
        precise float v550 = 1.0f / v537;
        precise float v551 = 2.0f + v544;
        precise float v552 = 1.0f - v544;
        precise float v553 = abs(v548);
        precise float v554 = mad(v553, asfloat(0xbc996e30u), asfloat(0x3d981627u));
        precise float v555 = 1.0f - v553;
        bool v556 = !(v553 >= 0.0f);
        bool v557 = 0.0f < v548;
        precise float v558 = asfloat(0xbf1e6b0du) - v549;
        precise float v559 = mad(v553, v554, asfloat(0xbe593484u));
        precise float v560 = sqrt(v555);
        precise float v561 = asfloat(0xbe1256a2u) * v543;
        precise float v562 = asfloat(0x413f6cf1u) * v550;
        precise float v563 = mad(v553, v559, asfloat(0x3fc90da4u));
        precise float v564 = exp2(v558);
        precise float v565 = v548 + v548;
        precise float v566 = asfloat(0x3df47645u) * v552;
        precise float v567 = asfloat(0x40a758f9u) - v562;
        precise float v568 = 1.0f + v544;
        precise float v569 = v560 * v563;
        precise float v570 = -v560;
        precise float v571 = mad(v570, v563, asfloat(0x40490fdbu));
        precise float v572 = exp2(v561);
        precise float v573 = -v565;
        precise float v574 = mad(v518, v573, v546);
        precise float v575 = mad(v533, v573, v568);
        precise float v576 = v564 * v564;
        precise float v577 = 1.0f / v538;
        uint v578 = v425 + 16u;
        precise float4 v579 = float4(lights.Load<float2>(v578), 0.0f, 0.0f);
        precise float v580 = v579.x;
        precise float v581 = v579.y;
        uint v582 = 52u + v27;
        precise float4 v583 = float4(WaveReadLaneFirst(cameraData.Load<float>(v582)), 0.0f, 0.0f, 0.0f);
        precise float v584 = v583.x;
        precise float v585 = 1.0f + v576;
        precise float v586 = v556 ? v571 : v569;
        precise float v587 = asfloat(0x403758b4u) * v586;
        precise float v588 = saturate(v587);
        precise float v589 = v572 * v572;
        precise float v590 = 1.0f / v551;
        precise float v591 = mad(v548, v548, 1.0f);
        precise float v592 = mad(v573, v564, v585);
        precise float v593 = v557 ? 0.4375f : 0.5625f;
        precise float4 v594 = srv11.SampleLevel(smp0, float2(v593, v588), 0.0f);
        precise float v595 = v594.x;
        precise float v596 = v594.y;
        precise float v597 = v594.z;
        precise float v598 = 1.0f + v589;
        precise float v599 = asfloat(0x3f5d4290u) * v577;
        precise float v600 = log2(v574);
        precise float v601 = asfloat(0x3d747645u) * v591;
        uint v602 = v557 ? v523 : v524;
        precise float v603 = mad(v573, v572, v598);
        precise float v604 = v566 * v590;
        bool v605 = v566 == 0.0f;
        precise float v606 = v605 ? 0.0f : v604;
        precise float v607 = log2(v592);
        precise float v608 = v576 + v576;
        precise float v609 = asfloat(0xbf75eeb0u) - v599;
        precise float v610 = v548 * v548;
        precise float v611 = v606 * v591;
        precise float v612 = exp2(v567);
        precise float v613 = 1.5f * v600;
        precise float v614 = 1.0f + v608;
        precise float v615 = 1.0f - v576;
        bool v616 = !(-0.0f >= v548);
        precise float v617 = log2(v603);
        precise float v618 = 1.5f * v607;
        precise float v619 = asfloat(0x3da2f983u) * v615;
        precise float v620 = exp2(v609);
        precise float v621 = asfloat(0x3eaaaaabu) * v612;
        precise float v622 = mad(v610, v612, 1.0f);
        precise float v623 = v616 ? v571 : v569;
        precise float v624 = asfloat(0xbf060a92u) + v623;
        precise float v625 = log2(v575);
        precise float v626 = 1.5f * v617;
        precise float v627 = exp2(v618);
        precise float v628 = 1.0f - v589;
        precise float v629 = mad(v614, v621, 1.0f);
        precise float v630 = exp2(v613);
        precise float v631 = 1.5f * v625;
        precise float v632 = asfloat(0x3da2f983u) * v628;
        precise float v633 = exp2(v626);
        precise float v634 = 1.0f / v630;
        precise float v635 = 1.0f / v627;
        precise float v636 = exp2(v631);
        precise float v637 = v545 * v634;
        bool v638 = v545 == 0.0f;
        precise float v639 = v638 ? 0.0f : v637;
        precise float v640 = 1.0f / v633;
        precise float v641 = 1.0f / v629;
        precise float v642 = v619 * v635;
        bool v643 = v619 == 0.0f;
        precise float v644 = v643 ? 0.0f : v642;
        precise float v645 = 1.0f / v636;
        precise float v646 = v644 * v622;
        precise float v647 = v632 * v640;
        bool v648 = v632 == 0.0f;
        precise float v649 = v648 ? 0.0f : v647;
        precise float v650 = asfloat(0x3da2f983u) * v639;
        precise float v651 = -v649;
        precise float v652 = mad(v646, v641, v651);
        precise float v653 = v519 * v650;
        precise float v654 = asfloat(0x3ff47645u) * v624;
        precise float v655 = saturate(v654);
        precise float v656 = mad(v620, v652, v649);
        precise float v657 = min(v516, v584);
        precise float v658 = max(v516, v584);
        precise float v659 = min(v658, v581);
        precise float v660 = max(v657, v659);
        precise float v661 = v660 - v580;
        precise float v662 = v611 * v645;
        bool v663 = v611 == 0.0f;
        precise float v664 = v663 ? 0.0f : v662;
        precise float v665 = 1.0f / v661;
        precise float v666 = asfloat(v602);
        precise float v667 = v666 * v595;
        precise float v668 = v666 * v596;
        precise float v669 = v666 * v597;
        v671 = 0u;
        v673 = 0.0f;
        v674 = 0.0f;
        v675 = 0.0f;
        v676 = 0.0f;
        v677 = v261;
        v678 = 0.0f;
        v679 = 0.0f;
        v680 = 0.0f;
        v681 = 0.0f;
        v682 = 0.0f;
        v683 = 0.0f;
        v684 = v261;
        v685 = 0u;
        v686 = 0.0f;
        v687 = 0.0f;
        v688 = 0.0f;
        v689 = 1.0f;
        v690 = 1.0f;
        v691 = 1.0f;
        v693 = 0.0f;
        v694 = 1.0f;
        v695 = 1.0f;
        v696 = 1.0f;
        v697 = v500;
        v698 = asfloat(0x3dcccccdu);
        v699 = 0.0f;
        [loop] while (true)
        {
            // block 670
            precise float v700 = 0.0f - v274;
            precise float v701 = 0.0f - v276;
            precise float v702 = 0.0f - v275;
            precise float v703 = v441 - v677;
            precise float v704 = max(asfloat(0x3c23d70au), v703);
            precise float v705 = min(v698, v704);
            precise float v706 = mad(v705, v467, v677);
            precise float v707 = min(v706, v441);
            precise float v708 = mad(v707, v156, v702);
            precise float v709 = mad(v707, v155, v700);
            precise float v710 = mad(v707, v157, v701);
            precise float v711 = asfloat(0x3a83126fu) * v708;
            precise float v712 = asfloat(0x3a83126fu) * v709;
            precise float v713 = v294 + v710;
            precise float v714 = mad(asfloat(0x3a83126fu), v710, v339);
            precise float v715 = v708 - v282;
            precise float v716 = v709 - v281;
            precise float v717 = v715 * v715;
            precise float v718 = mad(v716, v716, v717);
            precise float v719 = v711 * v711;
            precise float v720 = mad(v713, v713, v718);
            precise float v721 = mad(v712, v712, v719);
            precise float v722 = asfloat(0x3d4ccccdu) + v339;
            precise float v723 = sqrt(v720);
            precise float v724 = mad(v714, v714, v721);
            precise float v725 = sqrt(v724);
            bool v726 = v722 >= v725;
            if (v726)
            {
                // block 728
                precise float v729 = v725 - v339;
                precise float v730 = 1.0f / v725;
                precise float v731 = v711 * v730;
                bool v732 = v711 == 0.0f;
                precise float v733 = v732 ? 0.0f : v731;
                precise float4 v734 = cb130[5u];
                precise float v735 = v734.x;
                precise float v736 = v735 - v339;
                precise float v737 = min(v729, asfloat(0x3d4ccccdu));
                precise float v738 = max(v729, asfloat(0x3d4ccccdu));
                precise float v739 = min(v738, v736);
                precise float v740 = max(v737, v739);
                precise float v741 = v712 * v730;
                bool v742 = v712 == 0.0f;
                precise float v743 = v742 ? 0.0f : v741;
                precise float v744 = v714 * v730;
                bool v745 = v714 == 0.0f;
                precise float v746 = v745 ? 0.0f : v744;
                precise float v747 = v339 + v740;
                precise float v748 = v747 * v743;
                precise float v749 = v747 * v733;
                precise float v750 = v747 * v746;
                v752 = v750;
                v753 = v748;
                v754 = v749;
            }
            else
            {
                // block 727
                v752 = v714;
                v753 = v712;
                v754 = v711;
            }
            // block 751
            precise float v755 = v723 - v294;
            precise float v756 = v755 - v284;
            precise float v757 = v756 * v286;
            precise float v758 = saturate(v757);
            precise float v759 = v438 * v707;
            precise float v760 = sqrt(v759);
            precise float v761 = v508 * v754;
            precise float v762 = mad(v507, v753, v761);
            precise float4 v763 = srv25.SampleLevel(smp1, float3(v132, v129, v760), 0.0f);
            precise float v764 = v763.x;
            precise float v765 = v763.y;
            precise float v766 = v763.z;
            precise float4 v767 = srv17.SampleLevel(smp1, float3(v132, v129, v760), 0.0f);
            precise float v768 = v767.x;
            precise float v769 = v767.y;
            precise float v770 = v767.z;
            precise float v771 = mad(v509, v752, v762);
            precise float4 v772 = srv23.SampleLevel(smp1, float3(v132, v129, v760), 0.0f);
            precise float v773 = v772.x;
            precise float v774 = v772.y;
            precise float v775 = v772.z;
            precise float4 v776 = srv28.SampleLevel(smp1, float3(v132, v129, v760), 0.0f);
            precise float v777 = v776.x;
            precise float v778 = v776.y;
            precise float v779 = v776.z;
            precise float4 v780 = srv24.SampleLevel(smp1, float3(v132, v129, v760), 0.0f);
            precise float v781 = v780.x;
            precise float v782 = v780.y;
            precise float v783 = v780.z;
            precise float v784 = -v771;
            precise float v785 = mad(v784, v508, v754);
            precise float v786 = mad(v784, v507, v753);
            precise float v787 = mad(v784, v509, v752);
            bool v788 = 0.0f < v771;
            precise float v789 = v785 * v785;
            precise float v790 = mad(v786, v786, v789);
            precise float v791 = mad(v787, v787, v790);
            precise float v792 = 1.0f - v339;
            precise float4 v793 = cb130[11u];
            precise float v794 = v793.y;
            precise float v795 = v793.z;
            precise float v796 = v793.w;
            precise float4 v797 = cb130[12u];
            precise float v798 = v797.x;
            precise float4 v799 = cb130[14u];
            precise float v800 = v799.x;
            precise float v801 = v799.y;
            precise float v802 = v799.z;
            precise float v803 = sqrt(v791);
            precise float v804 = v792 + v803;
            precise float v805 = saturate(v804);
            precise float v806 = v788 ? 1.0f : 0.0f;
            precise float v807 = max(v806, v805);
            precise float v808 = v800 * v707;
            precise float v809 = saturate(v808);
            precise float v810 = v795 - v809;
            precise float v811 = v796 * v810;
            precise float v812 = v764 * v601;
            precise float v813 = v765 * v601;
            precise float v814 = v766 * v601;
            bool v815 = v795 > v809;
            precise float v816 = v811 + v809;
            precise float v817 = v795 * v809;
            precise float v818 = 1.0f / v816;
            precise float v819 = v817 * v818;
            bool v820 = v817 == 0.0f;
            precise float v821 = v820 ? 0.0f : v819;
            precise float v822 = asfloat(0x3f800008u) - v809;
            precise float v823 = 1.0f - v795;
            precise float v824 = -1.0f + v809;
            precise float v825 = v822 - v811;
            precise float v826 = v823 * v824;
            precise float v827 = 1.0f / v825;
            precise float v828 = mad(v826, v827, 1.0f);
            precise float v829 = v815 ? v821 : v828;
            precise float v830 = mad(v768, v664, v812);
            precise float v831 = mad(v770, v664, v814);
            precise float v832 = mad(v769, v664, v813);
            precise float v833 = saturate(v829);
            precise float v834 = v794 + -1.0f;
            precise float v835 = mad(v723, v801, v802);
            precise float v836 = saturate(v835);
            precise float v837 = mad(v830, v807, v781);
            precise float v838 = mad(v832, v807, v782);
            precise float v839 = mad(v831, v807, v783);
            precise float v840 = mad(v834, v833, 1.0f);
            bool v841 = 0.0f < v758;
            bool v842 = v526 > v758;
            precise float v843 = asfloat(0x38d1b717u) * v840;
            precise float v844 = v797.y;
            precise float4 v845 = cb128[162u];
            precise float v846 = v845.x;
            precise float v847 = v845.y;
            precise float v848 = v845.z;
            precise float4 v849 = cb128[72u];
            precise float v850 = v849.x;
            precise float v851 = v844 - v798;
            precise float v852 = v846 * v837;
            precise float v853 = v847 * v838;
            precise float v854 = v848 * v839;
            precise float v855 = mad(v851, v836, v798);
            precise float v856 = v843 * v855;
            precise float v857 = v856 * v773;
            precise float v858 = v856 * v774;
            precise float v859 = v856 * v775;
            precise float v860 = v856 * v777;
            precise float v861 = v856 * v778;
            precise float v862 = v856 * v779;
            precise float v863 = v854 * v856;
            precise float v864 = max(v857, v858);
            precise float v865 = max(v864, v859);
            precise float v866 = v852 * v856;
            precise float v867 = v853 * v856;
            precise float v868 = v850 * v865;
            bool v869 = v842 && v841;
            if (v869)
            {
                // block 871
                precise float4 v872 = cb128[63u];
                precise float v873 = v872.x;
                precise float v874 = mad(v873, v709, 0.5f);
                precise float v875 = mad(v873, v708, 0.5f);
                precise float4 v876 = srv6.SampleLevel(smp2, float3(v874, v875, v758), 0.0f);
                precise float v877 = v876.x;
                precise float v878 = v876.y;
                precise float v879 = v876.z;
                precise float v880 = v876.w;
                bool v881 = 0.0f < v878;
                bool v882 = 0.0f < v877;
                bool v883 = 0.0f < v879;
                bool v884 = 0.0f < v880;
                bool v885 = v882 || v881;
                bool v886 = v883 || v885;
                bool v887 = v884 || v886;
                if (v887)
                {
                    // block 889
                    precise float v890 = v275 + v708;
                    precise float v891 = v274 + v709;
                    precise float v892 = v276 + v710;
                    precise float v893 = v890 * v890;
                    precise float v894 = mad(v891, v891, v893);
                    precise float v895 = mad(v892, v892, v894);
                    precise float4 v896 = cb128[164u];
                    precise float v897 = v896.x;
                    precise float v898 = v896.y;
                    precise float v899 = sqrt(v895);
                    precise float v900 = 32.0f * v758;
                    precise float v901 = saturate(v900);
                    precise float v902 = v901 * v877;
                    precise float v903 = v901 * v878;
                    precise float v904 = v901 * v879;
                    precise float v905 = v901 * v880;
                    precise float v906 = mad(v899, v897, v898);
                    precise float v907 = saturate(v906);
                    bool v908 = 0.0f < v907;
                    if (v908)
                    {
                        // block 910
                        precise float v911 = v896.z;
                        precise float v912 = mad(v911, v709, v511);
                        precise float v913 = mad(v911, v708, v512);
                        precise float v914 = mad(v911, v710, v513);
                        precise float v915 = v904 + v905;
                        precise float4 v916 = srv4.SampleLevel(smp3, float3(v912, v913, v914), 0.0f);
                        precise float v917 = v916.x;
                        precise float v918 = v916.y;
                        precise float v919 = v902 + v903;
                        precise float v920 = v919 + v915;
                        precise float v921 = 1.0f / v920;
                        precise float4 v922 = cb128[163u];
                        precise float v923 = v922.x;
                        precise float v924 = v922.y;
                        precise float v925 = v922.z;
                        precise float v926 = v922.w;
                        precise float v927 = v924 * v903;
                        precise float v928 = mad(v923, v902, v927);
                        precise float v929 = mad(v926, v905, v928);
                        precise float v930 = mad(v925, v904, v929);
                        precise float v931 = v930 * v921;
                        bool v932 = v930 == 0.0f;
                        precise float v933 = v932 ? 0.0f : v931;
                        precise float v934 = v933 * v907;
                        precise float v935 = -0.5f + v917;
                        precise float v936 = -0.5f + v918;
                        precise float v937 = v935 * v934;
                        precise float v938 = v936 * v934;
                        v940 = v938;
                        v941 = v937;
                    }
                    else
                    {
                        // block 909
                        v940 = 0.0f;
                        v941 = 0.0f;
                    }
                    // block 939
                    precise float v942 = v908 ? v940 : 0.0f;
                    precise float v943 = v908 ? v941 : 0.0f;
                    precise float v944 = v943 + v710;
                    precise float v945 = v942 + v708;
                    precise float v946 = v943 + v709;
                    precise float4 v947 = cb128[123u];
                    precise float v948 = v947.x;
                    precise float v949 = v947.y;
                    precise float v950 = v947.z;
                    precise float4 v951 = cb128[124u];
                    precise float v952 = v951.x;
                    precise float v953 = v951.y;
                    precise float v954 = v951.z;
                    uint v955 = v394.x;
                    uint v956 = v394.y;
                    precise float v957 = asfloat(v956);
                    precise float v958 = mad(v957, v945, v953);
                    precise float v959 = mad(v957, v946, v952);
                    precise float v960 = asfloat(v955);
                    precise float v961 = mad(v960, v946, v948);
                    precise float v962 = mad(v960, v945, v949);
                    precise float v963 = mad(v960, v944, v950);
                    precise float v964 = mad(v957, v944, v954);
                    precise float4 v965 = srv4.SampleLevel(smp4, float3(v959, v958, v964), 0.0f);
                    precise float v966 = v965.x;
                    precise float v967 = v965.y;
                    precise float4 v968 = srv4.SampleLevel(smp4, float3(v961, v962, v963), 0.0f);
                    precise float v969 = v968.x;
                    precise float v970 = v968.y;
                    precise float v971 = abs(v436);
                    bool v972 = !(v899 < v971);
                    if (v972)
                    {
                        // block 986
                        v988 = 0.5f;
                        v989 = 0.5f;
                    }
                    else
                    {
                        // block 973
                        uint v974 = v394.z;
                        precise float4 v975 = cb128[125u];
                        precise float v976 = v975.x;
                        precise float v977 = v975.y;
                        precise float v978 = v975.z;
                        precise float v979 = asfloat(v974);
                        precise float v980 = mad(v979, v946, v976);
                        precise float v981 = mad(v979, v945, v977);
                        precise float v982 = mad(v979, v944, v978);
                        precise float4 v983 = srv4.SampleLevel(smp4, float3(v980, v981, v982), 0.0f);
                        precise float v984 = v983.x;
                        precise float v985 = v983.y;
                        v988 = v984;
                        v989 = v985;
                    }
                    // block 987
                    precise float v990 = mad(v969, 2.0f, -1.0f);
                    precise float v991 = mad(v966, 2.0f, -1.0f);
                    precise float v992 = mad(v988, 2.0f, -1.0f);
                    precise float v993 = mad(v970, 2.0f, -1.0f);
                    precise float v994 = mad(v967, 2.0f, -1.0f);
                    precise float v995 = mad(v989, 2.0f, -1.0f);
                    bool v996 = !(0.0f < v902);
                    if (v996)
                    {
                        // block 1062
                        v1064 = 0.0f;
                    }
                    else
                    {
                        // block 997
                        precise float4 v998 = cb128[149u];
                        precise float v999 = v998.x;
                        precise float v1000 = v998.y;
                        precise float v1001 = v998.z;
                        precise float v1002 = v998.w;
                        precise float4 v1003 = cb128[186u];
                        precise float v1004 = v1003.x;
                        precise float v1005 = v1003.y;
                        precise float v1006 = v1003.z;
                        precise float v1007 = v1003.w;
                        precise float4 v1008 = cb128[187u];
                        precise float v1009 = v1008.x;
                        precise float v1010 = v1008.y;
                        precise float v1011 = v1008.z;
                        precise float v1012 = v1008.w;
                        precise float4 v1013 = cb128[188u];
                        precise float v1014 = v1013.x;
                        precise float v1015 = v1013.z;
                        precise float v1016 = v1013.w;
                        precise float4 v1017 = cb128[189u];
                        precise float v1018 = v1017.x;
                        precise float v1019 = v1017.y;
                        precise float v1020 = v1017.z;
                        precise float v1021 = v1017.w;
                        precise float4 v1022 = cb128[190u];
                        precise float v1023 = v1022.x;
                        precise float v1024 = v1022.y;
                        precise float v1025 = v1022.z;
                        precise float v1026 = v1022.w;
                        precise float v1027 = v1002 - v1001;
                        precise float v1028 = v1019 * v991;
                        precise float v1029 = v1010 - v1005;
                        precise float v1030 = mad(v758, v1016, v1015);
                        precise float v1031 = saturate(v1030);
                        precise float v1032 = v1009 - v1004;
                        precise float v1033 = v1018 * v990;
                        precise float v1034 = mad(v1024, v994, v1028);
                        precise float v1035 = v1020 * v992;
                        precise float v1036 = mad(v1029, v1031, v1005);
                        precise float v1037 = v1011 - v1006;
                        precise float v1038 = mad(v1032, v1031, v1004);
                        precise float v1039 = mad(v1023, v993, v1033);
                        precise float v1040 = v1026 - v1021;
                        precise float v1041 = v1034 * v1036;
                        precise float v1042 = mad(v1037, v1031, v1006);
                        precise float v1043 = v1012 - v1007;
                        precise float v1044 = mad(v1025, v995, v1035);
                        precise float v1045 = mad(v1040, v902, v1021);
                        precise float v1046 = mad(v1039, v1038, v1041);
                        precise float v1047 = v1014 * v902;
                        precise float v1048 = saturate(v1047);
                        precise float v1049 = mad(v1043, v1031, v1007);
                        precise float v1050 = mad(v1044, v1042, v1046);
                        precise float v1051 = v1049 * v1048;
                        precise float v1052 = v1045 + v1050;
                        precise float v1053 = v1051 * v1052;
                        precise float v1054 = max(0.0f, v1053);
                        precise float v1055 = v902 - v1054;
                        precise float v1056 = abs(v1055);
                        precise float v1057 = mad(v1056, v1000, v999);
                        precise float v1058 = saturate(v1057);
                        precise float v1059 = mad(v1027, v1058, v1001);
                        precise float v1060 = v1059 * v1054;
                        precise float v1061 = max(0.0f, v1060);
                        v1064 = v1061;
                    }
                    // block 1063
                    bool v1065 = !(0.0f < v903);
                    if (v1065)
                    {
                        // block 1131
                        v1133 = v1064;
                    }
                    else
                    {
                        // block 1066
                        precise float4 v1067 = cb128[149u];
                        precise float v1068 = v1067.x;
                        precise float v1069 = v1067.y;
                        precise float v1070 = v1067.z;
                        precise float v1071 = v1067.w;
                        precise float4 v1072 = cb128[193u];
                        precise float v1073 = v1072.x;
                        precise float v1074 = v1072.y;
                        precise float v1075 = v1072.z;
                        precise float v1076 = v1072.w;
                        precise float4 v1077 = cb128[194u];
                        precise float v1078 = v1077.x;
                        precise float v1079 = v1077.y;
                        precise float v1080 = v1077.z;
                        precise float v1081 = v1077.w;
                        precise float4 v1082 = cb128[195u];
                        precise float v1083 = v1082.x;
                        precise float v1084 = v1082.z;
                        precise float v1085 = v1082.w;
                        precise float4 v1086 = cb128[196u];
                        precise float v1087 = v1086.x;
                        precise float v1088 = v1086.y;
                        precise float v1089 = v1086.z;
                        precise float v1090 = v1086.w;
                        precise float4 v1091 = cb128[197u];
                        precise float v1092 = v1091.x;
                        precise float v1093 = v1091.y;
                        precise float v1094 = v1091.z;
                        precise float v1095 = v1091.w;
                        precise float v1096 = v1071 - v1070;
                        precise float v1097 = v1088 * v991;
                        precise float v1098 = v1079 - v1074;
                        precise float v1099 = mad(v758, v1085, v1084);
                        precise float v1100 = saturate(v1099);
                        precise float v1101 = v1078 - v1073;
                        precise float v1102 = v1087 * v990;
                        precise float v1103 = mad(v1093, v994, v1097);
                        precise float v1104 = v1089 * v992;
                        precise float v1105 = mad(v1098, v1100, v1074);
                        precise float v1106 = v1080 - v1075;
                        precise float v1107 = mad(v1101, v1100, v1073);
                        precise float v1108 = mad(v1092, v993, v1102);
                        precise float v1109 = v1095 - v1090;
                        precise float v1110 = v1103 * v1105;
                        precise float v1111 = mad(v1106, v1100, v1075);
                        precise float v1112 = v1081 - v1076;
                        precise float v1113 = mad(v1094, v995, v1104);
                        precise float v1114 = mad(v1109, v903, v1090);
                        precise float v1115 = mad(v1108, v1107, v1110);
                        precise float v1116 = v1083 * v903;
                        precise float v1117 = saturate(v1116);
                        precise float v1118 = mad(v1112, v1100, v1076);
                        precise float v1119 = mad(v1113, v1111, v1115);
                        precise float v1120 = v1118 * v1117;
                        precise float v1121 = v1114 + v1119;
                        precise float v1122 = v1120 * v1121;
                        precise float v1123 = max(0.0f, v1122);
                        precise float v1124 = v903 - v1123;
                        precise float v1125 = abs(v1124);
                        precise float v1126 = mad(v1125, v1069, v1068);
                        precise float v1127 = saturate(v1126);
                        precise float v1128 = mad(v1096, v1127, v1070);
                        precise float v1129 = v1128 * v1123;
                        precise float v1130 = max(v1064, v1129);
                        v1133 = v1130;
                    }
                    // block 1132
                    bool v1134 = !(0.0f < v904);
                    if (v1134)
                    {
                        // block 1200
                        v1202 = v1133;
                    }
                    else
                    {
                        // block 1135
                        precise float4 v1136 = cb128[149u];
                        precise float v1137 = v1136.x;
                        precise float v1138 = v1136.y;
                        precise float v1139 = v1136.z;
                        precise float v1140 = v1136.w;
                        precise float4 v1141 = cb128[200u];
                        precise float v1142 = v1141.x;
                        precise float v1143 = v1141.y;
                        precise float v1144 = v1141.z;
                        precise float v1145 = v1141.w;
                        precise float4 v1146 = cb128[201u];
                        precise float v1147 = v1146.x;
                        precise float v1148 = v1146.y;
                        precise float v1149 = v1146.z;
                        precise float v1150 = v1146.w;
                        precise float4 v1151 = cb128[202u];
                        precise float v1152 = v1151.x;
                        precise float v1153 = v1151.z;
                        precise float v1154 = v1151.w;
                        precise float4 v1155 = cb128[203u];
                        precise float v1156 = v1155.x;
                        precise float v1157 = v1155.y;
                        precise float v1158 = v1155.z;
                        precise float v1159 = v1155.w;
                        precise float4 v1160 = cb128[204u];
                        precise float v1161 = v1160.x;
                        precise float v1162 = v1160.y;
                        precise float v1163 = v1160.z;
                        precise float v1164 = v1160.w;
                        precise float v1165 = v1140 - v1139;
                        precise float v1166 = v1157 * v991;
                        precise float v1167 = v1148 - v1143;
                        precise float v1168 = mad(v758, v1154, v1153);
                        precise float v1169 = saturate(v1168);
                        precise float v1170 = v1147 - v1142;
                        precise float v1171 = v1156 * v990;
                        precise float v1172 = mad(v1162, v994, v1166);
                        precise float v1173 = v1158 * v992;
                        precise float v1174 = mad(v1167, v1169, v1143);
                        precise float v1175 = v1149 - v1144;
                        precise float v1176 = mad(v1170, v1169, v1142);
                        precise float v1177 = mad(v1161, v993, v1171);
                        precise float v1178 = v1164 - v1159;
                        precise float v1179 = v1172 * v1174;
                        precise float v1180 = mad(v1175, v1169, v1144);
                        precise float v1181 = v1150 - v1145;
                        precise float v1182 = mad(v1163, v995, v1173);
                        precise float v1183 = mad(v1178, v904, v1159);
                        precise float v1184 = mad(v1177, v1176, v1179);
                        precise float v1185 = v1152 * v904;
                        precise float v1186 = saturate(v1185);
                        precise float v1187 = mad(v1181, v1169, v1145);
                        precise float v1188 = mad(v1182, v1180, v1184);
                        precise float v1189 = v1187 * v1186;
                        precise float v1190 = v1183 + v1188;
                        precise float v1191 = v1189 * v1190;
                        precise float v1192 = max(0.0f, v1191);
                        precise float v1193 = v904 - v1192;
                        precise float v1194 = abs(v1193);
                        precise float v1195 = mad(v1194, v1138, v1137);
                        precise float v1196 = saturate(v1195);
                        precise float v1197 = mad(v1165, v1196, v1139);
                        precise float v1198 = v1197 * v1192;
                        precise float v1199 = max(v1133, v1198);
                        v1202 = v1199;
                    }
                    // block 1201
                    bool v1203 = !(0.0f < v905);
                    if (v1203)
                    {
                        // block 1269
                        v1271 = v1202;
                    }
                    else
                    {
                        // block 1204
                        precise float4 v1205 = cb128[149u];
                        precise float v1206 = v1205.x;
                        precise float v1207 = v1205.y;
                        precise float v1208 = v1205.z;
                        precise float v1209 = v1205.w;
                        precise float4 v1210 = cb128[207u];
                        precise float v1211 = v1210.x;
                        precise float v1212 = v1210.y;
                        precise float v1213 = v1210.z;
                        precise float v1214 = v1210.w;
                        precise float4 v1215 = cb128[208u];
                        precise float v1216 = v1215.x;
                        precise float v1217 = v1215.y;
                        precise float v1218 = v1215.z;
                        precise float v1219 = v1215.w;
                        precise float4 v1220 = cb128[209u];
                        precise float v1221 = v1220.x;
                        precise float v1222 = v1220.z;
                        precise float v1223 = v1220.w;
                        precise float4 v1224 = cb128[210u];
                        precise float v1225 = v1224.x;
                        precise float v1226 = v1224.y;
                        precise float v1227 = v1224.z;
                        precise float v1228 = v1224.w;
                        precise float4 v1229 = cb128[211u];
                        precise float v1230 = v1229.x;
                        precise float v1231 = v1229.y;
                        precise float v1232 = v1229.z;
                        precise float v1233 = v1229.w;
                        precise float v1234 = v1209 - v1208;
                        precise float v1235 = v1226 * v991;
                        precise float v1236 = v1217 - v1212;
                        precise float v1237 = mad(v758, v1223, v1222);
                        precise float v1238 = saturate(v1237);
                        precise float v1239 = v1216 - v1211;
                        precise float v1240 = v1225 * v990;
                        precise float v1241 = mad(v1231, v994, v1235);
                        precise float v1242 = v1227 * v992;
                        precise float v1243 = mad(v1236, v1238, v1212);
                        precise float v1244 = v1218 - v1213;
                        precise float v1245 = mad(v1230, v993, v1240);
                        precise float v1246 = mad(v1239, v1238, v1211);
                        precise float v1247 = mad(v1232, v995, v1242);
                        precise float v1248 = v1241 * v1243;
                        precise float v1249 = v1219 - v1214;
                        precise float v1250 = v1233 - v1228;
                        precise float v1251 = mad(v1244, v1238, v1213);
                        precise float v1252 = v1221 * v905;
                        precise float v1253 = saturate(v1252);
                        precise float v1254 = mad(v1245, v1246, v1248);
                        precise float v1255 = mad(v1249, v1238, v1214);
                        precise float v1256 = mad(v1250, v905, v1228);
                        precise float v1257 = mad(v1247, v1251, v1254);
                        precise float v1258 = v1255 * v1253;
                        precise float v1259 = v1256 + v1257;
                        precise float v1260 = v1258 * v1259;
                        precise float v1261 = max(0.0f, v1260);
                        precise float v1262 = v905 - v1261;
                        precise float v1263 = abs(v1262);
                        precise float v1264 = mad(v1263, v1207, v1206);
                        precise float v1265 = saturate(v1264);
                        precise float v1266 = mad(v1234, v1265, v1208);
                        precise float v1267 = v1266 * v1261;
                        precise float v1268 = max(v1202, v1267);
                        v1271 = v1268;
                    }
                }
                else
                {
                    // block 888
                    v1271 = 0.0f;
                }
                // block 1270
                precise float v1272 = saturate(v1271);
                precise float4 v1273 = cb128[41u];
                precise float v1274 = v1273.x;
                precise float v1275 = v1273.y;
                precise float v1276 = v1273.z;
                precise float4 v1277 = cb128[53u];
                precise float v1278 = v1277.x;
                precise float v1279 = v1277.y;
                precise float v1280 = v1277.z;
                precise float4 v1281 = cb128[59u];
                precise float v1282 = v1281.x;
                precise float v1283 = v1281.y;
                precise float v1284 = v1281.z;
                precise float4 v1285 = cb128[122u];
                precise float v1286 = v1285.x;
                precise float v1287 = v1285.y;
                precise float v1288 = v1285.z;
                precise float v1289 = v1278 * v1272;
                precise float v1290 = v1279 * v1272;
                precise float v1291 = v1280 * v1272;
                precise float v1292 = mad(v1282, v1272, v860);
                precise float v1293 = mad(v1283, v1272, v861);
                precise float v1294 = mad(v1284, v1272, v862);
                precise float v1295 = max(v1289, v1290);
                precise float v1296 = max(v1295, v1291);
                precise float v1297 = v1283 * v1296;
                precise float v1298 = v1282 * v1296;
                precise float v1299 = v1284 * v1296;
                precise float v1300 = v1274 * v1296;
                precise float v1301 = v1275 * v1296;
                precise float v1302 = v1297 * v1297;
                precise float v1303 = v1276 * v1296;
                precise float v1304 = v1296 + v865;
                precise float v1305 = mad(v1298, v1298, v1302);
                precise float v1306 = mad(v1299, v1299, v1305);
                precise float v1307 = sqrt(v1306);
                precise float v1308 = -v1286;
                precise float v1309 = v1307 * v1308;
                precise float v1310 = -v1287;
                precise float v1311 = v1307 * v1310;
                precise float v1312 = -v1288;
                precise float v1313 = v1307 * v1312;
                v1315 = v1292;
                v1316 = v1293;
                v1317 = v1294;
                v1318 = v1313;
                v1319 = v1307;
                v1320 = v1311;
                v1321 = v1309;
                v1322 = v1291;
                v1323 = v1290;
                v1324 = v1289;
                v1325 = v1304;
                v1326 = v1303;
                v1327 = v1300;
                v1328 = v1301;
                v1329 = v1272;
            }
            else
            {
                // block 870
                v1315 = v860;
                v1316 = v861;
                v1317 = v862;
                v1318 = 0.0f;
                v1319 = 0.0f;
                v1320 = 0.0f;
                v1321 = 0.0f;
                v1322 = 0.0f;
                v1323 = 0.0f;
                v1324 = 0.0f;
                v1325 = v865;
                v1326 = 0.0f;
                v1327 = 0.0f;
                v1328 = 0.0f;
                v1329 = 0.0f;
            }
            // block 1314
            uint v1330 = 1756u + v40;
            precise float4 v1331 = float4(WaveReadLaneFirst(sceneData.Load<float>(v1330)), 0.0f, 0.0f, 0.0f);
            precise float v1332 = v1331.x;
            bool v1333 = v1332 > v710;
            if (v1333)
            {
                // block 1335
                precise float4 v1336 = cb128[123u];
                precise float v1337 = v1336.w;
                precise float4 v1338 = cb128[164u];
                precise float v1339 = v1338.x;
                precise float v1340 = v1338.y;
                precise float v1341 = mad(v707, v1339, v1340);
                precise float v1342 = saturate(v1341);
                precise float v1343 = v1337 * v1342;
                bool v1344 = 0.0f < v1343;
                if (v1344)
                {
                    // block 1346
                    precise float4 v1347 = cb128[127u];
                    precise float v1348 = v1347.x;
                    precise float v1349 = v1347.y;
                    precise float v1350 = v1347.z;
                    precise float4 v1351 = cb128[165u];
                    precise float v1352 = v1351.z;
                    precise float v1353 = mad(v1352, v709, v1348);
                    precise float v1354 = mad(v1352, v708, v1349);
                    precise float v1355 = mad(v1352, v710, v1350);
                    precise float4 v1356 = srv4.SampleLevel(smp3, float3(v1353, v1354, v1355), 0.0f);
                    precise float v1357 = v1356.x;
                    precise float v1358 = v1356.y;
                    precise float v1359 = -0.5f + v1357;
                    precise float v1360 = -0.5f + v1358;
                    precise float v1361 = v1359 * v1343;
                    precise float v1362 = v1360 * v1343;
                    v1364 = v1361;
                    v1365 = v1362;
                }
                else
                {
                    // block 1345
                    v1364 = 0.0f;
                    v1365 = 0.0f;
                }
                // block 1363
                precise float v1366 = v1364 + v709;
                precise float v1367 = v1365 + v708;
                precise float v1368 = v1364 + v710;
                precise float4 v1369 = cb128[33u];
                precise float v1370 = v1369.x;
                precise float v1371 = v1369.y;
                precise float4 v1372 = cb128[34u];
                precise float v1373 = v1372.x;
                precise float v1374 = v1372.y;
                precise float4 v1375 = cb128[167u];
                precise float v1376 = v1375.w;
                precise float4 v1377 = cb128[179u];
                precise float v1378 = v1377.x;
                uint v1379 = 56u + v27;
                precise float4 v1380 = float4(WaveReadLaneFirst(cameraData.Load<float>(v1379)), 0.0f, 0.0f, 0.0f);
                precise float v1381 = v1380.x;
                precise float v1382 = 1.0f - v1374;
                precise float v1383 = mad(v1370, v1366, v1373);
                precise float v1384 = asfloat(0x33d6bf95u) + v1376;
                precise float v1385 = -v1371;
                precise float v1386 = mad(v1367, v1385, v1382);
                precise float v1387 = 1.0f / v1384;
                precise float4 v1388 = srv12.SampleLevel(smp5, float2(v1383, v1386), 0.0f);
                precise float v1389 = v1388.x;
                precise float v1390 = v1388.y;
                precise float v1391 = v1388.z;
                bool v1392 = 0.0f < v1390;
                bool v1393 = v1368 < v1390;
                precise float v1394 = v1390 - v1378;
                precise float v1395 = v1389 - v1368;
                bool v1396 = v710 < v1394;
                precise float v1397 = v1395 * v1387;
                bool v1398 = v1395 == 0.0f;
                precise float v1399 = v1398 ? 0.0f : v1397;
                precise float v1400 = saturate(v1399);
                bool v1401 = v1393 && v1392;
                precise float v1402 = v1401 ? 1.0f : 0.0f;
                precise float v1403 = v1396 ? 0.0f : 1.0f;
                bool v1404 = v1381 < v677;
                precise float v1405 = v1400 * v1391;
                precise float v1406 = v1404 ? v1402 : v693;
                bool v1407 = 0.0f < v1405;
                if (v1407)
                {
                    // block 1409
                    precise float4 v1410 = cb128[39u];
                    precise float v1411 = v1410.x;
                    precise float v1412 = v1410.y;
                    precise float v1413 = v1410.z;
                    precise float4 v1414 = cb128[45u];
                    precise float v1415 = v1414.x;
                    precise float v1416 = v1414.y;
                    precise float4 v1417 = cb128[51u];
                    precise float v1418 = v1417.x;
                    precise float v1419 = v1417.y;
                    precise float v1420 = v1417.z;
                    precise float4 v1421 = cb128[57u];
                    precise float v1422 = v1421.x;
                    precise float v1423 = v1421.y;
                    precise float v1424 = v1421.z;
                    precise float v1425 = v1418 * v1405;
                    precise float v1426 = v1419 * v1405;
                    precise float v1427 = v1420 * v1405;
                    precise float v1428 = mad(v1422, v1405, v1315);
                    precise float v1429 = mad(v1423, v1405, v1316);
                    precise float v1430 = mad(v1424, v1405, v1317);
                    precise float v1431 = max(v1425, v1426);
                    precise float v1432 = max(v1431, v1427);
                    precise float v1433 = mad(v1411, v1432, v1327);
                    precise float v1434 = mad(v1412, v1432, v1328);
                    precise float v1435 = mad(v1413, v1432, v1326);
                    precise float v1436 = v1415 * v1432;
                    precise float v1437 = v1416 * v1432;
                    v1439 = v1406;
                    v1440 = v1428;
                    v1441 = v1429;
                    v1442 = v1430;
                    v1443 = v1427;
                    v1444 = v1403;
                    v1445 = v1426;
                    v1446 = v1425;
                    v1447 = v1435;
                    v1448 = v1433;
                    v1449 = v1434;
                    v1450 = v1432;
                    v1451 = v1437;
                    v1452 = v1436;
                }
                else
                {
                    // block 1408
                    v1439 = v1406;
                    v1440 = v1315;
                    v1441 = v1316;
                    v1442 = v1317;
                    v1443 = 0.0f;
                    v1444 = v1403;
                    v1445 = 0.0f;
                    v1446 = 0.0f;
                    v1447 = v1326;
                    v1448 = v1327;
                    v1449 = v1328;
                    v1450 = 0.0f;
                    v1451 = 0.0f;
                    v1452 = 0.0f;
                }
            }
            else
            {
                // block 1334
                v1439 = v693;
                v1440 = v1315;
                v1441 = v1316;
                v1442 = v1317;
                v1443 = 0.0f;
                v1444 = 1.0f;
                v1445 = 0.0f;
                v1446 = 0.0f;
                v1447 = v1326;
                v1448 = v1327;
                v1449 = v1328;
                v1450 = 0.0f;
                v1451 = 0.0f;
                v1452 = 0.0f;
            }
            // block 1438
            precise float v1453 = 1.0f / v284;
            precise float v1454 = -v755;
            precise float v1455 = v1454 * v1453;
            bool v1456 = v1454 == 0.0f;
            precise float v1457 = v1456 ? 0.0f : v1455;
            precise float v1458 = v1457 + 1.0f;
            precise float v1459 = saturate(v1458);
            precise float4 v1460 = cb128[63u];
            precise float v1461 = v1460.x;
            precise float4 v1462 = cb128[132u];
            precise float v1463 = v1462.z;
            precise float v1464 = v1462.w;
            precise float v1465 = mad(v1464, v1459, v708);
            precise float v1466 = mad(v1463, v1459, v709);
            precise float v1467 = mad(v1465, v1461, 0.5f);
            precise float v1468 = mad(v1466, v1461, 0.5f);
            precise float4 v1469 = srv14.SampleLevel(smp3, float2(v1468, v1467), 0.0f);
            precise float v1470 = v1469.x;
            precise float v1471 = abs(v1470);
            bool v1472 = v1471 > 0.0f;
            if (v1472)
            {
                // block 1474
                precise float4 v1475 = cb128[131u];
                precise float v1476 = v1475.w;
                precise float4 v1477 = cb128[133u];
                precise float v1478 = v1477.x;
                precise float v1479 = v1477.y;
                precise float v1480 = v1477.z;
                precise float v1481 = v1478 + v1466;
                precise float v1482 = v1479 + v1465;
                precise float v1483 = v1480 + v710;
                precise float v1484 = asfloat(0x3b03126fu) * v1481;
                precise float v1485 = asfloat(0x3b03126fu) * v1482;
                precise float v1486 = asfloat(0x3a83126fu) * v1483;
                precise float4 v1487 = srv3.SampleLevel(smp4, float3(v1484, v1485, v1486), 0.0f);
                precise float v1488 = v1487.x;
                precise float v1489 = asfloat(0xbd4ccccdu) + v1476;
                precise float4 v1490 = cb128[169u];
                precise float v1491 = v1490.w;
                precise float v1492 = v758 - v1489;
                precise float v1493 = -v1492;
                precise float v1494 = -20.0f * v1492;
                bool v1495 = v1493 == 0.0f;
                precise float v1496 = v1495 ? 0.0f : v1494;
                precise float v1497 = v1496 + 1.0f;
                precise float v1498 = saturate(v1497);
                precise float v1499 = v1498 * v1470;
                precise float v1500 = -0.75f + v1488;
                precise float v1501 = v1500 * 4.0f;
                precise float v1502 = saturate(v1501);
                precise float v1503 = -v1502;
                precise float v1504 = mad(v1499, v1491, v1503);
                precise float v1505 = v1491 * v1499;
                precise float v1506 = max(0.0f, v1504);
                v1508 = v1506;
                v1509 = v1505;
            }
            else
            {
                // block 1473
                v1508 = 0.0f;
                v1509 = 0.0f;
            }
            // block 1507
            uint4 v1510 = asuint(cb128[46u]);
            uint v1511 = v1510.x;
            uint v1512 = v1510.y;
            bool v1513 = 0.0f < v1509;
            if (v1513)
            {
                // block 1515
                precise float4 v1516 = cb128[171u];
                precise float v1517 = v1516.x;
                bool v1518 = v1517 <= 0.0f;
                if (v1518)
                {
                    // block 1578
                    v1580 = v1508;
                    v1581 = v1512;
                    v1582 = v1511;
                }
                else
                {
                    // block 1519
                    uint v1520 = v25 & 12u;
                    bool v1521 = isinf(-4.0f);
                    uint v1522 = 148u + v1520;
                    precise float2 raw1523 = skyData.Load<float2>(v1522);
                    uint v1526 = 160u + v1520;
                    precise float2 raw1527 = skyData.Load<float2>(v1526);
                    precise float4 v1523 = float4(WaveReadLaneFirst(raw1523), 0.0f, 0.0f);
                    precise float v1524 = v1523.x;
                    precise float v1525 = v1523.y;
                    precise float4 v1527 = float4(WaveReadLaneFirst(raw1527), 0.0f, 0.0f);
                    precise float v1528 = v1527.x;
                    precise float v1529 = v1527.y;
                    precise float v1530 = mad(v1524, v709, v1528);
                    precise float v1531 = mad(v1525, v708, v1529);
                    precise float v1532 = -0.5f + v1530;
                    precise float v1533 = -0.5f + v1531;
                    precise float v1534 = abs(v1532);
                    precise float v1535 = abs(v1533);
                    precise float v1536 = max(v1534, v1535);
                    precise float v1537 = -0.5f + v1536;
                    precise float v1538 = v1521 ? 4.0f : -4.0f;
                    precise float v1539 = v1538 * v1537;
                    precise float v1540 = saturate(v1539);
                    bool v1541 = 0.0f < v1540;
                    if (v1541)
                    {
                        // block 1543
                        precise float4 v1544 = srv27.SampleLevel(smp6, float2(v1530, v1531), 0.0f);
                        precise float v1545 = v1544.x;
                        precise float v1546 = v710 - v1545;
                        bool v1547 = 0.0f < v1546;
                        if (v1547)
                        {
                            // block 1549
                            precise float v1550 = v1516.y;
                            precise float v1551 = -v1517;
                            precise float v1552 = 1.0f / v1551;
                            uint v1553 = asuint(v1552);
                            precise float v1554 = v1546 - v1517;
                            precise float v1555 = v1540 * v1509;
                            uint v1556 = v1553 & 2147483647u;
                            bool v1557 = isinf(v1552);
                            uint v1558 = v1557 ? v1556 : v1553;
                            precise float v1559 = asfloat(v1558);
                            precise float v1560 = v1559 * v1554;
                            bool v1561 = v1554 == 0.0f;
                            precise float v1562 = v1561 ? 0.0f : v1560;
                            precise float v1563 = saturate(v1562);
                            precise float v1564 = -0.25f * v1540;
                            precise float v1565 = v1555 * v1563;
                            precise float v1566 = mad(v1564, v1563, 1.25f);
                            precise float v1567 = mad(v1550, v1565, v1508);
                            precise float v1568 = asfloat(v1511);
                            precise float v1569 = v1568 * v1566;
                            uint v1570 = asuint(v1569);
                            precise float v1571 = asfloat(v1512);
                            precise float v1572 = v1571 * v1566;
                            uint v1573 = asuint(v1572);
                            v1575 = v1567;
                            v1576 = v1573;
                            v1577 = v1570;
                        }
                        else
                        {
                            // block 1548
                            v1575 = v1508;
                            v1576 = v1512;
                            v1577 = v1511;
                        }
                    }
                    else
                    {
                        // block 1542
                        v1575 = v1508;
                        v1576 = v1512;
                        v1577 = v1511;
                    }
                    // block 1574
                    v1580 = v1575;
                    v1581 = v1576;
                    v1582 = v1577;
                }
            }
            else
            {
                // block 1514
                v1580 = v1508;
                v1581 = v1512;
                v1582 = v1511;
            }
            // block 1579
            precise float v1583 = v849.y;
            precise float v1584 = v707 - v580;
            precise float4 v1585 = cb128[32u];
            precise float v1586 = v1585.w;
            precise float4 v1587 = cb128[40u];
            precise float v1588 = v1587.x;
            precise float v1589 = v1587.y;
            precise float v1590 = v1587.z;
            precise float4 v1591 = cb128[52u];
            precise float v1592 = v1591.x;
            precise float v1593 = v1591.y;
            precise float v1594 = v1591.z;
            precise float4 v1595 = cb128[58u];
            precise float v1596 = v1595.x;
            precise float v1597 = v1595.y;
            precise float v1598 = v1595.z;
            precise float4 v1599 = cb128[164u];
            precise float v1600 = v1599.w;
            precise float4 v1601 = cb128[165u];
            precise float v1602 = v1601.x;
            precise float v1603 = v1592 * v1580;
            precise float v1604 = v1593 * v1580;
            precise float v1605 = v1594 * v1580;
            precise float v1606 = mad(v1592, v1580, v1446);
            precise float v1607 = mad(v1593, v1580, v1445);
            precise float v1608 = mad(v707, v1600, v1602);
            precise float v1609 = saturate(v1608);
            precise float v1610 = mad(v1594, v1580, v1443);
            precise float v1611 = max(v1603, v1604);
            precise float v1612 = max(v1611, v1605);
            precise float v1613 = mad(v1596, v1580, v1440);
            precise float v1614 = mad(v1597, v1580, v1441);
            precise float v1615 = mad(v1598, v1580, v1442);
            precise float v1616 = v1612 + v1450;
            precise float v1617 = v1609 * v1612;
            precise float v1618 = asfloat(v1582);
            precise float v1619 = mad(v1612, v1618, v1452);
            precise float v1620 = asfloat(v1581);
            precise float v1621 = mad(v1612, v1620, v1451);
            precise float v1622 = mad(v1589, v1612, v1449);
            precise float v1623 = v1616 + v1325;
            precise float v1624 = mad(v1590, v1612, v1447);
            precise float v1625 = mad(v1588, v1617, v1448);
            precise float v1626 = mad(v1583, v1616, v868);
            precise float v1627 = v1586 * v1616;
            precise float v1628 = v274 + v709;
            precise float v1629 = v275 + v708;
            precise float v1630 = v276 + v710;
            precise float v1631 = v1584 * v665;
            bool v1632 = v1584 == 0.0f;
            precise float v1633 = v1632 ? 0.0f : v1631;
            precise float v1634 = saturate(v1633);
            // The original test against nextafter(1,+inf) always passes after saturate.
            {
                // block 1637
                // Traverse the wave union of occupied cells, then the set bits in each cell.
                precise float v1638 = 32.0f * v1634;
                uint v1639 = uint(v1638);
                uint v1640 = v1639 << 1u;
                uint v1641 = v1639 << 2u;
                uint v1642 = v1641 + v1640;
                uint v1643 = 5u + v1642;
                uint4 v1644 = srv7.Load(int4(v442, v443, v1643, 0u));
                uint v1645 = v1644.x;
                uint v1646 = WaveActiveBitOr(v1645);
                bool v1647 = v1646 == 0u;
                if (v1647)
                {
                    // block 2166
                    v2168 = v1613;
                    v2169 = v1614;
                    v2170 = v1615;
                    v2171 = v859;
                    v2172 = v858;
                    v2173 = v857;
                    v2174 = v1322;
                    v2175 = v1323;
                    v2176 = v1324;
                    v2177 = v1610;
                    v2178 = v1607;
                    v2179 = v1606;
                    v2180 = v1626;
                    v2181 = v1624;
                    v2182 = v1625;
                    v2183 = v1622;
                    v2184 = v1621;
                    v2185 = v1619;
                    v2186 = v1627;
                    v2187 = 0.0f;
                    v2188 = v1623;
                    v2189 = v1623;
                }
                else
                {
                    // block 1648
                    uint v1650 = firstbitlow(v1646);
                    uint v1651 = firstbithigh(v1646);
                    // Nonzero 32-bit mask: low <= high <= 31. Both loops take at most
                    // 32 steps, so the paired srv2 indices are bounded by 2047.
                    {
                        v1656 = v1613;
                        v1657 = v1614;
                        v1658 = v1615;
                        v1659 = v859;
                        v1660 = v858;
                        v1661 = v857;
                        v1662 = v1322;
                        v1663 = v1323;
                        v1664 = v1324;
                        v1665 = v1610;
                        v1666 = v1607;
                        v1667 = v1606;
                        v1668 = v1626;
                        v1669 = v1624;
                        v1670 = v1625;
                        v1671 = v1622;
                        v1672 = v1621;
                        v1673 = v1619;
                        v1674 = v1627;
                        v1675 = 0.0f;
                        v1676 = v1623;
                        v1677 = v1623;
                        v1678 = v1650;
                        [loop] while (true)
                        {
                            // block 1654
                            uint v1679 = v1678 + v1642;
                            uint4 v1680 = srv7.Load(int4(v442, v443, v1679, 0u));
                            uint v1681 = v1680.x;
                            uint v1682 = WaveActiveBitOr(v1681);
                            bool v1683 = v1682 == 0u;
                            if (v1683)
                            {
                                // block 2135
                                v2137 = v1656;
                                v2138 = v1657;
                                v2139 = v1658;
                                v2140 = v1659;
                                v2141 = v1660;
                                v2142 = v1661;
                                v2143 = v1662;
                                v2144 = v1663;
                                v2145 = v1664;
                                v2146 = v1665;
                                v2147 = v1666;
                                v2148 = v1667;
                                v2149 = v1668;
                                v2150 = v1669;
                                v2151 = v1670;
                                v2152 = v1671;
                                v2153 = v1672;
                                v2154 = v1673;
                                v2155 = v1674;
                                v2156 = v1675;
                                v2157 = v1676;
                                v2158 = v1677;
                            }
                            else
                            {
                                // block 1684
                                v1687 = v1656;
                                v1688 = v1657;
                                v1689 = v1658;
                                v1690 = v1659;
                                v1691 = v1660;
                                v1692 = v1661;
                                v1693 = v1662;
                                v1694 = v1663;
                                v1695 = v1664;
                                v1696 = v1665;
                                v1697 = v1666;
                                v1698 = v1667;
                                v1699 = v1668;
                                v1700 = v1669;
                                v1701 = v1670;
                                v1702 = v1671;
                                v1703 = v1672;
                                v1704 = v1673;
                                v1705 = v1674;
                                v1706 = v1675;
                                v1707 = v1676;
                                v1708 = v1677;
                                v1709 = v1682;
                                [loop] while (true)
                                {
                                    // block 1685
                                    uint v1710 = v1678 << 5u;
                                    uint v1711 = firstbitlow(v1709);
                                    uint v1712 = v1711 + v1710;
                                    uint v1713 = v1712 << 1u;
                                    uint v1714 = v1712 * 9u;
                                    uint v1715 = v1713 | 1u;
                                    precise float4 v1721 = srv2.Load(v1713);
                                    precise float v1722 = v1721.x;
                                    precise float v1723 = v1721.y;
                                    precise float v1724 = v1721.z;
                                    precise float4 v1726 = srv2.Load(v1715);
                                    precise float v1727 = v1726.x;
                                    precise float v1728 = v1726.y;
                                    precise float v1729 = v1726.z;
                                    uint lightBase = v425 + v1714 * 16u;
                                    uint4 row2 = lightRow(lights, lightBase + 32u);
                                    precise float v1733 = asfloat(row2.x);
                                    precise float v1737 = asfloat(row2.y);
                                    precise float v1741 = asfloat(row2.z);
                                    uint v1745 = row2.w;
                                    uint4 row3 = lightRow(lights, lightBase + 48u);
                                    uint v1750 = row3.x;
                                    uint v1755 = row3.y;
                                    uint v1760 = row3.z;
                                    uint v1765 = row3.w;
                                    uint4 row7 = lightRow(lights, lightBase + 112u);
                                    precise float v1769 = asfloat(row7.x);
                                    precise float v1773 = asfloat(row7.y);
                                    precise float v1777 = asfloat(row7.z);
                                    precise float v1781 = asfloat(row7.w);
                                    uint4 row8 = lightRow(lights, lightBase + 128u);
                                    precise float v1786 = asfloat(row8.x);
                                    precise float v1791 = asfloat(row8.y);
                                    precise float v1796 = asfloat(row8.z);
                                    precise float v1801 = asfloat(row8.w);
                                    uint4 row9 = lightRow(lights, lightBase + 144u);
                                    precise float v1806 = asfloat(row9.x);
                                    precise float v1811 = asfloat(row9.y);
                                    precise float v1816 = asfloat(row9.z);
                                    precise float v1821 = asfloat(row9.w);
                                    uint4 row10 = lightRow(lights, lightBase + 160u);
                                    precise float v1826 = asfloat(row10.x);
                                    precise float v1831 = asfloat(row10.y);
                                    precise float v1836 = asfloat(row10.z);
                                    precise float v1841 = asfloat(row10.w);
                                    precise float v1842 = v1628 - v1733;
                                    precise float v1843 = v1629 - v1737;
                                    precise float v1844 = v1630 - v1741;
                                    bool v1845 = v1836 < 0.0f;
                                    bool v1846 = v1836 > 0.0f;
                                    bool v1847 = v1845 || v1846;
                                    precise float v1848 = v1777 * v1842;
                                    precise float v1849 = v1773 * v1842;
                                    precise float v1850 = v1769 * v1842;
                                    uint v1851 = (v1765 >> 2u) & 0x1u;
                                    precise float v1852 = mad(v1796, v1843, v1848);
                                    precise float v1853 = mad(v1791, v1843, v1849);
                                    precise float v1854 = mad(v1786, v1843, v1850);
                                    bool v1855 = v1851 != 1u;
                                    precise float v1856 = v1847 ? v1836 : asfloat(0x38d1b717u);
                                    precise float v1857 = v1856 + v1856;
                                    precise float v1858 = mad(v1816, v1844, v1852);
                                    precise float v1859 = mad(v1811, v1844, v1853);
                                    precise float v1860 = mad(v1806, v1844, v1854);
                                    precise float v1861 = 1.0f / v1857;
                                    precise float v1862 = mad(v1831, v1858, 1.0f);
                                    precise float v1863 = 4.0f * v1859;
                                    precise float v1864 = -v1836;
                                    precise float v1865 = mad(v1864, v1859, v1862);
                                    precise float v1866 = v1865 * v1865;
                                    precise float v1867 = mad(v1856, v1863, v1866);
                                    precise float v1868 = sqrt(v1867);
                                    precise float v1869 = v1868 - v1865;
                                    precise float v1870 = v1869 * v1861;
                                    bool v1871 = v1869 == 0.0f;
                                    precise float v1872 = v1871 ? 0.0f : v1870;
                                    precise float v1873 = mad(v1872, v1836, 1.0f);
                                    precise float v1874 = mad(v1872, v1841, 1.0f);
                                    precise float v1875 = 1.0f / v1873;
                                    precise float v1876 = v1858 * v1875;
                                    bool v1877 = v1858 == 0.0f;
                                    precise float v1878 = v1877 ? 0.0f : v1876;
                                    precise float v1879 = mad(v1826, v1878, v1874);
                                    precise float v1880 = 1.0f / v1879;
                                    precise float v1881 = v1860 * v1880;
                                    bool v1882 = v1860 == 0.0f;
                                    precise float v1883 = v1882 ? 0.0f : v1881;
                                    if (v1855)
                                    {
                                        // block 1891
                                        precise float v1892 = v1872 * v1872;
                                        precise float v1893 = mad(v1878, v1878, v1892);
                                        precise float v1894 = mad(v1883, v1883, v1893);
                                        precise float v1895 = sqrt(v1894);
                                        uint v1896 = asuint(v1895);
                                        v1898 = v1896;
                                        v1899 = v1896;
                                        v1900 = v1896;
                                    }
                                    else
                                    {
                                        // block 1884
                                        uint v1885 = asuint(v1872);
                                        uint v1886 = asuint(v1878);
                                        uint v1887 = asuint(v1883);
                                        uint v1888 = 2147483647u & v1887;
                                        uint v1889 = 2147483647u & v1885;
                                        uint v1890 = 2147483647u & v1886;
                                        v1898 = v1890;
                                        v1899 = v1889;
                                        v1900 = v1888;
                                    }
                                    // block 1897
                                    // Clear exactly the bit selected by firstbitlow, preserving light order.
                                    uint v1903 = v1709 & (v1709 - 1u);
                                    precise float v1904 = asfloat(v1900);
                                    precise float v1905 = -v1904;
                                    precise float v1906 = mad(v1781, v1905, v1781);
                                    precise float v1907 = saturate(v1906);
                                    precise float v1908 = asfloat(v1899);
                                    precise float v1909 = -v1908;
                                    precise float v1910 = mad(v1801, v1909, v1801);
                                    precise float v1911 = saturate(v1910);
                                    uint v1912 = v1745 >> 16u;
                                    precise float v1913 = asfloat(v1898);
                                    precise float v1914 = -v1913;
                                    precise float v1915 = mad(v1821, v1914, v1821);
                                    precise float v1916 = saturate(v1915);
                                    precise float v1917 = f16tof32(v1912);
                                    precise float v1918 = log2(v1907);
                                    uint v1919 = v1714 + 6u;
                                    precise float v1920 = f16tof32(v1745);
                                    uint v1921 = v1919 << 4u;
                                    uint v1922 = v1765 >> 16u;
                                    precise float v1923 = log2(v1911);
                                    precise float v1924 = f16tof32(v1922);
                                    uint v1925 = v425 + v1921;
                                    uint v1926 = v1925 | 12u;
                                    uint v1927 = min(v1926, 2147483584u);
                                    uint4 v1928 = uint4(lights.Load(v1927), 0u, 0u, 0u);
                                    uint v1929 = v1928.x;
                                    uint v1930 = v1755 >> 16u;
                                    precise float v1931 = log2(v1916);
                                    precise float v1932 = v1917 * v1918;
                                    bool v1933 = v1917 == 0.0f;
                                    precise float v1934 = v1933 ? 0.0f : v1932;
                                    precise float v1935 = v1920 * v1923;
                                    bool v1936 = v1920 == 0.0f;
                                    precise float v1937 = v1936 ? 0.0f : v1935;
                                    precise float v1938 = exp2(v1934);
                                    precise float v1939 = saturate(v1938);
                                    precise float v1940 = v1924 * v1931;
                                    bool v1941 = v1924 == 0.0f;
                                    precise float v1942 = v1941 ? 0.0f : v1940;
                                    precise float v1943 = exp2(v1937);
                                    precise float v1944 = saturate(v1943);
                                    precise float v1945 = f16tof32(v1755);
                                    precise float v1946 = asfloat(0x3b808081u) * v1939;
                                    precise float v1947 = exp2(v1942);
                                    precise float v1948 = saturate(v1947);
                                    precise float v1949 = f16tof32(v1930);
                                    uint v1950 = v1929 & 255u;
                                    precise float v1951 = float(v1950);
                                    bool v1952 = 0.0f == v1945;
                                    precise float v1953 = v1946 * v1944;
                                    bool v1954 = 10000.0f <= v1949;
                                    precise float v1955 = v1953 * v1948;
                                    precise float v1957 = v1951 * v1955;
                                    uint4 row4 = lightRow(lights, lightBase + 64u);
                                    bool v1959 = v1954 || v1952;
                                    if (v1959)
                                    {
                                        // block 2001
                                        v2003 = v1957;
                                    }
                                    else
                                    {
                                        // block 1960
                                        uint v1964 = row4.x;
                                        uint v1968 = row4.y;
                                        uint v1972 = row4.w;
                                        uint v1973 = v1968 >> 16u;
                                        uint v1974 = v1972 >> 16u;
                                        uint v1975 = v1964 >> 16u;
                                        precise float v1976 = f16tof32(v1972);
                                        precise float v1977 = f16tof32(v1968);
                                        precise float v1978 = f16tof32(v1964);
                                        precise float v1979 = f16tof32(v1975);
                                        precise float v1980 = f16tof32(v1973);
                                        precise float v1981 = f16tof32(v1974);
                                        precise float v1982 = mad(v1976, v1878, v1977);
                                        precise float v1983 = mad(v1979, v1883, v1978);
                                        precise float v1984 = mad(v1981, v1872, v1980);
                                        precise float4 v1985 = srv3.SampleLevel(smp4, float3(v1983, v1984, v1982), 0.0f);
                                        precise float v1986 = v1985.x;
                                        precise float v1987 = -1.0f + v1957;
                                        precise float v1988 = mad(v1986, v1949, v1945);
                                        precise float v1989 = saturate(v1988);
                                        precise float v1990 = 1.0f / v1989;
                                        uint v1991 = asuint(v1990);
                                        precise float v1992 = v1987 + v1989;
                                        uint v1993 = 2147483647u & v1991;
                                        bool v1994 = isinf(v1990);
                                        uint v1995 = v1994 ? v1993 : v1991;
                                        precise float v1996 = asfloat(v1995);
                                        precise float v1997 = v1996 * v1992;
                                        bool v1998 = v1992 == 0.0f;
                                        precise float v1999 = v1998 ? 0.0f : v1997;
                                        precise float v2000 = saturate(v1999);
                                        v2003 = v2000;
                                    }
                                    // block 2002
                                    uint v2004 = v1714 + 5u;
                                    uint v2005 = v2004 << 4u;
                                    precise float v2006 = v1722 * v2003;
                                    precise float v2007 = v1723 * v2003;
                                    precise float v2008 = v1724 * v2003;
                                    precise float v2009 = v1727 * v2003;
                                    precise float v2010 = v1728 * v2003;
                                    precise float v2011 = v1729 * v2003;
                                    precise float v2012 = max(v2006, v2007);
                                    precise float v2013 = max(v2012, v2008);
                                    precise float v2014 = f16tof32(v1750);
                                    uint v2019 = row4.z;
                                    uint v2020 = v425 + v2005;
                                    uint v2021 = v2020 | 12u;
                                    uint v2022 = min(v2021, 2147483584u);
                                    uint4 v2023 = uint4(lights.Load(v2022), 0u, 0u, 0u);
                                    uint v2024 = v2023.x;
                                    uint v2025 = (v1760 >> 8u) & 0xffu;
                                    precise float v2026 = float(v2025);
                                    uint v2027 = v1760 & 255u;
                                    precise float v2028 = float(v2027);
                                    uint v2029 = v1760 >> 16u;
                                    precise float v2030 = f16tof32(v2029);
                                    precise float v2031 = asfloat(0x3b808081u) * v2028;
                                    precise float v2032 = asfloat(0x3b808081u) * v2026;
                                    precise float v2033 = v2014 * v2013;
                                    precise float v2034 = v2030 * v2013;
                                    precise float v2035 = v2032 * v2013;
                                    precise float v2036 = v2031 * v2013;
                                    uint v2037 = v1765 & 3u;
                                    precise float v2038 = f16tof32(v2019);
                                    uint v2039 = v2024 >> 16u;
                                    precise float v2040 = f16tof32(v2024);
                                    precise float v2041 = f16tof32(v2039);
                                    bool v2042 = v2037 == 0u;
                                    precise float v2043 = v2040 * v2013;
                                    precise float v2044 = v2041 * v2013;
                                    precise float v2045 = v2038 * v2013;
                                    if (v2042)
                                    {
                                        // block 2083
                                        v2085 = v1690;
                                        v2086 = v1691;
                                        v2087 = v1692;
                                        v2088 = v1693;
                                        v2089 = v1694;
                                        v2090 = v1695;
                                        v2091 = v1700;
                                        v2092 = v2009;
                                        v2093 = v2010;
                                        v2094 = v2011;
                                        v2095 = v2013;
                                        v2096 = v2007;
                                        v2097 = v2008;
                                        v2098 = v2006;
                                        v2099 = v2033;
                                        v2100 = v2034;
                                        v2101 = v2035;
                                        v2102 = v2036;
                                        v2103 = v2043;
                                        v2104 = v2044;
                                        v2105 = v2045;
                                    }
                                    else
                                    {
                                        // block 2046
                                        precise float v2047 = 1.0f - v1957;
                                        precise float v2048 = v2006 - v1698;
                                        precise float v2049 = v2007 - v1697;
                                        precise float v2050 = v2008 - v1696;
                                        precise float v2051 = v2009 - v1687;
                                        precise float v2052 = v2010 - v1688;
                                        precise float v2053 = v2011 - v1689;
                                        precise float v2054 = v2033 - v1708;
                                        precise float v2055 = v2034 - v1699;
                                        precise float v2056 = v2035 - v1702;
                                        precise float v2057 = v2036 - v1701;
                                        precise float v2058 = v2044 - v1704;
                                        precise float v2059 = v2043 - v1703;
                                        precise float v2060 = v2045 - v1705;
                                        precise float v2061 = v2013 - v1707;
                                        precise float v2062 = v2048 * v1957;
                                        precise float v2063 = v2049 * v1957;
                                        precise float v2064 = v2050 * v1957;
                                        precise float v2065 = v2047 * v1695;
                                        precise float v2066 = v2047 * v1694;
                                        precise float v2067 = v2047 * v1693;
                                        precise float v2068 = v2047 * v1692;
                                        precise float v2069 = v2047 * v1691;
                                        precise float v2070 = v2047 * v1690;
                                        precise float v2071 = v2047 * v1700;
                                        precise float v2072 = v2051 * v1957;
                                        precise float v2073 = v2052 * v1957;
                                        precise float v2074 = v2053 * v1957;
                                        precise float v2075 = v2054 * v1957;
                                        precise float v2076 = v2055 * v1957;
                                        precise float v2077 = v2056 * v1957;
                                        precise float v2078 = v2057 * v1957;
                                        precise float v2079 = v2058 * v1957;
                                        precise float v2080 = v2059 * v1957;
                                        precise float v2081 = v2060 * v1957;
                                        precise float v2082 = v2061 * v1957;
                                        v2085 = v2070;
                                        v2086 = v2069;
                                        v2087 = v2068;
                                        v2088 = v2067;
                                        v2089 = v2066;
                                        v2090 = v2065;
                                        v2091 = v2071;
                                        v2092 = v2072;
                                        v2093 = v2073;
                                        v2094 = v2074;
                                        v2095 = v2082;
                                        v2096 = v2063;
                                        v2097 = v2064;
                                        v2098 = v2062;
                                        v2099 = v2075;
                                        v2100 = v2076;
                                        v2101 = v2077;
                                        v2102 = v2078;
                                        v2103 = v2080;
                                        v2104 = v2079;
                                        v2105 = v2081;
                                    }
                                    // block 2084
                                    uint v2106 = (v1765 >> 3u) & 0x1fu;
                                    uint v2107 = (v1765 >> 8u) & 0x1fu;
                                    precise float v2108 = float(v2106);
                                    precise float v2109 = float(v2107);
                                    precise float v2110 = asfloat(0x3d042108u) * v2108;
                                    precise float v2111 = asfloat(0x3d042108u) * v2109;
                                    v2112 = v1696 + v2097;
                                    v2113 = v1697 + v2096;
                                    precise float v2114 = v1706 - v2110;
                                    precise float v2115 = v2110 - v1706;
                                    v2116 = v1698 + v2098;
                                    v2117 = v1703 + v2103;
                                    v2118 = v1704 + v2104;
                                    v2119 = v1705 + v2105;
                                    precise float v2120 = mad(v2111, v2114, v2115);
                                    v2121 = v1702 + v2101;
                                    v2122 = v1701 + v2102;
                                    v2123 = v1708 + v2099;
                                    v2124 = v1699 + v2100;
                                    v2125 = v1689 + v2094;
                                    v2126 = v1688 + v2093;
                                    v2127 = v1687 + v2092;
                                    v2128 = v2095 + v1707;
                                    v2129 = mad(v2120, v1957, v1706);
                                    bool v2130 = v1903 == 0u;
                                    if (v2130)
                                    {
                                        break;
                                    }
                                    else
                                    {
                                        // block 2131
                                        v1687 = v2127;
                                        v1688 = v2126;
                                        v1689 = v2125;
                                        v1690 = v2085;
                                        v1691 = v2086;
                                        v1692 = v2087;
                                        v1693 = v2088;
                                        v1694 = v2089;
                                        v1695 = v2090;
                                        v1696 = v2112;
                                        v1697 = v2113;
                                        v1698 = v2116;
                                        v1699 = v2124;
                                        v1700 = v2091;
                                        v1701 = v2122;
                                        v1702 = v2121;
                                        v1703 = v2117;
                                        v1704 = v2118;
                                        v1705 = v2119;
                                        v1706 = v2129;
                                        v1707 = v2128;
                                        v1708 = v2123;
                                        v1709 = v1903;
                                        continue;
                                    }
                                }
                                // block 2134
                                v2137 = v2127;
                                v2138 = v2126;
                                v2139 = v2125;
                                v2140 = v2085;
                                v2141 = v2086;
                                v2142 = v2087;
                                v2143 = v2088;
                                v2144 = v2089;
                                v2145 = v2090;
                                v2146 = v2112;
                                v2147 = v2113;
                                v2148 = v2116;
                                v2149 = v2124;
                                v2150 = v2091;
                                v2151 = v2122;
                                v2152 = v2121;
                                v2153 = v2117;
                                v2154 = v2118;
                                v2155 = v2119;
                                v2156 = v2129;
                                v2157 = v2128;
                                v2158 = v2123;
                            }
                            // block 2136
                            uint v2159 = v1678 + 1u;
                            bool v2160 = v2159 > v1651;
                            if (v2160)
                            {
                                break;
                            }
                            else
                            {
                                // block 2161
                                v1656 = v2137;
                                v1657 = v2138;
                                v1658 = v2139;
                                v1659 = v2140;
                                v1660 = v2141;
                                v1661 = v2142;
                                v1662 = v2143;
                                v1663 = v2144;
                                v1664 = v2145;
                                v1665 = v2146;
                                v1666 = v2147;
                                v1667 = v2148;
                                v1668 = v2149;
                                v1669 = v2150;
                                v1670 = v2151;
                                v1671 = v2152;
                                v1672 = v2153;
                                v1673 = v2154;
                                v1674 = v2155;
                                v1675 = v2156;
                                v1676 = v2157;
                                v1677 = v2158;
                                v1678 = v2159;
                                continue;
                            }
                        }
                        // block 2164
                        v2168 = v2137;
                        v2169 = v2138;
                        v2170 = v2139;
                        v2171 = v2140;
                        v2172 = v2141;
                        v2173 = v2142;
                        v2174 = v2143;
                        v2175 = v2144;
                        v2176 = v2145;
                        v2177 = v2146;
                        v2178 = v2147;
                        v2179 = v2148;
                        v2180 = v2149;
                        v2181 = v2150;
                        v2182 = v2151;
                        v2183 = v2152;
                        v2184 = v2153;
                        v2185 = v2154;
                        v2186 = v2155;
                        v2187 = v2156;
                        v2188 = v2157;
                        v2189 = v2158;
                    }
                }
            }
            // block 2167
            uint4 v2190 = asuint(cb128[31u]);
            uint v2191 = v2190.x;
            uint v2192 = v2190.y;
            bool v2193 = 0.0f < v2188;
            precise float v2194 = 1.0f / v2188;
            precise float v2195 = v2194 * v2180;
            bool v2196 = v2180 == 0.0f;
            precise float v2197 = v2196 ? 0.0f : v2195;
            precise float v2198 = v2193 ? v2197 : v2180;
            precise float v2199 = v2194 * v2189;
            bool v2200 = v2189 == 0.0f;
            precise float v2201 = v2200 ? 0.0f : v2199;
            precise float v2202 = v2193 ? v2201 : 1.0f;
            precise float v2203 = v2194 * v2186;
            bool v2204 = v2186 == 0.0f;
            precise float v2205 = v2204 ? 0.0f : v2203;
            precise float v2206 = v2193 ? v2205 : v2186;
            precise float v2207 = v2194 * v2185;
            bool v2208 = v2185 == 0.0f;
            precise float v2209 = v2208 ? 0.0f : v2207;
            precise float v2210 = v2193 ? v2209 : v2185;
            precise float v2211 = v2194 * v2184;
            bool v2212 = v2184 == 0.0f;
            precise float v2213 = v2212 ? 0.0f : v2211;
            precise float v2214 = v2193 ? v2213 : v2184;
            precise float v2215 = v2194 * v2182;
            bool v2216 = v2182 == 0.0f;
            precise float v2217 = v2216 ? 0.0f : v2215;
            precise float v2218 = v2193 ? v2217 : v2182;
            precise float v2219 = v2194 * v2183;
            bool v2220 = v2183 == 0.0f;
            precise float v2221 = v2220 ? 0.0f : v2219;
            precise float v2222 = v2193 ? v2221 : v2183;
            precise float v2223 = v2194 * v2181;
            bool v2224 = v2181 == 0.0f;
            precise float v2225 = v2224 ? 0.0f : v2223;
            precise float v2226 = v2193 ? v2225 : v2181;
            precise float v2227 = asfloat(v2191);
            precise float v2228 = asfloat(v2192);
            precise float v2229 = mad(v2227, v677, v2228);
            precise float v2230 = saturate(v2229);
            bool v2231 = 1.0f > v2230;
            if (v2231)
            {
                // block 2233
                bool v2234 = 0.0f < v2210;
                bool v2235 = 0.0f > v2210;
                bool v2236 = v2234 || v2235;
                bool v2237 = 0.0f < v2214;
                bool v2238 = 0.0f > v2214;
                bool v2239 = v2237 || v2238;
                bool v2240 = v2239 && v2236;
                if (v2240)
                {
                    // block 2242
                    uint v2243 = v2190.z;
                    uint v2244 = v2190.w;
                    precise float v2245 = v1585.x;
                    precise float v2246 = v1585.y;
                    precise float v2247 = v1585.z;
                    precise float v2248 = 1.0f / v2214;
                    precise float4 v2249 = cb128[30u];
                    precise float v2250 = v2249.z;
                    precise float v2251 = v2249.w;
                    precise float v2252 = v2250 * v709;
                    uint v2253 = v2243 * 3u;
                    precise float v2254 = v2250 * v708;
                    precise float v2256 = v2251 * v710;
                    uint v2262 = v2253 << 2u;
                    precise float v2263 = v2245 * v2206;
                    uint v2264 = v2262 + 16u;
                    uint v2265 = v2264 >> 2u;
                    uint v2267 = min(v2265, 32u);
                    uint v2269 = codeWords[v2267];
                    uint v2270 = v2253 + 1u;
                    precise float v2271 = asfloat(v2244);
                    precise float v2272 = v2271 + -1.0f;
                    precise float v2274 = v2246 * v2206;
                    uint v2280 = v2270 << 2u;
                    precise float v2281 = v2247 * v2206;
                    precise float v2282 = v2272 * v2263;
                    uint v2283 = v2280 + 16u;
                    uint v2284 = v2283 >> 2u;
                    uint v2286 = min(v2284, 32u);
                    uint v2288 = codeWords[v2286];
                    uint v2289 = v2253 + 2u;
                    precise float v2290 = v2272 * v2274;
                    precise float v2292 = -v2282;
                    precise float v2293 = mad(v2252, 4.0f, v2292);
                    uint v2299 = v2289 << 2u;
                    precise float v2300 = v2272 * v2281;
                    precise float v2301 = v2271 * v2263;
                    uint v2302 = v2299 + 16u;
                    uint v2303 = v2302 >> 2u;
                    uint v2305 = min(v2303, 32u);
                    uint v2307 = codeWords[v2305];
                    uint v2308 = v2253 + 3u;
                    precise float v2309 = v2271 * v2274;
                    precise float v2311 = v2271 * v2281;
                    uint v2317 = v2308 << 2u;
                    precise float v2318 = -v2301;
                    precise float v2319 = mad(v2252, 4.0f, v2318);
                    precise float v2320 = -v2290;
                    precise float v2321 = mad(v2254, 4.0f, v2320);
                    uint v2322 = v2317 + 16u;
                    uint v2323 = v2322 >> 2u;
                    uint v2325 = min(v2323, 32u);
                    uint v2327 = codeWords[v2325];
                    uint v2328 = v2253 + 4u;
                    precise float v2329 = -v2309;
                    precise float v2330 = mad(v2254, 4.0f, v2329);
                    precise float v2332 = -v2300;
                    precise float v2333 = mad(v2256, 4.0f, v2332);
                    uint v2339 = v2328 << 2u;
                    precise float v2340 = -v2311;
                    precise float v2341 = mad(v2256, 4.0f, v2340);
                    uint v2342 = v2253 + 5u;
                    uint v2343 = v2339 + 16u;
                    uint v2344 = v2343 >> 2u;
                    uint v2346 = min(v2344, 32u);
                    uint v2348 = codeWords[v2346];
                    precise float v2350 = asfloat(v2269);
                    precise float v2351 = mad(v2350, v2206, v2319);
                    uint v2357 = v2342 << 2u;
                    precise float v2358 = asfloat(v2288);
                    precise float v2359 = mad(v2358, v2206, v2330);
                    precise float v2360 = asfloat(v2307);
                    precise float v2361 = mad(v2360, v2206, v2341);
                    uint v2362 = v2357 + 16u;
                    uint v2363 = v2362 >> 2u;
                    uint v2365 = min(v2363, 32u);
                    uint v2367 = codeWords[v2365];
                    precise float v2368 = asfloat(v2327);
                    precise float v2369 = mad(v2368, v2206, v2293);
                    precise float v2370 = asfloat(v2348);
                    precise float v2371 = mad(v2370, v2206, v2321);
                    precise float v2372 = asfloat(v2367);
                    precise float v2373 = mad(v2372, v2206, v2333);
                    precise float4 v2374 = srv3.SampleLevel(smp4, float3(v2351, v2359, v2361), 0.0f);
                    precise float v2375 = v2374.x;
                    precise float4 v2376 = srv3.SampleLevel(smp4, float3(v2369, v2371, v2373), 0.0f);
                    precise float v2377 = v2376.x;
                    precise float v2378 = v2375 - v2210;
                    precise float v2379 = v2377 - v2375;
                    precise float v2380 = mad(v2271, v2379, v2378);
                    precise float v2381 = v2380 * v2248;
                    bool v2382 = v2380 == 0.0f;
                    precise float v2383 = v2382 ? 0.0f : v2381;
                    precise float v2384 = saturate(v2383);
                    precise float v2385 = v2384 * v2384;
                    precise float v2386 = -2.0f * v2384;
                    precise float v2387 = v2386 + 3.0f;
                    precise float v2388 = v2385 * v2387;
                    precise float v2389 = -v2385;
                    precise float v2390 = mad(v2389, v2387, 1.0f);
                    precise float v2391 = mad(v2390, v2230, v2388);
                    precise float v2392 = v2391 * v2179;
                    precise float v2393 = v2391 * v2178;
                    precise float v2394 = v2391 * v2177;
                    precise float v2395 = v2391 * v2168;
                    precise float v2396 = v2391 * v2169;
                    precise float v2397 = v2391 * v2170;
                    v2399 = v2395;
                    v2400 = v2396;
                    v2401 = v2397;
                    v2402 = v2394;
                    v2403 = v2393;
                    v2404 = v2392;
                }
                else
                {
                    // block 2241
                    v2399 = v2168;
                    v2400 = v2169;
                    v2401 = v2170;
                    v2402 = v2177;
                    v2403 = v2178;
                    v2404 = v2179;
                }
            }
            else
            {
                // block 2232
                v2399 = v2168;
                v2400 = v2169;
                v2401 = v2170;
                v2402 = v2177;
                v2403 = v2178;
                v2404 = v2179;
            }
            // block 2398
            precise float4 v2405 = cb129[33u];
            precise float v2406 = v2405.x;
            precise float v2407 = v2405.y;
            precise float v2408 = v2405.z;
            precise float v2409 = v2405.w;
            precise float4 v2410 = cb129[34u];
            precise float v2411 = v2410.x;
            precise float v2412 = v2410.y;
            precise float v2413 = v2410.z;
            precise float v2414 = v2410.w;
            precise float4 v2415 = cb129[35u];
            precise float v2416 = v2415.x;
            precise float v2417 = v2415.y;
            precise float v2418 = v2415.z;
            precise float v2419 = v2415.w;
            precise float v2420 = v2406 * v1628;
            precise float v2421 = v2411 * v1628;
            precise float v2422 = v2416 * v1628;
            precise float v2423 = mad(v2407, v1629, v2420);
            precise float v2424 = mad(v2412, v1629, v2421);
            precise float v2425 = mad(v2417, v1629, v2422);
            precise float v2426 = mad(v2408, v1630, v2423);
            precise float v2427 = mad(v2413, v1630, v2424);
            precise float v2428 = mad(v2418, v1630, v2425);
            precise float v2429 = v2409 + v2426;
            precise float v2430 = v2414 + v2427;
            precise float v2431 = v2419 + v2428;
            precise float v2432 = mad(v2429, 2.0f, -1.0f);
            precise float v2433 = mad(v2430, 2.0f, -1.0f);
            precise float v2434 = abs(v2432);
            bool v2435 = v2434 > 1.0f;
            precise float v2436 = abs(v2433);
            bool v2437 = v2436 > 1.0f;
            bool v2438 = v2437 || v2435;
            if (v2438)
            {
                // block 2454
                v2456 = 1.0f;
                v2457 = 0.0f;
                v2458 = 0.0f;
                v2459 = 0.0f;
            }
            else
            {
                // block 2439
                uint v2440 = asuint(v2432);
                uint v2441 = asuint(v2433);
                uint v2442 = 2147483647u & v2440;
                uint v2443 = 2147483647u & v2441;
                precise float4 v2444 = srv19.SampleLevel(smp0, float2(v2429, v2430), 1.0f);
                precise float v2445 = v2444.x;
                precise float v2446 = v2444.y;
                precise float v2447 = v2444.z;
                precise float v2448 = asfloat(v2442);
                precise float v2449 = asfloat(v2443);
                precise float v2450 = max(v2448, v2449);
                precise float v2451 = asfloat(0xbf666666u) + v2450;
                precise float v2452 = 10.0f * v2451;
                precise float v2453 = saturate(v2452);
                v2456 = v2453;
                v2457 = v2445;
                v2458 = v2446;
                v2459 = v2447;
            }
            // block 2455
            precise float v2460 = -v2457;
            precise float v2461 = mad(v2458, v2431, v2460);
            precise float v2462 = max(0.0f, v2461);
            precise float v2463 = min(v2459, v2462);
            precise float v2464 = asfloat(0xbfb8aa3bu) * v2463;
            precise float4 v2465 = cb128[68u];
            precise float v2466 = v2465.y;
            precise float v2467 = v2465.z;
            precise float4 v2468 = cb128[185u];
            precise float v2469 = v2468.z;
            precise float v2470 = v2468.w;
            precise float v2471 = exp2(v2464);
            uint4 v2472 = asuint(cb129[3u]);
            uint v2473 = v2472.w;
            precise float v2474 = v2466 + v2471;
            precise float v2475 = mad(v677, v2469, v2470);
            precise float v2476 = saturate(v2475);
            bool v2477 = v2473 == 0u;
            precise float v2478 = saturate(v2474);
            precise float v2479 = 1.0f - v2474;
            precise float v2480 = saturate(v2479);
            precise float v2481 = v2476 * v2202;
            precise float v2482 = v2467 - v2478;
            precise float v2483 = v2480 * v2456;
            precise float v2484 = mad(v2482, v2456, v2478);
            if (v2477)
            {
                // block 3237
                uint v3238 = asuint(v2481);
                v3240 = 1065353216u;
                v3241 = 1065353216u;
                v3242 = 1065353216u;
                v3243 = v3238;
                v3244 = v3238;
                v3245 = v3238;
            }
            else
            {
                // block 2485
                uint v2486 = asuint(v2202);
                bool v2487 = v520 > v706;
                if (v2487)
                {
                    // block 2489
                    precise float v2490 = -16.0f + v677;
                    precise float v2491 = asfloat(0x3d924925u) * v2490;
                    precise float v2492 = saturate(v2491);
                    uint v2493 = v25 >> 26u;
                    uint v2494 = v2493 & 12u;
                    uint v2495 = 272u + v2494;
                    precise float4 v2496 = float4(WaveReadLaneFirst(frameData.Load<float3>(v2495)), 0.0f);
                    precise float v2497 = v2496.x;
                    precise float v2498 = v2496.y;
                    precise float v2499 = v2496.z;
                    uint4 v2500 = asuint(cb129[28u]);
                    uint v2501 = v2500.y;
                    precise float v2502 = -v2498;
                    precise float v2503 = v503 * v2502;
                    precise float v2504 = -v2497;
                    precise float v2505 = mad(v504, v2504, v2503);
                    bool v2506 = v2501 == 0u;
                    precise float v2507 = -v2499;
                    precise float v2508 = mad(v505, v2507, v2505);
                    precise float4 v2509 = cb129[0u];
                    precise float v2510 = v2509.x;
                    precise float v2511 = v2509.y;
                    precise float v2512 = v2509.z;
                    precise float4 v2513 = cb129[1u];
                    precise float v2514 = v2513.x;
                    precise float v2515 = v2513.y;
                    precise float v2516 = v2513.z;
                    precise float4 v2517 = cb129[2u];
                    precise float v2518 = v2517.x;
                    precise float v2519 = v2517.y;
                    precise float v2520 = v2517.z;
                    precise float v2521 = v2508 * v2508;
                    precise float v2522 = mad(v2521, asfloat(0xbf32b8b7u), asfloat(0xbf5f66e8u));
                    precise float v2523 = mad(v2522, v2508, asfloat(0x3fc90fdbu));
                    precise float v2524 = v527 + -2.0f;
                    precise float v2525 = -v2523;
                    precise float v2526 = asfloat(0xbea2f983u) * v2523;
                    bool v2527 = v2525 == 0.0f;
                    precise float v2528 = v2527 ? 0.0f : v2526;
                    precise float v2529 = v2528 + 1.0f;
                    precise float v2530 = saturate(v2529);
                    precise float v2531 = v2510 * v1628;
                    precise float v2532 = v2511 * v1628;
                    precise float v2533 = v2512 * v1628;
                    precise float v2534 = mad(v2530, v2524, 2.0f);
                    precise float v2535 = mad(v2514, v1629, v2531);
                    precise float v2536 = mad(v2515, v1629, v2532);
                    precise float v2537 = mad(v2516, v1629, v2533);
                    precise float4 v2538 = cb129[9u];
                    precise float v2539 = v2538.x;
                    precise float v2540 = v2538.y;
                    precise float v2541 = v2538.z;
                    uint4 v2542 = asuint(cb129[13u]);
                    uint v2543 = v2542.x;
                    uint v2544 = v2542.y;
                    uint v2545 = v2542.z;
                    precise float v2546 = -v2530;
                    precise float v2547 = mad(v2546, v2524, -1.0f);
                    precise float v2548 = mad(v2518, v1630, v2535);
                    precise float v2549 = mad(v2519, v1630, v2536);
                    precise float v2550 = mad(v2520, v1630, v2537);
                    precise float v2551 = mad(v2547, v2492, v2534);
                    precise float v2552 = asfloat(v2543);
                    precise float v2553 = mad(v2539, v2548, v2552);
                    precise float v2554 = asfloat(v2544);
                    precise float v2555 = mad(v2540, v2549, v2554);
                    precise float v2556 = asfloat(v2545);
                    precise float v2557 = mad(v2541, v2550, v2556);
                    precise float v2558 = abs(v2553);
                    precise float v2559 = abs(v2555);
                    precise float v2560 = max(v2558, v2559);
                    if (v2506)
                    {
                        // block 2569
                        uint v2570 = asuint(v2560);
                        v2572 = v2570;
                    }
                    else
                    {
                        // block 2561
                        precise float v2562 = -0.5f + v2557;
                        precise float v2563 = abs(v2562);
                        precise float v2564 = asfloat(0xbecccccdu) + v2563;
                        precise float v2565 = max(0.0f, v2564);
                        precise float v2566 = asfloat(0x40a00001u) * v2565;
                        precise float v2567 = max(v2566, v2560);
                        uint v2568 = asuint(v2567);
                        v2572 = v2568;
                    }
                    // block 2571
                    precise float4 v2573 = cb129[23u];
                    precise float v2574 = v2573.z;
                    precise float v2575 = v2574 + v2574;
                    precise float v2576 = 0.5f - v2575;
                    precise float v2577 = asfloat(v2572);
                    bool v2578 = v2576 > v2577;
                    if (v2578)
                    {
                        // block 2580
                        uint v2581 = 1324u + v40;
                        uint4 v2582 = uint4(WaveReadLaneFirst(sceneData.Load(v2581)), 0u, 0u, 0u);
                        uint v2583 = v2582.x;
                        bool v2584 = v2583 == 1065353216u;
                        uint v2585 = v2584 ? 9u : 8u;
                        v2587 = v2585;
                    }
                    else
                    {
                        // block 2579
                        v2587 = 8u;
                    }
                    // block 2586
                    precise float4 v2588 = cb129[10u];
                    precise float4 v2589 = cb129[14u];
                    bool v2590 = v2501 != 0u;
                    precise float v2591 = v2588.x;
                    precise float v2592 = v2588.y;
                    precise float v2593 = v2588.z;
                    precise float v2594 = v2589.x;
                    precise float v2595 = v2589.y;
                    precise float v2596 = v2589.z;
                    precise float v2597 = mad(v2591, v2548, v2594);
                    precise float v2598 = mad(v2592, v2549, v2595);
                    precise float v2599 = mad(v2593, v2550, v2596);
                    precise float v2600 = abs(v2597);
                    precise float v2601 = abs(v2598);
                    precise float v2602 = max(v2600, v2601);
                    if (v2590)
                    {
                        // block 2605
                        precise float v2606 = -0.5f + v2599;
                        precise float v2607 = abs(v2606);
                        precise float v2608 = asfloat(0xbecccccdu) + v2607;
                        precise float v2609 = max(0.0f, v2608);
                        precise float v2610 = asfloat(0x40a00001u) * v2609;
                        precise float v2611 = max(v2610, v2602);
                        uint v2612 = asuint(v2611);
                        v2614 = v2612;
                    }
                    else
                    {
                        // block 2603
                        uint v2604 = asuint(v2602);
                        v2614 = v2604;
                    }
                    // block 2613
                    precise float4 v2615 = cb129[11u];
                    precise float4 v2616 = cb129[15u];
                    precise float v2617 = v2615.x;
                    precise float v2618 = v2615.y;
                    precise float v2619 = v2615.z;
                    precise float v2620 = v2616.x;
                    precise float v2621 = v2616.y;
                    precise float v2622 = v2616.z;
                    precise float v2623 = asfloat(v2614);
                    bool v2624 = v2576 > v2623;
                    precise float v2625 = mad(v2617, v2548, v2620);
                    precise float v2626 = mad(v2618, v2549, v2621);
                    precise float v2627 = mad(v2619, v2550, v2622);
                    precise float v2628 = abs(v2625);
                    precise float v2629 = abs(v2626);
                    precise float v2630 = max(v2628, v2629);
                    if (v2590)
                    {
                        // block 2633
                        precise float v2634 = -0.5f + v2627;
                        precise float v2635 = abs(v2634);
                        precise float v2636 = asfloat(0xbecccccdu) + v2635;
                        precise float v2637 = max(0.0f, v2636);
                        precise float v2638 = asfloat(0x40a00001u) * v2637;
                        precise float v2639 = max(v2638, v2630);
                        uint v2640 = asuint(v2639);
                        v2642 = v2640;
                    }
                    else
                    {
                        // block 2631
                        uint v2632 = asuint(v2630);
                        v2642 = v2632;
                    }
                    // block 2641
                    precise float4 v2643 = cb129[12u];
                    precise float4 v2644 = cb129[16u];
                    precise float v2645 = v2643.x;
                    precise float v2646 = v2643.y;
                    precise float v2647 = v2643.z;
                    precise float v2648 = v2644.x;
                    precise float v2649 = v2644.y;
                    precise float v2650 = v2644.z;
                    precise float v2651 = asfloat(v2642);
                    bool v2652 = v2576 > v2651;
                    precise float v2653 = mad(v2646, v2549, v2649);
                    precise float v2654 = mad(v2645, v2548, v2648);
                    precise float v2655 = mad(v2647, v2550, v2650);
                    precise float v2656 = abs(v2654);
                    precise float v2657 = abs(v2653);
                    precise float v2658 = max(v2656, v2657);
                    if (v2590)
                    {
                        // block 2661
                        precise float v2662 = -0.5f + v2655;
                        precise float v2663 = abs(v2662);
                        precise float v2664 = asfloat(0xbecccccdu) + v2663;
                        precise float v2665 = max(0.0f, v2664);
                        precise float v2666 = asfloat(0x40a00001u) * v2665;
                        precise float v2667 = max(v2666, v2658);
                        uint v2668 = asuint(v2667);
                        v2670 = v2668;
                    }
                    else
                    {
                        // block 2659
                        uint v2660 = asuint(v2658);
                        v2670 = v2660;
                    }
                    // block 2669
                    uint v2671 = 2u | v2587;
                    uint v2672 = v2624 ? v2671 : v2587;
                    uint v2673 = 4u | v2672;
                    uint v2674 = v2652 ? v2673 : v2672;
                    precise float v2675 = round(v2551);
                    precise float v2676 = max(1.0f, v2675);
                    uint v2677 = asuint(v2557);
                    uint v2678 = asuint(v2599);
                    uint v2679 = asuint(v2627);
                    uint v2680 = asuint(v2655);
                    uint v2681 = firstbitlow(v2674);
                    bool v2682 = 1u == v2681;
                    bool v2683 = 2u == v2681;
                    bool v2684 = 3u == v2681;
                    precise float v2685 = float(int(v2681));
                    precise float v2686 = v2682 ? v2598 : v2555;
                    precise float v2687 = v2682 ? v2597 : v2553;
                    uint v2688 = v2682 ? v2678 : v2677;
                    precise float v2689 = 0.5f + v2685;
                    precise float v2690 = v2683 ? v2626 : v2686;
                    precise float v2691 = v2683 ? v2625 : v2687;
                    uint v2692 = v2683 ? v2679 : v2688;
                    precise float v2693 = v2684 ? v2653 : v2690;
                    precise float v2694 = v2684 ? v2654 : v2691;
                    uint v2695 = v2684 ? v2680 : v2692;
                    precise float v2696 = v2689 + v2693;
                    precise float v2697 = 0.5f + v2694;
                    precise float v2698 = 0.25f * v2696;
                    bool v2699 = 1.0f < v2676;
                    if (v2699)
                    {
                        // block 2702
                        precise float v2703 = 0.0f - v274;
                        precise float v2704 = 0.0f - v276;
                        precise float v2705 = 0.0f - v275;
                        precise float v2706 = v705 + v677;
                        precise float v2707 = mad(v677, v155, v2703);
                        precise float v2708 = mad(v677, v156, v2705);
                        precise float v2709 = mad(v677, v157, v2704);
                        precise float v2710 = 1.0f / v2676;
                        precise float v2711 = mad(v2706, v155, v2703);
                        precise float v2712 = mad(v2706, v156, v2705);
                        precise float v2713 = v274 + v2707;
                        precise float v2714 = mad(v2706, v157, v2704);
                        precise float v2715 = v275 + v2708;
                        precise float v2716 = v274 + v2711;
                        precise float v2717 = v275 + v2712;
                        precise float v2718 = v276 + v2714;
                        precise float v2719 = v276 + v2709;
                        precise float v2720 = v467 * v2710;
                        precise float v2721 = v2510 * v2713;
                        precise float v2722 = v2511 * v2713;
                        precise float v2723 = v2512 * v2713;
                        precise float v2724 = v2510 * v2716;
                        precise float v2725 = v2511 * v2716;
                        precise float v2726 = v2512 * v2716;
                        precise float v2727 = mad(v2514, v2715, v2721);
                        precise float v2728 = mad(v2515, v2715, v2722);
                        precise float v2729 = mad(v2514, v2717, v2724);
                        precise float v2730 = mad(v2515, v2717, v2725);
                        precise float v2731 = mad(v2516, v2715, v2723);
                        precise float v2732 = mad(v2516, v2717, v2726);
                        precise float v2733 = mad(v2518, v2719, v2727);
                        precise float v2734 = mad(v2519, v2719, v2728);
                        precise float v2735 = mad(v2519, v2718, v2730);
                        precise float v2736 = mad(v2518, v2718, v2729);
                        precise float v2737 = mad(v2520, v2719, v2731);
                        precise float v2738 = mad(v2520, v2718, v2732);
                        precise float v2739 = -1.0f + v467;
                        precise float v2740 = v2735 - v2734;
                        precise float v2741 = v2736 - v2733;
                        precise float v2742 = v2738 - v2737;
                        precise float v2743 = v2739 + v2676;
                        precise float v2744 = mad(v2720, v2740, v2734);
                        precise float v2745 = mad(v2720, v2741, v2733);
                        precise float v2746 = v2743 * v2710;
                        precise float v2747 = mad(v2720, v2742, v2737);
                        precise float v2748 = mad(v2539, v2745, v2552);
                        precise float v2749 = mad(v2540, v2744, v2554);
                        precise float v2750 = mad(v2746, v2741, v2733);
                        precise float v2751 = mad(v2746, v2740, v2734);
                        precise float v2752 = mad(v2746, v2742, v2737);
                        precise float v2753 = mad(v2541, v2747, v2556);
                        precise float v2754 = abs(v2748);
                        precise float v2755 = abs(v2749);
                        precise float v2756 = max(v2754, v2755);
                        if (v2590)
                        {
                            // block 2758
                            precise float v2759 = -0.5f + v2753;
                            precise float v2760 = abs(v2759);
                            precise float v2761 = asfloat(0xbecccccdu) + v2760;
                            precise float v2762 = max(0.0f, v2761);
                            precise float v2763 = asfloat(0x40a00001u) * v2762;
                            precise float v2764 = max(v2763, v2756);
                            v2766 = v2764;
                        }
                        else
                        {
                            // block 2757
                            v2766 = v2756;
                        }
                        // block 2765
                        bool v2767 = v2576 > v2766;
                        if (v2767)
                        {
                            // block 2769
                            uint v2770 = 1324u + v40;
                            uint4 v2771 = uint4(WaveReadLaneFirst(sceneData.Load(v2770)), 0u, 0u, 0u);
                            uint v2772 = v2771.x;
                            bool v2773 = v2772 == 1065353216u;
                            uint v2774 = v2773 ? 9u : 8u;
                            v2776 = v2774;
                        }
                        else
                        {
                            // block 2768
                            v2776 = 8u;
                        }
                        // block 2775
                        precise float v2777 = mad(v2591, v2745, v2594);
                        precise float v2778 = mad(v2592, v2744, v2595);
                        precise float v2779 = mad(v2593, v2747, v2596);
                        precise float v2780 = abs(v2777);
                        precise float v2781 = abs(v2778);
                        precise float v2782 = max(v2780, v2781);
                        if (v2590)
                        {
                            // block 2784
                            precise float v2785 = -0.5f + v2779;
                            precise float v2786 = abs(v2785);
                            precise float v2787 = asfloat(0xbecccccdu) + v2786;
                            precise float v2788 = max(0.0f, v2787);
                            precise float v2789 = asfloat(0x40a00001u) * v2788;
                            precise float v2790 = max(v2789, v2782);
                            v2792 = v2790;
                        }
                        else
                        {
                            // block 2783
                            v2792 = v2782;
                        }
                        // block 2791
                        bool v2793 = v2576 > v2792;
                        precise float v2794 = mad(v2617, v2745, v2620);
                        precise float v2795 = mad(v2618, v2744, v2621);
                        precise float v2796 = mad(v2619, v2747, v2622);
                        precise float v2797 = abs(v2794);
                        precise float v2798 = abs(v2795);
                        precise float v2799 = max(v2797, v2798);
                        if (v2590)
                        {
                            // block 2801
                            precise float v2802 = -0.5f + v2796;
                            precise float v2803 = abs(v2802);
                            precise float v2804 = asfloat(0xbecccccdu) + v2803;
                            precise float v2805 = max(0.0f, v2804);
                            precise float v2806 = asfloat(0x40a00001u) * v2805;
                            precise float v2807 = max(v2806, v2799);
                            v2809 = v2807;
                        }
                        else
                        {
                            // block 2800
                            v2809 = v2799;
                        }
                        // block 2808
                        bool v2810 = v2576 > v2809;
                        precise float v2811 = mad(v2645, v2745, v2648);
                        precise float v2812 = mad(v2646, v2744, v2649);
                        precise float v2813 = mad(v2647, v2747, v2650);
                        precise float v2814 = abs(v2811);
                        precise float v2815 = abs(v2812);
                        precise float v2816 = max(v2814, v2815);
                        if (v2590)
                        {
                            // block 2818
                            precise float v2819 = -0.5f + v2813;
                            precise float v2820 = abs(v2819);
                            precise float v2821 = asfloat(0xbecccccdu) + v2820;
                            precise float v2822 = max(0.0f, v2821);
                            precise float v2823 = asfloat(0x40a00001u) * v2822;
                            precise float v2824 = max(v2823, v2816);
                            v2826 = v2824;
                        }
                        else
                        {
                            // block 2817
                            v2826 = v2816;
                        }
                        // block 2825
                        uint v2827 = 2u | v2776;
                        uint v2828 = v2793 ? v2827 : v2776;
                        uint v2829 = 4u | v2828;
                        uint v2830 = v2810 ? v2829 : v2828;
                        uint v2831 = firstbitlow(v2830);
                        bool v2832 = 1u == v2831;
                        bool v2833 = 2u == v2831;
                        bool v2834 = 3u == v2831;
                        precise float v2835 = v2832 ? v2778 : v2749;
                        precise float v2836 = v2832 ? v2777 : v2748;
                        precise float v2837 = float(int(v2831));
                        precise float v2838 = v2832 ? v2779 : v2753;
                        precise float v2839 = v2833 ? v2795 : v2835;
                        precise float v2840 = v2833 ? v2794 : v2836;
                        precise float v2841 = 0.5f + v2837;
                        precise float v2842 = v2833 ? v2796 : v2838;
                        precise float v2843 = v2834 ? v2812 : v2839;
                        precise float v2844 = v2834 ? v2811 : v2840;
                        precise float v2845 = mad(v2539, v2750, v2552);
                        precise float v2846 = mad(v2540, v2751, v2554);
                        precise float v2847 = v2841 + v2843;
                        precise float v2848 = v2834 ? v2813 : v2842;
                        precise float v2849 = mad(v2541, v2752, v2556);
                        precise float v2850 = abs(v2845);
                        precise float v2851 = abs(v2846);
                        precise float v2852 = max(v2850, v2851);
                        if (v2590)
                        {
                            // block 2854
                            precise float v2855 = -0.5f + v2849;
                            precise float v2856 = abs(v2855);
                            precise float v2857 = asfloat(0xbecccccdu) + v2856;
                            precise float v2858 = max(0.0f, v2857);
                            precise float v2859 = asfloat(0x40a00001u) * v2858;
                            precise float v2860 = max(v2859, v2852);
                            v2862 = v2860;
                        }
                        else
                        {
                            // block 2853
                            v2862 = v2852;
                        }
                        // block 2861
                        bool v2863 = v2576 > v2862;
                        if (v2863)
                        {
                            // block 2865
                            uint v2866 = 1324u + v40;
                            uint4 v2867 = uint4(WaveReadLaneFirst(sceneData.Load(v2866)), 0u, 0u, 0u);
                            uint v2868 = v2867.x;
                            bool v2869 = v2868 == 1065353216u;
                            uint v2870 = v2869 ? 9u : 8u;
                            v2872 = v2870;
                        }
                        else
                        {
                            // block 2864
                            v2872 = 8u;
                        }
                        // block 2871
                        precise float v2873 = mad(v2591, v2750, v2594);
                        precise float v2874 = mad(v2592, v2751, v2595);
                        precise float v2875 = mad(v2593, v2752, v2596);
                        precise float v2876 = abs(v2873);
                        precise float v2877 = abs(v2874);
                        precise float v2878 = max(v2876, v2877);
                        if (v2590)
                        {
                            // block 2880
                            precise float v2881 = -0.5f + v2875;
                            precise float v2882 = abs(v2881);
                            precise float v2883 = asfloat(0xbecccccdu) + v2882;
                            precise float v2884 = max(0.0f, v2883);
                            precise float v2885 = asfloat(0x40a00001u) * v2884;
                            precise float v2886 = max(v2885, v2878);
                            v2888 = v2886;
                        }
                        else
                        {
                            // block 2879
                            v2888 = v2878;
                        }
                        // block 2887
                        bool v2889 = v2576 > v2888;
                        precise float v2890 = mad(v2617, v2750, v2620);
                        precise float v2891 = mad(v2618, v2751, v2621);
                        precise float v2892 = mad(v2619, v2752, v2622);
                        precise float v2893 = abs(v2890);
                        precise float v2894 = abs(v2891);
                        precise float v2895 = max(v2893, v2894);
                        if (v2590)
                        {
                            // block 2897
                            precise float v2898 = -0.5f + v2892;
                            precise float v2899 = abs(v2898);
                            precise float v2900 = asfloat(0xbecccccdu) + v2899;
                            precise float v2901 = max(0.0f, v2900);
                            precise float v2902 = asfloat(0x40a00001u) * v2901;
                            precise float v2903 = max(v2902, v2895);
                            v2905 = v2903;
                        }
                        else
                        {
                            // block 2896
                            v2905 = v2895;
                        }
                        // block 2904
                        uint v2906 = 2u | v2872;
                        uint v2907 = v2889 ? v2906 : v2872;
                        uint v2908 = 4u | v2907;
                        bool v2909 = v2576 > v2905;
                        bool v2910 = 1.0f < v2848;
                        uint v2911 = v2909 ? v2908 : v2907;
                        bool v2912 = 0.0f > v2848;
                        uint v2913 = firstbitlow(v2911);
                        bool v2914 = 1u == v2913;
                        bool v2915 = 2u == v2913;
                        bool v2916 = 3u == v2913;
                        precise float v2917 = v2914 ? v2874 : v2846;
                        precise float v2918 = v2914 ? v2873 : v2845;
                        precise float v2919 = float(int(v2913));
                        precise float v2920 = mad(v2646, v2751, v2649);
                        precise float v2921 = v2914 ? v2875 : v2849;
                        precise float v2922 = v2915 ? v2891 : v2917;
                        precise float v2923 = mad(v2645, v2750, v2648);
                        precise float v2924 = v2915 ? v2890 : v2918;
                        precise float v2925 = 0.5f + v2919;
                        precise float v2926 = v2915 ? v2892 : v2921;
                        precise float v2927 = v2916 ? v2920 : v2922;
                        precise float v2928 = mad(v2647, v2752, v2650);
                        precise float v2929 = v2916 ? v2923 : v2924;
                        precise float v2930 = v2925 + v2927;
                        precise float v2931 = v2916 ? v2928 : v2926;
                        bool v2932 = v2912 || v2910;
                        bool v2933 = v2932 != true;
                        precise float v2934 = v2832 ? v2792 : v2766;
                        precise float v2935 = v2833 ? v2809 : v2934;
                        precise float v2936 = v2834 ? v2826 : v2935;
                        precise float v2937 = abs(v2936);
                        bool v2938 = v2937 <= 0.5f;
                        bool v2939 = v2933 && v2938;
                        if (v2939)
                        {
                            // block 2941
                            precise float4 v2942 = srv9.SampleLevel(smp6, float2(v2697, v2698), 0.0f);
                            precise float v2943 = v2942.x;
                            precise float v2944 = asfloat(v2695);
                            bool v2945 = v2943 < v2944;
                            if (v2945)
                            {
                                // block 2947
                                precise float4 v2948 = srv8.SampleLevel(smp0, float2(v2697, v2698), 0.0f);
                                precise float v2949 = v2948.x;
                                precise float v2950 = v2948.y;
                                precise float v2951 = v2948.z;
                                v2953 = v2949;
                                v2954 = v2950;
                                v2955 = v2951;
                            }
                            else
                            {
                                // block 2946
                                v2953 = 1.0f;
                                v2954 = 1.0f;
                                v2955 = 1.0f;
                            }
                            // block 2952
                            precise float v2956 = 0.5f + v2844;
                            precise float v2957 = 0.25f * v2847;
                            precise float v2958 = 0.5f + v2929;
                            precise float v2959 = 0.25f * v2930;
                            precise float v2960 = -1.0f + v2676;
                            bool v2961 = 1.0f < v2960;
                            precise float4 v2962 = srv5.SampleCmpLevelZero(smp7, float2(v2956, v2957), v2848).xxxx;
                            precise float v2963 = v2962.x;
                            bool v2964 = v2831 == v2913;
                            if (v2964)
                            {
                                // block 2966
                                if (v2961)
                                {
                                    // block 2968
                                    precise float v2969 = 1.0f / v2960;
                                    precise float v2970 = v2930 - v2847;
                                    precise float v2971 = v2958 - v2956;
                                    precise float v2972 = v2931 - v2848;
                                    precise float v2973 = 0.25f * v2970;
                                    v2975 = 0u;
                                    v2976 = 1.0f;
                                    v2977 = v2963;
                                    [loop] while (true)
                                    {
                                        // block 2974
                                        precise float v2978 = v2976 * v2969;
                                        bool v2979 = v2976 == 0.0f;
                                        precise float v2980 = v2979 ? 0.0f : v2978;
                                        v2981 = 1.0f + v2976;
                                        v2982 = mad(v2980, v2971, v2956);
                                        v2983 = mad(v2973, v2980, v2957);
                                        precise float v2984 = mad(v2980, v2972, v2848);
                                        precise float4 v2985 = srv5.SampleCmpLevelZero(smp7, float2(v2982, v2983), v2984).xxxx;
                                        precise float v2986 = v2985.x;
                                        v2987 = v2986 + v2977;
                                        bool v2988 = v2981 >= v2960;
                                        if (v2988)
                                        {
                                            break;
                                        }
                                        else
                                        {
                                            // block 2989
                                            uint v2990 = v2975 + 1u;
                                            bool v2991 = v2990 < 4096u;
                                            if (v2991)
                                            {
                                                v2975 = v2990;
                                                v2976 = v2981;
                                                v2977 = v2987;
                                                continue;
                                            }
                                            else
                                            {
                                                return;
                                            }
                                        }
                                    }
                                    // block 2992
                                    uint v2993 = asuint(v2982);
                                    uint v2994 = asuint(v2983);
                                    v2996 = v2994;
                                    v2997 = v2993;
                                    v2998 = v2972;
                                    v2999 = v2981;
                                    v3000 = v2987;
                                }
                                else
                                {
                                    // block 2967
                                    v2996 = v2544;
                                    v2997 = v2545;
                                    v2998 = v2741;
                                    v2999 = v2740;
                                    v3000 = v2963;
                                }
                                // block 2995
                                precise float4 v3001 = srv5.SampleCmpLevelZero(smp7, float2(v2958, v2959), v2931).xxxx;
                                precise float v3002 = v3001.x;
                                precise float v3003 = v3002 + v3000;
                                uint v3004 = asuint(v3003);
                                v3006 = v3004;
                                v3007 = v2996;
                                v3008 = v2997;
                                v3009 = v2998;
                                v3010 = v2999;
                                v3011 = v3000;
                            }
                            else
                            {
                                // block 2965
                                v3006 = v2543;
                                v3007 = v2544;
                                v3008 = v2545;
                                v3009 = v2741;
                                v3010 = v2740;
                                v3011 = v2963;
                            }
                            // block 3005
                            if (v2964)
                            {
                                // block 3136
                                v3138 = v3006;
                                v3139 = v3011;
                                v3140 = v2695;
                            }
                            else
                            {
                                // block 3012
                                if (v2961)
                                {
                                    // block 3014
                                    precise float v3015 = v2743 - v467;
                                    precise float v3016 = 1.0f / v2960;
                                    precise float v3017 = v3015 * v2710;
                                    precise float v3018 = v3009 * v3017;
                                    precise float v3019 = v3010 * v3017;
                                    precise float v3020 = v2742 * v3017;
                                    precise float v3021 = asfloat(v3006);
                                    precise float v3022 = asfloat(v3007);
                                    precise float v3023 = asfloat(v3008);
                                    v3025 = 0u;
                                    v3026 = v3011;
                                    v3027 = 1.0f;
                                    [loop] while (true)
                                    {
                                        // block 3024
                                        precise float v3028 = v3027 * v3016;
                                        bool v3029 = v3027 == 0.0f;
                                        precise float v3030 = v3029 ? 0.0f : v3028;
                                        precise float v3031 = mad(v3030, v3018, v2745);
                                        precise float v3032 = mad(v3030, v3019, v2744);
                                        precise float v3033 = mad(v3030, v3020, v2747);
                                        precise float v3034 = mad(v2539, v3031, v3021);
                                        precise float v3035 = mad(v2540, v3032, v3022);
                                        precise float v3036 = mad(v2541, v3033, v3023);
                                        precise float v3037 = abs(v3034);
                                        precise float v3038 = abs(v3035);
                                        precise float v3039 = max(v3037, v3038);
                                        if (v2590)
                                        {
                                            // block 3041
                                            precise float v3042 = -0.5f + v3036;
                                            precise float v3043 = abs(v3042);
                                            precise float v3044 = asfloat(0xbecccccdu) + v3043;
                                            precise float v3045 = max(0.0f, v3044);
                                            precise float v3046 = asfloat(0x40a00001u) * v3045;
                                            precise float v3047 = max(v3046, v3039);
                                            v3049 = v3047;
                                        }
                                        else
                                        {
                                            // block 3040
                                            v3049 = v3039;
                                        }
                                        // block 3048
                                        bool v3050 = v2576 > v3049;
                                        if (v3050)
                                        {
                                            // block 3052
                                            uint v3053 = 1324u + v40;
                                            uint4 v3054 = uint4(WaveReadLaneFirst(sceneData.Load(v3053)), 0u, 0u, 0u);
                                            uint v3055 = v3054.x;
                                            bool v3056 = v3055 == 1065353216u;
                                            uint v3057 = v3056 ? 9u : 8u;
                                            v3059 = v3057;
                                        }
                                        else
                                        {
                                            // block 3051
                                            v3059 = 8u;
                                        }
                                        // block 3058
                                        precise float v3060 = mad(v2591, v3031, v2594);
                                        precise float v3061 = mad(v2592, v3032, v2595);
                                        precise float v3062 = mad(v2593, v3033, v2596);
                                        precise float v3063 = abs(v3060);
                                        precise float v3064 = abs(v3061);
                                        precise float v3065 = max(v3063, v3064);
                                        if (v2590)
                                        {
                                            // block 3067
                                            precise float v3068 = -0.5f + v3062;
                                            precise float v3069 = abs(v3068);
                                            precise float v3070 = asfloat(0xbecccccdu) + v3069;
                                            precise float v3071 = max(0.0f, v3070);
                                            precise float v3072 = asfloat(0x40a00001u) * v3071;
                                            precise float v3073 = max(v3072, v3065);
                                            v3075 = v3073;
                                        }
                                        else
                                        {
                                            // block 3066
                                            v3075 = v3065;
                                        }
                                        // block 3074
                                        bool v3076 = v2576 > v3075;
                                        precise float v3077 = mad(v2617, v3031, v2620);
                                        precise float v3078 = mad(v2618, v3032, v2621);
                                        precise float v3079 = mad(v2619, v3033, v2622);
                                        precise float v3080 = abs(v3077);
                                        precise float v3081 = abs(v3078);
                                        precise float v3082 = max(v3080, v3081);
                                        if (v2590)
                                        {
                                            // block 3084
                                            precise float v3085 = -0.5f + v3079;
                                            precise float v3086 = abs(v3085);
                                            precise float v3087 = asfloat(0xbecccccdu) + v3086;
                                            precise float v3088 = max(0.0f, v3087);
                                            precise float v3089 = asfloat(0x40a00001u) * v3088;
                                            precise float v3090 = max(v3089, v3082);
                                            v3092 = v3090;
                                        }
                                        else
                                        {
                                            // block 3083
                                            v3092 = v3082;
                                        }
                                        // block 3091
                                        uint v3093 = 2u | v3059;
                                        uint v3094 = v3076 ? v3093 : v3059;
                                        uint v3095 = 4u | v3094;
                                        bool v3096 = v2576 > v3092;
                                        uint v3097 = v3096 ? v3095 : v3094;
                                        precise float v3098 = 1.0f + v3027;
                                        uint v3099 = firstbitlow(v3097);
                                        bool v3100 = 1u == v3099;
                                        bool v3101 = 2u == v3099;
                                        bool v3102 = 3u == v3099;
                                        precise float v3103 = v3100 ? v3061 : v3035;
                                        precise float v3104 = v3100 ? v3060 : v3034;
                                        precise float v3105 = float(int(v3099));
                                        precise float v3106 = mad(v2646, v3032, v2649);
                                        precise float v3107 = v3100 ? v3062 : v3036;
                                        precise float v3108 = v3101 ? v3078 : v3103;
                                        precise float v3109 = mad(v2645, v3031, v2648);
                                        precise float v3110 = v3101 ? v3077 : v3104;
                                        precise float v3111 = 0.5f + v3105;
                                        precise float v3112 = v3101 ? v3079 : v3107;
                                        precise float v3113 = v3102 ? v3106 : v3108;
                                        precise float v3114 = mad(v2647, v3033, v2650);
                                        precise float v3115 = v3102 ? v3109 : v3110;
                                        precise float v3116 = v3111 + v3113;
                                        precise float v3117 = v3102 ? v3114 : v3112;
                                        precise float v3118 = 0.5f + v3115;
                                        precise float v3119 = 0.25f * v3116;
                                        precise float4 v3120 = srv5.SampleCmpLevelZero(smp7, float2(v3118, v3119), v3117).xxxx;
                                        v3121 = v3120.x;
                                        v3122 = v3121 + v3026;
                                        bool v3123 = v3098 >= v2960;
                                        if (v3123)
                                        {
                                            break;
                                        }
                                        else
                                        {
                                            // block 3124
                                            uint v3125 = v3025 + 1u;
                                            bool v3126 = v3125 < 4096u;
                                            if (v3126)
                                            {
                                                v3025 = v3125;
                                                v3026 = v3122;
                                                v3027 = v3098;
                                                continue;
                                            }
                                            else
                                            {
                                                return;
                                            }
                                        }
                                    }
                                    // block 3127
                                    uint v3128 = asuint(v3121);
                                    v3130 = v3122;
                                    v3131 = v3128;
                                }
                                else
                                {
                                    // block 3013
                                    v3130 = v3011;
                                    v3131 = v2695;
                                }
                                // block 3129
                                precise float4 v3132 = srv5.SampleCmpLevelZero(smp7, float2(v2958, v2959), v2931).xxxx;
                                precise float v3133 = v3132.x;
                                precise float v3134 = v3133 + v3130;
                                uint v3135 = asuint(v3134);
                                v3138 = v3135;
                                v3139 = v3130;
                                v3140 = v3131;
                            }
                            // block 3137
                            precise float v3141 = asfloat(v3138);
                            precise float v3142 = v3141 * v2710;
                            precise float v3143 = v3142 * v2953;
                            uint v3144 = asuint(v3143);
                            precise float v3145 = v3142 * v2954;
                            uint v3146 = asuint(v3145);
                            precise float v3147 = v3142 * v2955;
                            uint v3148 = asuint(v3147);
                            v3150 = v3144;
                            v3151 = v3146;
                            v3152 = v3148;
                            v3153 = v3139;
                            v3154 = v2960;
                            v3155 = v3140;
                        }
                        else
                        {
                            // block 2940
                            v3150 = v2486;
                            v3151 = v2486;
                            v3152 = v2486;
                            v3153 = v2697;
                            v3154 = v2698;
                            v3155 = v2695;
                        }
                        // block 3149
                        uint v3156 = asuint(v2742);
                        uint v3157 = asuint(v2744);
                        v3159 = v3150;
                        v3160 = v3151;
                        v3161 = v3152;
                        v3162 = v3151;
                        v3163 = v3150;
                        v3164 = v3152;
                        v3165 = v3156;
                        v3166 = v3157;
                        v3167 = v3153;
                        v3168 = v3154;
                        v3169 = v3155;
                    }
                    else
                    {
                        // block 2700
                        uint v2701 = asuint(v2676);
                        v3159 = v2572;
                        v3160 = v2614;
                        v3161 = v2692;
                        v3162 = v2701;
                        v3163 = v2543;
                        v3164 = v2544;
                        v3165 = v2670;
                        v3166 = v2642;
                        v3167 = v2697;
                        v3168 = v2698;
                        v3169 = v2695;
                    }
                    // block 3158
                    if (v2699)
                    {
                        // block 3229
                        v3231 = v3159;
                        v3232 = v3160;
                        v3233 = v3161;
                        v3234 = v3162;
                        v3235 = v3163;
                        v3236 = v3164;
                    }
                    else
                    {
                        // block 3170
                        precise float v3171 = asfloat(v3169);
                        bool v3172 = 0.0f > v3171;
                        bool v3173 = 1.0f < v3171;
                        bool v3174 = v3173 || v3172;
                        bool v3175 = v3174 != true;
                        uint v3176 = v2682 ? v3160 : v3159;
                        uint v3177 = v2683 ? v3166 : v3176;
                        uint v3178 = v2684 ? v3165 : v3177;
                        precise float v3179 = asfloat(v3178);
                        precise float v3180 = abs(v3179);
                        bool v3181 = v3180 <= 0.5f;
                        bool v3182 = v3175 && v3181;
                        if (v3182)
                        {
                            // block 3184
                            precise float4 v3185 = srv21.SampleLevel(smp6, float2(v3167, v3168), 0.0f);
                            precise float v3186 = v3185.x;
                            precise float v3187 = v3185.y;
                            bool v3188 = v3171 <= v3187;
                            if (v3188)
                            {
                                // block 3190
                                precise float4 v3191 = srv9.SampleLevel(smp6, float2(v3167, v3168), 0.0f);
                                precise float v3192 = v3191.x;
                                bool v3193 = v3192 < v3171;
                                if (v3193)
                                {
                                    // block 3195
                                    precise float4 v3196 = srv8.SampleLevel(smp0, float2(v3167, v3168), 0.0f);
                                    precise float v3197 = v3196.x;
                                    uint v3198 = asuint(v3197);
                                    precise float v3199 = v3196.y;
                                    uint v3200 = asuint(v3199);
                                    precise float v3201 = v3196.z;
                                    uint v3202 = asuint(v3201);
                                    v3204 = v3198;
                                    v3205 = v3200;
                                    v3206 = v3202;
                                }
                                else
                                {
                                    // block 3194
                                    v3204 = 1065353216u;
                                    v3205 = 1065353216u;
                                    v3206 = 1065353216u;
                                }
                                // block 3203
                                bool v3207 = v3171 >= v3186;
                                if (v3207)
                                {
                                    // block 3209
                                    precise float4 v3210 = srv5.SampleCmpLevelZero(smp7, float2(v3167, v3168), v3171).xxxx;
                                    precise float v3211 = v3210.x;
                                    precise float v3212 = asfloat(v3204);
                                    precise float v3213 = v3211 * v3212;
                                    uint v3214 = asuint(v3213);
                                    precise float v3215 = asfloat(v3205);
                                    precise float v3216 = v3211 * v3215;
                                    uint v3217 = asuint(v3216);
                                    precise float v3218 = asfloat(v3206);
                                    precise float v3219 = v3211 * v3218;
                                    uint v3220 = asuint(v3219);
                                    v3222 = v3214;
                                    v3223 = v3217;
                                    v3224 = v3220;
                                }
                                else
                                {
                                    // block 3208
                                    v3222 = v3204;
                                    v3223 = v3205;
                                    v3224 = v3206;
                                }
                                // block 3221
                                v3226 = v3222;
                                v3227 = v3223;
                                v3228 = v3224;
                            }
                            else
                            {
                                // block 3189
                                v3226 = 0u;
                                v3227 = 0u;
                                v3228 = 0u;
                            }
                            // block 3225
                            v3231 = v3226;
                            v3232 = v3227;
                            v3233 = v3228;
                            v3234 = v3227;
                            v3235 = v3226;
                            v3236 = v3228;
                        }
                        else
                        {
                            // block 3183
                            v3231 = v2486;
                            v3232 = v2486;
                            v3233 = v2486;
                            v3234 = v2486;
                            v3235 = v2486;
                            v3236 = v2486;
                        }
                    }
                }
                else
                {
                    // block 2488
                    v3231 = 1065353216u;
                    v3232 = 1065353216u;
                    v3233 = 1065353216u;
                    v3234 = v2486;
                    v3235 = v2486;
                    v3236 = v2486;
                }
                // block 3230
                v3240 = v3231;
                v3241 = v3232;
                v3242 = v3233;
                v3243 = v3234;
                v3244 = v3235;
                v3245 = v3236;
            }
            // block 3239
            uint v3246 = v25 & 12u;
            precise float v3247 = asfloat(0x3903126fu) * v710;
            precise float v3248 = asfloat(v3243);
            precise float v3249 = v3248 - v2481;
            precise float v3250 = asfloat(v3244);
            precise float v3251 = v3250 - v2481;
            precise float v3252 = asfloat(v3245);
            precise float v3253 = v3252 - v2481;
            precise float v3254 = log2(v3247);
            precise float v3255 = mad(v521, v3249, v2481);
            uint v3256 = 1024u + v3246;
            uint v3265 = 1996u + v3246;
            precise float3 raw3266 = skyData.Load<float3>(v3265);
            precise float2 raw3257 = skyData.Load<float2>(v3256);
            uint v3260 = v25 >> 2u;
            uint v3261 = v3260 & 12u;
            uint v3262 = 8u + v3261;
            precise float raw3263 = exposureData.Load<float>(v3262);
            precise float4 v3257 = float4(WaveReadLaneFirst(raw3257), 0.0f, 0.0f);
            precise float v3258 = v3257.x;
            precise float v3259 = v3257.y;
            precise float4 v3263 = float4(WaveReadLaneFirst(raw3263), 0.0f, 0.0f, 0.0f);
            precise float v3264 = v3263.x;
            precise float4 v3266 = float4(WaveReadLaneFirst(raw3266), 0.0f);
            precise float v3267 = v3266.x;
            precise float v3268 = v3266.y;
            precise float v3269 = v3266.z;
            precise float v3270 = 0.25f * v3254;
            precise float v3271 = exp2(v3270);
            precise float v3272 = mad(v3269, v1628, v3267);
            precise float v3273 = mad(v3269, v1629, v3268);
            precise float4 v3274 = srv13.SampleLevel(smp0, float3(v3272, v3273, 0.0f), 0.0f);
            precise float v3275 = v3274.x;
            precise float v3276 = v3274.y;
            precise float v3277 = v3274.z;
            precise float4 v3278 = srv16.SampleLevel(smp0, float3(v3272, v3273, 0.0f), 0.0f);
            precise float v3279 = v3278.x;
            precise float v3280 = v3278.y;
            precise float v3281 = v3278.z;
            uint v3282 = v25 >> 28u;
            uint v3283 = v3282 & 12u;
            uint v3284 = 144u + v3283;
            precise float4 v3290 = srv26.SampleLevel(smp0, v3271, 0.0f);
            precise float4 raw3285 = materialData.Load<float4>(v3284);
            uint v3300 = v25 >> 26u;
            uint v3301 = v3300 & 12u;
            uint v3302 = 328u + v3301;
            precise float3 raw3303 = frameData.Load<float3>(v3302);
            uint v3336 = 240u + v3283;
            precise float raw3337 = materialData.Load<float>(v3336);
            precise float4 v3285 = WaveReadLaneFirst(raw3285);
            precise float v3286 = v3285.x;
            precise float v3287 = v3285.y;
            precise float v3288 = v3285.z;
            precise float v3289 = v3285.w;
            precise float v3291 = v3290.x;
            precise float v3292 = v3290.y;
            precise float v3293 = v3290.z;
            precise float4 v3294 = cb128[69u];
            precise float v3295 = v3294.x;
            precise float v3296 = v3294.y;
            precise float v3297 = v3294.z;
            precise float4 v3298 = cb128[134u];
            precise float v3299 = v3298.w;
            precise float4 v3303 = float4(WaveReadLaneFirst(raw3303), 0.0f);
            precise float v3304 = v3303.x;
            precise float v3305 = v3303.y;
            precise float v3306 = v3303.z;
            precise float v3307 = v3305 + -1.0f;
            precise float v3308 = v3306 + -1.0f;
            precise float v3309 = mad(v3307, v2187, 1.0f);
            precise float v3310 = mad(v3308, v2187, 1.0f);
            precise float v3311 = v3276 - v3280;
            precise float v3312 = v3275 - v3279;
            precise float v3313 = asfloat(0x3f62dfcfu) * v3280;
            precise float v3314 = v3277 - v3281;
            precise float v3315 = v3299 * v710;
            precise float v3316 = saturate(v3315);
            precise float v3317 = asfloat(0x3f62dfcfu) * v3311;
            precise float v3318 = asfloat(0x3f62dfcfu) * v3279;
            precise float v3319 = v3264 * v3313;
            precise float v3320 = asfloat(0x3f62dfcfu) * v3312;
            precise float v3321 = asfloat(0x3f62dfcfu) * v3314;
            precise float v3322 = v3264 * v3317;
            precise float v3323 = v3264 * v3318;
            precise float v3324 = asfloat(0x3f62dfcfu) * v3281;
            precise float v3325 = v3264 * v3320;
            precise float v3326 = v3304 + -1.0f;
            precise float v3327 = mad(v3322, v3316, v3319);
            precise float v3328 = v3264 * v3321;
            precise float v3329 = v3264 * v3324;
            precise float v3330 = mad(v3325, v3316, v3323);
            precise float v3331 = mad(v3326, v2187, 1.0f);
            precise float v3332 = v3327 * v2202;
            precise float v3333 = mad(v3259, v706, 1.0f);
            precise float v3334 = mad(v3328, v3316, v3329);
            precise float v3335 = v3330 * v2202;
            precise float4 v3337 = float4(WaveReadLaneFirst(raw3337), 0.0f, 0.0f, 0.0f);
            precise float v3338 = v3337.x;
            precise float v3339 = v3332 * v3332;
            precise float v3340 = log2(v3333);
            precise float v3341 = v3334 * v2202;
            precise float v3342 = v3295 * v3331;
            precise float v3343 = v3297 * v3310;
            precise float v3344 = mad(v3335, v3335, v3339);
            precise float v3345 = v3296 * v3309;
            precise float v3346 = v3342 * v3291;
            precise float v3347 = v3343 * v3293;
            precise float v3348 = mad(v3341, v3341, v3344);
            precise float v3349 = v3345 * v3292;
            precise float v3350 = v3258 * v3340;
            bool v3351 = v3258 == 0.0f;
            precise float v3352 = v3351 ? 0.0f : v3350;
            precise float v3353 = mad(v521, v3253, v2481);
            precise float v3354 = mad(v521, v3251, v2481);
            precise float v3355 = v3289 * v3347;
            precise float v3356 = v3289 * v3349;
            precise float v3357 = v3289 * v3346;
            bool v3358 = 1.0f > v3352;
            if (v3358)
            {
                // block 3360
                precise float raw3361 = exposureData.Load<float>(v3261);
                uint v3363 = 1012u + v3246;
                uint raw3364 = skyData.Load(v3363);
                precise float4 v3361 = float4(WaveReadLaneFirst(raw3361), 0.0f, 0.0f, 0.0f);
                precise float v3362 = v3361.x;
                uint4 v3364 = uint4(WaveReadLaneFirst(raw3364), 0u, 0u, 0u);
                uint v3365 = v3364.x;
                precise float v3366 = float(v3365);
                precise float v3367 = 1.0f / v3366;
                precise float v3368 = v3352 - v3367;
                precise float v3369 = asfloat(0xbf733333u) + v3352;
                precise float v3370 = max(0.0f, v3368);
                precise float v3371 = asfloat(0x419ffffeu) * v3369;
                precise float v3372 = saturate(v3371);
                precise float4 v3373 = srv22.SampleLevel(smp0, float3(v132, v129, v3370), 0.0f);
                precise float v3374 = v3373.x;
                precise float v3375 = v3373.y;
                precise float v3376 = v3373.z;
                precise float v3377 = asfloat(0x3f62dfcfu) * v3376;
                precise float v3378 = asfloat(0x3f62dfcfu) * v3375;
                precise float v3379 = asfloat(0x3f62dfcfu) * v3374;
                precise float v3380 = max(0.0f, v3377);
                precise float v3381 = max(0.0f, v3378);
                precise float v3382 = max(0.0f, v3379);
                precise float v3383 = -v3362;
                precise float v3384 = mad(v3383, v3380, v3334);
                precise float v3385 = v3362 * v3380;
                precise float v3386 = mad(v3383, v3381, v3327);
                precise float v3387 = v3362 * v3381;
                precise float v3388 = mad(v3383, v3382, v3330);
                precise float v3389 = v3362 * v3382;
                precise float v3390 = mad(v3384, v3372, v3385);
                precise float v3391 = mad(v3386, v3372, v3387);
                precise float v3392 = mad(v3388, v3372, v3389);
                precise float v3393 = v3390 * v2202;
                precise float v3394 = v3391 * v2202;
                precise float v3395 = v3392 * v2202;
                v3397 = v3394;
                v3398 = v3395;
                v3399 = v3393;
            }
            else
            {
                // block 3359
                v3397 = v3332;
                v3398 = v3335;
                v3399 = v3341;
            }
            // block 3396
            bool v3400 = 0.0f < v1329;
            precise float4 v3401 = cb128[161u];
            precise float v3402 = v3401.z;
            precise float v3403 = v3402 * v1444;
            precise float v3404 = v3403 * v3397;
            precise float v3405 = v3403 * v3398;
            precise float v3406 = v3403 * v3399;
            if (v3400)
            {
                // block 3408
                precise float v3409 = mad(v1461, v709, 0.5f);
                precise float v3410 = mad(v1461, v708, 0.5f);
                precise float4 v3411 = srv29.SampleLevel(smp2, float3(v3409, v3410, v758), 0.0f);
                precise float v3412 = v3411.x;
                precise float v3413 = v3411.y;
                precise float v3414 = v3411.z;
                precise float v3415 = v3264 * v3412;
                precise float v3416 = v3264 * v3413;
                precise float v3417 = v3264 * v3414;
                v3419 = v3417;
                v3420 = v3416;
                v3421 = v3415;
            }
            else
            {
                // block 3407
                v3419 = 0.0f;
                v3420 = 0.0f;
                v3421 = 0.0f;
            }
            // block 3418
            bool v3422 = isinf(-2.0f);
            precise float v3423 = max(v2404, v2403);
            precise float v3424 = max(v3423, v2402);
            precise float4 v3425 = cb128[148u];
            precise float v3426 = v3425.z;
            precise float v3427 = mad(v3426, v3424, -1.0f);
            precise float v3428 = v3422 ? 2.0f : -2.0f;
            precise float v3429 = v3427 * v3428;
            precise float v3430 = saturate(v3429);
            precise float v3431 = v3430 * v2198;
            precise float v3432 = mad(v3431, v3431, 1.0f);
            precise float v3433 = mad(v573, v3431, v3432);
            precise float v3434 = -v3431;
            precise float v3435 = mad(v3434, v3431, 1.0f);
            precise float v3436 = log2(v3433);
            precise float v3437 = 1.5f * v3436;
            precise float v3438 = exp2(v3437);
            precise float v3439 = 1.0f / v3438;
            precise float v3440 = v3435 * v3439;
            bool v3441 = v3435 == 0.0f;
            precise float v3442 = v3441 ? 0.0f : v3440;
            bool v3443 = 0.0f < v2218;
            if (v3443)
            {
                // block 3445
                precise float v3446 = 0.3125f * v2222;
                precise float4 v3447 = srv11.SampleLevel(smp0, float2(v3446, v655), 0.0f);
                precise float v3448 = v3447.x;
                precise float v3449 = v3447.y;
                precise float v3450 = v3447.z;
                precise float v3451 = v3448 * v2218;
                precise float v3452 = v3449 * v2218;
                precise float v3453 = v3450 * v2218;
                v3455 = v3453;
                v3456 = v3452;
                v3457 = v3451;
            }
            else
            {
                // block 3444
                v3455 = 0.0f;
                v3456 = 0.0f;
                v3457 = 0.0f;
            }
            // block 3454
            precise float v3458 = sqrt(v3348);
            precise float v3459 = asfloat(0x3da2f983u) * v3442;
            bool v3460 = 0.0f < v2226;
            precise float v3461 = 1.25f * v758;
            precise float v3462 = saturate(v3461);
            precise float v3463 = v667 * v2226;
            precise float v3464 = v668 * v2226;
            precise float v3465 = v669 * v2226;
            precise float v3466 = mad(v3463, v3462, v3457);
            precise float v3467 = v3460 ? v3466 : v3457;
            precise float v3468 = mad(v3464, v3462, v3456);
            precise float v3469 = v3460 ? v3468 : v3456;
            precise float v3470 = mad(v3465, v3462, v3455);
            precise float v3471 = v3460 ? v3470 : v3455;
            precise float v3472 = v3354 * v2484;
            precise float v3473 = v2484 + -0.5f;
            precise float v3474 = v3473 * 2.0f;
            precise float v3475 = saturate(v3474);
            precise float v3476 = v3255 * v2484;
            precise float v3477 = v1444 * v653;
            precise float v3478 = v3472 * v3346;
            precise float v3479 = v3475 * v3467;
            precise float v3480 = v3476 * v3349;
            precise float v3481 = mad(v3475, v3467, v3459);
            precise float v3482 = mad(v3475, v3469, v3459);
            precise float v3483 = v3338 * v3478;
            precise float v3484 = v3475 * v3469;
            precise float v3485 = v3475 * v3471;
            precise float v3486 = mad(v3475, v3471, v3459);
            precise float v3487 = v3477 * v3354;
            precise float v3488 = v3483 * v3481;
            precise float v3489 = v3477 * v3255;
            precise float v3490 = v3338 * v3480;
            precise float v3491 = v3477 * v3353;
            precise float v3492 = v3487 * v3331;
            precise float v3493 = v3353 * v2484;
            precise float v3494 = v3489 * v3309;
            precise float v3495 = v3490 * v3482;
            precise float v3496 = v3491 * v3310;
            precise float v3497 = v3492 * v3458;
            precise float v3498 = v3493 * v3347;
            precise float v3499 = 1.0f - v2484;
            precise float v3500 = v3494 * v3458;
            precise float v3501 = v3496 * v3458;
            precise float v3502 = v3286 * v3497;
            precise float v3503 = mad(0.5f, v3499, v2484);
            precise float v3504 = v3338 * v3498;
            precise float v3505 = v3287 * v3500;
            precise float v3506 = v3288 * v3501;
            precise float v3507 = v3502 * v3503;
            precise float v3508 = v3504 * v3486;
            precise float v3509 = v3505 * v3503;
            precise float v3510 = v3506 * v3503;
            if (v3400)
            {
                // block 3512
                precise float v3513 = max(v689, v690);
                precise float v3514 = max(v3513, v691);
                precise float v3515 = mad(asfloat(0xb951b717u), v706, 1.0f);
                precise float v3516 = saturate(v3515);
                precise float v3517 = sqrt(v3514);
                precise float v3518 = 8.0f * v3516;
                precise float v3519 = v3518 * v3517;
                precise float v3520 = max(4.0f, v3519);
                uint v3521 = uint(int(v3520));
                bool v3522 = int(0u) < int(v3521);
                if (v3522)
                {
                    // block 3524
                    precise float4 v3525 = cb128[74u];
                    precise float v3526 = v3525.x;
                    precise float v3527 = v3525.y;
                    precise float v3528 = v3525.z;
                    precise float4 v3529 = cb128[192u];
                    precise float v3530 = v3529.x;
                    precise float4 v3531 = cb128[199u];
                    precise float v3532 = v3531.x;
                    precise float4 v3533 = cb128[206u];
                    precise float v3534 = v3533.x;
                    precise float4 v3535 = cb128[213u];
                    precise float v3536 = v3535.x;
                    precise float v3537 = float(int(v3521));
                    precise float v3538 = 1.0f / v3537;
                    precise float4 v3539 = cb128[123u];
                    precise float v3540 = v3539.x;
                    precise float v3541 = v3539.y;
                    precise float v3542 = v3539.z;
                    uint v3543 = v394.x;
                    uint v3544 = v394.y;
                    precise float4 v3545 = cb128[124u];
                    precise float v3546 = v3545.x;
                    precise float v3547 = v3545.y;
                    precise float v3548 = v3545.z;
                    precise float v3549 = asfloat(v3543);
                    precise float v3550 = asfloat(v3544);
                    precise float4 v3551 = cb128[149u];
                    precise float v3552 = v3551.x;
                    precise float v3553 = v3551.y;
                    precise float v3554 = v3551.z;
                    precise float v3555 = v3551.w;
                    precise float v3580 = v3555 - v3554;
                    precise float4 v3653 = cb128[59u];
                    precise float v3654 = v3653.x;
                    precise float v3655 = v3653.y;
                    precise float v3656 = v3653.z;
                    // Stop at the requested step count or the original 4096-step guard.
                    v3659 = 0u;
                    v3660 = 1.0f;
                    v3661 = 1.0f;
                    v3662 = 1.0f;
                    v3663 = 0.0f;
                    [loop] while (true)
                    {
                        // block 3657
                        precise float v3664 = float(int(v3659));
                        precise float v3665 = 0.5f + v3664;
                        precise float v3666 = v3665 * v3538;
                        bool v3667 = v3665 == 0.0f;
                        precise float v3668 = v3667 ? 0.0f : v3666;
                        precise float v3669 = v3668 * v3668;
                        precise float v3670 = 500.0f * v3669;
                        precise float v3671 = mad(v3527, v3670, v708);
                        precise float v3672 = mad(v3526, v3670, v709);
                        precise float v3673 = v3671 - v282;
                        precise float v3674 = v3672 - v281;
                        precise float v3675 = v3673 * v3673;
                        precise float v3676 = mad(v3528, v3670, v710);
                        precise float v3677 = mad(v3674, v3674, v3675);
                        precise float v3678 = v294 + v3676;
                        precise float v3679 = mad(v3678, v3678, v3677);
                        precise float v3680 = sqrt(v3679);
                        precise float v3681 = v3680 - v294;
                        precise float v3682 = v3681 - v284;
                        precise float v3683 = v3682 * v286;
                        precise float v3684 = saturate(v3683);
                        bool v3685 = 0.0f < v3684;
                        bool v3686 = 1.0f > v3684;
                        bool v3687 = v3686 && v3685;
                        if (v3687)
                        {
                            // block 3689
                            precise float v3690 = mad(v1461, v3671, 0.5f);
                            precise float v3691 = mad(v1461, v3672, 0.5f);
                            precise float4 v3692 = srv6.SampleLevel(smp2, float3(v3691, v3690, v3684), 0.0f);
                            precise float v3693 = v3692.x;
                            precise float v3694 = v3692.y;
                            precise float v3695 = v3692.z;
                            precise float v3696 = v3692.w;
                            bool v3697 = 0.0f < v3694;
                            bool v3698 = 0.0f < v3693;
                            bool v3699 = 0.0f < v3695;
                            bool v3700 = 0.0f < v3696;
                            bool v3701 = v3698 || v3697;
                            bool v3702 = v3699 || v3701;
                            bool v3703 = v3700 || v3702;
                            if (v3703)
                            {
                                // block 3705
                                precise float v3706 = mad(v3549, v3672, v3540);
                                precise float v3707 = mad(v3549, v3671, v3541);
                                precise float v3708 = mad(v3550, v3672, v3546);
                                precise float v3709 = mad(v3549, v3676, v3542);
                                precise float v3710 = mad(v3550, v3671, v3547);
                                precise float v3711 = mad(v3550, v3676, v3548);
                                precise float4 v3712 = srv4.SampleLevel(smp4, float3(v3706, v3707, v3709), 2.0f);
                                precise float v3713 = v3712.x;
                                precise float v3714 = v3712.y;
                                precise float4 v3715 = srv4.SampleLevel(smp4, float3(v3708, v3710, v3711), 2.0f);
                                precise float v3716 = v3715.x;
                                precise float v3717 = v3715.y;
                                precise float v3718 = 32.0f * v3684;
                                precise float v3719 = saturate(v3718);
                                precise float v3720 = v3719 * v3693;
                                precise float v3721 = v3719 * v3694;
                                precise float v3722 = v3719 * v3695;
                                precise float v3723 = v3719 * v3696;
                                precise float v3724 = mad(v3713, 2.0f, -1.0f);
                                precise float v3725 = mad(v3714, 2.0f, -1.0f);
                                precise float v3726 = mad(v3717, 2.0f, -1.0f);
                                precise float v3727 = mad(v3716, 2.0f, -1.0f);
                                bool v3728 = !(0.0f < v3720);
                                if (v3728)
                                {
                                    // block 3756
                                    v3758 = 0.0f;
                                }
                                else
                                {
                                    // Fixed cascade rows are local to each active channel.
                                    // block 3729
                                    // Finish interpolation before loading the next pair of rows.
                                    precise float4 v3564 = cb128[188u];
                                    precise float v3565 = v3564.x;
                                    precise float v3566 = v3564.z;
                                    precise float v3567 = v3564.w;
                                    precise float v3731 = mad(v3684, v3567, v3566);
                                    precise float v3732 = saturate(v3731);
                                    precise float v3738 = v3565 * v3720;
                                    precise float v3739 = saturate(v3738);
                                    precise float4 v3556 = cb128[186u];
                                    precise float v3557 = v3556.x;
                                    precise float v3558 = v3556.y;
                                    precise float v3559 = v3556.w;
                                    precise float4 v3560 = cb128[187u];
                                    precise float v3561 = v3560.x;
                                    precise float v3562 = v3560.y;
                                    precise float v3563 = v3560.w;
                                    precise float v3579 = v3563 - v3559;
                                    precise float v3737 = mad(v3579, v3732, v3559);
                                    precise float v3578 = v3561 - v3557;
                                    precise float v3741 = mad(v3578, v3732, v3557);
                                    precise float v3576 = v3562 - v3558;
                                    precise float v3735 = mad(v3576, v3732, v3558);
                                    precise float4 v3568 = cb128[189u];
                                    precise float v3569 = v3568.x;
                                    precise float v3570 = v3568.y;
                                    precise float v3571 = v3568.w;
                                    precise float4 v3572 = cb128[190u];
                                    precise float v3573 = v3572.x;
                                    precise float v3574 = v3572.y;
                                    precise float v3575 = v3572.w;
                                    precise float v3577 = v3575 - v3571;
                                    precise float v3734 = mad(v3577, v3720, v3571);
                                    precise float v3730 = v3570 * v3727;
                                    precise float v3736 = mad(v3574, v3726, v3730);
                                    precise float v3733 = v3569 * v3724;
                                    precise float v3740 = mad(v3573, v3725, v3733);
                                    precise float v3742 = mad(v3736, v3735, v3734);
                                    precise float v3743 = v3737 * v3739;
                                    precise float v3744 = mad(v3740, v3741, v3742);
                                    precise float v3745 = v3743 * v3744;
                                    precise float v3746 = max(0.0f, v3745);
                                    precise float v3747 = -v3746;
                                    precise float v3748 = mad(v3747, v3530, v3720);
                                    precise float v3749 = v3530 * v3746;
                                    precise float v3750 = abs(v3748);
                                    precise float v3751 = mad(v3750, v3553, v3552);
                                    precise float v3752 = saturate(v3751);
                                    precise float v3753 = mad(v3580, v3752, v3554);
                                    precise float v3754 = v3753 * v3749;
                                    precise float v3755 = max(0.0f, v3754);
                                    v3758 = v3755;
                                }
                                // block 3757
                                bool v3759 = !(0.0f < v3721);
                                if (v3759)
                                {
                                    // block 3787
                                    v3789 = v3758;
                                }
                                else
                                {
                                    // block 3760
                                    // Finish interpolation before loading the next pair of rows.
                                    precise float4 v3589 = cb128[195u];
                                    precise float v3590 = v3589.x;
                                    precise float v3591 = v3589.z;
                                    precise float v3592 = v3589.w;
                                    precise float v3762 = mad(v3684, v3592, v3591);
                                    precise float v3763 = saturate(v3762);
                                    precise float v3769 = v3590 * v3721;
                                    precise float v3770 = saturate(v3769);
                                    precise float4 v3581 = cb128[193u];
                                    precise float v3582 = v3581.x;
                                    precise float v3583 = v3581.y;
                                    precise float v3584 = v3581.w;
                                    precise float4 v3585 = cb128[194u];
                                    precise float v3586 = v3585.x;
                                    precise float v3587 = v3585.y;
                                    precise float v3588 = v3585.w;
                                    precise float v3604 = v3588 - v3584;
                                    precise float v3768 = mad(v3604, v3763, v3584);
                                    precise float v3603 = v3586 - v3582;
                                    precise float v3772 = mad(v3603, v3763, v3582);
                                    precise float v3601 = v3587 - v3583;
                                    precise float v3766 = mad(v3601, v3763, v3583);
                                    precise float4 v3593 = cb128[196u];
                                    precise float v3594 = v3593.x;
                                    precise float v3595 = v3593.y;
                                    precise float v3596 = v3593.w;
                                    precise float4 v3597 = cb128[197u];
                                    precise float v3598 = v3597.x;
                                    precise float v3599 = v3597.y;
                                    precise float v3600 = v3597.w;
                                    precise float v3602 = v3600 - v3596;
                                    precise float v3765 = mad(v3602, v3721, v3596);
                                    precise float v3761 = v3595 * v3727;
                                    precise float v3767 = mad(v3599, v3726, v3761);
                                    precise float v3764 = v3594 * v3724;
                                    precise float v3771 = mad(v3598, v3725, v3764);
                                    precise float v3773 = mad(v3767, v3766, v3765);
                                    precise float v3774 = v3768 * v3770;
                                    precise float v3775 = mad(v3771, v3772, v3773);
                                    precise float v3776 = v3774 * v3775;
                                    precise float v3777 = max(0.0f, v3776);
                                    precise float v3778 = -v3777;
                                    precise float v3779 = mad(v3778, v3532, v3721);
                                    precise float v3780 = v3532 * v3777;
                                    precise float v3781 = abs(v3779);
                                    precise float v3782 = mad(v3781, v3553, v3552);
                                    precise float v3783 = saturate(v3782);
                                    precise float v3784 = mad(v3580, v3783, v3554);
                                    precise float v3785 = v3784 * v3780;
                                    precise float v3786 = max(v3758, v3785);
                                    v3789 = v3786;
                                }
                                // block 3788
                                bool v3790 = !(0.0f < v3722);
                                if (v3790)
                                {
                                    // block 3818
                                    v3820 = v3789;
                                }
                                else
                                {
                                    // block 3791
                                    // Finish interpolation before loading the next pair of rows.
                                    precise float4 v3613 = cb128[202u];
                                    precise float v3614 = v3613.x;
                                    precise float v3615 = v3613.z;
                                    precise float v3616 = v3613.w;
                                    precise float v3793 = mad(v3684, v3616, v3615);
                                    precise float v3794 = saturate(v3793);
                                    precise float v3800 = v3614 * v3722;
                                    precise float v3801 = saturate(v3800);
                                    precise float4 v3605 = cb128[200u];
                                    precise float v3606 = v3605.x;
                                    precise float v3607 = v3605.y;
                                    precise float v3608 = v3605.w;
                                    precise float4 v3609 = cb128[201u];
                                    precise float v3610 = v3609.x;
                                    precise float v3611 = v3609.y;
                                    precise float v3612 = v3609.w;
                                    precise float v3628 = v3612 - v3608;
                                    precise float v3799 = mad(v3628, v3794, v3608);
                                    precise float v3627 = v3610 - v3606;
                                    precise float v3803 = mad(v3627, v3794, v3606);
                                    precise float v3625 = v3611 - v3607;
                                    precise float v3797 = mad(v3625, v3794, v3607);
                                    precise float4 v3617 = cb128[203u];
                                    precise float v3618 = v3617.x;
                                    precise float v3619 = v3617.y;
                                    precise float v3620 = v3617.w;
                                    precise float4 v3621 = cb128[204u];
                                    precise float v3622 = v3621.x;
                                    precise float v3623 = v3621.y;
                                    precise float v3624 = v3621.w;
                                    precise float v3626 = v3624 - v3620;
                                    precise float v3796 = mad(v3626, v3722, v3620);
                                    precise float v3792 = v3619 * v3727;
                                    precise float v3798 = mad(v3623, v3726, v3792);
                                    precise float v3795 = v3618 * v3724;
                                    precise float v3802 = mad(v3622, v3725, v3795);
                                    precise float v3804 = mad(v3798, v3797, v3796);
                                    precise float v3805 = v3799 * v3801;
                                    precise float v3806 = mad(v3802, v3803, v3804);
                                    precise float v3807 = v3805 * v3806;
                                    precise float v3808 = max(0.0f, v3807);
                                    precise float v3809 = -v3808;
                                    precise float v3810 = mad(v3809, v3534, v3722);
                                    precise float v3811 = v3534 * v3808;
                                    precise float v3812 = abs(v3810);
                                    precise float v3813 = mad(v3812, v3553, v3552);
                                    precise float v3814 = saturate(v3813);
                                    precise float v3815 = mad(v3580, v3814, v3554);
                                    precise float v3816 = v3815 * v3811;
                                    precise float v3817 = max(v3789, v3816);
                                    v3820 = v3817;
                                }
                                // block 3819
                                bool v3821 = !(0.0f < v3723);
                                if (v3821)
                                {
                                    // block 3849
                                    v3851 = v3820;
                                }
                                else
                                {
                                    // block 3822
                                    // Finish interpolation before loading the next pair of rows.
                                    precise float4 v3637 = cb128[209u];
                                    precise float v3638 = v3637.x;
                                    precise float v3639 = v3637.z;
                                    precise float v3640 = v3637.w;
                                    precise float v3824 = mad(v3684, v3640, v3639);
                                    precise float v3825 = saturate(v3824);
                                    precise float v3832 = v3638 * v3723;
                                    precise float v3833 = saturate(v3832);
                                    precise float4 v3629 = cb128[207u];
                                    precise float v3630 = v3629.x;
                                    precise float v3631 = v3629.y;
                                    precise float v3632 = v3629.w;
                                    precise float4 v3633 = cb128[208u];
                                    precise float v3634 = v3633.x;
                                    precise float v3635 = v3633.y;
                                    precise float v3636 = v3633.w;
                                    precise float v3652 = v3636 - v3632;
                                    precise float v3831 = mad(v3652, v3825, v3632);
                                    precise float v3651 = v3634 - v3630;
                                    precise float v3834 = mad(v3651, v3825, v3630);
                                    precise float v3649 = v3635 - v3631;
                                    precise float v3827 = mad(v3649, v3825, v3631);
                                    precise float4 v3641 = cb128[210u];
                                    precise float v3642 = v3641.x;
                                    precise float v3643 = v3641.y;
                                    precise float v3644 = v3641.w;
                                    precise float4 v3645 = cb128[211u];
                                    precise float v3646 = v3645.x;
                                    precise float v3647 = v3645.y;
                                    precise float v3648 = v3645.w;
                                    precise float v3650 = v3648 - v3644;
                                    precise float v3828 = mad(v3650, v3723, v3644);
                                    precise float v3823 = v3643 * v3727;
                                    precise float v3829 = mad(v3647, v3726, v3823);
                                    precise float v3826 = v3642 * v3724;
                                    precise float v3830 = mad(v3646, v3725, v3826);
                                    precise float v3835 = mad(v3829, v3827, v3828);
                                    precise float v3836 = v3831 * v3833;
                                    precise float v3837 = mad(v3830, v3834, v3835);
                                    precise float v3838 = v3836 * v3837;
                                    precise float v3839 = max(0.0f, v3838);
                                    precise float v3840 = -v3839;
                                    precise float v3841 = mad(v3840, v3536, v3723);
                                    precise float v3842 = v3536 * v3839;
                                    precise float v3843 = abs(v3841);
                                    precise float v3844 = mad(v3843, v3553, v3552);
                                    precise float v3845 = saturate(v3844);
                                    precise float v3846 = mad(v3580, v3845, v3554);
                                    precise float v3847 = v3846 * v3842;
                                    precise float v3848 = max(v3820, v3847);
                                    v3851 = v3848;
                                }
                            }
                            else
                            {
                                // block 3704
                                v3851 = 0.0f;
                            }
                            // block 3850
                            precise float v3852 = saturate(v3851);
                            precise float v3853 = v3654 * v3852;
                            precise float v3854 = v3655 * v3852;
                            precise float v3855 = v3656 * v3852;
                            v3857 = v3855;
                            v3858 = v3854;
                            v3859 = v3853;
                        }
                        else
                        {
                            // block 3688
                            v3857 = 0.0f;
                            v3858 = 0.0f;
                            v3859 = 0.0f;
                        }
                        // block 3856
                        precise float v3860 = v3670 - v3663;
                        precise float v3861 = asfloat(0xbfb8aa3bu) * v3860;
                        precise float v3862 = v3861 * v3859;
                        precise float v3863 = v3861 * v3858;
                        precise float v3864 = v3861 * v3857;
                        precise float v3865 = exp2(v3862);
                        precise float v3866 = exp2(v3863);
                        precise float v3867 = exp2(v3864);
                        precise float v3868 = v3865 * v3662;
                        bool v3869 = v3662 == 0.0f;
                        precise float v3870 = v3869 ? 0.0f : v3868;
                        precise float v3871 = v3866 * v3661;
                        bool v3872 = v3661 == 0.0f;
                        precise float v3873 = v3872 ? 0.0f : v3871;
                        bool v3874 = 0.0f == v3870;
                        precise float v3875 = v3867 * v3660;
                        bool v3876 = v3660 == 0.0f;
                        precise float v3877 = v3876 ? 0.0f : v3875;
                        bool v3878 = 0.0f == v3873;
                        bool v3879 = 0.0f == v3877;
                        bool v3880 = v3878 || v3874;
                        bool v3881 = v3879 || v3880;
                        if (v3881)
                        {
                            v3891 = v3877;
                            v3892 = v3873;
                            v3893 = v3870;
                            break;
                        }
                        else
                        {
                            // block 3882
                            uint v3883 = v3659 + 1u;
                            bool v3884 = int(v3883) >= int(v3521);
                            if (v3884)
                            {
                                v3891 = v3877;
                                v3892 = v3873;
                                v3893 = v3870;
                                break;
                            }
                            else
                            {
                                // block 3885

                                bool v3887 = v3883 < 4096u;
                                if (v3887)
                                {
                                    v3659 = v3883;
                                    v3660 = v3877;
                                    v3661 = v3873;
                                    v3662 = v3870;
                                    v3663 = v3670;
                                    continue;
                                }
                                else
                                {
                                    return;
                                }
                            }
                        }
                    }
                }
                else
                {
                    // block 3523
                    v3891 = 1.0f;
                    v3892 = 1.0f;
                    v3893 = 1.0f;
                }
                // block 3890
                precise float v3894 = v3294.w;
                precise float v3895 = asfloat(0xbdcccccdu) + v2478;
                precise float v3896 = asfloat(0xbc23d70au) + v3893;
                precise float v3897 = asfloat(0xbc23d70au) + v3892;
                precise float v3898 = asfloat(0xbc23d70au) + v3891;
                precise float v3899 = v3895 + v2483;
                precise float v3900 = asfloat(0x3f814afdu) * v3896;
                precise float v3901 = saturate(v3900);
                precise float v3902 = mad(v3896, asfloat(0xbf814afdu), 1.0f);
                precise float v3903 = saturate(v3902);
                precise float v3904 = asfloat(0x3f814afdu) * v3898;
                precise float v3905 = saturate(v3904);
                precise float v3906 = mad(v3898, asfloat(0xbf814afdu), 1.0f);
                precise float v3907 = saturate(v3906);
                precise float v3908 = asfloat(0x3f814afdu) * v3897;
                precise float v3909 = saturate(v3908);
                precise float v3910 = mad(v3897, asfloat(0xbf814afdu), 1.0f);
                precise float v3911 = saturate(v3910);
                precise float v3912 = asfloat(0x3f8e38e4u) * v3899;
                precise float v3913 = saturate(v3912);
                precise float v3914 = max(v2176, v2175);
                precise float v3915 = max(v3914, v2174);
                precise float v3916 = mad(0.5f, v3907, v3905);
                precise float v3917 = mad(0.5f, v3903, v3901);
                precise float v3918 = mad(0.5f, v3911, v3909);
                precise float v3919 = asfloat(v3240);
                precise float v3920 = v3913 * v3919;
                precise float v3921 = mad(v3913, v3919, -1.0f);
                precise float4 v3922 = cb128[130u];
                precise float v3923 = v3922.x;
                precise float v3924 = v3922.y;
                precise float v3925 = v3922.z;
                precise float4 v3926 = cb128[131u];
                precise float v3927 = v3926.x;
                precise float v3928 = v3926.y;
                precise float v3929 = v3926.z;
                precise float v3930 = v3917 * v3502;
                precise float v3931 = v3918 * v3505;
                precise float v3932 = v3916 * v3506;
                precise float v3933 = asfloat(v3241);
                precise float v3934 = mad(v3913, v3933, -1.0f);
                precise float v3935 = v3913 * v3933;
                precise float v3936 = asfloat(v3242);
                precise float v3937 = v3913 * v3936;
                precise float v3938 = mad(v3913, v3936, -1.0f);
                precise float v3939 = abs(v3894);
                precise float v3940 = mad(v3939, v3921, 1.0f);
                precise float v3941 = mad(v3939, v3934, 1.0f);
                precise float v3942 = v3357 * v3901;
                precise float v3943 = v3356 * v3909;
                precise float v3944 = mad(v3939, v3938, 1.0f);
                precise float v3945 = v3940 * v3901;
                precise float v3946 = -v3940;
                precise float v3947 = mad(v3946, v3901, 1.0f);
                precise float v3948 = v3941 * v3909;
                precise float v3949 = -v3941;
                precise float v3950 = mad(v3949, v3909, 1.0f);
                precise float v3951 = v3355 * v3905;
                precise float v3952 = v3944 * v3905;
                precise float v3953 = mad(0.75f, v3947, v3945);
                precise float v3954 = mad(v3915, v3923, v3927);
                precise float v3955 = saturate(v3954);
                precise float v3956 = mad(v3915, v3924, v3928);
                precise float v3957 = saturate(v3956);
                precise float v3958 = -v3944;
                precise float v3959 = mad(v3958, v3905, 1.0f);
                precise float v3960 = mad(0.75f, v3950, v3948);
                precise float v3961 = mad(v3915, v3925, v3929);
                precise float v3962 = saturate(v3961);
                precise float v3963 = v3955 * v656;
                precise float v3964 = mad(0.75f, v3959, v3952);
                precise float v3965 = v3962 * v3421;
                precise float v3966 = mad(asfloat(0x3ea2f983u), v3957, v3963);
                precise float v3967 = v3966 + v3479;
                precise float v3968 = v3966 + v3484;
                precise float v3969 = v3966 + v3485;
                precise float v3970 = v3942 * v3967;
                precise float v3971 = v3943 * v3968;
                precise float v3972 = v3951 * v3969;
                precise float v3973 = v3962 * v3420;
                precise float v3974 = v3962 * v3419;
                precise float v3975 = mad(v3970, v3920, v3930);
                precise float v3976 = mad(v3971, v3935, v3931);
                precise float v3977 = mad(v3972, v3937, v3932);
                precise float v3978 = mad(v3965, v3953, v3975);
                precise float v3979 = mad(v3973, v3960, v3976);
                precise float v3980 = mad(v3974, v3964, v3977);
                v3982 = v3980;
                v3983 = v3979;
                v3984 = v3978;
            }
            else
            {
                // block 3511
                v3982 = 0.0f;
                v3983 = 0.0f;
                v3984 = 0.0f;
            }
            // block 3981
            bool v3985 = v710 == 0.0f;
            precise float v3986 = v3425.w;
            precise float4 v3987 = cb128[136u];
            precise float v3988 = v3987.x;
            precise float v3989 = v3987.y;
            precise float v3990 = v3987.z;
            precise float4 v3991 = cb128[138u];
            precise float v3992 = v3991.z;
            precise float4 v3993 = cb128[139u];
            precise float v3994 = v3993.x;
            precise float v3995 = v3993.y;
            precise float v3996 = v3993.z;
            precise float v3997 = v3993.w;
            precise float4 v3998 = cb128[140u];
            precise float v3999 = v3998.x;
            precise float v4000 = v3998.y;
            precise float v4001 = v3998.z;
            precise float v4002 = v3998.w;
            precise float v4003 = 1.0f / v3992;
            precise float v4004 = mad(v3996, v709, v3994);
            precise float v4005 = mad(v3997, v708, v3995);
            precise float4 v4006 = cb128[141u];
            precise float v4007 = v4006.z;
            precise float v4008 = v710 * v4003;
            precise float v4009 = v3985 ? 0.0f : v4008;
            precise float v4010 = log2(v4009);
            bool v4011 = v4007 == -1.0f;
            precise float v4012 = 1.0f + v4010;
            precise float v4013 = v3986 + v4012;
            precise float v4014 = max(0.0f, v4013);
            precise float4 v4015 = srv20.SampleLevel(smp5, float2(v4004, v4005), v4014);
            precise float v4016 = v4015.x;
            precise float v4017 = v4015.y;
            precise float v4018 = v4015.z;
            precise float4 v4019 = cb128[137u];
            precise float v4020 = v4019.y;
            precise float v4021 = v4019.z;
            precise float v4022 = v4019.w;
            precise float v4023 = v1629 * v1629;
            precise float4 v4024 = cb128[180u];
            precise float v4025 = v4024.y;
            precise float v4026 = v4024.z;
            precise float v4027 = v4024.w;
            precise float v4028 = mad(v1628, v1628, v4023);
            precise float v4029 = v4002 - v4001;
            precise float v4030 = mad(v1630, v1630, v4028);
            precise float v4031 = sqrt(v4030);
            precise float v4032 = mad(v4021, v710, v4020);
            precise float v4033 = 1.0f - v4032;
            precise float v4034 = saturate(v4033);
            precise float v4035 = mad(v4031, v3999, v4000);
            precise float v4036 = saturate(v4035);
            precise float v4037 = log2(v4034);
            precise float v4038 = mad(v4029, v4036, v4001);
            precise float v4039 = v4022 * v4037;
            bool v4040 = v4022 == 0.0f;
            precise float v4041 = v4040 ? 0.0f : v4039;
            precise float v4042 = exp2(v4041);
            precise float v4043 = mad(v3988, v4016, v4025);
            precise float v4044 = mad(v3989, v4017, v4026);
            precise float v4045 = mad(v3990, v4018, v4027);
            precise float v4046 = v4042 * v4043;
            bool v4047 = v4043 == 0.0f;
            precise float v4048 = v4047 ? 0.0f : v4046;
            precise float v4049 = v4042 * v4044;
            bool v4050 = v4044 == 0.0f;
            precise float v4051 = v4050 ? 0.0f : v4049;
            precise float v4052 = v4042 * v4045;
            bool v4053 = v4045 == 0.0f;
            precise float v4054 = v4053 ? 0.0f : v4052;
            precise float v4055 = v4048 * v4038;
            precise float v4056 = v4051 * v4038;
            precise float v4057 = v4054 * v4038;
            if (v4011)
            {
                // block 4078
                v4080 = 1.0f;
            }
            else
            {
                // block 4058
                precise float v4059 = v4006.x;
                precise float v4060 = v4006.y;
                precise float v4061 = v4006.w;
                precise float v4062 = v708 - v4060;
                precise float v4063 = v709 - v4059;
                precise float v4064 = 1.0f - v4061;
                precise float v4065 = v4062 * v4062;
                precise float v4066 = mad(v4063, v4063, v4065);
                precise float v4067 = sqrt(v4066);
                precise float v4068 = 1.0f / v4064;
                precise float v4069 = -v4061;
                precise float v4070 = mad(v4007, v4067, v4069);
                precise float v4071 = v4070 * v4068;
                bool v4072 = v4070 == 0.0f;
                precise float v4073 = v4072 ? 0.0f : v4071;
                precise float v4074 = saturate(v4073);
                precise float v4075 = mad(-2.0f, v4074, 3.0f);
                precise float v4076 = v4074 * v4074;
                precise float v4077 = mad(v4076, v4075, asfloat(0x38d1b717u));
                v4080 = v4077;
            }
            // block 4079
            precise float v4081 = v845.w;
            precise float v4082 = v4081 * v3404;
            precise float v4083 = v4081 * v3405;
            precise float v4084 = v4081 * v3406;
            precise float v4085 = v4056 * v4080;
            precise float v4086 = -0.25f + v2484;
            precise float v4087 = v4055 * v4080;
            precise float v4088 = v4057 * v4080;
            precise float v4089 = v3404 + v3509;
            precise float v4090 = v2477 ? v2202 : 1.0f;
            precise float v4091 = mad(v4090, v4085, v3495);
            precise float v4092 = v867 * v3255;
            precise float v4093 = v4085 * v1444;
            precise float v4094 = asfloat(0x3faaaaabu) * v4086;
            precise float v4095 = saturate(v4094);
            precise float v4096 = v3405 + v3507;
            precise float v4097 = mad(v4090, v4087, v3488);
            precise float v4098 = v3406 + v3510;
            precise float v4099 = mad(v4090, v4088, v3508);
            precise float v4100 = v866 * v3354;
            precise float v4101 = v863 * v3353;
            precise float v4102 = v4087 * v1444;
            precise float v4103 = v4088 * v1444;
            precise float v4104 = mad(v4093, v4090, v4082);
            uint v4105 = 1224u + v40;
            precise float4 v4106 = float4(WaveReadLaneFirst(sceneData.Load<float>(v4105)), 0.0f, 0.0f, 0.0f);
            precise float v4107 = v4106.x;
            precise float v4108 = v4092 * v4095;
            precise float v4109 = v3983 * v2175;
            precise float v4110 = v3984 * v2176;
            precise float v4111 = mad(v4102, v4090, v4083);
            precise float v4112 = v4100 * v4095;
            precise float v4113 = v3982 * v2174;
            precise float v4114 = mad(v4103, v4090, v4084);
            precise float v4115 = v4101 * v4095;
            precise float v4116 = v2176 + v2173;
            precise float v4117 = v2175 + v2172;
            precise float v4118 = v2174 + v2171;
            precise float v4119 = mad(v4104, v2172, v4109);
            precise float v4120 = mad(v4091, v1444, v4089);
            precise float v4121 = mad(v4097, v1444, v4096);
            precise float v4122 = mad(v4111, v2173, v4110);
            precise float v4123 = mad(v4099, v1444, v4098);
            precise float v4124 = mad(v4114, v2171, v4113);
            precise float v4125 = v4116 + v2404;
            precise float v4126 = v4117 + v2403;
            precise float v4127 = min(v4108, 0.0f);
            precise float v4128 = max(v4108, 0.0f);
            precise float v4129 = min(v4128, v4107);
            precise float v4130 = max(v4127, v4129);
            precise float v4131 = min(v4112, 0.0f);
            precise float v4132 = max(v4112, 0.0f);
            precise float v4133 = min(v4132, v4107);
            precise float v4134 = max(v4131, v4133);
            precise float v4135 = min(v4115, 0.0f);
            precise float v4136 = max(v4115, 0.0f);
            precise float v4137 = min(v4136, v4107);
            precise float v4138 = max(v4135, v4137);
            precise float v4139 = mad(v4121, v2404, v4122);
            precise float v4140 = mad(v4120, v2403, v4119);
            precise float v4141 = v4130 * v1444;
            v4142 = v705 + v677;
            precise float v4143 = v4134 * v1444;
            precise float v4144 = mad(v4123, v2402, v4124);
            precise float v4145 = v4138 * v1444;
            precise float v4146 = v4118 + v2402;
            bool v4147 = v677 < v479;
            bool v4148 = v479 < v4142;
            precise float v4149 = mad(v4143, v4090, v4139);
            precise float v4150 = mad(v4141, v4090, v4140);
            precise float v4151 = mad(v4145, v4090, v4144);
            precise float v4152 = max(v4125, v4126);
            precise float v4153 = max(v4152, v4146);
            precise float v4154 = max(asfloat(0x358637bdu), v2399);
            precise float v4155 = max(asfloat(0x358637bdu), v2400);
            precise float v4156 = max(asfloat(0x358637bdu), v2401);
            bool v4157 = v4148 && v4147;
            if (v4157)
            {
                // block 4159
                precise float v4160 = v479 - v677;
                precise float v4161 = 1.0f / v4154;
                precise float v4162 = asfloat(0xbfb8aa3bu) * v4160;
                precise float v4163 = 1.0f / v4156;
                precise float v4164 = v4162 * v2399;
                precise float v4165 = v4162 * v2400;
                precise float v4166 = v4162 * v2401;
                precise float v4167 = 1.0f / v4155;
                precise float v4168 = exp2(v4164);
                precise float v4169 = exp2(v4165);
                precise float v4170 = exp2(v4166);
                precise float v4171 = 1.0f - v4168;
                precise float v4172 = 1.0f - v4169;
                precise float v4173 = v4171 * v4149;
                precise float v4174 = v4168 * v689;
                bool v4175 = v689 == 0.0f;
                precise float v4176 = v4175 ? 0.0f : v4174;
                precise float v4177 = 1.0f - v4170;
                precise float v4178 = v4172 * v4150;
                precise float v4179 = v4173 * v4161;
                precise float v4180 = v4177 * v4151;
                precise float v4181 = v4178 * v4167;
                precise float v4182 = v4170 * v691;
                bool v4183 = v691 == 0.0f;
                precise float v4184 = v4183 ? 0.0f : v4182;
                precise float v4185 = mad(v4179, v689, v674);
                precise float v4186 = v4180 * v4163;
                precise float v4187 = v4169 * v690;
                bool v4188 = v690 == 0.0f;
                precise float v4189 = v4188 ? 0.0f : v4187;
                precise float v4190 = mad(v4181, v690, v675);
                precise float v4191 = mad(v4186, v691, v676);
                v4193 = 1u;
                v4194 = v4191;
                v4195 = v4190;
                v4196 = v4185;
                v4197 = v4184;
                v4198 = v4176;
                v4199 = v4189;
            }
            else
            {
                // block 4158
                v4193 = v685;
                v4194 = v686;
                v4195 = v687;
                v4196 = v688;
                v4197 = v694;
                v4198 = v695;
                v4199 = v696;
            }
            // block 4192
            precise float v4200 = asfloat(0xbfb8aa3bu) * v705;
            precise float v4201 = 1.0f / v1319;
            bool v4202 = 0.0f < v1319;
            precise float v4203 = v677 - v684;
            precise float v4204 = v4200 * v2399;
            precise float v4205 = v4200 * v2400;
            precise float v4206 = v4200 * v2401;
            precise float v4207 = 1.0f / v4154;
            precise float v4208 = v1321 * v4201;
            bool v4209 = v1321 == 0.0f;
            precise float v4210 = v4209 ? 0.0f : v4208;
            precise float v4211 = v1318 * v4201;
            bool v4212 = v1318 == 0.0f;
            precise float v4213 = v4212 ? 0.0f : v4211;
            precise float v4214 = exp2(v4204);
            precise float v4215 = exp2(v4205);
            precise float v4216 = exp2(v4206);
            precise float v4217 = 1.0f - v4214;
            precise float v4218 = 1.0f / v4156;
            precise float v4219 = v4217 * v4149;
            precise float v4220 = 1.0f - v4215;
            precise float v4221 = v1320 * v4201;
            bool v4222 = v1320 == 0.0f;
            precise float v4223 = v4222 ? 0.0f : v4221;
            precise float v4224 = 1.0f - v4216;
            precise float v4225 = 1.0f / v4155;
            precise float v4226 = v4220 * v4150;
            precise float v4227 = v4219 * v4207;
            precise float v4228 = v4224 * v4151;
            precise float v4229 = 1.0f / v491;
            v4230 = mad(v4227, v689, v674);
            precise float v4231 = v4214 * v689;
            bool v4232 = v689 == 0.0f;
            v4233 = v4232 ? 0.0f : v4231;
            precise float v4234 = v4228 * v4218;
            precise float v4235 = v4226 * v4225;
            v4236 = mad(v4234, v691, v676);
            precise float v4237 = max(v4227, v4235);
            precise float v4238 = max(v4237, v4234);
            v4239 = mad(v4235, v690, v675);
            precise float v4240 = v4233 * v4233;
            precise float v4241 = v4215 * v690;
            bool v4242 = v690 == 0.0f;
            v4243 = v4242 ? 0.0f : v4241;
            precise float v4244 = v4142 * v4229;
            bool v4245 = v4142 == 0.0f;
            precise float v4246 = v4245 ? 0.0f : v4244;
            precise float v4247 = saturate(v4246);
            precise float v4248 = max(asfloat(0x2b8cbcccu), v4238);
            precise float v4249 = v4216 * v691;
            bool v4250 = v691 == 0.0f;
            v4251 = v4250 ? 0.0f : v4249;
            precise float v4252 = v4240 * v4240;
            v4253 = mad(v4248, v677, v681);
            v4254 = v4248 + v678;
            precise float v4255 = v4202 ? v4210 : 0.0f;
            v4256 = mad(v4255, v4248, v682);
            precise float v4257 = v4202 ? v4223 : 0.0f;
            v4258 = mad(v4257, v4248, v680);
            precise float v4259 = v4202 ? v4213 : 0.0f;
            v4260 = mad(v4259, v4248, v679);
            v4261 = mad(v4252, v4203, v684);
            v4262 = v4248 + v683;
            bool v4263 = 1.0f > v4247;
            if (v4263)
            {
                // block 4265
                precise float v4266 = v531 + -1.0f;
                precise float4 v4267 = cb128[154u];
                precise float v4268 = v4267.x;
                precise float v4269 = v4267.y;
                precise float v4270 = v4267.z;
                precise float v4271 = v4267.w;
                uint4 v4272 = asuint(cb128[155u]);
                uint v4273 = v4272.x;
                uint v4274 = v4272.y;
                uint v4275 = v4272.z;
                uint v4276 = v4272.w;
                precise float4 v4277 = cb128[156u];
                precise float v4278 = v4277.z;
                precise float4 v4279 = cb128[157u];
                precise float v4280 = v4279.x;
                precise float v4281 = mad(v4270, v4142, 1.0f);
                precise float v4282 = float(v4274);
                precise float v4283 = float(v4273);
                precise float v4284 = float(v4275);
                precise float v4285 = log2(v4281);
                precise float v4286 = -1.0f + v4282;
                precise float v4287 = v4282 * v129;
                precise float v4288 = -1.0f + v4283;
                precise float v4289 = v4283 * v132;
                precise float v4290 = -1.0f + v4284;
                precise float v4291 = floor(v4287);
                precise float v4292 = floor(v4289);
                precise float v4293 = v4271 * v4285;
                bool v4294 = v4271 == 0.0f;
                precise float v4295 = v4294 ? 0.0f : v4293;
                precise float v4296 = min(v4286, v4291);
                precise float v4297 = v530 + -1.0f;
                precise float v4298 = min(v4288, v4292);
                precise float v4299 = v4284 * v4295;
                precise float4 v4300 = srv15.SampleLevel(smp0, float3(v132, v129, v4295), 0.0f);
                precise float v4301 = v4300.x;
                uint v4302 = uint(int(v4296));
                precise float v4303 = mad(v4247, v4297, 1.0f);
                uint v4304 = uint(int(v4298));
                precise float v4305 = floor(v4299);
                precise float v4306 = asfloat(v697);
                precise float v4307 = 1.0f - v4306;
                precise float v4308 = saturate(v4307);
                precise float v4309 = mad(v4303, v529, asfloat(0xbdcccccdu));
                precise float v4310 = min(v4290, v4305);
                precise float v4311 = max(v4233, v4243);
                precise float v4312 = max(v4311, v4251);
                uint v4313 = uint(int(v4310));
                precise float v4314 = 1.0f - v4312;
                precise float4 v4315 = srv18.Load(int4(v4304, v4302, v4313, 0u));
                precise float v4316 = v4315.x;
                precise float v4317 = float(int(v4313));
                precise float v4318 = v4268 * v4142;
                precise float v4319 = v4278 * v4317;
                precise float v4320 = exp2(v4318);
                precise float v4321 = asfloat(v4276);
                precise float v4322 = v4321 * v4319;
                precise float v4323 = exp2(v4322);
                precise float v4324 = -1.0f + v4320;
                precise float v4325 = v4269 * v4324;
                precise float v4326 = saturate(v4325);
                precise float v4327 = -1.0f + v4323;
                precise float v4328 = mad(v4326, v4309, asfloat(0x3dcccccdu));
                precise float v4329 = -v4280;
                precise float v4330 = mad(v4327, v4329, v4142);
                precise float v4331 = max(0.0f, v4330);
                precise float v4332 = -v4308;
                precise float v4333 = mad(v4332, v4247, v4301);
                precise float v4334 = saturate(v4333);
                precise float v4335 = mad(asfloat(0x3dcccccdu), v4314, 1.0f);
                precise float v4336 = mad(v4266, v4334, 1.0f);
                precise float v4337 = v4306 - v4334;
                precise float v4338 = max(0.0f, v4337);
                uint v4339 = asuint(v4338);
                precise float v4340 = v4316 - v4331;
                precise float v4341 = v4336 * v4328;
                precise float v4342 = v4335 * v4340;
                precise float v4343 = min(v4341, v4342);
                v4345 = v4339;
                v4346 = v4343;
            }
            else
            {
                // block 4264
                v4345 = v697;
                v4346 = v705;
            }
            // block 4344
            if (v484)
            {
                // block 4348
                uint v4375 = sliceIndex;
                uint v4376 = volumeSlice(v4142, invRange, sliceScale, sliceBias);
                sliceIndex = v4376;
                bool v4377 = int(v4375) < int(v4376);
                if (v4377)
                {
                    // block 4379
                    v4381 = 0u;
                    v4382 = v4375;
                    [loop] while (true)
                    {
                        // block 4380
                        uav1[uint3(v85, v86, v4382)] = float4(v4230, v4239, v4236, 0.0f);
                        uav0[uint3(v85, v86, v4382)] = float4(v4233, v4243, v4251, 1.0f);
                        uint v4383 = 1u + v4382;
                        bool v4384 = v4383 == v4376;
                        if (v4384)
                        {
                            break;
                        }
                        else
                        {
                            // block 4385
                            uint v4386 = v4381 + 1u;
                            bool v4387 = v4386 < 4096u;
                            if (v4387)
                            {
                                v4381 = v4386;
                                v4382 = v4383;
                                continue;
                            }
                            else
                            {
                                return;
                            }
                        }
                    }
                    // block 4388
                }
                else
                {
                    // block 4378
                }
            }
            else
            {
                // block 4347
            }
            // block 4389
            v4390 = 1.0f + v699;
            bool v4391 = v490 >= v4233;
            bool v4392 = v490 >= v4243;
            bool v4393 = v490 >= v4251;
            bool v4394 = v4142 > v441;
            precise float v4395 = max(v673, v4153);
            bool v4397 = 0.0f < v1439;
            bool v4398 = 0.0f > v1439;
            bool v4399 = v4397 || v4398;
            bool v4400 = v4142 > v446;
            v4402 = v4400 ? v673 : v4395;
            bool v4403 = v4392 && v4391;
            bool v4404 = v4393 && v4403;
            bool v4405 = v4394 || v4404;
            bool v4406 = v4399 || v4405;
            if (v4406)
            {
                break;
            }
            else
            {
                // block 4408
                precise float v4409 = max(asfloat(0x3dcccccdu), v4346);
                uint v4410 = v671 + 1u;
                bool v4411 = v4410 < 4096u;
                if (v4411)
                {
                    v671 = v4410;
                    v673 = v4402;
                    v674 = v4230;
                    v675 = v4239;
                    v676 = v4236;
                    v677 = v4142;
                    v678 = v4254;
                    v679 = v4260;
                    v680 = v4258;
                    v681 = v4253;
                    v682 = v4256;
                    v683 = v4262;
                    v684 = v4261;
                    v685 = v4193;
                    v686 = v4194;
                    v687 = v4195;
                    v688 = v4196;
                    v689 = v4233;
                    v690 = v4243;
                    v691 = v4251;
                    v693 = v1439;
                    v694 = v4197;
                    v695 = v4198;
                    v696 = v4199;
                    v697 = v4345;
                    v698 = v4409;
                    v699 = v4390;
                    continue;
                }
                else
                {
                    return;
                }
            }
        }
        // block 4412
        v4414 = v4402;
        v4415 = v4230;
        v4416 = v4239;
        v4417 = v4236;
        v4418 = v4254;
        v4419 = v4260;
        v4420 = v4258;
        v4421 = v4253;
        v4422 = v4256;
        v4423 = v4262;
        v4424 = v4261;
        v4425 = v4193;
        v4426 = v4194;
        v4427 = v4195;
        v4428 = v4196;
        v4429 = v4233;
        v4430 = v4243;
        v4431 = v4251;
        v4432 = v1439;
        v4433 = v4197;
        v4434 = v4198;
        v4435 = v4199;
        v4436 = v4142;
        v4437 = v4390;
    }
    else
    {
        // block 494
        v4414 = 0.0f;
        v4415 = 0.0f;
        v4416 = 0.0f;
        v4417 = 0.0f;
        v4418 = 0.0f;
        v4419 = 0.0f;
        v4420 = 0.0f;
        v4421 = 0.0f;
        v4422 = 0.0f;
        v4423 = 0.0f;
        v4424 = v261;
        v4425 = 0u;
        v4426 = 0.0f;
        v4427 = 0.0f;
        v4428 = 0.0f;
        v4429 = 1.0f;
        v4430 = 1.0f;
        v4431 = 1.0f;
        v4432 = 0.0f;
        v4433 = 1.0f;
        v4434 = 1.0f;
        v4435 = 1.0f;
        v4436 = v261;
        v4437 = 0.0f;
    }
    // block 4413
    if (v484)
    {
        // block 4440
        uint v4462 = sliceIndex;
        bool v4463 = int(68u) > int(v4462);
        if (v4463)
        {
            // block 4465
            uint v4474 = volumeSlice(v441, invRange, sliceScale, sliceBias);
            v4476 = 0u;
            v4477 = v4462;
            [loop] while (true)
            {
                // block 4475
                bool v4478 = int(v4477) > int(v4474);
                uav1[uint3(v85, v86, v4477)] = float4(v4415, v4416, v4417, 0.0f);
                precise float v4479 = v4478 ? 0.0f : 1.0f;
                uav0[uint3(v85, v86, v4477)] = float4(v4429, v4430, v4431, v4479);
                uint v4480 = 1u + v4477;
                bool v4481 = 68u == v4480;
                if (v4481)
                {
                    break;
                }
                else
                {
                    // block 4482
                    uint v4483 = v4476 + 1u;
                    bool v4484 = v4483 < 4096u;
                    if (v4484)
                    {
                        v4476 = v4483;
                        v4477 = v4480;
                        continue;
                    }
                    else
                    {
                        return;
                    }
                }
            }
            // block 4486
        }
        else
        {
            // block 4464
        }
    }
    else
    {
        // block 4439
    }
    // block 4487
    precise float v4488 = 1.0f - v490;
    precise float v4489 = v4430 - v490;
    precise float v4490 = v4431 - v490;
    precise float v4491 = v4434 - v490;
    precise float v4492 = v4435 - v490;
    precise float v4493 = 1.0f / v4488;
    uint v4494 = asuint(v4493);
    uint v4495 = 56u + v27;
    precise float4 v4496 = float4(WaveReadLaneFirst(cameraData.Load<float>(v4495)), 0.0f, 0.0f, 0.0f);
    precise float v4497 = v4496.x;
    uint v4498 = v4494 & 2147483647u;
    bool v4499 = isinf(v4493);
    uint v4500 = v4499 ? v4498 : v4494;
    precise float v4501 = v4429 - v490;
    precise float v4502 = v4433 - v490;
    bool v4503 = 0.0f < v4432;
    precise float v4504 = asfloat(v4500);
    precise float v4505 = v4504 * v4492;
    bool v4506 = v4492 == 0.0f;
    precise float v4507 = v4506 ? 0.0f : v4505;
    precise float v4508 = v4504 * v4501;
    bool v4509 = v4501 == 0.0f;
    precise float v4510 = v4509 ? 0.0f : v4508;
    precise float v4511 = saturate(v4510);
    precise float v4512 = v4504 * v4490;
    bool v4513 = v4490 == 0.0f;
    precise float v4514 = v4513 ? 0.0f : v4512;
    precise float v4515 = saturate(v4514);
    precise float v4516 = v4504 * v4489;
    bool v4517 = v4489 == 0.0f;
    precise float v4518 = v4517 ? 0.0f : v4516;
    precise float v4519 = saturate(v4518);
    precise float v4520 = v4504 * v4491;
    bool v4521 = v4491 == 0.0f;
    precise float v4522 = v4521 ? 0.0f : v4520;
    precise float v4523 = v4504 * v4502;
    bool v4524 = v4502 == 0.0f;
    precise float v4525 = v4524 ? 0.0f : v4523;
    bool v4526 = v4497 < v4436;
    bool v4527 = v4526 && v4503;
    if (v4527)
    {
        // block 4529
        precise float v4530 = 0.0f - v274;
        precise float v4531 = 0.0f - v275;
        precise float v4534 = mad(v4436, v155, v4530);
        precise float v4535 = mad(v4436, v156, v4531);
        uint v4536 = 1772u + v40;
        precise float2 raw4537 = sceneData.Load<float2>(v4536);
        uint v4540 = 1760u + v40;
        precise float2 raw4541 = sceneData.Load<float2>(v4540);
        precise float4 v4537 = float4(WaveReadLaneFirst(raw4537), 0.0f, 0.0f);
        precise float v4538 = v4537.x;
        precise float v4539 = v4537.y;
        precise float4 v4541 = float4(WaveReadLaneFirst(raw4541), 0.0f, 0.0f);
        precise float v4542 = v4541.x;
        precise float v4543 = v4541.y;
        precise float v4544 = mad(v4542, v4534, v4538);
        precise float v4545 = mad(v4543, v4535, v4539);
        precise float4 v4546 = srv30.SampleLevel(smp0, float2(v4544, v4545), 0.0f);
        precise float v4547 = v4546.x;
        precise float v4548 = v4546.y;
        precise float v4549 = v4546.z;
        precise float4 v4550 = cb128[161u];
        precise float v4551 = v4550.x;
        precise float v4552 = v4550.y;
        uint v4554 = v25;
        uint v4555 = v4554 >> 2u;
        uint v4556 = v4555 & 12u;
        uint v4557 = 8u + v4556;
        precise float4 v4558 = float4(WaveReadLaneFirst(exposureData.Load<float>(v4557)), 0.0f, 0.0f, 0.0f);
        precise float v4559 = v4558.x;
        precise float v4560 = mad(v4436, v4551, v4552);
        precise float v4561 = saturate(v4560);
        precise float v4562 = max(asfloat(0x3d4ccccdu), v4561);
        precise float v4563 = v4559 * v4547;
        precise float v4564 = v4559 * v4548;
        precise float v4565 = v4559 * v4549;
        precise float v4566 = v4563 * v4511;
        precise float v4567 = v4564 * v4519;
        precise float v4568 = v4565 * v4515;
        precise float v4569 = max(v4563, v4564);
        precise float v4570 = max(v4569, v4565);
        precise float v4571 = mad(v4566, v4562, v4415);
        precise float v4572 = mad(v4567, v4562, v4416);
        precise float v4573 = mad(v4568, v4562, v4417);
        precise float v4574 = mad(v4570, v4436, v4421);
        precise float v4575 = v4570 + v4418;
        v4577 = 0.0f;
        v4578 = 0.0f;
        v4579 = v4571;
        v4580 = v4572;
        v4581 = v4573;
        v4582 = v4575;
        v4583 = v4574;
        v4584 = v4436;
        v4585 = 0.0f;
    }
    else
    {
        // block 4528
        v4577 = v4515;
        v4578 = v4519;
        v4579 = v4415;
        v4580 = v4416;
        v4581 = v4417;
        v4582 = v4418;
        v4583 = v4421;
        v4584 = v4424;
        v4585 = v4511;
    }
    // block 4576
    uint v4586 = v287.w;
    precise float v4587 = saturate(v4507);
    precise float v4588 = saturate(v4522);
    precise float v4589 = saturate(v4525);
    bool v4590 = 0u == v480;
    bool v4591 = 0u != v4425;
    precise float v4592 = asfloat(v4586);
    precise float v4593 = v4592 + v4592;
    bool v4594 = v4591 || v4590;
    precise float v4595 = v4594 ? v4588 : v4585;
    precise float v4596 = v4594 ? v4428 : v4579;
    precise float v4597 = v4594 ? v4587 : v4578;
    precise float v4598 = v4594 ? v4589 : v4577;
    precise float v4599 = min(v4584, v77);
    precise float v4600 = v4594 ? v4427 : v4580;
    precise float v4601 = v4594 ? v4426 : v4581;
    bool v4602 = v4584 > v261;
    precise float v4603 = v4602 ? v4599 : v77;
    bool v4604 = v4593 > v77;
    if (v4604)
    {
        // block 4606
        precise float4 v4607 = cb128[161u];
        precise float v4608 = v4607.x;
        precise float v4609 = v4607.y;
        precise float v4610 = mad(v77, v4608, v4609);
        precise float v4611 = saturate(v4610);
        precise float v4612 = max(asfloat(0x3d4ccccdu), v4611);
        precise float v4613 = v4612 * v4585;
        precise float v4614 = v4612 * v4578;
        precise float v4615 = v4612 * v4577;
        v4617 = v4615;
        v4618 = v4614;
        v4619 = v4613;
    }
    else
    {
        // block 4605
        v4617 = v4577;
        v4618 = v4578;
        v4619 = v4585;
    }
    // block 4616
    precise float v4620 = 0.0f - v274;
    precise float v4621 = 0.0f - v276;
    precise float v4622 = 0.0f - v275;
    uint v4629 = v4.y;
    precise float v4636 = 1.0f / v4582;
    bool v4637 = 0.0f < v4582;
    precise float v4638 = 1.0f / v4423;
    bool v4639 = 0.0f < v4423;
    precise float v4640 = max(1.0f, v4437);
    precise float v4641 = v4583 * v4636;
    bool v4642 = v4583 == 0.0f;
    precise float v4643 = v4642 ? 0.0f : v4641;
    precise float v4644 = v4422 * v4638;
    bool v4645 = v4422 == 0.0f;
    precise float v4646 = v4645 ? 0.0f : v4644;
    precise float v4647 = v4637 ? v4643 : v4583;
    bool v4648 = 0.0f > v4582;
    bool v4649 = v4637 || v4648;
    precise float v4650 = v4420 * v4638;
    bool v4651 = v4420 == 0.0f;
    precise float v4652 = v4651 ? 0.0f : v4650;
    precise float v4653 = v4419 * v4638;
    bool v4654 = v4419 == 0.0f;
    precise float v4655 = v4654 ? 0.0f : v4653;
    precise float v4656 = 0.5f - v132;
    precise float v4657 = v4649 ? v4647 : v4603;
    precise float4 v4658 = cb128[161u];
    precise float v4659 = v4658.x;
    precise float v4660 = v4658.y;
    precise float4 v4661 = cb131[26u];
    precise float v4662 = v4661.x;
    precise float v4663 = v4661.y;
    precise float v4664 = v4661.w;
    precise float4 v4665 = cb131[27u];
    precise float v4666 = v4665.x;
    precise float v4667 = v4665.y;
    precise float v4668 = v4665.w;
    precise float4 v4669 = cb131[28u];
    precise float v4670 = v4669.x;
    precise float v4671 = v4669.y;
    precise float v4672 = v4669.w;
    precise float4 v4673 = cb131[29u];
    precise float v4674 = v4673.x;
    precise float v4675 = v4673.y;
    precise float v4676 = v4673.w;
    precise float v4677 = mad(v4657, v155, v4620);
    precise float v4678 = mad(v4657, v156, v4622);
    precise float v4679 = mad(v4657, v157, v4621);
    uint v4681 = v25;
    uint v4682 = v4681 >> 2u;
    uint v4683 = v4682 & 12u;
    uint v4684 = 4u + v4683;
    precise float4 v4685 = float4(WaveReadLaneFirst(exposureData.Load<float>(v4684)), 0.0f, 0.0f, 0.0f);
    precise float v4686 = v4685.x;
    precise float v4687 = 0.5f - v129;
    precise float v4688 = v4639 ? v4646 : 0.0f;
    precise float v4689 = v4677 + v4688;
    precise float v4690 = v4639 ? v4652 : 0.0f;
    precise float v4691 = v4678 + v4690;
    precise float v4692 = 1.0f / v4640;
    precise float v4693 = v4639 ? v4655 : 0.0f;
    precise float v4694 = v4679 + v4693;
    precise float v4695 = v274 + v4689;
    precise float v4696 = v275 + v4691;
    precise float v4697 = v276 + v4694;
    precise float v4698 = mad(v479, v4659, v4660);
    precise float v4699 = saturate(v4698);
    precise float v4700 = v4582 * v4692;
    precise float v4701 = v4664 * v4695;
    precise float v4702 = v4662 * v4695;
    precise float v4703 = v4663 * v4695;
    precise float v4704 = max(asfloat(0x3d4ccccdu), v4699);
    precise float v4705 = mad(v4668, v4696, v4701);
    precise float v4706 = mad(v4666, v4696, v4702);
    precise float v4707 = mad(v4667, v4696, v4703);
    precise float v4708 = v4686 * v4579;
    precise float v4709 = v4704 * v4595;
    precise float v4710 = mad(v4672, v4697, v4705);
    precise float v4711 = mad(v4670, v4697, v4706);
    precise float v4712 = mad(v4671, v4697, v4707);
    precise float v4713 = v4704 * v4598;
    precise float v4714 = v4704 * v4597;
    precise float v4715 = v4676 + v4710;
    precise float v4716 = v4674 + v4711;
    precise float v4717 = v4675 + v4712;
    precise float v4718 = v4686 * v4580;
    precise float v4719 = v4686 * v4581;
    precise float v4720 = 1.0f / v4715;
    precise float v4721 = v4686 * v4596;
    precise float v4722 = v4686 * v4600;
    precise float v4723 = v4686 * v4601;
    uint v4724 = v4629 >> 5u;
    uint v4725 = v4724 << 2u;
    uint v4726 = v4725 + 64u;
    // Adjacent table 1 entries 16 and 17 supply the remaining two outputs.
    uint4 v4727 = uint4(tables.Load2(v4726), 0u, 0u);
    uint v4728 = v4727.x;
    uint v4729 = v4728 & 268435455u;
    uint v4730 = min(v4729, 999999u);
    RWTexture2D<float4> target4730 = ResourceDescriptorHeap[v4730];
    target4730[uint2(v71, v70)] = float4(v4708, v4718, v4719, 0.0f);
    precise float v4733 = asfloat(0x3f372474u) * v4718;
    uav6[uint2(v71, v70)] = float4(v4721, v4722, v4723, 0.0f);
    uav5[uint2(v71, v70)] = float4(v4619, v4618, v4617, 0.0f);
    precise float v4734 = v4716 * v4720;
    bool v4735 = v4716 == 0.0f;
    precise float v4736 = v4735 ? 0.0f : v4734;
    precise float v4737 = v4717 * v4720;
    bool v4738 = v4717 == 0.0f;
    precise float v4739 = v4738 ? 0.0f : v4737;
    uav4[uint2(v71, v70)] = float4(v4709, v4714, v4713, 0.0f);
    precise float v4740 = mad(asfloat(0x3e59999au), v4708, v4733);
    precise float v4741 = max(asfloat(0x358637bdu), v4414);
    precise float v4742 = mad(0.5f, v4736, v4656);
    precise float v4743 = mad(-0.5f, v4739, v4687);
    precise float v4744 = mad(asfloat(0x3d93a92au), v4719, v4740);
    precise float v4745 = max(v4619, v4618);
    precise float v4746 = max(v4745, v4617);
    uav7[uint2(v71, v70)] = float4(v4742, v4743, v4647, v4700);
    precise float4 v4747 = uav3[uint2(v71, v70)];
    precise float v4748 = v4747.y;
    precise float v4749 = v4747.z;
    precise float v4750 = v4747.w;
    uav3[uint2(v71, v70)] = float4(v4741, v4748, v4749, v4750);
    precise float4 v4751 = uav2[uint2(v71, v70)];
    precise float v4752 = v4751.x;
    precise float v4753 = v4751.y;
    precise float v4754 = v4751.z;
    precise float v4755 = v4751.w;
    precise float v4756 = mad(v4752, v4746, v4744);
    uav2[uint2(v71, v70)] = float4(v4756, v4753, v4754, v4755);
    uint v4757 = v4727.y;
    uint v4758 = v4757 & 268435455u;
    uint v4759 = min(v4758, 999999u);
    RWTexture2D<float4> target4759 = ResourceDescriptorHeap[v4759];
    target4759[uint2(v71, v70)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    return;
}
