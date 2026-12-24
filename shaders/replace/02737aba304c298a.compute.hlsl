
// 02737aba304c298a, compute: ComputeClosestDepth. Per thread eight rays from a record's position (or a point
// offset along its frame) along directions spread around its normal; the thread stores the largest t of the rays
// that hit a back face where more than 6 of the 8 did, else 0.
//
// The layer's translation of the console program without a table entry, its walk left in, turned into HLSL
// (dxil-spirv, then SPIRV-Cross) with its bindings restored as the
// translation makes them (README "Bindings": heap views through ResourceDescriptorHeap typed as the translation's
// handles, with this host's view heap clamps, null slot 999999; user data b0 space0, 12 dwords; [WaveSize(32)]
// [numthreads(32, 1, 1)]), with these changes. Every other name is a number of the decompile. Offsets below are of the
// console code's listing.
//
// - Site 1 (`// site 1`): the walk of the console's structure (32-bit form: the top level walked by the whole
//   wave, node test 0x450, the bottom level per lane, node test 0xb08; E 0x3f8, X 0xfc0), with the root load
//   before it (header +48, 0x374, and its test 0x39c, which skips the walk as a miss), is one host ray query
//   of structure view 0, t248 space1 (02737aba304c298a.compute.views: the table at root parameter 1, dword 0,
//   the console's s_load_dwordx4 s[16:19] at 0x98), with the ray the code holds at E: origin v24, v23, v22,
//   direction v37, v36, v35 (= v20, v21, v19, 0x3dc-0x3e4), t max v25 = min(1, the record's half at 0x368),
//   t min v26 (the record's +104 low half, 0x3c4; the walk's test t >= v26 at 0xda4).
//   Flags RAY_FLAG_CULL_NON_OPAQUE (0x80): the cull multiplier at 0xa78 is 0 (no face culled), and only a
//   triangle the instance flags (0xa6c) and the triangle's opaque bit (0xd44, 0xd54) make opaque is tested
//   (0xd7c); a commit does not end the walk (closest hit). Mask 0xd5 (instance +48 & 0xd5000000, 0x644).
//   The ray is traced where it is valid (no NaN among origin and direction, t min <= t max), as the
//   translator's substitution does; elsewhere a miss.
//   What the code after X reads of what the walk wrote, and what it became:
//   - v28, the committed triangle's pointer (0 at E): 1 on a hit, 0 on a miss. Read only as `== 0` (0xfc4).
//   - v25, the walk's t max that each commit shortens: CommittedRayT() on a hit, else its value at E.
//   - v18, the hit kind (0xfe front, 0xff back, from the denominator's sign xor the instance's
//     counter-clockwise bit, 0xdc0-0xde0): 0xfe where CommittedTriangleFrontFace() (whose front face holds
//     the instance's winding), else 0xff, on a hit; irrelevant on a miss. Only a committed back
//     face counts (0xfe0).
//   - v33, the walk's node-test count (0 at E): 0. The console stops the bottom level past 0xfffe (0xedc), and
//     the code after X counts a ray that committed nothing and whose count passed 0xfffe as it counts a
//     back-face hit (0xfc4: v28 == 0 and v33 > 0xfffe; its t max at E enters the max). A host query has no
//     iteration cap and gives the closest opaque hit of the whole structure, so no ray is counted for the cap;
//     a ray the console capped counts here only if its closest hit is a back face. The cap is the console walk's bound on node
//     tests of the console's tree (the constant 0xfffe), a property of that walk and not of the scene; the host
//     structure is another tree and its traversal is not counted.
//   The other registers the walk wrote are read after X only by the walk of the next ray; the query does not
//   read them.
// - The walk's group-shared stack (_46) and its lane-stack registers go with the walk; the program reads no title
//   memory by address: memory_pages (t254) and memory_faults (u253) are not declared (README "Ray tracing": they
//   stay bound), and no memory_copy_* read is left.
// - The stores are the translation's: one dword per thread to the view at slot 1 +0x20 (0x1000-0x1010).
//
// Not established: how often the console's cap of 0xfffe node tests is reached for this pass's rays (it would
// show as rays counted there and not here).

static bool _3734;
static uint _3772;
static int _3866;

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
// A 32-byte descriptor maps to one dword (at most 0x1ffffffc).
// Shift entries end at 0x7ffffc. Both offsets are aligned and below 0x7fffffc0.
uint tableOffset(uint address) { return (address >> 5u) << 2u; }
uint viewShift(uint entry) { return view_shifts.Load(min(entry, 2097151u) << 2u); }
cbuffer _40_42 : register(b0, space0)
{
    float4 _42_m0[3] : packoffset(c0);
};


// The host top level of structure view 0 (the table at root parameter 1, dword 0; site 1).
RaytracingAccelerationStructure scene0 : register(t248, space1);


Buffer<float4> heap_Buffer_float4(uint i) { Buffer<float4> r = ResourceDescriptorHeap[i]; return r; }
ByteAddressBuffer heap_ByteAddressBuffer(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
RWByteAddressBuffer heap_RWByteAddressBuffer(uint i) { RWByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }

static uint3 gl_WorkGroupID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
};


uint spvPackHalf2x16(float2 value)
{
    uint2 Packed = f32tof16(value);
    return Packed.x | (Packed.y << 16);
}

float2 spvUnpackHalf2x16(uint value)
{
    return f16tof32(uint2(value & 0xffff, value >> 16));
}

void comp_main()
{
    uint4 _59 = asuint(_42_m0[1u]);
    uint _73 = _59.x;
    uint _81 = tableOffset(_73 + 864u);
    uint _88 = asuint(asfloat(table_lists.Load<uint>((_81 >> 2u) * 4 + 0)));
    uint _89 = min(_88, 999999u);
    uint _101 = viewShift(_88);
    uint _103 = ((gl_WorkGroupID.x + _59.z) << 5u) + WaveGetLaneIndex();
    uint _108 = _103 * 512u;
    // A 512-byte aligned record plus at most 12 bytes of view shift and
    // 108 bytes of field offset cannot wrap or straddle the 0x7fffffc0 cap.
    // Above it, each original load starts at the cap, including scalar loads.
    bool capped = _108 >= 0x80000000u;
    uint record = _108 + _101;
    const uint cap = 2147483584u;
    float2 _125 = asfloat(heap_ByteAddressBuffer(_89).Load2(capped ? cap : record + 20u));
    uint _127 = asuint(_125.x);
    uint _129 = asuint(_125.y);
    uint _3475;
    uint _3476;
    if ((_129 & 0x80000000u) != 0u)
    {
        _3475 = 0u;
        _3476 = 0u;
    }
    else
    {
        float4 _176 = asfloat(heap_ByteAddressBuffer(_89).Load4(capped ? cap : record));
        float _177 = _176.x;
        float _179 = _176.y;
        float _181 = _176.z;
        uint4 frame = heap_ByteAddressBuffer(_89).Load4(capped ? cap : record + 32u);
        uint _199 = frame.x;
        float2 _215 = spvUnpackHalf2x16(_127 >> 16u);
        float _216 = _215.x;
        uint _223 = tableOffset(_73 + 1312u);
        float2 _224 = spvUnpackHalf2x16(_127);
        float _225 = _224.x;
        float2 _227 = spvUnpackHalf2x16(_129);
        float _228 = _227.x;
        float _230 = rsqrt(mad(_228, _228, mad(_225, _225, mad(_216, _216, 0.0f))));
        float _231 = mad(_230, _225, 0.0f);
        float _232 = mad(_230, _216, 0.0f);
        float _233 = mad(_230, _228, 0.0f);
        float2 _237 = spvUnpackHalf2x16((asuint(_176.w) >> 16u) & 65535u);
        float _238 = _237.x;
        float2 _241 = spvUnpackHalf2x16(_199 >> 16u);
        float _242 = _241.x;
        float2 _245 = spvUnpackHalf2x16(capped ? frame.x : frame.w);
        float _246 = _245.x;
        float2 _247 = spvUnpackHalf2x16(_199);
        float _248 = _247.x;
        float2 _250 = spvUnpackHalf2x16(frame.y);
        float _251 = _250.x;
        float _253 = rsqrt(mad(_251, _251, mad(_248, _248, mad(_242, _242, 0.0f))));
        float _254 = mad(_253, _248, 0.0f);
        float _255 = mad(_253, _251, 0.0f);
        float _256 = mad(_253, _242, 0.0f);
        float _257 = _254 * _232;
        bool _258 = _254 == 0.0f;
        bool _259 = _232 == 0.0f;
        float _262 = _255 * _231;
        bool _263 = _255 == 0.0f;
        bool _264 = _231 == 0.0f;
        float _267 = _256 * _233;
        bool _268 = _256 == 0.0f;
        bool _269 = _233 == 0.0f;
        float _272 = (-0.0f) - ((_258 || _259) ? 0.0f : _257);
        float _274 = mad(_256, _231, _272);
        float _275 = (-0.0f) - ((_263 || _264) ? 0.0f : _262);
        float _276 = mad(_254, _233, _275);
        float _277 = (-0.0f) - ((_268 || _269) ? 0.0f : _267);
        float _278 = mad(_255, _232, _277);
        // The record and the sample table descriptor are immutable across all eight rays.
        uint2 _323 = heap_ByteAddressBuffer(_89).Load2(capped ? cap : record + 104u);
        float _687 = spvUnpackHalf2x16(_323.x).x;
        // Clamp the ray start to +0 but keep NaN for the ordered interval test.
        float site1_tmin = (_687 > 0.0f || isnan(_687)) ? _687 : 0.0f;
        float site1_tmax = min(1.0f, _238);
        uint _344 = 3221225472u & (capped ? _127 : _129);
        bool _399 = 1073741824u == _344;
        uint sampleBase = (_323.y & (1u << 22u)) ? 1669u : 0u;
        Buffer<float4> samples = heap_Buffer_float4(min(table_lists.Load(_223), 999999u));
        float frameScale = spvUnpackHalf2x16(capped ? frame.x : frame.z).x;
        uint _283 = 0u;
        uint _285 = 0u;
        for (uint _281 = 0u; _281 < 8u; ++_281)
        {
            uint _364 = asuint(samples.Load(sampleBase | (_281 << 14u)).x);
            float _372 = 0.5f + float((_364 >> 8u) & 255u);
            float _374 = 0.5f + float(_364 & 255u);
            // Odd multiples of 1/512 in (0,1): trunc is zero and wrapping cannot
            // land at 0, +/-1/4 or +/-1/2. No cardinal-angle overrides apply.
            float _382 = 0.00390625f * _372;
            float _386 = _382 - round(_382);
            float _387 = _386 * 6.283185482025146484375f;
            float _393 = cos(_387);
            float _397 = sin(_387);
            float3 site1_origin, site1_direction;
            if (_399)
            {
                float _426 = 0.00390625f * _374;
                float _435 = 0.5f + float((_364 >> 16u) & 255u);
                float _438 = mad(frameScale, _426, mad(-0.00390625f, _374, 1.0f));
                float _442 = (-0.0f) - _438;
                float _444 = _438 * _231;
                bool _445 = _438 == 0.0f;
                float _448 = _438 * _233;
                float _451 = 0.5f + float((_364 >> 24u) & 255u);
                float _453 = sqrt(mad(_442, _438, 1.0f));
                float _454 = _393 * _453;
                bool _456 = _453 == 0.0f;
                float _458 = ((_393 == 0.0f) || _456) ? 0.0f : _454;
                float _459 = _438 * _232;
                float _462 = _397 * _453;
                float _465 = ((_397 == 0.0f) || _456) ? 0.0f : _462;
                float _466 = mad(0.0078125f, _435, -1.0f);
                float _470 = mad(0.0078125f, _451, -1.0f);
                bool _483 = abs(_466) > abs(_470);
                // Both coordinates are odd multiples of 1/256. Divide by the
                // dominant one only, preserving the original reciprocal then multiply.
                float radius = _483 ? _466 : _470;
                float ratio = (_483 ? _470 : _466) * (1.0f / radius);
                float angle = select(_483, 0.785398185253143310546875f * ratio,
                                     mad(ratio, -0.785398185253143310546875f, 1.57079637050628662109375f));
                // The angle is in [-pi/4, 3*pi/4], so trunc and round in turns are zero.
                float turns = mad(angle, 0.15915493667125701904296875f, 0.0f);
                float radians = turns * 6.283185482025146484375f;
                float _546 = cos(radians) * radius;
                float _550 = sin(radians) * radius;
                float _551 = _546 * _254;
                float _555 = _546 * _256;
                float _558 = _546 * _255;
                site1_direction.z = mad(_465, _255, mad(_458, _274, (_445 || _269) ? 0.0f : _448));
                site1_direction.x = mad(_465, _254, mad(_458, _278, (_445 || _264) ? 0.0f : _444));
                site1_direction.y = mad(_465, _256, mad(_458, _276, (_445 || _259) ? 0.0f : _459));
                site1_origin.z = mad(mad(_550, _274, _263 ? 0.0f : _558), _246, _181);
                site1_origin.y = mad(mad(_550, _276, _268 ? 0.0f : _555), _246, _179);
                site1_origin.x = mad(mad(_550, _278, _258 ? 0.0f : _551), _246, _177);
            }
            else
            {
                site1_origin = float3(_177, _179, _181);
                float z = mad(-0.0078125f, _374, 1.0f);
                // z is an odd multiple of 1/256 strictly between -1 and 1.
                // 1 - z*z is exactly representable and strictly positive.
                float radial = sqrt(mad(-z, z, 1.0f));
                site1_direction = float3(_393 == 0.0f ? 0.0f : _393 * radial,
                                         _397 == 0.0f ? 0.0f : _397 * radial, z);
            }
            // site 1 (console E 0x3f8, X 0xfc0): structure view 0, flags RAY_FLAG_CULL_NON_OPAQUE, mask 0xd5.
            bool site1_hit = false;
            float site1_t = 0.0f;
            bool site1_front = false;
            if ((site1_tmin <= site1_tmax) && !any(isnan(site1_origin)) && !any(isnan(site1_direction)))
            {
                RayDesc site1_ray = {site1_origin, site1_tmin, site1_direction, site1_tmax};
                RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> site1_q;
                site1_q.TraceRayInline(scene0, 128u, 213u, site1_ray);
                while (site1_q.Proceed())
                {
                }
                site1_hit = site1_q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
                site1_t = site1_q.CommittedRayT();
                [branch]
                if (site1_hit)
                {
                    site1_front = site1_q.CommittedTriangleFrontFace();
                }
            }
            if (site1_hit && !site1_front)
            {
                uint _3453 = asuint(site1_t);
                _283 = asuint((((_3453 | _283) & 2147483647u) == 0u) ? asfloat(_3453 & _283) : max(asfloat(_3453), asfloat(_283)));
                ++_285;
            }
            // Two non-counting rays make seven back faces impossible. Remaining
            // queries have no side effects and the final store must write zero.
            if (_281 > _285)
                break;
        }
        _3475 = _283;
        _3476 = _285;
    }
    uint _3482 = (_103 * 8u) + 4u;
    uint _3487 = table_lists.Load(tableOffset(_59.y + 32u));
    uint _3495 = viewShift(_3487);
    uint _3496 = _3482 + _3495;
    uint _3499 = min(_3487, 999999u);
    heap_RWByteAddressBuffer(_3499).Store<uint>((min(((_3496 < _3495) ? _3482 : _3496), 2147483584u) >> 2u) * 4 + 0, (_3476 > 6u) ? _3475 : 0u);
}

[WaveSize(32)]
[numthreads(32, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    comp_main();
}
