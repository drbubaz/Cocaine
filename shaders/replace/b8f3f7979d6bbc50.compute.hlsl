// b8f3f7979d6bbc50, compute: CS_WriteRasterClassificationResults_71bbdf9d_Wrapped. Sorts the screen's 16 x 16
// tiles into the lists of their classes: one thread a tile, 1024 a group (16 console waves of 64).
//
// The tile: gid = (s6 << 10) + v0 (0x24; s6 the group, plus the first group of this part, Other(260)); its
// x = gid % s10 and y = gid / s10 (0x50-0xc4, the console's division by the reciprocal; s8, s9, s10 = dwords
// 0-2 of table 1 +0x60's constants, 0x2c-0x44). A thread with 16 x < f17 and 16 y < f18 (floats at bytes 68,
// 72 of table 1 +0x0, 0xa4, 0xdc-0xf4) and gid < s9 (0x10c) reads its word, element 2 s9 + gid of table 0
// +0x780's typed buffer (0x114, 0x124), and is live: the others leave EXEC for good (0x12c, 0x130), and a
// console wave with no live lane ends (0x134).
//
// Its classes (0x138-0x280), none unless bit 0 of the word is set: with A = !bit9 && (bit4 || bit 8 of s8),
//   bit1 == 0: bit11 ? (bit10 ? 15 : A ? 12 : 10) : (bit10 ? 6 : A ? 3 : 1)
//   bit1 == 1: bit11 ? (A ? (bit10 ? 14 : 11) : (bit10 ? 13 : 9)) : (A ? (bit10 ? 5 : 2) : (bit10 ? 4 : 0))
// and a second one, 18 + bit6 + (bit13 ? 2 : 0), when bit2 or bit13 is set; a mask of 25 bits (classes 0-24).
//
// The lists (0x28c-0x110c): thread 0, if live, clears group-shared dwords 0-799 (0x28c-0xf2c); a barrier
// (0xf34); per class c the console wave's count of its live lanes in c goes to dword c * 32 + w (w = v0 >> 6;
// the first live lane writes it, 0xf80-0xf9c) and each lane keeps the count of those below it (mbcnt, 0xf6c,
// 0xf7c); a barrier (0xfbc); thread 0, if live, makes the counts of each class exclusive sums over the 16
// waves (0xfe8-0x1024) and puts the group's first element of class c, the dword at element s6, byte 4 c of
// table 1 +0x40, into dword 800 + c (0x1028-0x1048); a barrier (0x105c); then each live thread, per class c
// of its mask, stores (y << 8) | x | (word << 16) in the four components of table 0 +0x780's typed buffer at
// element (dword c of table 1 +0x20) + dword 800 + c + dword c * 32 + w + its count below (0x1060-0x110c).
// The program writes memory there alone.
//
// The interface is the translation's: user data b0 space0, 8 dwords (4: table 0, root parameter 0; 5: table 1,
// root parameter 1; 6: Other(260)); t252, t253 space1; views from the heap typed as the translation's handles
// (table 0 +0x780 RWBuffer<float4>, read .x and written whole; table 1 +0x0 a raw SRV; +0x20 and +0x40 raw
// UAVs, read only, their strides 8 and 100 the translation's, from the container's resource entries; +0x60 a
// constant view read as raw bytes, README "Descriptors"). [numthreads(1024, 1, 1)] and
// [WaveSize(32)] as the translation: the code takes host waves of 32.
//
// Written from the console program's listing (its disassembly; addresses
// are the console program's), with the translation
// as its reference.
//
// The threads are numbered as the translation numbers them: after the initial barrier a counter assigns
// consecutive blocks of 32 threads to host waves in arrival order. A scan over 32 host waves gives the
// same number of earlier lanes per class as summing the preceding console waves and, for an upper half,
// adding its lower half. The lane rank within the host wave completes the prefix.

// What the translation had and this file does not:
// - its meetings around individual clears and sums. The parallel clear shares the wave counter's initial
//   barrier. One barrier separates the sparse counts from their scans, another the scans from the stores.
// - its whole-group tests (WaveActiveAnyTrue and the exchange of the host waves' flags) for the console's
//   skips: each lane's own branch. 0xfc (the load) and 0x1090 (a class's store): no operation across lanes
//   between the branch and its target. 0x28c and 0xfc4: thread 0 alone runs the code they skip. 0x134 (a
//   console wave with no live lane ends; in the translation both its host waves return): here its threads go
//   on to the barriers but are not live, and every operation of the code after 0x134 that crosses lanes takes
//   a zero mask for dead lanes. They contribute to no class.
// - the first-lane read of the reciprocal (0x68): the lane's own value, made from s10 alone (0x44-0x64). The
//   sums (0x1014) use the scan above.
// - the loop guards: the count loop removes one set bit each pass, and each tile stores at most twice.
// - each slot read from its list at every use: read once, where the console loads the descriptor (table 1
//   +0x60 0x2c, table 0 +0x780 0x38, table 1 +0x0 0x80, table 1 +0x40 0xfc8, table 1 +0x20 0x1060), and the
//   shifts with them; table 0 +0x780 is one handle for the load (0x124) and the stores (0x10f4), as the
//   console's one descriptor s[12:15].
// - thread 0's clears and sums: each occupied slot has one clearing thread, the first 22 waves each scan
//   one class, and threads 0..21 load the group's first elements.
// - thread 0's liveness test in front of the clears and the sums (the console skips both when thread 0's own
//   tile is not live): they run for every group, as larp-more-better v0.6.3's native fix (GPL-3.0-or-later,
//   by_hash CODE, "thread 0 chosen from every lane") makes them. Under a padded tile-row pitch thread 0 can
//   lie in the right-margin padding while later threads wrap onto live rows; the console's counts of the live
//   waves then stay raw, the dead waves' dwords and dwords 800-824 hold whatever group-shared memory held,
//   and the group's tiles land at wrong list slots (16 x 16 blocks of lost or doubled shadow). The count kernel
//   (eae3498e6553afa8) stores its counts for every group with a live tile to match.
// - the barriers' order of all memory (AllMemoryBarrierWithGroupSync): each orders group-shared memory alone.
//   The class word feeds the counts before the scan and every buffer write follows the last barrier.
// - bounds: the read of a table's list, none; the shift's index into t253, min 2097151
//   alone; table 1 +0x0's offsets, none: the console's are the literal 0x44 and 0x48 (0xa4); table 1 +0x20's,
//   none: 8 c with c up to 24 (0x1108) and the shift at most 12.
// Bounds kept: a slot from a list, min 999999; the constant view's offset, min 2147483584; table 1 +0x40's
// offset, 100 s6 + 4 c (s6 not bounded in the listing), the equivalent pre-add clamp; the typed buffer's
// elements, 2 s9 + gid and the sum at 0x10ec (s9 and the dwords of table 1 +0x20 and +0x40 not bounded in the
// listing), min 134217727.
// - the legacy multiply's test for a zero operand in the division (0x5c): the plain product. Its operands are
//   the literal 0x4f7ffffe and 1 / float(s10), which is never zero (float(s10) is finite), so the test never
//   gave its +0.
//
// Kept from the translation, as it has them: its numbering of the threads (above); the division as the console
// makes it (0x50-0xc4); `precise` on the float operations.
//
// Not established:
// - The numbering of the threads: the conversion rules let it go for a group of one console wave; this group is 16, and
//   whether the host's lanes of a wave are always 32 consecutive threads of the group is not shown here.
// - Thread 0: the console clears and sums only when thread 0 is live; here always (above). Thread 0 can be
//   not live while another is only through the x test (x of s6 << 10 past f17 while a later thread's row
//   wraps to x = 0), which depends on s10 and f17, not read.
// - The console's v_rcp_iflag_f32 (0x58) is an approximation; here, as in the translation, a division. The
//   corrections (0x98-0xc4) make the quotient exact for s10 != 0; for s10 == 0 the result is the host's
//   conversion of +inf.
// - The typed buffer is read and written as the translation types it, RWBuffer<float4>, the word as the bits
//   of x: that the bits reach the texel unchanged rests on the format of the host's view.
// - The strides of table 1 +0x40 and +0x20 (100, 8) are the translation's, not read in the listing (they are
//   the console descriptors').
// - The bounds kept above, for want of a bound in the listing.

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };   // ud[1].x table 0 (dword 4), .y table 1 (dword 5), .z Other(260)

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint NULL_SLOT = 999999u;
static const uint HEAP_VIEW_SLOT = 606783u;
static const uint MAX_BYTE = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;

// Pad each class row so different classes at the same wave index use distinct LDS banks.
static const uint CLASS_LIMIT = 22u; // The largest secondary class is 21.
groupshared uint counts[CLASS_LIMIT * 33];
groupshared uint group_first[CLASS_LIMIT];
groupshared uint wave_counter;

// The heap slot of the list entry for byte b of a table (its user-data dword's value).
uint list_word(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }
// The bytes the raw view at slot e begins before the title's view.
uint view_shift(uint e) { return view_shifts.Load(min(e, 2097151u) << 2u); }

// n / d and n % d as the console divides (0x50-0xc4): the reciprocal of d scaled (0x50-0x64), one step
// (0x6c-0x74), the quotient (0x78) and two corrections (0x98-0xc4).
void divide(uint n, uint d, out uint q, out uint r)
{
    float rd = 1.0f / float(d);
    float rds = 4294966784.0f * rd;
    uint e = uint(rds);
    q = uint((uint64_t(n) * uint64_t(e + uint((uint64_t(e) * uint64_t((0u - d) * e)) >> 32ull))) >> 32ull);
    r = n - q * d;
    if (d <= r) { r -= d; q += 1u; }
    if (d <= r) { r -= d; q += 1u; }
}

[numthreads(1024, 1, 1)]
[WaveSize(32)]
void main(uint3 group_id : SV_GroupID, uint index : SV_GroupIndex)
{
    uint4 u = ud[1u];
    uint table0 = u.x;
    uint table1 = u.y;
    uint group = group_id.x + u.z;              // s6

    // The translation's numbering of the console's threads: host wave by host wave, in the order they come.
    if (index < CLASS_LIMIT * 33u) counts[index] = 0u;
    if (index == 0u) wave_counter = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint lane = WaveGetLaneIndex();
    uint first = 0u;
    if (lane == 0u)
        InterlockedAdd(wave_counter, 32u, first);
    uint t = WaveReadLaneFirst(first) + lane;   // 32 reservations of 32 lanes, v0 in 0..1023
    uint host_wave = t >> 5u;                   // 0..31

    uint gid = (group << 10u) + t;              // 0x24

    // 0x2c-0x44: table 1 +0x60, constants: s8 = .x, s9 = .y (the count), s10 = .z (tiles in a row).
    uint ce = list_word(table1, 96u);
    bool ce_heap = (ce >> 31u) != 0u;
    ByteAddressBuffer cv = ResourceDescriptorHeap[min(ce_heap ? HEAP_VIEW_SLOT : ce, NULL_SLOT)];
    uint4 k = cv.Load4(min(ce_heap ? (ce << 4u) : 0u, MAX_BYTE));
    uint count = k.y;
    uint width = k.z;
    // 0x38: table 0 +0x780, the typed buffer read at 0x124 and written at 0x10f4.
    RWBuffer<float4> words = ResourceDescriptorHeap[min(list_word(table0, 1920u), NULL_SLOT)];

    uint x, y;
    divide(gid, width, y, x);                   // v1 = x, v2 = y

    // 0x80, 0xa4, 0xdc-0xf8: table 1 +0x0, the floats at bytes 68 and 72.
    uint se = list_word(table1, 0u);
    uint ss = view_shift(se);
    ByteAddressBuffer sv = ResourceDescriptorHeap[min(se, NULL_SLOT)];
    float2 edge = asfloat(sv.Load2(68u + ss));
    bool in_x = edge.x > float(x << 4u);
    bool in_y = edge.y > float(y << 4u);

    // 0xfc-0x130: a thread inside both and below the count reads its word, element 2 s9 + gid of table 0
    // +0x780's typed buffer; it alone is live after 0x130 (the others are never in EXEC again).
    uint word = 0u;
    if (in_x && in_y && gid < count)
    {
        word = asuint(words[min((count << 1u) + gid, MAX_ELEMENT)].x);
    }

    // 0x138-0x280: its classes, at most two, as a mask.
    uint mask = 0u;
    if ((word & 1u) != 0u)
    {
        // Same one-hot selection as the count pass: bit 11 shifts either bank by nine.
        bool b10 = (word & 1024u) != 0u;
        bool b11 = (word & 2048u) != 0u;
        bool a = ((word | ((k.x >> 4u) & 16u)) & 528u) == 16u;
        uint clear = b10 ? 64u : (a ? 8u : 2u);
        uint set = b10 ? (a ? 32u : 16u) : (a ? 4u : 1u);
        mask = ((word & 2u) == 0u ? clear : set) << (b11 ? 9u : 0u);
        if ((word & 0x2004u) != 0u)             // 0x190, 0x1b0, 0x240
        {
            // Bit 6 selects the lane within the pair, bit 13 selects the pair.
            uint secondary = (word & 64u) != 0u ? 2u : 1u;
            mask |= secondary << ((word & 8192u) != 0u ? 20u : 18u);
        }
    }

    uint value = (y << 8u) | x | (word << 16u);

    // Only the primary (0..15) and optional secondary (18..21) ranks survive the scan.
    uint2 below = 0u;
    uint lower_lanes = (1u << lane) - 1u;
    uint active = WaveActiveBitOr(mask);
    while (active != 0u)
    {
        uint bit = active & (0u - active);
        active ^= bit;
        uint c = firstbitlow(bit);
        uint match = mask & bit;
        bool member = match != 0u;
        uint lanes = WaveActiveBallot(member).x;
        uint rank = countbits(lanes & lower_lanes);
        below.x = select((match & 0xffffu) != 0u, rank, below.x);
        below.y = select(match >= 0x10000u, rank, below.y);
        if (lane == 0u)
            counts[c * 33u + host_wave] = countbits(lanes);
    }
    GroupMemoryBarrierWithGroupSync();

    // One full wave per class. Each lane reads and replaces only its own count.
    if (host_wave < CLASS_LIMIT)
    {
        uint at = host_wave * 33u + lane;
        counts[at] = WavePrefixSum(counts[at]);
    }
    if (t < CLASS_LIMIT)
    {
        uint c = t;
        uint be = list_word(table1, 64u);
        uint bs = view_shift(be);
        RWByteAddressBuffer bv = ResourceDescriptorHeap[min(be, NULL_SLOT)];
        uint off = group * 100u + (c << 2u);
        // bs <= 12, so an overflowing sum would clamp even after falling back to off.
        group_first[c] = bv.Load(min(off, MAX_BYTE - bs) + bs);
    }
    GroupMemoryBarrierWithGroupSync();          // 0x105c

    // 0x1060-0x110c: per class of the thread, its element: the class's first, dword 2 c of table 1 +0x20
    // (stride 8; descriptor 0x1060, load 0x10b8), plus the group's, the wave's and the lane's; there the word
    // (y << 8) | x | (word << 16), in the four components of table 0 +0x780's typed buffer.
    if (mask != 0u)
    {
        uint fe = list_word(table1, 32u);
        uint fs = view_shift(fe);
        RWByteAddressBuffer fv = ResourceDescriptorHeap[min(fe, NULL_SLOT)];
        [unroll]
        for (uint i = 0u; i < 2u; ++i)
        {
            if (mask != 0u)
            {
                uint c = firstbitlow(mask);
                mask &= mask - 1u;
                uint first_c = fv.Load((c << 3u) + fs);
                uint at = first_c + group_first[c] + counts[c * 33u + host_wave] + below[i];
                words[min(at, MAX_ELEMENT)] = asfloat(uint4(value, value, value, value));
            }
        }
    }
}
