//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. For the passes selected by
//! `draw::State::execute_indirect`, a compute shader copies and bounds active
//! records on the GPU just before execution, leaving the title's argument
//! and count buffers untouched. The caller owns shadow resolution, command
//! signatures and the subsequent title pipeline and descriptor heap bind.
//!
//! Each clamp of a recording writes a place of the list's scratch buffer
//! of its own (`HostList::indirect_slot`), which stays in the common state
//! as the host copies do: what orders the record's write before the
//! clamp's read is the title's barrier to execute-indirect, widened to the
//! clamp's compute read (`crate::barriers` `Read::widen`), and the clamp's
//! write before the fetch one buffer barrier after it
//! (`crate::barriers::clamp_after`). The budget's words are touched
//! by atomics only (in the source below), between clamps unordered. The
//! executions that read the scratch record no barrier of their own.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either.
//!
//! A draw record of 2^23 or more vertices or indices an instance, and a
//! mesh record over 65,535 groups, is a slot the title has not filled (it
//! leaves all ones there): such a record runs empty and charges nothing.
//!
//! shortcut: the bounds (below 2^23 vertices an instance, 2^26 vertex
//! instances, 65,535 groups per dimension and 2^20 per dispatch,
//! one-dimensional mesh dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

// Build once when compiling the clamp. The shader writes exactly the records
// draw.rs executes, with the same group bases and scratch stride.
fn clamp_source(parts: u32) -> String {
    clamp_source_with(parts, headroom())
}

fn clamp_source_with(parts: u32, headroom: u32) -> String {
    format!(
        "static const uint SPLIT = {parts}u;\n\
         static const uint BUDGET = {}u;\n\
         static const uint RECORD_WORK = {}u;\n\
         static const uint FINAL_GATHER = {FINAL_GATHER}u;\n\
         static const uint PART = {PART}u;\n\
         static const uint PART_WORDS = {}u;\n{SOURCE}",
        BUDGET << headroom,
        RECORD_WORK << headroom,
        PART_BYTES / 4
    )
}

// Written for both compilers `D3DCompile` may be: Microsoft's and, under
// Wine, vkd3d-shader's, which lacks `ByteAddressBuffer`/`RWByteAddressBuffer`
// methods, `[allow_uav_condition]`, and embedded `[RootSignature(...)]`.
// Root SRVs/UAVs take structured word buffers identically.
const SOURCE: &str = r#"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 2: one dispatch,
    // written as SPLIT records of at most 65,535 groups in x each. Bit 3:
    // the check below. Bit 4: zero-GS TOPO(19) DRAW expansion (3 -> 6
    // vertices/rect). Bit 5: zero-GS TOPO(19) DRAW_INDEXED -> packed
    // 16-byte DRAW expansion. Bit 6: FinalGather diagnostics. Bit 7, with
    // bit 2: a host group runs two of the title's, so the records hold half
    // as many (the budget and the diagnostics still count the title's).
    uint has_count;
    // (In the check: the program's tag.)
    uint count_offset;
};
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> count_buf : register(t1);
RWStructuredBuffer<uint> dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWStructuredBuffer<uint> budget : register(u1);
// The vertices or indices an instance from which a draw record runs empty.
static const uint MOST_DRAW = 1u << 23;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
// Each group charges the budget once: the costs of its records go here,
// one thread charges their sum, saturating as each record would in lane
// order, and every thread then reads whether its own record fitted. A
// compare and swap per record, 64 threads racing for one word, cost a
// round for each record, and in memory the CPU maps (where the
// budget was) every atomic crosses the bus on a card of its own.
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint group_all_fit;
groupshared uint largest_asked;
groupshared uint all_asked;
groupshared uint changed_count;
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint eff_count = records;
    // Bit 3: the check of one dispatch record executed as made (one group,
    // diagnostics): budget word 7 counts a record that asks more than
    // 65,535 groups in a dimension, word 8 takes the largest x, word 9 the
    // tag of a program whose record did. No record is active then: nothing
    // else is charged or written.
    if ((has_count & 8u) != 0) {
        if (id.x == 0) {
            uint at = args_offset / 4u;
            uint3 given = uint3(src_args[at], src_args[at + 1u], src_args[at + 2u]);
            uint was;
            if (max(given.x, max(given.y, given.z)) > PART) {
                InterlockedAdd(budget[7], 1u, was);
                InterlockedMax(budget[9], count_offset, was);
            }
            InterlockedMax(budget[8], given.x, was);
        }
        // Dispatch-uniform check mode has no group charge or outputs.
        return;
    }
    // Bits 4 and 5 (uniform across the dispatch): zero-GS TOPO(19)
    // rectangle-list indirect argument expansion (3 vertices/rect -> 6
    // triangle-list vertices/rect). No budget atomics or group sync.
    if ((has_count & 48u) != 0) {
        if ((has_count & 1u) != 0) {
            eff_count = min(eff_count, count_buf[count_offset / 4u]);
        }
        if (id.x < eff_count) {
            uint stride_words = stride / 4u;
            uint src_at = (args_offset / 4u) + id.x * stride_words;
            uint vcount = (src_args[src_at] / 3u) * 6u;
            uint icount = src_args[src_at + 1u];
            uint svert = (src_args[src_at + 2u] / 3u) * 6u;
            if ((has_count & 32u) != 0) {
                uint dst_at = id.x * 4u;
                dst_args[dst_at] = vcount;
                dst_args[dst_at + 1u] = icount;
                dst_args[dst_at + 2u] = svert;
                dst_args[dst_at + 3u] = src_args[src_at + 4u];
            } else {
                uint dst_at = id.x * stride_words;
                dst_args[dst_at] = vcount;
                dst_args[dst_at + 1u] = icount;
                dst_args[dst_at + 2u] = svert;
                dst_args[dst_at + 3u] = src_args[src_at + 3u];
                for (uint off = 4u; off < stride_words; off += 1u) {
                    dst_args[dst_at + off] = src_args[src_at + off];
                }
            }
        }
        return;
    }
    bool split = (has_count & 4u) != 0;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf[count_offset / 4u]);
    }
    // Threads past the records take part in the group's charge (cost 0)
    // and store nothing.
    bool active = id.x < eff_count;
    uint stride_words = stride / 4u;
    uint src_at = (args_offset / 4u) + id.x * stride_words;
    uint dst_at = id.x * stride_words;
    uint rkind = kind;
    uint cost = 0;
    uint asked = 0;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    uint3 orig = uint3(0, 0, 0);
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
        changed_count = 0;
        group_all_fit = 0;
    }
    if (active && rkind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 want = uint2(src_args[src_at], src_args[src_at + 1u]);
        orig = uint3(want.x, want.y, 0u);
        // A record of MOST_DRAW vertices or indices an instance, or more, is
        // no draw of the title's (a slot it has not filled): it runs empty
        // and charges nothing (a window checker found 90 records of 2^24
        // vertices in one list).
        if (want.x >= MOST_DRAW) {
            want = uint2(0, 0);
        }
        uint count = want.x;
        uint instances = min(want.y, RECORD_WORK / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else if (active && rkind == 2) {
        uint3 given = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        orig = given;
        // Diagnostics only. Take the GPU writer's request before the clamp
        // or budget can change it. Words 3 and 4 already travel with the list.
        if ((has_count & FINAL_GATHER) != 0 && given.y == 1u && given.z == 1u) {
            uint was;
            InterlockedMax(budget[3], given.x, was);
            if (given.x > SPLIT * PART) {
                InterlockedAdd(budget[4], 1u, was);
            }
        }
        uint3 g = min(given, uint3(PART, PART, PART));
        // In parts: one dimension, and not the garbage of an argument
        // nothing wrote.
        if (split && g.y <= 1u && g.z <= 1u && given.x <= SPLIT * PART) {
            g.x = given.x;
        }
        // x * y fits 32 bits; the whole count may not.
        if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else if (active) {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        orig = g;
        // A record over the most a dispatch runs is a slot the title has
        // not filled (all ones): empty, and not counted as asked either.
        // As 65,535 groups, its meshlets would read through the garbage
        // beside it, past every buffer.
        if (g.x > PART) {
            g = uint3(0, 0, 0);
        }
        asked = g.x;
        g = uint3(g.x, min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128u;
        groups = g;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && rkind > 2 && asked != 0) {
        // Diagnostics, in the budget buffer's next words (below): the
        // largest group count a mesh record asked for, and the groups
        // asked in all.
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    // The group's own records: none for a group past a count buffer's
    // count (an execution may ask for thousands and count a few), which
    // touches the budget not at all, as its threads did not before.
    uint first = id.x - gi;
    uint n = eff_count > first ? min(64u, eff_count - first) : 0u;
    if (gi == 0 && n > 0) {
        // Pre-sum the group's cost once; when the whole group fits, retry CAS in O(1) (#1477).
        uint total_cost = 0;
        for (uint j = 0; j < n; j++) {
            uint c = costs[j];
            if (c > BUDGET - total_cost) {
                total_cost = BUDGET + 1u;
                break;
            }
            total_cost += c;
        }
        if (total_cost == 0) {
            group_all_fit = 1u;
        } else {
            uint before;
            InterlockedOr(budget[0], 0, before);
            bool all_fit = false;
            while (before < BUDGET) {
                // Nonnegative costs saturate at the same total in any
                // order. Resolve individual fits once, after winning CAS.
                all_fit = total_cost <= BUDGET - before;
                uint next = all_fit ? before + total_cost : BUDGET;
                uint prev;
                InterlockedCompareExchange(budget[0], before, next, prev);
                if (prev == before) break;
                before = prev;
            }
            if (all_fit && before < BUDGET) {
                group_all_fit = 1u;
            } else {
                uint at = before;
                for (uint k = 0; k < n; k++) {
                    uint c = costs[k];
                    uint fit = 1;
                    if (c > 0) {
                        fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                        at = (at >= BUDGET || BUDGET - at <= c) ? BUDGET : (at + c);
                    }
                    fits[k] = fit;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    bool over = active && group_all_fit == 0u && fits[gi] == 0u;
    if (active) {
        // Aggregate changed records in groupshared memory instead of per-thread global atomics (#1477).
        bool changed;
        if (rkind <= 1) {
            uint2 out2 = over ? uint2(0, 0) : draw_counts;
            changed = out2.x != orig.x || out2.y != orig.y;
        } else {
            uint3 out3 = over ? uint3(0, 0, 0) : groups;
            changed = out3.x != orig.x || out3.y != orig.y || out3.z != orig.z;
        }
        if (changed) {
            uint was;
            InterlockedAdd(changed_count, 1u, was);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0) {
        uint was;
        if (rkind > 2 && all_asked != 0) {
            InterlockedMax(budget[1], largest_asked, was);
            InterlockedAdd(budget[2], all_asked, was);
        }
        InterlockedAdd(budget[6], n, was);
        if (changed_count != 0) {
            InterlockedAdd(budget[5], changed_count, was);
        }
    }
    if (!active) {
        return;
    }
    if (rkind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args[dst_at] = draw_counts.x;
        dst_args[dst_at + 1u] = draw_counts.y;
        for (uint off = 2u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        if (split) {
            uint host_x = (has_count & 128u) != 0 ? (groups.x + 1u) / 2u : groups.x;
            for (uint part = 0; part < SPLIT; part++) {
                uint before = part * PART;
                uint x = host_x > before ? min(host_x - before, PART) : 0u;
                uint at = dst_at + part * PART_WORDS;
                dst_args[at] = x;
                dst_args[at + 1u] = groups.y;
                dst_args[at + 2u] = groups.z;
            }
            return;
        }
        dst_args[dst_at] = groups.x;
        dst_args[dst_at + 1u] = groups.y;
        dst_args[dst_at + 2u] = groups.z;
        for (uint off = 3u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    }
}
"#;

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

/// Compiles the clamp before the title runs, on a thread of its own. Made at
/// the first indirect execution, it held every recording thread that came to
/// one for 40 to 150 ms. One that comes meanwhile waits for the rest.
pub(crate) fn prewarm() {
    let spawned = std::thread::Builder::new().name("larp-clamp".into()).spawn(|| {
        clamp();
    });
    if let Err(e) = spawned {
        tracing::debug!(error = %e, "argument clamp: made at its first use");
    }
}

/// The clamp's pipeline: one of our own that any run can make, for what
/// the host says of itself in a pipeline's cached blob
/// (`crate::pipeline::blobs`).
pub(crate) fn own_pipeline() -> Option<&'static ID3D12PipelineState> {
    clamp().map(|c| &c.pso)
}

fn make() -> windows::core::Result<Clamp> {
    let _zone = larp_tracy::zone_fine!("indirect: create clamp pipeline");
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_for(device)
}

fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    make_from(device, &clamp_source(SPLIT))
}

/// The clamp compiled from `source`.
fn make_from(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("argument clamp: its shader did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    let root = root_signature(device)?;
    // SAFETY: the blob's own bytes.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Clamp { root, pso })
    }
}

/// Constants b0 (six words), SRVs t0..t1, and UAVs u0..u1.
fn root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 6),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 10 => Some(12),
        _ => None,
    }
}

/// Check both the title's resource-relative offsets and the host offsets
/// after resolving aliases. Their buffer starts need not coincide.
pub(crate) fn aligned_offsets(src: u64, count: Option<u64>) -> bool {
    (src | count.unwrap_or(0)).is_multiple_of(4)
}

/// Shared by ordinary indirect execution and the scratch passes.
fn record_bytes(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !aligned_offsets(src_offset | u64::from(stride), count_offset) {
        return None;
    }
    Some(u64::from(stride) * u64::from(records))
}

// Each scratch pass uses 32-bit byte offsets and dispatches a single
// row of groups with 64 threads each. Neither limit applies to the
// original argument buffer when the host executes it directly.
const RECORDS_PER_GROUP: u32 = 64;

fn validate_layout(
    spec: (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let bytes = record_bytes(spec, src_offset, count_offset)?;
    (bytes <= u64::from(u32::MAX) && spec.2.div_ceil(RECORDS_PER_GROUP) <= PART).then_some(bytes)
}

/// A title buffer before a shadow lookup can widen it to an alias or an
/// entire allocation. Offsets are relative to this particular resource.
#[derive(Clone, Copy)]
pub(crate) struct Buffer {
    pub base: u64,
    pub width: u64,
    pub offset: u64,
}

impl Buffer {
    #[inline]
    fn address(self, len: u64) -> Option<u64> {
        let end = self.offset.checked_add(len)?;
        if self.base == 0 || end > self.width {
            return None;
        }
        // The checked end also bounds the start, including empty records.
        self.base.checked_add(end)?;
        Some(self.base + self.offset)
    }
}

pub(crate) struct Records {
    pub buffer_start: u64,
    pub address: u64,
    pub bytes: u64,
    pub counter: Option<u64>,
}

/// The GPU count may be written later. Validate the full maximum now,
/// even when a counter will limit execution to fewer records.
#[inline]
pub(crate) fn records(
    spec: (u32, u32, u32),
    arguments: Buffer,
    count: Option<Buffer>,
) -> Option<Records> {
    let Some(b) = count else {
        let bytes = record_bytes(spec, arguments.offset, None)?;
        return Some(Records {
            buffer_start: arguments.base,
            address: arguments.address(bytes)?,
            bytes,
            counter: None,
        });
    };
    let bytes = record_bytes(spec, arguments.offset, Some(b.offset))?;
    // For a shared range, checking the farther end proves both addresses
    // fit. Equal bases alone aren't enough: aliases may have different widths.
    if b.base == arguments.base && b.width == arguments.width {
        let end = arguments.offset.checked_add(bytes)?.max(b.offset.checked_add(4)?);
        Buffer { offset: 0, ..arguments }.address(end)?;
        return Some(Records {
            buffer_start: arguments.base,
            address: arguments.base + arguments.offset,
            bytes,
            counter: Some(b.base + b.offset),
        });
    }
    Some(Records {
        buffer_start: arguments.base,
        address: arguments.address(bytes)?,
        bytes,
        counter: Some(b.address(4)?),
    })
}

/// Shared by the clamp and the host's spending diagnostics (rinsrevenge,
/// #904). Keep the work limit independent of the number of split records.
pub(crate) const BUDGET: u32 = 1 << 27;
/// The most vertex instances one draw record runs (its instances are cut
/// to fit): 2^26.
const RECORD_WORK: u32 = 1 << 26;
/// `LARP_INDIRECT_HEADROOM` at most: 2^30 a list, 2^29 a record, still
/// far inside 32 bits for the clamp's sums.
const MOST_HEADROOM: u32 = 3;

/// Tequila default for [`headroom`] since 0.3.0 (the extended draw distance).
const DEFAULT_HEADROOM: u32 = 1;

/// `LARP_INDIRECT_HEADROOM=N` (default 1, 0 = off, at most 3): the list's
/// budget ([`BUDGET`]) and a draw record's vertex instances
/// ([`RECORD_WORK`]) times 2^N. Tequila WP-B: with an extended draw
/// distance an instanced vegetation list could reach the bounds, which cut
/// its last records or instances (`LARP_CULL_TRACE` counts the runs that
/// spent the whole budget). A list of garbage records runs up to 2^N times
/// longer before it is cut.
pub(crate) fn headroom() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let n = parse_headroom(std::env::var("LARP_INDIRECT_HEADROOM").ok().as_deref());
        if n != 0 {
            tracing::info!(
                headroom = n,
                budget = BUDGET << n,
                record = RECORD_WORK << n,
                "indirect: list budget and record bound raised (LARP_INDIRECT_HEADROOM)"
            );
        }
        n
    })
}

fn parse_headroom(value: Option<&str>) -> u32 {
    value.and_then(|v| v.trim().parse::<u32>().ok()).map_or(DEFAULT_HEADROOM, |n| n.min(MOST_HEADROOM))
}

/// The list's indirect budget in force ([`BUDGET`] times 2^[`headroom`]).
pub(crate) fn budget() -> u32 {
    BUDGET << headroom()
}

/// FinalGather needs up to eight groups per 16x16 tile (four in checkerboard
/// mode). Six parts cover 49,151 full-rate tiles, including native 5120x2160.
/// Larger requests fall back to one part. The GPU can write the count after
/// recording. Neither the output size nor a previous upscale dispatch
/// establishes this grid.
/// Each extra part costs an ExecuteIndirect and scratch even when empty.
// Adapted from readmet3xt-lab/Beer-by-Foxhound 1f0317d (GPL-3.0-or-later).
pub(crate) const SPLIT: u32 = 6;
pub(crate) const PART: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
pub(crate) const PART_BYTES: u64 = size_of::<D3D12_DISPATCH_ARGUMENTS>() as u64;
const SPLIT_BYTES: u64 = SPLIT as u64 * PART_BYTES;

/// `LARP_INDIRECT_ADAPTIVE_SPLIT=1` (opt-in): run only as many of the
/// [`SPLIT`] parts as the live render grid needs for the tile lists whose
/// layout is known (`draw.rs` `State::split_groups`). Adapted from VODKA
/// v0.8.0 #4224, GPL-3.0-or-later.
pub(crate) fn adaptive_split_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_INDIRECT_ADAPTIVE_SPLIT").is_ok_and(|s| s.trim() == "1"))
}

/// `LARP_CLAMP_REUSE=1` (opt-in): dispatches of one list that read the same
/// record run from the parts [`bound_split`] made for the first of them, as
/// long as nothing recorded in between can have changed the record
/// (`HostList::split_record`): no second clamp, and no second wait for all
/// compute work before it. The list's budget is charged once for them. Not
/// for the final gathers, whose split is their own ([`split_flags`]).
pub(crate) fn reuses_split(hash: &str) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::renderopt::enabled("LARP_CLAMP_REUSE"))
        && !matches!(hash, "2dc364df5d3278b8" | "940c2635dc1312f4")
}

/// Dispatches run from the parts of an earlier one ([`reuses_split`]).
pub(crate) static SPLITS_REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Only one-dimensional lists with a known entry layout. A texture by
/// itself says nothing about how many times the writer can append a tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TileList {
    Gather,
    DecalReduce,
    DecalResolve,
}

// Two equal lists, each one word per 16x16 tile. List 1 starts at
// tilesW * tilesH (940c2635dc1312f4). Both index within their list by
// group >> 3, or >> 2 for checkerboarding.
pub(crate) fn gather_groups((w, h): (u32, u32), mask: (u32, u32), list_bytes: u64) -> Option<u64> {
    let grid = (w.div_ceil(16), h.div_ceil(16));
    let tiles = u64::from(grid.0) * u64::from(grid.1);
    (tiles != 0 && mask == grid && list_bytes == tiles * 2 * 4).then_some(tiles * 8)
}

// One word and one four-word mask per 8x8 group. The two variants
// walk the same allocation from opposite ends. Allow 16x16 padding.
pub(crate) fn decal_groups((w, h): (u32, u32), list_bytes: u64, mask_bytes: u64) -> Option<u64> {
    let dense = u64::from(w.div_ceil(8)) * u64::from(h.div_ceil(8));
    let padded = u64::from(w.div_ceil(16)) * u64::from(h.div_ceil(16)) * 4;
    [dense, padded].into_iter().find(|&n| n != 0 && list_bytes == n * 4 && mask_bytes == n * 16)
}

/// The pixels of the render grid that one group of an [`OVER`] program stands
/// for, where its record goes by the grid: 64 for a list of 8x8 tiles, 32 for a
/// list of rays and for the final gather's eight groups a 16x16 tile, 128 for a
/// tile list traced at half rate. None where it goes by content.
fn pixels_a_group(hash: &str) -> Option<u64> {
    Some(match hash {
        // A list of rays, or of their hits.
        "08e50a381bf0a55d" | "0fa0a1fcb90a8d21" | "3257f01e42c55983" | "3592426e3e9142d8" | "36f04a4ed0ad1d9b"
        | "381b0f5373ee35d4" | "381ef16494cc782d" | "3b91b8b7fbd36f87" | "3d121c93c7f9a057" | "41d9434155880e8a"
        | "6d7fe7745ab9c6d8" | "8e5d070d8d4793ea" | "a6478bc7f3711c07" | "aeb93e0888250bd3" | "bb85ae39b74872a7"
        // The final gathers.
        | "2dc364df5d3278b8" | "940c2635dc1312f4" => 32,
        // A list of 8x8 tiles.
        "03e3e26783a5799b" | "049459e0c78e0d50" | "09a73f5bcb3ee2e8" | "0ffd3b911e35e7d0" | "11276d0c8bbe180a"
        | "1250dc0656b3c091" | "1a90e86251be0059" | "1f1fbd86759b3da2" | "2d16a9b30ad8b6bb" | "34992f2b65a789a5"
        | "534b3645dd344ab2" | "6547aeeef562cc81" | "6fad2980c2774c90" | "7168dd781ca7efb9" | "71883e40620a567a"
        | "731a39171b568298" | "813783478ebb80e6" | "8673201660135e58" | "88def822f75bd744" | "89ed0b981f99573c"
        | "9a33a94e28209a2f" | "b7953a05b189dfc1" | "b96880482a17f632" | "c4183d3cbee28e8e" | "cad2edef5ecea3ba"
        | "cdaa46da629ca631" | "d2b169b82f67ec5b" | "dce085c07b9414b6" | "dd411d22d78b3625" | "e4a9f58e3acfcf7b"
        | "edb8e66237fc38e6" | "fb515ca95d694c18" | "fd8393c7f4e0e3da" => 64,
        "a41f0b553a07e79d" | "ffd9788ba9fec033" => 128,
        _ => return None,
    })
}

/// `LARP_SPLIT_FIT` (on; `0` = all [`SPLIT`] parts at any size): a program
/// whose record goes by the render grid ([`pixels_a_group`]) runs in the parts
/// the grid of `render` fills, and as the title made it where one part holds it
/// all: no clamp, and no wait for the card's compute work ahead of it. A
/// dimension is taken as padded to 16 pixels, as the title's tiles are.
pub(crate) fn fitting_parts(hash: &str, render: Option<[u32; 2]>) -> Option<u32> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !crate::abtest::pick("LARP_SPLIT_FIT", *ON.get_or_init(|| crate::optimization("LARP_SPLIT_FIT"))) {
        return None;
    }
    grid_parts(hash, render?)
}

fn grid_parts(hash: &str, render: [u32; 2]) -> Option<u32> {
    let [w, h] = render.map(|side| u64::from(side.next_multiple_of(16)));
    let pixels = w * h;
    (pixels != 0).then_some(())?;
    Some(parts_for_groups(pixels.div_ceil(pixels_a_group(hash)?)))
}

fn parts_for_groups(groups: u64) -> u32 {
    let parts = groups.div_ceil(u64::from(PART));
    if parts == 0 { SPLIT } else { parts.min(u64::from(SPLIT)) as u32 }
}

pub(crate) fn active_parts(
    enabled: bool,
    hash: &str,
    threads: Option<[u32; 3]>,
    inspect: impl FnOnce(TileList) -> Option<u64>,
) -> u32 {
    if !enabled {
        return SPLIT;
    }
    let layout = match (hash, threads) {
        ("2dc364df5d3278b8" | "940c2635dc1312f4", Some([8, 4, 1])) => TileList::Gather,
        ("1f1fbd86759b3da2" | "b96880482a17f632", Some([64, 1, 1])) => TileList::DecalReduce,
        ("c4183d3cbee28e8e" | "e4a9f58e3acfcf7b", Some([64, 1, 1])) => TileList::DecalResolve,
        // The shadow counts depend on content. Neither a reflection
        // texture (possibly half size) nor Transmission establishes the
        // writer's grid. This also leaves redirected water unchanged.
        _ => return SPLIT,
    };
    inspect(layout).map_or(SPLIT, parts_for_groups)
}

/// The bit of the group base that tells a program of
/// `crate::shader_replace::paired_groups` that a host group runs two of the
/// title's groups; the base then counts host groups.
pub(crate) const PAIRED_BASE: u32 = 1 << 31;

/// How many of the records of [`bound_split`] to execute for `active` parts
/// of the title's groups, and what to set in the group base of each.
pub(crate) fn parts_to_run(active: u32, paired: bool) -> (u32, u32) {
    if paired { (active.div_ceil(2), PAIRED_BASE) } else { (active, 0) }
}

/// Records, in `list`, the non-destructive clamp of the record at `src` of
/// one dispatch that a program with a group base runs
/// (`larp_shader::emit::USER_GROUP_BASE`), from [`OVER`] or a large
/// redirected full-resolution water resolve, into a
/// device-local scratch buffer ([`ClampInput::record`]). Each of the [`SPLIT`]
/// consecutive records covers up to [`PART`] groups in x, with unused
/// records set to zero groups. With `paired` they hold one group for every
/// two of the title's ([`parts_to_run`]). An odd count would run one group
/// past its last, of the same tile: the lists of such a program have four or
/// eight groups a tile. Returns the buffer and its starting offset.
pub(crate) fn bound_split(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    hash: &str,
    paired: bool,
) -> Option<(ID3D12Resource, u64)> {
    let spec = (2, PART_BYTES as u32, 1);
    let how = split_flags(hash) | if paired { PAIRED } else { 0 };
    let input = ClampInput::new(src, None, spec, how)?;
    clamp_into(list, input, None)
}

/// Bits of the clamp's `has_count`.
const IN_PARTS: u32 = 4;
/// Bit 6 in diagnostics builds. A zero mask compiles the probe out of HLSL.
const FINAL_GATHER: u32 = if cfg!(feature = "diagnostics") { 64 } else { 0 };

fn split_flags(hash: &str) -> u32 {
    if FINAL_GATHER != 0 && matches!(hash, "2dc364df5d3278b8" | "940c2635dc1312f4") {
        IN_PARTS | FINAL_GATHER
    } else {
        IN_PARTS
    }
}

/// Bit 7: the split's records count host groups of two title groups each.
const PAIRED: u32 = 128;

/// The check of a record executed as made ([`record_check`]).
#[cfg(feature = "diagnostics")]
const CHECK: u32 = 8;
/// Zero-GS `TOPO(19)` indirect `DRAW` expansion (`3 -> 6` vertices per rect).
const RECT_EXPAND_DRAW: u32 = 16;
/// Zero-GS `TOPO(19)` indirect `DRAW_INDEXED` -> packed 16-byte `DRAW` expansion.
const RECT_EXPAND_INDEXED: u32 = 32;

/// Scales a console `TOPO(19)` (`RECTANGLES`) vertex/index count or start offset
/// (3 vertices per rectangle) to a host `TRIANGLELIST` count (6 vertices per
/// rectangle, 2 triangles).
pub(crate) fn expand_rect_vertices(count: u32) -> u32 {
    (count / 3).saturating_mul(6)
}

/// Records, in `list`, a fast zero-GS compute pass that expands `TOPO(19)`
/// indirect `DRAW` (`kind == 0`) or `DRAW_INDEXED` (`kind == 1`) argument
/// records (`3 -> 6` vertices per rectangle) into device-local scratch memory
/// followed by [`crate::barriers::clamp_after`]. Returns the scratch
/// buffer, byte offset, and resulting `DRAW` record stride.
pub(crate) fn expand_rect_draw(
    list: &HostList,
    state: &mut crate::draw::State,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    kind: u32,
    stride: u32,
    records: u32,
) -> Option<(ID3D12Resource, u64, u32)> {
    let (how, dst_stride) = match kind {
        0 => (RECT_EXPAND_DRAW, stride),
        1 => (RECT_EXPAND_INDEXED, 16),
        _ => return None,
    };
    let spec = (kind, stride, records);
    if records == 0 {
        validate_layout(spec, src.1, count.map(|(_, off)| off))?;
        return Some((src.0.clone(), src.1, dst_stride));
    }
    let input = ClampInput::new(src, count, spec, how)?;
    let (dst, at) = clamp_into(list, input, Some(state))?;
    Some((dst, at, dst_stride))
}

/// Why an indirect dispatch of a program with a group base is executed as
/// the title made it ([`bounded`]). Screen passes assume the tile grid fits
/// in [`PART`] groups. Larger grids (e.g. native 7680x4320) can exceed that
/// even with a wider FinalGather split.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bound {
    /// The CPU writes the count and caps it: the batch cull's blocks
    /// (at most 17 and 1,024).
    Cpu = 0,
    /// The writer adds a fixed amount once per group of a dispatch of its
    /// own (the classified gathers, at most 9,180 at 2160p; the
    /// reconstruction, 1,170 at 1080p; the water simulation, 1,024).
    Writer = 1,
    /// The writer adds once per 16x16 tile (32,640 at padded 3840x2176).
    /// The separate packed lighting list also needs its X coordinate
    /// widened past 4096 render pixels (larp-ultrawide's tiles module).
    Screen = 2,
    /// No bound is read for it, and nothing read says its record can pass
    /// the limit (it is not one of [`OVER`]); a diagnostics build checks
    /// every such record ([`record_check`]).
    Unread = 3,
}

/// The programs whose indirect dispatches are executed in parts
/// ([`bound_split`]): by their writer's arithmetic the record can pass
/// [`PART`] groups in x at a render size the layer gives.
/// By hash, in order.
///
/// Only a dispatch whose pipeline reads the host's group base
/// (`larp_shader::emit::USER_GROUP_BASE`) is ever split (`crate::draw`'s
/// `based`): an entry whose pipeline does not is executed as made, as before
/// it was listed, so no part re-runs groups from zero.
///
/// The full-resolution GI, reflection, volumetric, alpha, transmission and
/// 1-RPP shadow passes past the original eleven come from tequila-smooth
/// Wave 12E, after NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer
/// 0b50429 + f4a371c): at native 2160p each passes 65,535 groups in x and
/// was truncated when executed as made. The trail and in-scattering passes
/// are from VODKA v0.8.0 #4224. GPL-3.0-or-later.
///
/// The ray-binned traces of the reflections and the gathers of their hits run
/// a group for 32 rays of one list, and on the full grid (Beer RR) a ray may
/// leave every pixel: executed as made they stop after 2,097,120 rays, fewer
/// than the pixels of any grid above 1080p.
const OVER: &[&str] = &[
    "002e93a6cc2aa355", // Lamp shadow trace (1/2 rate): by content; .interface group-base
    "03e3e26783a5799b", // CS_RayBudgeting_Cull_RayBinning: 129,600 at 2160p full-res
    "049459e0c78e0d50", // CS_RayPrePass_Water: 129,600 at 2160p full-res
    "04e36794ef6fdf63", // CS_DenoiseShadowMask: by content
    "07c93bfb77fecebb", // Lamp shadow trace (packed): by content; .interface group-base
    "08e50a381bf0a55d", // RaytraceVBuffer_RayBinning_ShaderBinning_Shared: as 0fa0a1fcb90a8d21
    "09a73f5bcb3ee2e8", // CS_RayBudgeting_Fill: 129,600 at 2160p full-res
    "0e64f14fae060d04", // Lamp shadow trace (1/4 rate): by content; .interface group-base
    "0ea6fac38d096770", // DenoiseShadowMaskLDSPacked: by content
    "0f303afc7d91c03a", // TrailMapBlitBlurCombineFade_indirect: 65,536 at any size
    "0fa0a1fcb90a8d21", // RaytraceVBuffer_ShaderBinning: 259,200 at 2160p full-res
    "0ffd3b911e35e7d0", // TemporalResolve1_Opaque_FrameStatistics: 129,600 at 2160p full-res
    "11276d0c8bbe180a", // CS_RayPrePass_Water_SSR: 129,600 at 2160p full-res
    "1250dc0656b3c091", // RTShadowTrace32TemporalHQ_Tiled (1 RPP): 129,600 at 2160p
    "1963cfb471a3cf19", // CS_DenoiseShadowMaskPacked: by content
    "1a90e86251be0059", // IndirectApplyDiffusionInScattering: 58,320 at 2160p Quality, ~130,000 native
    "1f1fbd86759b3da2", // ProjDecalReduceClassification_Scalarized: 129,600 at 2160p
    "2d16a9b30ad8b6bb", // CS_BilateralBlurAndUpdateHistory: 129,600 at 2160p full-res
    "2dc364df5d3278b8", // FinalGather_0_1_1_0: 115,200 at 1440p
    "3257f01e42c55983", // CS_ResolveVBuffer_Voxels: 259,200 at 2160p full-res
    "34992f2b65a789a5", // TemporalResolve1_Alpha: 129,600 at 2160p
    "3592426e3e9142d8", // Primary_GatherVBuffer_WithFar: as aeb93e0888250bd3
    "36f04a4ed0ad1d9b", // GatherAlphaVBuffer_WithFar: as aeb93e0888250bd3
    "381b0f5373ee35d4", // CS_ResolveVBuffer: 259,200 at 2160p full-res
    "381ef16494cc782d", // RaytraceVBuffer_ShaderBinning_WithFar: 259,200 at 2160p full-res
    "3b91b8b7fbd36f87", // CS_ResolveGBuffer_Water: 259,200 at 2160p full-res
    "3d121c93c7f9a057", // GatherAlphaVBuffer: as aeb93e0888250bd3
    "41d9434155880e8a", // RaytraceVBuffer_RayBinning_ShaderBinning_Mixed: as 0fa0a1fcb90a8d21
    "4e816e1ef600ddcf", // TraceShadowRays_Fullres: by content
    "534b3645dd344ab2", // RTShadowTrace32HQ_TiledFarOnly (1 RPP): 129,600 at 2160p
    "559d9f0184e15fe3", // TraceShadowRays_Checkerboard: by content
    "6547aeeef562cc81", // TemporalResolve1_Opaque: 129,600 at 2160p full-res
    "6d7fe7745ab9c6d8", // RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar: as 0fa0a1fcb90a8d21
    "6fad2980c2774c90", // CS_UpdateHistory: 129,600 at 2160p full-res
    "7168dd781ca7efb9", // CS_RayPrePass_Opaque_SSR: 129,600 at 2160p full-res
    "71883e40620a567a", // TemporalResolve2_Opaque_FrameStatistics: 129,600 at 2160p
    "731a39171b568298", // IndirectApplyDiffusionInScattering_HeatHaze: as 1a90e86251be0059
    "813783478ebb80e6", // RTShadowTrace32TemporalHQ_TiledFarOnly (1 RPP): 129,600 at 2160p
    "8673201660135e58", // CS_DeferredFallbacksWater_SkyProbe: 129,600 at 2160p full-res
    "88def822f75bd744", // CS_RayBudgeting_Cull: 129,600 at 2160p full-res
    "89ed0b981f99573c", // CS_ResolveVolumetrics: 129,600 at 2160p full-res
    "8e5d070d8d4793ea", // RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar: as 0fa0a1fcb90a8d21
    "940c2635dc1312f4", // FinalGather_1_1_1_0: 115,200 at 1440p
    "96ccb14ef981fd85", // Lamp shadow trace (1/8 rate): by content; .interface group-base
    "9a33a94e28209a2f", // CS_TemporalResolve2_Water: 129,600 at 2160p full-res
    "a41f0b553a07e79d", // RTShadowTrace32TemporalHQ_OneOver2RPP_TiledFarOnly: 86,400 at 5120x2160
    "a6478bc7f3711c07", // CS_ResolveGBuffer_Opaque: 259,200 at 2160p full-res
    "a7ea75e2653e54d1", // CS_DenoiseShadowMaskLDS: by content
    "aeb93e0888250bd3", // Primary_GatherVBuffer: a group for 32 rays, 259,200 at 2160p full-res
    "b1eb5db361c10621", // Lamp shadow blur (unpacked): by content
    "b7953a05b189dfc1", // CS_DeferredFallbacksAlpha_SkyProbe: 129,600 at 2160p full-res
    "b96880482a17f632", // ProjDecalReduceClassification_Vectorized
    "bb85ae39b74872a7", // CS_ResolveGBuffer_Alpha: 259,200 at 2160p full-res
    "c07823591d4c66c0", // Lamp shadow blur (packed): by content
    "c4183d3cbee28e8e", // ProjDecalResolve_Vectorized
    "cad2edef5ecea3ba", // Transmission: 129,600 at 2160p
    "cdaa46da629ca631", // TemporalResolve1_Water: 129,600 at 2160p full-res
    "d2b169b82f67ec5b", // CS_RayPrePass_Alpha: 129,600 at 2160p full-res
    "dbdbf36298727135", // Lamp shadow trace (full rate): by content; .interface group-base
    "dce085c07b9414b6", // CS_BilateralBlur: 129,600 at 2160p full-res
    "dd411d22d78b3625", // CS_GenerateRayBins: 129,600 at 2160p full-res
    "e4a9f58e3acfcf7b", // ProjDecalResolve_Scalarized
    "e6ac855a4cddb16d", // CS_TraceShadowRays_ScreenSpaceOnlyCheckerboard: by content
    "eb9a057a81d18c42", // CS_TraceShadowRays_ScreenSpaceOnlyFullRes: by content
    "edb8e66237fc38e6", // CS_RayPrePass_Alpha_SSR: 129,600 at 2160p full-res
    "fb515ca95d694c18", // RTShadowTrace32HQ_Tiled (1 RPP): 129,600 at 2160p
    "fd8393c7f4e0e3da", // CS_RayPrePass_Opaque: 129,600 at 2160p full-res
    "ffd9788ba9fec033", // RTShadowTrace32TemporalHQ_OneOver2RPP_Tiled: 86,400 at 5120x2160
];

/// The programs whose record's bound is read ([`Bound`]), by hash, in
/// order.
const BOUNDED: &[(&str, Bound)] = &[
    ("0184869d6e47e5fa", Bound::Writer), // Gather_Classified_8
    ("037ba4fa5aecbf89", Bound::Writer), // Gather_Classified_15
    ("06796b9a23b4a7b1", Bound::Writer), // GatherRaymarchedLocalLightsClassified13
    ("0a4eca09cad151c0", Bound::Writer), // Gather_Classified_31
    ("0d6e8ac93ccea91b", Bound::Writer), // GatherRaymarchedLocalLightsClassified6
    ("13f18b271bfdaca6", Bound::Writer), // GatherRaymarchedLocalLightsClassified28
    ("1ac5f63486c4698b", Bound::Writer), // GatherRaymarchedLocalLightsClassified30
    ("20ab5ea44cad8dca", Bound::Writer), // GatherRaymarchedLocalLightsClassified3
    ("26cf79a814c4a7c8", Bound::Writer), // Gather_Classified_25
    ("2854b7f2e22168ed", Bound::Screen), // NearPlaneTileClassificationSingleRender_UseEarlyOut
    ("2862e80ae0bfbd1f", Bound::Writer), // Gather_Classified_5
    ("2d1a812e23c2b70f", Bound::Writer), // GatherRaymarchedLocalLightsClassified11
    ("2dc1a06791036e46", Bound::Writer), // GatherRaymarchedLocalLightsClassified8
    ("374e035a642e7955", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck_UseEarlyOut
    ("38c735dff962d023", Bound::Writer), // Sweep
    ("3b471c122be79b3e", Bound::Cpu), // BatchCullMeshlets
    ("481d8caa494c661c", Bound::Writer), // Gather_Classified_22
    ("4a88a9732b2f30c4", Bound::Writer), // GatherRaymarchedLocalLightsClassified10
    ("4c97c2ac777ebc3c", Bound::Writer), // GatherRaymarchedLocalLightsClassified5
    ("4c9cd93d98b9347f", Bound::Writer), // GatherRaymarchedLocalLightsClassified15
    ("4fed4bf6248dbea2", Bound::Writer), // GatherRaymarchedLocalLightsClassified29
    ("542917a7b1af4dcd", Bound::Writer), // GatherRaymarchedLocalLightsClassified21
    ("5b919f378a79b1a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified19
    ("5d31643ffcd84085", Bound::Writer), // Gather_Classified_27
    ("5d6ccbb896943e8f", Bound::Screen), // NearPlaneTileClassificationSingleRender
    ("5e197ce95da2d6ad", Bound::Writer), // GatherRaymarchedLocalLightsClassified22
    ("63381c3250b287fa", Bound::Screen), // SpatialFilter_Std
    ("6697dff15287e544", Bound::Writer), // GatherRaymarchedLocalLightsClassified16
    ("6f47c21364591991", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck
    ("7398df71d31fc190", Bound::Writer), // GatherRaymarchedLocalLightsClassified4
    ("756fa3f4e4b4e935", Bound::Writer), // Gather_Classified_29
    ("764ca63daec9c616", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows
    ("776d835da5ffa646", Bound::Writer), // Gather_Classified_18
    ("782e8e19cfa21ce1", Bound::Writer), // GatherRaymarchedLocalLightsClassified12
    ("7a071f906f98311b", Bound::Writer), // GatherRaymarchedLocalLightsClassified20
    ("7c1419b5888b6d38", Bound::Writer), // Gather_Classified_4
    ("7cd148448c6f5f5e", Bound::Screen), // ClearTileSingleRender
    ("84eafa50504bc9ef", Bound::Writer), // Gather_Classified_16
    ("85f8e9aba7fde2a6", Bound::Writer), // Gather_Classified_20
    ("87df99711607dd60", Bound::Writer), // Gather_Classified_19
    ("8a7b68076089f7a8", Bound::Writer), // Gather_Classified_17
    ("8bbcbda6008eaa37", Bound::Writer), // Gather_Classified_2
    ("8d0899ce5fcf72a7", Bound::Writer), // GatherRaymarchedLocalLightsClassified9
    ("90f66a7ce8cd6085", Bound::Writer), // Gather_Classified_7
    ("9146291b38ea9ce1", Bound::Cpu), // BatchCullInitArgs
    ("915ed81ea580a276", Bound::Writer), // Gather_Classified_3
    ("919bafe017d59512", Bound::Writer), // Gather_Classified_11
    ("95233550c259a69e", Bound::Writer), // GatherRaymarchedLocalLightsClassified31
    ("962a7cfc5520cf4f", Bound::Writer), // GatherRaymarchedLocalLightsClassified7
    ("982f3cccd5c04294", Bound::Writer), // ReconstructRaymarchClassifiedNoAlpha
    ("9c15f00bc28065f6", Bound::Writer), // GatherRaymarchedLocalLightsClassified0
    ("9c6637ef8c1f1d96", Bound::Writer), // Gather_Classified_13
    ("a76402b7158613cf", Bound::Writer), // Gather_Classified_23
    ("a9983f75e1e974a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified14
    ("aa1b3f9d32f16240", Bound::Screen), // FillTileSingleRender
    ("ab8bd5a9904baf76", Bound::Writer), // GatherRaymarchedLocalLightsClassified2
    ("b3077d23eaff71b8", Bound::Writer), // Gather_Classified_14
    ("b461734931c923ed", Bound::Writer), // GatherRaymarchedLocalLightsClassified18
    ("b4939788e50c1ed7", Bound::Writer), // Gather_Classified_12
    ("b90ad53ea8b086b0", Bound::Writer), // GatherRaymarchedLocalLightsClassified26
    ("bba90b2f0ff2eada", Bound::Writer), // Gather_Classified_9
    ("bc6ca78d5425c179", Bound::Writer), // Gather_Classified_1
    ("c33149466b5352ed", Bound::Writer), // Gather_Classified_28
    ("c5c4a7e31b5aa399", Bound::Writer), // GatherRaymarchedLocalLightsClassified27
    ("c7feccae4e01e454", Bound::Writer), // Gather_Classified_0
    ("ce30cb330ef34306", Bound::Writer), // Gather_Classified_10
    ("d1934235b4c1a802", Bound::Writer), // GatherRaymarchedLocalLightsClassified17
    ("d6328cc01ebc6026", Bound::Screen), // FillTileSingleRender_BoundsCheck
    ("d650520811a54b13", Bound::Screen), // ClearTileSingleRender_BoundsCheck
    ("d9978c76c746d809", Bound::Writer), // ReconstructRaymarchClassifiedFull
    ("dafaedf3b3cf3c09", Bound::Writer), // GatherRaymarchedLocalLightsClassified1
    ("db18772fff8e2c62", Bound::Writer), // Gather_Classified_21
    ("dd1a1a8167ae636e", Bound::Writer), // Gather_Classified_24
    ("df3aef23e6df0b24", Bound::Writer), // Gather_Classified_6
    ("e1efefa86dc88889", Bound::Writer), // ComputeTimestep
    ("e5008781a83e9e6d", Bound::Writer), // Gather_Classified_26
    ("e510f34f4e2abadb", Bound::Writer), // GatherRaymarchedLocalLightsClassified23
    ("e71c92f2a86c8760", Bound::Writer), // GatherRaymarchedLocalLightsClassified24
    ("e8dae012dd07a9ba", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows_Prev
    ("ede59e0c382bd4d9", Bound::Writer), // Gather_Classified_30
    ("fb251bdc3c450bd3", Bound::Writer), // GatherRaymarchedLocalLightsClassified25
    ("fc5e66f8f873d3bb", Bound::Cpu), // BatchCullMeshlets_Prev
    ("ff6fdf23ce0b9048", Bound::Screen), // SpatialFilter
];

/// RT lighting dispatches that normally bypass the clamp. Adapted from
/// shadow9owo's iceboerg00/larp-amd#873 (82e580c). Keep sorted by hash.
/// RaytraceVBuffer_ShaderBinning (and `_WithFar`) moved to [`OVER`]
/// (tequila-smooth Wave 12E): they are executed in parts instead.
const GUARDED: &[&str] = &[
    "0f9382de73901605", // ScreenProbes_TraceRays_BVH_Shared_ShaderBinning
    "117143a278e9a631", // ScreenSpaceBentConesCheckerboard
    "306e8053bb5c7b83", // ScreenProbes_TraceRays_RayBinning_BVH_Shared_ShaderBinning_WithFar
    "3adb6fc86da11a5b", // ScreenProbes_TraceRays_RayBinning_BVH_Shared_ShaderBinning
    "9ac4b1d124bf5473", // ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning
    "a74a0746279f960d", // IrradianceCache_GatherVBuffer
    "b58eb3ca6ee46427", // IrradianceCache_GatherVBuffer_WithFar
    "ca91c1392fd098a4", // ScreenProbes_TraceRays_BVH_Shared_ShaderBinning_WithFar
    "d5f6125b52723fc9", // ScreenProbes_TraceRays_BVH_Mixed_ShaderBinning_WithFar
    "f22a76fcb967ee59", // ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar
    "f76abe011ea678b3", // ScreenProbes_TraceRays_BVH_Mixed_ShaderBinning
];

pub(crate) fn guard_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_GUARD_RT_DISPATCH").is_ok_and(|s| s.trim() == "1"))
}

/// Only apply to known lighting programs, never to all compute dispatches.
pub(crate) fn guarded(hash: &str) -> bool {
    GUARDED.binary_search(&hash).is_ok()
}

/// Copy the active records into list-owned scratch space. Preserve the
/// caller's count buffer and stride, and reuse the existing GPU budget.
pub(crate) fn bound_guarded(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    stride: u32,
    records: u32,
    count: Option<(&ID3D12Resource, u64)>,
) -> Option<(ID3D12Resource, u64)> {
    let spec = (2, stride, records);
    let input = ClampInput::new(src, count, spec, 0)?;
    clamp_into(list, input, None)
}

// One immutable lookup for both tables. Hash a prefix to choose a bucket,
// but compare all 16 bytes before allowing either a split or an exemption.
// Empty buckets terminate a probe, including for unknown programs.
const BUCKETS: usize = 256;

const fn bucket(hash: &[u8]) -> usize {
    let prefix = u32::from_le_bytes([hash[0], hash[1], hash[2], hash[3]]);
    (prefix.wrapping_mul(0x9e37_79b9) >> 24) as usize
}

static BOUNDS: [(&str, Option<Bound>); BUCKETS] = {
    assert!(OVER.len() + BOUNDED.len() < BUCKETS);
    let mut table = [("", None); BUCKETS];
    let mut i = 0;
    while i < OVER.len() + BOUNDED.len() {
        let entry = if i < OVER.len() {
            (OVER[i], None)
        } else {
            let (hash, bound) = BOUNDED[i - OVER.len()];
            (hash, Some(bound))
        };
        assert!(entry.0.len() == 16);
        let mut at = bucket(entry.0.as_bytes());
        while !table[at].0.is_empty() {
            at = (at + 1) % BUCKETS;
        }
        table[at] = entry;
        i += 1;
    }
    table
};

/// Whether an indirect dispatch of program `hash` is executed as the title
/// made it, and why: every program but those of [`OVER`].
pub(crate) fn bounded(hash: &str) -> Option<Bound> {
    if hash.len() != 16 {
        return Some(Bound::Unread);
    }
    let mut at = bucket(hash.as_bytes());
    loop {
        let (candidate, bound) = BOUNDS[at];
        if candidate.is_empty() {
            return Some(Bound::Unread);
        }
        if candidate == hash {
            return bound;
        }
        at = (at + 1) % BUCKETS;
    }
}

/// Diagnostics: in `list`, before the execution of the record at `src` of a
/// program [`bounded`] exempts, one group of the clamp's pipeline that reads
/// the record and notes in the list's budget words whether a dimension
/// passes [`PART`] (word 7) and the largest x (word 8). It writes no record
/// and charges no budget: no barrier after it. The title's barrier that
/// orders the clamp's read of a record (`crate::barriers` `Read::widen`)
/// orders it. Replaces the list's compute root signature and pipeline
/// (callers bind theirs after). False, with nothing recorded, if the
/// record or the clamp is not there.
#[cfg(feature = "diagnostics")]
pub(crate) fn record_check(list: &HostList, (src, src_offset): (&ID3D12Resource, u64), tag: u32) -> bool {
    let Some(bytes) = validate_layout((2, 12, 1), src_offset, None) else { return false };
    // SAFETY: a live D3D12 buffer resource.
    let base = unsafe { src.GetGPUVirtualAddress() };
    let Some((src_gpu, args_offset)) = clamp_address(base, src_offset, bytes) else { return false };
    let (Some(c), Some(budget)) = (clamp(), list.budget()) else { return false };
    if !valid_root(budget) {
        return false;
    }
    list.note_op(|| "check (ours, the group counts of a record executed as made by its count's bound)".to_owned());
    let constants = [2u32, 12, 1, args_offset, CHECK, tag];
    list.note_gpu_commands(|| true);
    // SAFETY: an open list; our root signature and pipeline; the record's
    // buffer and the list's budget words, live. Nothing is written but the
    // budget's words 7 and 8, by atomics.
    unsafe {
        let l = &list.list;
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRootUnorderedAccessView(4, budget);
        l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, src_gpu);
        // Not written in the check mode.
        l.SetComputeRootUnorderedAccessView(3, budget);
        l.Dispatch(1, 1, 1);
    }
    // Its atomics promote a primed budget (`crate::bubbles`).
    list.budget_charged();
    true
}

/// Diagnostics, from the budget words of a list's last run (word 7: exempt
/// records that asked more than [`PART`] groups in a dimension; word 8: the
/// largest x one asked; word 9: the tag of a program one of them was of,
/// its hash's first eight digits), since the last report.
#[cfg(feature = "diagnostics")]
pub(crate) static EXEMPT_ASKED: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

// Sixteen split dispatches or 72 packed rectangle draws. Large requests
// still reserve their full maximum even if the GPU count turns out small.
const BATCH_BYTES: u64 = 16 * SPLIT_BYTES;
const HOT_BYTES: u64 = 64 << 10;

struct Scratch {
    buffer: ID3D12Resource,
    gpu: u64,
    free: std::ops::Range<u64>,
}

fn take_range(free: &mut std::ops::Range<u64>, bytes: u64) -> Option<u64> {
    let at = free.start;
    let end = at.checked_add(bytes)?;
    if bytes == 0 || !bytes.is_multiple_of(4) || end > free.end {
        return None;
    }
    free.start = end;
    Some(at)
}

fn reserve<T>(bytes: u64, batch: bool, mut allocate: impl FnMut(u64) -> Option<T>) -> Option<(T, u64)> {
    // Include multi-record draws and guarded dispatches when at least
    // four requests fit. Avoid stranding a partial record on each refill.
    if batch && bytes != 0 && bytes <= BATCH_BYTES / 4 {
        let size = if bytes <= SPLIT_BYTES { BATCH_BYTES } else { BATCH_BYTES / bytes * bytes };
        if let Some(slot) = allocate(size) {
            return Some((slot, size));
        }
    }
    // If growth failed, the exact request may still fit the old buffer.
    Some((allocate(bytes)?, bytes))
}

// The exclusive recorder can move between workers. Reserve the entire
// range through indirect_slot before caching any of it. Another worker
// gets a disjoint range, and the list keeps even a replaced buffer alive
// through execution. A reset/release gives the list a fresh id.
struct Recording {
    id: u64,
    // Rectangles can reserve scratch without ever using a budget.
    budget: Option<u64>,
    batch: bool,
    scratch: Option<Scratch>,
}

thread_local! {
    static LAST: std::cell::Cell<Option<Recording>> = const { std::cell::Cell::new(None) };
}

impl Recording {
    fn take(id: u64) -> Option<Self> {
        LAST.take().filter(|r| r.id == id)
    }

    /// First charging dispatch on this worker, independent of scratch refills.
    fn charge(&mut self, get: impl FnOnce() -> Option<u64>) -> Option<(u64, bool)> {
        if let Some(gpu) = self.budget {
            return Some((gpu, false));
        }
        let gpu = get().filter(|&gpu| valid_root(gpu))?;
        self.budget = Some(gpu);
        Some((gpu, true))
    }

    fn slot(&mut self, list: &HostList, bytes: u64, first: bool) -> Option<(ID3D12Resource, u64, u64)> {
        use windows::core::Interface;
        if let Some(s) = &mut self.scratch
            && let Some(at) = take_range(&mut s.free, bytes)
        {
            return Some((s.buffer.clone(), at, s.gpu + at));
        }

        let _zone = larp_tracy::zone_fine!("indirect: reserve scratch");
        // Don't spend a batch on a one-off clamp or on every worker handoff.
        let ((buffer, at), reserved) = reserve(bytes, !first && self.batch, |n| list.indirect_slot(n))?;
        let end = at.checked_add(reserved)?;
        if !at.is_multiple_of(4) {
            return None;
        }
        // On refill the old reference proves identity, base address and
        // hot-buffer eligibility. Keep it and return the new reference
        // from indirect_slot, avoiding both driver queries and a COM clone.
        if let Some(s) = &mut self.scratch
            && buffer.as_raw() == s.buffer.as_raw()
        {
            s.gpu.checked_add(end)?;
            if reserved > bytes {
                s.free = at + bytes..end;
            }
            self.batch &= end <= HOT_BYTES - BATCH_BYTES;
            return Some((buffer, at, s.gpu + at));
        }
        // SAFETY: the list owns the whole reservation in this live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        gpu.checked_add(end)?;
        if !valid_root(gpu) {
            return None;
        }
        if reserved > bytes {
            // Never pin oversized allocations past the idle list pool's trim.
            // SAFETY: the resource is live and its description is immutable.
            self.batch = unsafe { buffer.GetDesc() }.Width <= HOT_BYTES;
            if self.batch {
                self.scratch = Some(Scratch { buffer: buffer.clone(), gpu, free: at + bytes..end });
            }
        }
        // Use exact reservations near the end of the hot buffer.
        self.batch &= end <= HOT_BYTES - BATCH_BYTES;
        Some((buffer, at, gpu + at))
    }
}

/// Every new output needs its own UAV-to-indirect dependency. Only the
/// graphics recorder can retain compute bindings between rectangle draws.
fn clamp_into(
    list: &HostList,
    input: ClampInput,
    rect: Option<&mut crate::draw::State>,
) -> Option<(ID3D12Resource, u64)> {
    let _zone = larp_tracy::zone_fine!("indirect: clamp");
    let c = clamp()?;
    let id = list.id();
    // No TLS borrow across a host allocation or driver call. Failure
    // discards the cache, never publishing an uncharged budget as charged.
    let cached = Recording::take(id);
    let first = cached.is_none();
    let mut recording = cached.unwrap_or(Recording { id, budget: None, batch: true, scratch: None });
    let (dst, at, gpu) = recording.slot(list, input.output_bytes(), first)?;
    // Both paths read buffers and write only private buffers, never depth
    // textures or their twins. Flush pending title barriers in either case.
    if let Some(state) = rect {
        // The uniform rectangle branch returns before all budget accesses.
        // Do not even acquire the budget: that can emit a clear, transitions
        // and a close-time copy for a list consisting solely of these draws.
        assert!(matches!(input.constants[4] & !1, RECT_EXPAND_DRAW | RECT_EXPAND_INDEXED));
        list.note_gpu_commands(|| true);
        state.bind_rect_expansion(list, &c.root, &c.pso, &input.constants, [input.src_gpu, input.count_gpu], gpu);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
        // SAFETY: the expansion's sources and reserved output are live
        // through execution; its validated record count fits one row.
        unsafe { list.list.Dispatch(input.constants[2].div_ceil(RECORDS_PER_GROUP), 1, 1) };
    } else {
        let (budget, charge) = recording.charge(|| {
            let _zone = larp_tracy::zone_fine!("indirect: list budget");
            list.budget()
        })?;
        list.note_gpu_commands(|| true);
        input.record(c, &list.list, gpu, budget);
        if charge {
            list.budget_charged();
        }
    }
    crate::barriers::clamp_after(list, &dst);
    LAST.set(Some(recording));
    Some((dst, at))
}

fn valid_root(address: u64) -> bool {
    address != 0 && address.is_multiple_of(4)
}

/// Keep the root at the base when the shader's 32-bit offset spans the
/// entire range. Otherwise move the root to the first word.
fn clamp_address(base: u64, offset: u64, bytes: u64) -> Option<(u64, u32)> {
    if !valid_root(base) || !offset.is_multiple_of(4) {
        return None;
    }
    let end = offset.checked_add(bytes)?;
    base.checked_add(end)?;
    if end <= u64::from(u32::MAX) {
        Some((base, offset as u32))
    } else {
        Some((base + offset, 0))
    }
}

/// Resolve one pass's layout and SRVs once, before taking list scratch.
struct ClampInput {
    src_gpu: u64,
    count_gpu: u64,
    constants: [u32; 6],
    bytes: u64,
}

impl ClampInput {
    // Scratch must cover the maximum the shader can write. The GPU count
    // is unknown while recording. A split expands one record to six and
    // an indexed rectangle becomes a packed, non-indexed draw.
    fn output_bytes(&self) -> u64 {
        let flags = self.constants[4];
        if flags & IN_PARTS != 0 {
            SPLIT_BYTES
        } else if flags & RECT_EXPAND_INDEXED != 0 {
            u64::from(self.constants[2]) * 16
        } else {
            self.bytes
        }
    }

    fn new(
        (src, offset): (&ID3D12Resource, u64),
        count: Option<(&ID3D12Resource, u64)>,
        spec: (u32, u32, u32),
        how: u32,
    ) -> Option<Self> {
        use windows::core::Interface;
        let (kind, stride, records) = spec;
        let bytes = validate_layout(spec, offset, count.map(|(_, off)| off))?;
        if records == 0 {
            return None;
        }
        // SAFETY: a live D3D12 buffer resource.
        let base = unsafe { src.GetGPUVirtualAddress() };
        let (src_gpu, args_offset) = clamp_address(base, offset, bytes)?;
        let (count_gpu, count_offset) = if let Some((buf, off)) = count {
            let count_base = if buf.as_raw() == src.as_raw() {
                base
            } else {
                // SAFETY: the count buffer is live for this pass.
                unsafe { buf.GetGPUVirtualAddress() }
            };
            clamp_address(count_base, off, 4)?
        } else {
            (src_gpu, 0)
        };
        let flags = how | u32::from(count.is_some());
        let constants = [kind, stride, records, args_offset, flags, count_offset];
        Some(Self { src_gpu, count_gpu, constants, bytes })
    }

    fn record(
        self,
        c: &Clamp,
        l: &ID3D12GraphicsCommandList,
        dst_gpu: u64,
        budget: u64,
    ) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
        // SAFETY: an open list, our root signature and pipeline, live
        // source, count, scratch and budget buffers. The caller orders
        // the writes before the indirect fetch.
        unsafe {
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRootUnorderedAccessView(4, budget);
            l.SetComputeRoot32BitConstants(0, 6, self.constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, self.src_gpu);
            l.SetComputeRootShaderResourceView(2, self.count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.Dispatch(self.constants[2].div_ceil(RECORDS_PER_GROUP), 1, 1);
        }
    }
}

#[cfg(test)]
mod guarded_tests {
    use super::*;

    #[test]
    fn scratch_covers_every_output_even_with_a_count_buffer() {
        let input = |kind, stride, records, flags| ClampInput {
            src_gpu: 0x1000,
            count_gpu: 0x2000,
            constants: [kind, stride, records, 0, flags, 0],
            bytes: validate_layout((kind, stride, records), 0, Some(0)).unwrap(),
        };
        assert_eq!(input(2, 12, 1, IN_PARTS | FINAL_GATHER).output_bytes(), SPLIT_BYTES);
        assert_eq!(input(2, 12, 1, IN_PARTS | PAIRED).output_bytes(), SPLIT_BYTES);
        for count in [0, 1] {
            for n in [1, 63, 64, 65, PART * RECORDS_PER_GROUP] {
                let records = u64::from(n);
                assert_eq!(input(2, 28, n, count).output_bytes(), records * 28);
                assert_eq!(input(0, 32, n, RECT_EXPAND_DRAW | count).output_bytes(), records * 32);
                assert_eq!(input(1, 24, n, RECT_EXPAND_INDEXED | count).output_bytes(), records * 16);
            }
        }
    }

    #[test]
    fn batched_slots_are_disjoint_across_worker_handoffs() {
        let mut cursor = 0;
        let mut allocate = |bytes| {
            let at = cursor;
            cursor += bytes;
            Some(at)
        };
        let (a, len) = reserve(SPLIT_BYTES, true, &mut allocate).unwrap();
        let mut first = a..a + len;
        assert_eq!(take_range(&mut first, SPLIT_BYTES), Some(0));
        let (b, len) = reserve(16, true, &mut allocate).unwrap();
        let mut second = b..b + len;
        assert_eq!(first.end, second.start);
        for i in 1..16 {
            assert_eq!(take_range(&mut first, SPLIT_BYTES), Some(i * SPLIT_BYTES));
        }
        assert_eq!(take_range(&mut first, 4), None);
        for i in 0..72 {
            assert_eq!(take_range(&mut second, 16), Some(b + i * 16));
        }
        assert_eq!(take_range(&mut second, 16), None);
        assert_eq!(cursor, 2 * BATCH_BYTES);
    }

    #[test]
    fn medium_clamps_share_whole_reservations_with_exact_fallback() {
        for bytes in [80, 96, 128, 160, BATCH_BYTES / 4] {
            let mut requests = Vec::new();
            let mut free = 0..0;
            let mut cursor = 0;
            for i in 0..32 {
                let at = take_range(&mut free, bytes).unwrap_or_else(|| {
                    let (at, len) = reserve(bytes, true, |n| {
                        requests.push(n);
                        let at = cursor;
                        cursor += n;
                        Some(at)
                    }).unwrap();
                    free = at..at + len;
                    take_range(&mut free, bytes).unwrap()
                });
                assert_eq!(at, i * bytes);
            }
            assert!(requests.len() <= 8);
            assert!(requests.iter().all(|n| *n <= BATCH_BYTES && n % bytes == 0));
            assert_eq!(reserve(bytes, true, |n| (n == bytes).then_some(0)), Some((0, bytes)));
        }
        let large = BATCH_BYTES / 4 + 4;
        assert_eq!(reserve(large, true, Some), Some((large, large)));
    }

    #[test]
    fn failed_or_large_reservations_never_shorten_a_clamp() {
        let mut requests = Vec::new();
        let mut limited = |bytes| {
            requests.push(bytes);
            (bytes <= SPLIT_BYTES).then_some(128)
        };
        assert_eq!(reserve(16, true, &mut limited), Some((128, 16)));
        assert_eq!(reserve(16, false, &mut limited), Some((128, 16)));
        assert_eq!(reserve(BATCH_BYTES + 4, true, &mut limited), None);
        assert_eq!(requests, [BATCH_BYTES, 16, 16, BATCH_BYTES + 4]);
        assert_eq!(reserve::<()>(12, true, |_| None), None);
        let mut free = 16..88;
        for bad in [0, 1, 14, 76, u64::MAX - 3] {
            assert_eq!(take_range(&mut free, bad), None);
            assert_eq!(free, 16..88);
        }
        assert_eq!(take_range(&mut free, 72), Some(16));
    }

    #[test]
    fn scratch_only_recording_still_charges_the_first_real_clamp_once() {
        let mut rec = Recording { id: crate::host::fresh_id(), budget: None, batch: true, scratch: None };
        for bad in [None, Some(0), Some(3)] {
            assert_eq!(rec.charge(|| bad), None);
            assert_eq!(rec.budget, None);
        }
        assert_eq!(rec.charge(|| Some(0x4000)), Some((0x4000, true)));
        assert_eq!(rec.charge(|| unreachable!()), Some((0x4000, false)));
    }

    #[test]
    fn charged_budget_is_private_to_the_worker_and_recording() {
        let id = crate::host::fresh_id();
        let next = crate::host::fresh_id();
        LAST.set(Some(Recording { id, budget: Some(0x4000), batch: true, scratch: None }));
        std::thread::spawn(move || assert!(Recording::take(id).is_none())).join().unwrap();
        let hit = Recording::take(id).unwrap();
        assert_eq!(hit.budget, Some(0x4000));
        // A failed setup would leave the cache empty here.
        assert!(Recording::take(id).is_none());
        LAST.set(Some(hit));
        assert!(Recording::take(next).is_none());
        assert!(Recording::take(id).is_none());
    }

    #[test]
    fn clamp_roots_rebase_only_ranges_crossing_the_shader_offset_limit() {
        let base = 0x4000;
        let boundary = 1u64 << 32;
        assert_eq!(clamp_address(0, 4, 12), None);
        assert_eq!(clamp_address(base, boundary + 2, 4), None);
        assert_eq!(clamp_address(base, boundary - 16, 12), Some((base, 0xfffffff0)));
        assert_eq!(clamp_address(base, boundary - 12, 12), Some((base + boundary - 12, 0)));
        assert_eq!(clamp_address(base, boundary + 4, 4), Some((base + boundary + 4, 0)));
        assert_eq!(clamp_address(base + 1, 0, 4), None);
        assert_eq!(clamp_address(base, u64::MAX - 3, 4), None);
        assert_eq!(clamp_address(u64::MAX - 7, 4, 4), None);
    }

    #[test]
    fn aggregate_charge_matches_lane_saturation_even_on_budget_retries() {
        for shift in 0..=MOST_HEADROOM {
            let budget = BUDGET << shift;
            let work = RECORD_WORK << shift;
            for costs in [[0; 64], [1; 64], [work; 64], std::array::from_fn(|i| if i % 3 == 0 { work / 8 } else { 0 })] {
                let total = costs.iter().fold(0u32, |sum, &c| (sum + c).min(budget + 1));
                for before in [0, 1, budget / 2, budget - 64, budget - 1, budget] {
                    let next = if total <= budget - before { before + total } else { budget };
                    let by_lane = costs.iter().fold(before, |at, &c| (at + c).min(budget));
                    assert_eq!(next, by_lane);
                }
            }
        }
    }

    #[test]
    fn guarded_is_sorted_and_unique() {
        assert!(GUARDED.windows(2).all(|w| w[0] < w[1]), "GUARDED must be sorted for its binary search");
    }

    #[test]
    fn every_guarded_program_is_found() {
        assert!(guarded("b58eb3ca6ee46427"));
        // Runs in parts, not cut.
        assert!(!guarded("3592426e3e9142d8") && OVER.contains(&"3592426e3e9142d8"));
        for h in GUARDED {
            assert!(guarded(h), "{h}");
        }
        assert!(!guarded("0000000000000000"));
    }

    #[test]
    fn indirect_shared_range_checks_the_farther_end_and_narrow_aliases() {
        let spec = (0, 16, 1);
        let args = Buffer { base: 0x1000, width: 20, offset: 0 };
        let count = Buffer { offset: 16, ..args };
        assert_eq!(records(spec, args, Some(count)).unwrap().counter, Some(0x1010));
        assert!(records(spec, args, Some(Buffer { width: 19, ..count })).is_none());
        assert!(records(spec, args, Some(Buffer { offset: u64::MAX - 3, ..count })).is_none());
        let high = Buffer { base: u64::MAX - 19, ..args };
        assert!(records(spec, high, Some(Buffer { offset: 16, ..high })).is_none());
        assert!(records(spec, high, Some(Buffer { offset: 12, ..high })).is_some());
    }

    #[test]
    fn indirect_records_use_the_supplied_buffers_even_with_wider_aliases() {
        let args = Buffer { base: 0x10000, width: 76, offset: 64 };
        let count = Buffer { base: 0x20000, width: 8, offset: 4 };
        for kind in [2, 10] {
            let spec = (kind, 12, 1);
            let r = records(spec, args, Some(count)).unwrap();
            assert_eq!((r.address, r.bytes, r.counter), (0x10040, 12, Some(0x20004)));
            assert!(records(spec, Buffer { width: 75, ..args }, None).is_none());
            assert!(records(spec, Buffer { offset: 62, ..args }, None).is_none());
            assert!(records(spec, args, Some(Buffer { width: 7, ..count })).is_none());
            assert!(records(spec, args, Some(Buffer { offset: 2, ..count })).is_none());
            assert!(records((kind, 12, 2), args, Some(count)).is_none());
        }
        let end = Buffer { base: 0x2000, width: 16, offset: 16 };
        assert!(records((0, 16, 1), end, None).is_none());
        let empty = records((0, 16, 0), end, None).unwrap();
        assert_eq!((empty.address, empty.bytes), (0x2010, 0));
        assert!(records((0, 16, 0), Buffer { offset: 20, ..end }, None).is_none());
    }

    #[test]
    fn indirect_records_check_both_ends_and_preserve_64_bit_ranges() {
        let args = Buffer { base: 4096, width: u64::MAX, offset: 0 };
        let spec = (1, 24, 2);
        assert_eq!(records(spec, args, None).unwrap().bytes, 48);
        assert!(records((1, 16, 1), args, None).is_none());
        assert!(records((1, 21, 1), args, None).is_none());
        assert!(records(spec, Buffer { offset: u64::MAX - 3, ..args }, None).is_none());
        assert!(records(spec, Buffer { base: u64::MAX - 15, ..args }, None).is_none());
        assert!(records(spec, Buffer { base: u64::MAX - 15, offset: 16, ..args }, None).is_none());
        assert!(records(spec, args, Some(Buffer { base: u64::MAX - 3, ..args })).is_none());
        let big = (2, 16, 1 << 28);
        assert_eq!(records(big, args, None).unwrap().bytes, 1 << 32);
        assert_eq!(validate_layout(big, 0, None), None);
    }

    #[test]
    fn indirect_host_offsets_and_scratch_dispatch_must_fit() {
        assert!(aligned_offsets(0, Some(4)));
        assert!(!aligned_offsets(2, Some(4)));
        assert!(!aligned_offsets(4, Some(2)));
        let limit = PART * RECORDS_PER_GROUP;
        assert_eq!(validate_layout((2, 12, limit), 0, None), Some(u64::from(limit) * 12));
        assert_eq!(validate_layout((2, 12, limit + 1), 0, None), None);
        assert!(record_bytes((2, 12, limit + 1), 0, None).is_some());
    }

    #[test]
    fn guarded_dispatch_layout_preserves_padding_and_checks_offsets() {
        assert_eq!(validate_layout((2, 12, 1), 0, None), Some(12));
        assert_eq!(validate_layout((2, 16, 3), 4, Some(8)), Some(48));
        assert_eq!(validate_layout((2, 8, 1), 0, None), None);
        assert_eq!(validate_layout((2, 12, 1), 0, Some(2)), None);
        assert_eq!(validate_layout((2, 16, u32::MAX), 0, None), None);
    }

    #[test]
    fn guarded_programs_otherwise_run_unclamped() {
        // The guard matters only where `bounded` would run the record as made.
        for h in GUARDED {
            assert!(bounded(h).is_some(), "{h} is already executed in parts");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_parts_round_up_and_preserve_the_full_clamp_limit() {
        assert_eq!(parts_for_groups(0), SPLIT);
        assert_eq!(parts_for_groups(65_535), 1);
        assert_eq!(parts_for_groups(65_536), 2);
        for n in 1..=SPLIT {
            let edge = u64::from(n * PART);
            assert_eq!(parts_for_groups(edge - 1), n);
            assert_eq!(parts_for_groups(edge), n);
            assert_eq!(parts_for_groups(edge + 1), (n + 1).min(SPLIT));
        }
        assert_eq!(parts_for_groups(u64::MAX), SPLIT);
    }

    #[test]
    fn a_grid_that_one_part_holds_is_not_split() {
        // The binned trace of the reflections, a tile list, a half-rate shadow trace.
        let parts = |w, h| ["6d7fe7745ab9c6d8", "03e3e26783a5799b", "ffd9788ba9fec033"].map(|p| grid_parts(p, [w, h]));
        assert_eq!(parts(1920, 1080), [Some(1), Some(1), Some(1)]);
        assert_eq!(parts(2293, 960), [Some(2), Some(1), Some(1)]); // 3440x1440, Quality
        assert_eq!(parts(2560, 1440), [Some(2), Some(1), Some(1)]);
        assert_eq!(parts(2957, 1663), [Some(3), Some(2), Some(1)]); // 2160p, Ultra Quality
        assert_eq!(parts(3840, 2160), [Some(4), Some(2), Some(1)]);
        assert_eq!(parts(5120, 2160), [Some(6), Some(3), Some(2)]);
        // By content, unknown, or no grid: all the parts, as before.
        assert_eq!(grid_parts("559d9f0184e15fe3", [1280, 720]), None);
        assert_eq!(grid_parts("9a33a94e28209a2e", [1280, 720]), None);
        assert_eq!(grid_parts("6d7fe7745ab9c6d8", [0, 720]), None);
        assert_eq!(fitting_parts("6d7fe7745ab9c6d8", None), None);
        // Whatever has a grid is one of the split programs, and what the comments of the table say.
        for &hash in OVER {
            let at_2160p = pixels_a_group(hash).map(|n| 3840 * 2160 / n);
            assert!(matches!(at_2160p, None | Some(64_800 | 129_600 | 259_200)), "{hash}");
        }
        assert_eq!(OVER.iter().filter(|h| pixels_a_group(h).is_some()).count(), 52);
    }

    #[test]
    fn adaptive_lists_use_the_current_render_grid() {
        // Revisit a smaller grid after an ultrawide one. Neither the
        // display nor a previous dispatch sets the bound.
        for (w, h, x, y, gather, decal) in [
            (1280, 720, 80, 45, 1, 1),
            (1920, 1080, 120, 68, 1, 1),
            (1920, 1089, 120, 69, 2, 1),
            (2560, 1440, 160, 90, 2, 1),
            (3440, 1440, 215, 90, 3, 2),
            (3840, 2160, 240, 135, 4, 2),
            (3840, 2176, 240, 136, 4, 2),
            (5120, 2160, 320, 135, 6, 3),
            (7680, 4320, 480, 270, 6, 6),
            (1279, 719, 80, 45, 1, 1),
        ] {
            let tiles = u64::from(x) * u64::from(y);
            let groups = gather_groups((w, h), (x, y), tiles * 8).unwrap();
            assert_eq!(groups, tiles * 8);
            assert_eq!(parts_for_groups(groups), gather, "{w}x{h}");
            let groups = decal_groups((w, h), tiles * 16, tiles * 64).unwrap();
            assert_eq!(groups, tiles * 4);
            assert_eq!(parts_for_groups(groups), decal, "{w}x{h}");
        }
        assert_eq!(decal_groups((1920, 1080), 32_400 * 4, 32_400 * 16), Some(32_400));
        assert_eq!(decal_groups((2048, 2048), 65_536 * 4, 65_536 * 16), Some(65_536));
    }

    #[test]
    fn adaptive_lists_require_matching_capacities() {
        assert_eq!(gather_groups((0, 720), (0, 45), 0), None);
        assert_eq!(gather_groups((1280, 720), (45, 80), 28_800), None);
        assert_eq!(gather_groups((1280, 720), (80, 45), 65_280), None);
        assert_eq!(gather_groups((1280, 720), (80, 45), 14_400), None);
        assert_eq!(decal_groups((1280, 0), 0, 0), None);
        assert_eq!(decal_groups((1280, 720), 14_400 * 4, 14_399 * 16), None);
        assert_eq!(decal_groups((1280, 720), 14_400 * 4 + 1, 14_400 * 16), None);
        assert_eq!(decal_groups((u32::MAX, u32::MAX), 4, 16), None);
    }

    #[test]
    fn adaptive_split_is_opt_in_and_requires_a_known_one_dimensional_list() {
        for &hash in OVER {
            let (shape, layout) = match hash {
                "2dc364df5d3278b8" | "940c2635dc1312f4" => ([8, 4, 1], TileList::Gather),
                "1f1fbd86759b3da2" | "b96880482a17f632" => ([64, 1, 1], TileList::DecalReduce),
                "c4183d3cbee28e8e" | "e4a9f58e3acfcf7b" => ([64, 1, 1], TileList::DecalResolve),
                _ => {
                    for shape in [[8, 4, 1], [64, 1, 1], [8, 8, 1]] {
                        assert_eq!(active_parts(true, hash, Some(shape), |_| unreachable!()), SPLIT);
                    }
                    continue;
                }
            };
            assert_eq!(active_parts(false, hash, Some(shape), |_| unreachable!()), SPLIT);
            assert_eq!(active_parts(true, hash, Some(shape), |_| None), SPLIT);
            for other in [None, Some([8, 4, 2]), Some([1, 64, 1])] {
                assert_eq!(active_parts(true, hash, other, |_| unreachable!()), SPLIT);
            }
            for (groups, expected) in [(65_280, 1), (115_200, 2), (345_600, SPLIT)] {
                let n = active_parts(true, hash, Some(shape), |actual| {
                    assert_eq!(actual, layout);
                    Some(groups)
                });
                assert_eq!(n, expected, "{hash}");
            }
        }
        for hash in ["9a33a94e28209a2f", "unknown"] {
            assert_eq!(active_parts(true, hash, Some([8, 4, 1]), |_| unreachable!()), SPLIT);
        }
    }

    #[test]
    fn paired_parts_hold_every_group_in_half_the_records() {
        assert_eq!(parts_to_run(SPLIT, false), (SPLIT, 0));
        assert_eq!(parts_to_run(SPLIT, true), (SPLIT / 2, PAIRED_BASE));
        for active in 1..=SPLIT {
            let (records, bit) = parts_to_run(active, true);
            assert!((active * PART).div_ceil(2) <= records * PART, "{active}");
            // The group numbers of the last record leave the bit alone.
            assert_eq!((records * PART) & bit, 0);
        }
        // The bit the clamp's source reads, and no other mode's.
        assert!(SOURCE.contains(&format!("(has_count & {PAIRED}u) != 0 ? (groups.x + 1u) / 2u")));
        assert_eq!(PAIRED & (1 | IN_PARTS | FINAL_GATHER | 8 | RECT_EXPAND_DRAW | RECT_EXPAND_INDEXED), 0);
    }

    #[test]
    fn indexed_bounds_match_both_tables_and_reject_prefix_collisions() {
        for &(hash, bound) in BOUNDED {
            assert_eq!(bounded(hash), Some(bound), "{hash}");
        }
        for hash in OVER.iter().copied().chain(BOUNDED.iter().map(|p| p.0)) {
            let collision = format!("{}!", &hash[..15]);
            assert_eq!(bounded(&collision), Some(Bound::Unread));
        }
        for hash in ["", "71883e40", "df3aef23e6df0b240", "DF3AEF23E6DF0B24"] {
            assert_eq!(bounded(hash), Some(Bound::Unread));
        }
    }

    #[test]
    fn over_table_is_sorted_disjoint_and_splits_4k_passes() {
        assert!(OVER.windows(2).all(|pair| pair[0] < pair[1]), "OVER must be strictly sorted");
        // The original eleven, Wave 12E's 46, VODKA #4224's three and the binned reflections' eight.
        assert_eq!(OVER.len(), 68);
        for &h in OVER {
            assert_eq!(h.len(), 16, "{h}");
            assert!(h.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()), "{h}");
            assert_eq!(bounded(h), None, "{h} must split in parts");
            assert!(BOUNDED.binary_search_by(|(b, _)| (*b).cmp(h)).is_err(), "{h} in both OVER and BOUNDED");
            assert!(!guarded(h), "{h} in both OVER and GUARDED");
        }
        for h in ["0f303afc7d91c03a", "1a90e86251be0059", "731a39171b568298"] {
            assert_eq!(bounded(h), None, "{h}");
        }
    }

    #[test]
    fn both_final_gathers_split_through_native_5k2k() {
        assert!(OVER.windows(2).all(|pair| pair[0] < pair[1]));
        for hash in ["2dc364df5d3278b8", "940c2635dc1312f4"] {
            assert_eq!(bounded(hash), None, "{hash}");
            assert_eq!(split_flags(hash), IN_PARTS | FINAL_GATHER);
        }
        for hash in OVER {
            if !matches!(*hash, "2dc364df5d3278b8" | "940c2635dc1312f4") {
                assert_eq!(split_flags(hash), IN_PARTS);
            }
        }
        for (width, height, parts) in [
            (2560u32, 1440u32, 2),
            (2400, 1728, 2),
            (2480, 1792, 3),
            (2560, 1856, 3),
            (2960, 1664, 3),
            (3440, 1440, 3),
            (2960, 2144, 4),
            (5120, 1440, 4),
            (3840, 2160, 4),
            (3840, 2176, 4), // padded to 136 tile rows
            (5120, 2160, 6),
            (5120, 2176, 6),
        ] {
            let groups = width.div_ceil(16) * height.div_ceil(16) * 8;
            assert_eq!(groups.div_ceil(PART), parts, "{width}x{height}");
            assert!(groups <= SPLIT * PART, "{width}x{height}");
        }
    }

    // #904 (rinsrevenge): check the proposed eight parts against actual
    // render grids. A display resolution alone does not give the group count.
    #[test]
    fn final_gather_capacity_depends_on_render_grid_and_checkerboarding() {
        for (width, height, parts) in [
            (5120u32, 1440u32, 4), // 7680x2160 at 2/3 scale (#508)
            (3840, 2400, 5),
            (5120, 2160, 6),
            (7680, 2160, 8),
            (7680, 2176, 8), // padded to 136 rows
            (7680, 4320, 16),
        ] {
            let tiles = width.div_ceil(16) * height.div_ceil(16);
            assert_eq!((tiles * 8).div_ceil(PART), parts, "{width}x{height}");
            // At four groups per tile, even the padded 32:9 grid fits
            // today's split wherever the unsplit one-group tile passes fit.
            assert_eq!(tiles <= PART, parts <= 8);
            assert_eq!(tiles * 4 <= SPLIT * PART, parts <= 8);
        }
    }

    #[test]
    fn headroom_defaults_to_one_and_is_bounded() {
        assert_eq!(parse_headroom(None), DEFAULT_HEADROOM);
        assert_eq!(parse_headroom(Some("")), DEFAULT_HEADROOM);
        assert_eq!(parse_headroom(Some("x")), DEFAULT_HEADROOM);
        assert_eq!(parse_headroom(Some("0")), 0);
        assert_eq!(parse_headroom(Some("2")), 2);
        assert_eq!(parse_headroom(Some("9")), MOST_HEADROOM);
        let off = clamp_source_with(SPLIT, 0);
        assert!(off.contains("static const uint BUDGET = 134217728u;"));
        assert!(off.contains("static const uint RECORD_WORK = 67108864u;"));
        assert!(!SOURCE.contains("1u << 26"));
        let most = clamp_source_with(SPLIT, MOST_HEADROOM);
        assert!(most.contains(&format!("static const uint BUDGET = {}u;", 1u32 << 30)));
        assert!(most.contains(&format!("static const uint RECORD_WORK = {}u;", 1u32 << 29)));
        // The clamp adds a record's cost to a total below the budget.
        assert!(u64::from(BUDGET << MOST_HEADROOM) * 2 <= u64::from(u32::MAX) + 1);
    }

    #[test]
    fn split_records_fit_the_host_signature_and_scratch() {
        assert_eq!(PART, 65_535);
        assert_eq!(SPLIT_BYTES, 72);
        assert_eq!(BUDGET, 1 << 27);
        let source = clamp_source(SPLIT);
        assert!(source.contains(&format!("static const uint SPLIT = {SPLIT}u;")));
        assert!(source.contains("static const uint GROUPS = 1u << 20;"));
        assert!(source.contains(&format!("static const uint BUDGET = {}u;", BUDGET << headroom())));
        assert_eq!(SPLIT * PART, 393_210);
        assert_eq!(SPLIT * PART / 8, 49_151);
        assert_eq!(Some(PART_BYTES as u32), min_stride(2));
        assert_eq!(validate_layout((2, PART_BYTES as u32, SPLIT), 0, None), Some(SPLIT_BYTES));
        assert_eq!(SPLIT_BYTES, size_of::<[[u32; 3]; SPLIT as usize]>() as u64);
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a physical AMD D3D12 adapter"]
    fn amd_hardware_clamp_readback() -> windows::core::Result<()> {
        let device = crate::host::amd_test_device()?;
        let (records, words) = amd_readback::<{ SPLIT as usize }>(&device, 345_600, 0)?;
        assert_eq!(records, [PART, PART, PART, PART, PART, 17_925].map(|x| [x, 1, 1]));
        assert_eq!(words[0], 345_600 * 64);
        assert_eq!(words[5], 0);

        let (records, words) = amd_readback::<4>(&device, 2 * PART + 7, 0)?;
        assert_eq!(records, [[PART, 1, 1], [PART, 1, 1], [7, 1, 1], [0, 1, 1]]);
        assert_eq!(words[0], (2 * PART + 7) * 64);

        let (records, words) = amd_readback::<4>(&device, 230_400, 0)?;
        assert_eq!(records, [PART, PART, PART, 33_795].map(|x| [x, 1, 1]));
        assert_eq!(words[0], 230_400 * 64);
        assert_eq!(words[5], 0);

        // Compare the same 480 x 136 full-rate request with #904's eight
        // parts, on isolated buffers only. Never execute the generated work.
        let groups = 480 * 136 * 8;
        let (records, words) = amd_readback::<4>(&device, groups, 0)?;
        assert_eq!(records, [PART, 0, 0, 0].map(|x| [x, 1, 1]));
        assert_eq!(words[0], PART * 64);
        assert_eq!(words[5], 1);

        let cost = groups * 64;
        let (records, words) = amd_readback::<8>(&device, groups, BUDGET - cost)?;
        assert_eq!(records, [PART, PART, PART, PART, PART, PART, PART, 63_495].map(|x| [x, 1, 1]));
        assert_eq!(words[0], BUDGET);
        assert_eq!(words[5], 0);

        let (records, words) = amd_readback::<8>(&device, groups, BUDGET - cost + 1)?;
        assert_eq!(records, [[0; 3]; 8]);
        assert_eq!(words[0], BUDGET);
        assert_eq!(words[5], 1);
        Ok(())
    }

    #[cfg(windows)]
    fn amd_readback<const N: usize>(
        device: &ID3D12Device,
        groups: u32,
        spent: u32,
    ) -> windows::core::Result<([[u32; 3]; N], [u32; 10])> {
        use crate::host::transition;
        use std::time::{Duration, Instant};
        use windows::core::Interface;

        let clamp = if N == SPLIT as usize {
            make_for(device)?
        } else {
            make_from(device, &clamp_source(N as u32))?
        };
        let split_bytes = N as u64 * PART_BYTES;
        // Only four tiny committed buffers. No global host, pools, or presentation.
        let buffer = |kind, bytes, state| -> windows::core::Result<ID3D12Resource> {
            let mut desc = crate::poolheap::buffer_desc(bytes);
            if kind != D3D12_HEAP_TYPE_DEFAULT {
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
            }
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let mut resource = None;
            // SAFETY: the heap, buffer description and out pointer live through creation.
            unsafe {
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut resource,
                )?
            };
            resource.ok_or_else(windows::core::Error::empty)
        };
        const BUDGET_BYTES: u64 = 10 * 4;
        let upload = buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            PART_BYTES + BUDGET_BYTES,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        let budget = buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            BUDGET_BYTES,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        let dst = buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            split_bytes,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let back = buffer(
            D3D12_HEAP_TYPE_READBACK,
            split_bytes + BUDGET_BYTES,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
        // SAFETY: the upload holds one argument and ten initialized budget words.
        // All resources stay alive through submission and fence completion.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, Some(&D3D12_RANGE::default()), Some(&mut ptr))?;
            ptr.cast::<[u32; 3]>().write_unaligned([groups, 1, 1]);
            let mut initial = [0u32; 10];
            initial[0] = spent;
            ptr.cast::<u8>().add(PART_BYTES as usize).cast::<[u32; 10]>().write_unaligned(initial);
            upload.Unmap(0, None);

            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: direct,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(direct)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, direct, &allocator, None)?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            list.CopyBufferRegion(&budget, 0, &upload, PART_BYTES, BUDGET_BYTES);
            list.ResourceBarrier(&[transition(&budget, D3D12_RESOURCE_STATE_COPY_DEST, uav)]);
            // One clamp group only. The generated indirect records are never executed.
            let input = ClampInput::new(
                (&upload, 0),
                None,
                (2, PART_BYTES as u32, 1),
                split_flags("2dc364df5d3278b8"),
            ).unwrap();
            input.record(&clamp, &list, dst.GetGPUVirtualAddress(), budget.GetGPUVirtualAddress());
            list.ResourceBarrier(&[
                transition(&dst, uav, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&budget, uav, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            list.CopyBufferRegion(&back, 0, &dst, 0, split_bytes);
            list.CopyBufferRegion(&back, split_bytes, &budget, 0, BUDGET_BYTES);
            list.Close()?;
            queue.ExecuteCommandLists(&[Some(list.cast()?)]);
            queue.Signal(&fence, 1)?;
            let start = Instant::now();
            while fence.GetCompletedValue() < 1 {
                assert!(
                    start.elapsed() < Duration::from_secs(10),
                    "AMD clamp fence timed out"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            device.GetDeviceRemovedReason()?;

            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped))?;
            let records = mapped.cast::<[[u32; 3]; N]>().read_unaligned();
            let words = mapped
                .cast::<u8>()
                .add(split_bytes as usize)
                .cast::<[u32; 10]>()
                .read_unaligned();
            back.Unmap(0, Some(&D3D12_RANGE::default()));
            eprintln!("AMD clamp readback parts={N} groups={groups} spent={spent}: {records:?}, budget {words:?}");
            let probe = cfg!(feature = "diagnostics");
            assert_eq!(words[3], if probe { groups } else { 0 });
            assert_eq!(words[4], u32::from(probe && groups > N as u32 * PART));
            assert_eq!(words[6], 1);
            Ok((records, words))
        }
    }

    // Adapted from larpcity/larp via KleynArt's #601. Read the real clamp
    // output so a shader regression cannot pass by matching a CPU model.
    fn split_on_card(given: [u32; 3]) -> [[u32; 3]; SPLIT as usize] {
        split_on_card_for("2dc364df5d3278b8", given)
    }

    fn split_on_card_for(hash: &str, given: [u32; 3]) -> [[u32; 3]; SPLIT as usize] {
        split_on_card_as(hash, given, false)
    }

    fn split_on_card_as(hash: &str, given: [u32; 3], paired: bool) -> [[u32; 3]; SPLIT as usize] {
        use crate::hostmem::Pool;

        let host = host().expect("D3D12 host");
        let (src, data) = host.upload_buffer(Pool::Upload, PART_BYTES).unwrap();
        // SAFETY: the mapped upload buffer holds one dispatch record.
        unsafe { data.cast::<[u32; 3]>().write_unaligned(given) };
        let clamp = host.new_list().unwrap();
        let (dst, at) = bound_split(&clamp, (&src, 0), hash, paired).unwrap();
        clamp.close();
        host.execute(&[&clamp]);

        let back = host.read_back_buffer(Pool::ReadBack, SPLIT_BYTES).unwrap();
        let copy = host.new_list().unwrap();
        // SAFETY: the clamp has completed and both ranges cover SPLIT records.
        unsafe { copy.list.CopyBufferRegion(&back, 0, &dst, at, SPLIT_BYTES) };
        copy.note_gpu_work();
        copy.close();
        host.execute(&[&copy]);
        // SAFETY: execute waits for the copy. Read the mapped records before unmapping.
        let records = unsafe {
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped)).unwrap();
            let records = mapped.cast::<[[u32; 3]; SPLIT as usize]>().read_unaligned();
            back.Unmap(0, Some(&D3D12_RANGE::default()));
            records
        };
        clamp.release();
        copy.release();
        records
    }

    #[test]
    #[ignore = "requires D3D12 to read back budget-free rectangle expansions"]
    fn rectangle_roots_survive_repeated_expansions_and_a_late_charging_clamp() {
        use crate::hostmem::Pool;

        let host = host().expect("D3D12 host");
        let records = [[3u32, 2, 6, 77, 8], [9, 1, 12, 66, 7], [6, 3, 0, 55, 9]];
        let (src, data) = host.upload_buffer(Pool::Upload, 60).unwrap();
        let back = host.read_back_buffer(Pool::ReadBack, 48).unwrap();
        // SAFETY: three complete indexed records in the mapped upload.
        unsafe { data.cast::<[[u32; 5]; 3]>().write_unaligned(records) };
        let list = host.new_list().unwrap();
        let mut state = crate::draw::State::default();
        state.reset(std::ptr::null());
        let mut slots = Vec::new();
        for i in 0..3 {
            let (dst, at, stride) = expand_rect_draw(&list, &mut state, (&src, i * 20), None, 1, 20, 1).unwrap();
            assert_eq!(stride, 16);
            slots.push((dst, at));
            let rec = Recording::take(list.id()).unwrap();
            assert_eq!(rec.budget.is_some(), i == 2);
            LAST.set(Some(rec));
            if i == 1 {
                bound_split(&list, (&src, 0), "test", false).unwrap();
                state.host_compute_lost();
            }
        }
        list.close();
        host.execute(&[&list]);
        let copy = host.new_list().unwrap();
        for (i, (dst, at)) in slots.iter().enumerate() {
            // SAFETY: distinct output records from the completed submission.
            unsafe { copy.list.CopyBufferRegion(&back, i as u64 * 16, dst, *at, 16) };
        }
        copy.note_gpu_work();
        copy.close();
        host.execute(&[&copy]);
        // SAFETY: all 48 bytes were copied and the fence has completed.
        let actual = unsafe {
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped)).unwrap();
            let data = mapped.cast::<[[u32; 4]; 3]>().read_unaligned();
            back.Unmap(0, Some(&D3D12_RANGE::default()));
            data
        };
        copy.release();
        list.release();
        assert_eq!(actual, [[6, 2, 12, 8], [18, 1, 24, 7], [12, 3, 0, 9]]);
    }

    #[test]
    #[ignore = "requires D3D12 to read back consecutive clamped records"]
    fn batched_clamps_preserve_records_across_refill_and_reset() {
        use crate::hostmem::Pool;

        const N: usize = 18;
        let host = host().expect("D3D12 host");
        let (src, data) = host.upload_buffer(Pool::Upload, N as u64 * PART_BYTES).unwrap();
        let back = host.read_back_buffer(Pool::ReadBack, N as u64 * SPLIT_BYTES).unwrap();
        let list = host.new_list().unwrap();
        for round in 0..2 {
            if round != 0 {
                list.reset();
            }
            let mut slots = Vec::new();
            for i in 0..N {
                let groups = PART + 1 + i as u32 + round;
                // SAFETY: one distinct mapped record, previous submission complete.
                unsafe { data.cast::<[u32; 3]>().add(i).write_unaligned([groups, 1, 1]) };
                let slot = bound_split(&list, (&src, i as u64 * PART_BYTES), "test", false).unwrap();
                assert_eq!(slot.1, i as u64 * SPLIT_BYTES);
                slots.push(slot);
            }
            list.close();
            host.execute(&[&list]);
            let copy = host.new_list().unwrap();
            for (i, (dst, at)) in slots.iter().enumerate() {
                // SAFETY: copy each full output after the clamp submission completed.
                unsafe { copy.list.CopyBufferRegion(&back, i as u64 * SPLIT_BYTES, dst, *at, SPLIT_BYTES) };
            }
            copy.note_gpu_work();
            copy.close();
            host.execute(&[&copy]);
            // SAFETY: execute waited for all N copies. No generated work is executed.
            let records = unsafe {
                let mut mapped = std::ptr::null_mut();
                back.Map(0, None, Some(&mut mapped)).unwrap();
                let data = mapped.cast::<[[[u32; 3]; SPLIT as usize]; N]>().read_unaligned();
                back.Unmap(0, Some(&D3D12_RANGE::default()));
                data
            };
            for (i, parts) in records.into_iter().enumerate() {
                assert_eq!(parts, [PART, 1 + i as u32 + round, 0, 0, 0, 0].map(|x| [x, 1, 1]));
            }
            copy.release();
        }
        list.release();
    }

    #[test]
    #[ignore = "requires D3D12 to run the clamp and read back its records"]
    fn water_resolve_records_preserve_every_group_at_native_4k() {
        for (tiles, expected) in [
            (16_383, [65_532, 0, 0, 0, 0, 0]),
            (16_384, [PART, 1, 0, 0, 0, 0]),
            (240 * 135, [PART, 64_065, 0, 0, 0, 0]),
            (240 * 136, [PART, 65_025, 0, 0, 0, 0]),
        ] {
            let records = split_on_card_for("9a33a94e28209a2f", [4 * tiles, 1, 1]);
            assert_eq!(records, expected.map(|x| [x, 1, 1]));
        }
    }

    #[test]
    #[ignore = "requires D3D12 to run the clamp and read back its records"]
    fn the_card_writes_half_the_groups_for_pairs() {
        for (given, expected) in [
            (0, [0, 0, 0, 0, 0, 0]),
            (8, [4, 0, 0, 0, 0, 0]),
            (9, [5, 0, 0, 0, 0, 0]),
            (115_200, [57_600, 0, 0, 0, 0, 0]),
            (2 * PART + 2, [PART, 1, 0, 0, 0, 0]),
            (259_200, [PART, 64_065, 0, 0, 0, 0]),
            (393_210, [PART, PART, PART, 0, 0, 0]),
            // Beyond capacity: half of the one dispatch left.
            (u32::MAX, [32_768, 0, 0, 0, 0, 0]),
        ] {
            let records = split_on_card_as("2dc364df5d3278b8", [given, 1, 1], true);
            assert_eq!(records, expected.map(|x| [x, 1, 1]), "{given}");
        }
    }

    #[test]
    #[ignore = "requires D3D12 to run the clamp and read back its records"]
    fn the_card_writes_every_group_into_one_part() {
        for (given, expected) in [
            (0, [0, 0, 0, 0, 0, 0]),
            (1, [1, 0, 0, 0, 0, 0]),
            (PART, [PART, 0, 0, 0, 0, 0]),
            (PART + 1, [PART, 1, 0, 0, 0, 0]),
            (131_070, [PART, PART, 0, 0, 0, 0]),
            (131_071, [PART, PART, 1, 0, 0, 0]),
            (16_384 * 8, [PART, PART, 2, 0, 0, 0]),
            (153_920, [PART, PART, 22_850, 0, 0, 0]),
            (3 * PART, [PART, PART, PART, 0, 0, 0]),
            (3 * PART + 1, [PART, PART, PART, 1, 0, 0]),
            (259_200, [PART, PART, PART, 62_595, 0, 0]),
            (262_140, [PART, PART, PART, PART, 0, 0]),
            (262_141, [PART, PART, PART, PART, 1, 0]),
            (345_600, [PART, PART, PART, PART, PART, 17_925]),
            (393_210, [PART; 6]),
            // Beyond capacity the original single-dispatch clamp still applies.
            (393_211, [PART, 0, 0, 0, 0, 0]),
            (u32::MAX, [PART, 0, 0, 0, 0, 0]),
        ] {
            assert_eq!(split_on_card([given, 1, 1]), expected.map(|x| [x, 1, 1]), "{given}");
        }
        // Multi-dimensional dispatches must never opt into the extended X range.
        let mut expected = [[0, 2, 1]; SPLIT as usize];
        expected[0][0] = PART;
        assert_eq!(split_on_card([PART + 1, 2, 1]), expected);
    }

    #[test]
    fn expand_rect_vertices_scales_three_to_six() {
        assert_eq!(expand_rect_vertices(0), 0);
        assert_eq!(expand_rect_vertices(1), 0);
        assert_eq!(expand_rect_vertices(2), 0);
        assert_eq!(expand_rect_vertices(3), 6);
        assert_eq!(expand_rect_vertices(6), 12);
        assert_eq!(expand_rect_vertices(9), 18);
        assert_eq!(expand_rect_vertices(300), 600);
        assert_eq!(expand_rect_vertices(u32::MAX), u32::MAX);
    }

    #[test]
    fn validate_layout_accepts_draw_and_indexed_rect_expand() {
        assert_eq!(validate_layout((0, 16, 4), 0, None), Some(64));
        assert_eq!(validate_layout((1, 20, 4), 4, Some(8)), Some(80));
        assert_eq!(validate_layout((0, 12, 1), 0, None), None);
        assert_eq!(validate_layout((1, 16, 1), 0, None), None);
        assert_eq!(validate_layout((0, 16, 1), 2, None), None);
        assert_eq!(validate_layout((0, 16, 1), 0, Some(2)), None);
    }

    #[test]
    fn indirect_clamp_source_compiles_with_rect_expand() {
        let source = clamp_source(SPLIT);
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: the HLSL source and entry strings live through the call.
        let res = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("clamp"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = res {
            let msg = errors.map(|b| {
                // SAFETY: valid D3DBlob memory.
                let slice = unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()) };
                String::from_utf8_lossy(slice).into_owned()
            });
            panic!("indirect SOURCE failed to compile ({e}): {msg:?}");
        }
        assert!(code.is_some());
    }
}
