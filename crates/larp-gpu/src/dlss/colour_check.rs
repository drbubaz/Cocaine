//! Diagnostics (`LARP_DLSS_COLOUR_CHECK=1`, off by default): what the colour
//! the title hands DLSS holds that a lit picture should not. A pass over the
//! render area, ahead of the cleaning ([`super::sanitize`]), counts the texels
//! with a NaN, with an infinity, with a negative channel, with one at the top
//! of the format, and the lone dark ones in a bright surface, and keeps one of
//! each kind and quarter of the picture's height, with its place and colour.
//!
//! The counts go into memory the CPU maps and are read once the card is done
//! with the frame, some frames later: nothing waits for them. Every
//! [`SAID_EVERY`] frames one line says what was found since the last, also when
//! that is nothing.

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{Interface, s};

use super::sanitize::{Pass, acquire_heap, float_format, make_pass};

/// Frames whose counts can be on their way; one that finds no room goes uncounted.
const SLOTS: usize = 8;
/// Counted frames between two lines.
const SAID_EVERY: u32 = 240;
/// What is counted, in the order of the shader's bits.
const KINDS: [&str; 5] = ["NaN", "infinite", "negative", "at the top of the format", "lone dark"];
/// Parts of the picture's height, from the top.
const QUARTERS: usize = 4;
/// Dwords of a kind in a quarter: its texels, one's place (x | y << 16) and its colour.
const ENTRY: usize = 5;
/// The dword of a slot that says the pass ran, behind the entries.
const RAN: usize = KINDS.len() * QUARTERS * ENTRY;
const SLOT_DWORDS: usize = RAN + 1;

const GROUP: u32 = 8;
const ROOT: &str = "RootConstants(num32BitConstants=2, b0), DescriptorTable(SRV(t0, numDescriptors=1)), UAV(u0)";

const SOURCE: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
};
Texture2D<float4> colour : register(t0);
RWByteAddressBuffer found : register(u0);

groupshared uint seen[KINDS];
groupshared uint place[KINDS];

bool finite(float3 v)
{
    return all((asuint(v) & 0x7f800000u) != 0x7f800000u);
}

// The light of the texel at `at`; 0 of a broken one and outside the picture.
float light(int2 at)
{
    float3 v = 0.0;
    if (all(at >= 0) && all(at < int2(width, height)))
        v = colour.Load(int3(at, 0)).rgb;
    return finite(v) ? dot(max(v, 0.0), float3(0.2126, 0.7152, 0.0722)) : 0.0;
}

// A dot of up to three texels across in a bright surface: less than an eighth
// of the light of each of the eight texels two away. The floor leaves out the
// noise of a dark picture.
bool lone_dark(int2 at)
{
    float least = 1e30;
    [unroll] for (uint i = 0; i < 9; i++)
    {
        if (i != 4)
            least = min(least, light(at + 2 * (int2(i % 3, i / 3) - 1)));
    }
    return least > 8.0 * max(light(at), 1.0 / 256.0);
}

[RootSignature(LARP_CHECK_ROOT)]
[numthreads(8, 8, 1)]
void larp_dlss_colour_check(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    if (index < KINDS)
    {
        seen[index] = 0u;
        place[index] = 0xffffffffu;
    }
    GroupMemoryBarrierWithGroupSync();
    if (id.x < width && id.y < height)
    {
        float3 v = colour.Load(int3(id.xy, 0)).rgb;
        uint kinds = 0u;
        if (finite(v))
        {
            kinds |= any(v < 0.0) ? 4u : 0u;
            // The highest of an 11:11:10 float's blue; a half's is 65504.
            kinds |= any(v >= 64512.0) ? 8u : 0u;
            kinds |= lone_dark(int2(id.xy)) ? 16u : 0u;
        }
        else
        {
            kinds = any((asuint(v) & 0x7fffffffu) > 0x7f800000u) ? 1u : 2u;
        }
        [unroll] for (uint k = 0; k < KINDS; k++)
        {
            if ((kinds & (1u << k)) != 0u)
            {
                InterlockedAdd(seen[k], 1u);
                InterlockedMin(place[k], id.x | id.y << 16);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // One add per group and kind, and none where a group found nothing: the
    // counts are across the bus.
    if (index < KINDS && seen[index] != 0u)
    {
        uint quarter = min(group.y * 8u * QUARTERS / height, QUARTERS - 1u);
        uint at = (index * QUARTERS + quarter) * ENTRY_BYTES;
        uint before;
        found.InterlockedAdd(at, seen[index], before);
        if (before == 0u)
        {
            uint2 texel = uint2(place[index] & 0xffffu, place[index] >> 16);
            found.Store4(at + 4u, uint4(place[index], asuint(colour.Load(int3(texel, 0)).rgb)));
        }
    }
    if (all(group == 0u) && index == 0u)
        found.Store(RAN_AT, 1u);
}
"#;

fn source() -> String {
    format!(
        "#define LARP_CHECK_ROOT \"{ROOT}\"\n#define KINDS {}\n#define QUARTERS {QUARTERS}u\n#define ENTRY_BYTES {}u\n\
         #define RAN_AT {}u\n{SOURCE}",
        KINDS.len(),
        ENTRY * 4,
        RAN * 4,
    )
}

/// Whether the colour is checked (`LARP_DLSS_COLOUR_CHECK=1`).
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::renderopt::enabled("LARP_DLSS_COLOUR_CHECK");
        if on {
            tracing::info!("DLSS colour check: on, broken and lone dark texels are counted (LARP_DLSS_COLOUR_CHECK)");
        }
        on
    })
}

/// A frame whose counts are on their way.
struct Sent {
    frame: u64,
    /// The last submission started two frames on, by when the frame's list was
    /// sent; `u64::MAX` until then.
    after: u64,
}

impl Sent {
    /// Whether the card is done with it, at `frame` with these submissions
    /// started and finished.
    fn done(&mut self, frame: u64, (started, finished): (u64, u64)) -> bool {
        if self.after == u64::MAX && frame >= self.frame + 2 {
            self.after = started;
        }
        finished >= self.after
    }
}

/// What was found of one kind since the last line.
#[derive(Default)]
struct Found {
    texels: u64,
    /// Frames with any, and the most in one of them.
    frames: u32,
    most: u32,
    quarters: [u64; QUARTERS],
    /// The last one kept of each quarter: its place and its colour.
    kept: [Option<([u32; 2], [f32; 3])>; QUARTERS],
}

#[derive(Default)]
struct Tally {
    frames: u32,
    /// Frames whose pass left nothing: its list was not run.
    unrun: u32,
    found: [Found; KINDS.len()],
}

impl Tally {
    /// Adds a frame's slot.
    fn add(&mut self, slot: &[u32; SLOT_DWORDS]) {
        if slot[RAN] == 0 {
            self.unrun += 1;
            return;
        }
        self.frames += 1;
        for (found, quarters) in self.found.iter_mut().zip(slot.chunks_exact(QUARTERS * ENTRY)) {
            let mut texels = 0;
            for (q, entry) in quarters.chunks_exact(ENTRY).enumerate().filter(|(_, e)| e[0] != 0) {
                texels += entry[0];
                found.quarters[q] += u64::from(entry[0]);
                let colour = [entry[2], entry[3], entry[4]].map(f32::from_bits);
                found.kept[q] = Some(([entry[1] & 0xffff, entry[1] >> 16], colour));
            }
            found.texels += u64::from(texels);
            found.frames += u32::from(texels != 0);
            found.most = found.most.max(texels);
        }
    }

    fn text(&self) -> String {
        let kinds = KINDS.iter().zip(&self.found).map(|(kind, found)| {
            if found.texels == 0 {
                return format!("{kind} none");
            }
            let kept = found.kept.iter().flatten().map(|(at, colour)| format!("{at:?} {colour:?}"));
            format!(
                "{kind} {} in {} frames ({} at most; by quarter from the top {:?}; at {})",
                found.texels,
                found.frames,
                found.most,
                found.quarters,
                kept.collect::<Vec<_>>().join(", "),
            )
        });
        kinds.collect::<Vec<_>>().join("; ")
    }
}

struct Check {
    pass: Pass,
    counts: ID3D12Resource,
    data: usize,
    state: Mutex<([Option<Sent>; SLOTS], Tally)>,
}
// SAFETY: D3D12 objects are free-threaded; `data` is a persistent mapping.
unsafe impl Send for Check {}
// SAFETY: as above.
unsafe impl Sync for Check {}

static MADE: OnceLock<Option<Check>> = OnceLock::new();

impl Check {
    fn made(host: &crate::host::Host) -> Option<&'static Self> {
        MADE.get_or_init(|| {
            let code = crate::host::compile(&source(), s!("larp_dlss_colour_check"), s!("cs_5_1"))
                .inspect_err(|e| tracing::warn!(error = %e, "DLSS colour check: its shader did not compile"))
                .ok()?;
            let pass = make_pass(&host.device, &code)?;
            let bytes = SLOTS * SLOT_DWORDS * 4;
            let (counts, data) = host.shared_buffer(crate::hostmem::Pool::Diagnostics, bytes as u64)?;
            crate::host::name(&counts, || "DLSS colour check".into());
            // SAFETY: the mapping of a buffer of that many bytes.
            unsafe { std::ptr::write_bytes(data, 0, bytes) };
            Some(Self { pass, counts, data: data as usize, state: Mutex::default() })
        })
        .as_ref()
    }

    /// The counts of `slot`, which the card is done with, cleared for the next frame.
    fn take(&self, slot: usize) -> [u32; SLOT_DWORDS] {
        std::array::from_fn(|i| {
            // SAFETY: a dword of the persistent mapping of SLOTS slots.
            unsafe {
                let at = (self.data as *mut u32).add(slot * SLOT_DWORDS + i);
                let value = at.read_volatile();
                at.write_volatile(0);
                value
            }
        })
    }

    /// Room for this frame's counts, once those the card is done with are read.
    fn slot(&self, size: [u32; 2], format: DXGI_FORMAT) -> Option<usize> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (slots, tally) = &mut *state;
        let (frame, submissions) = (crate::frame::current(), crate::host::submissions());
        for (i, slot) in slots.iter_mut().enumerate() {
            if slot.as_mut().is_some_and(|sent| sent.done(frame, submissions)) {
                tally.add(&self.take(i));
                *slot = None;
            }
        }
        if tally.frames >= SAID_EVERY {
            tracing::info!(
                frames = tally.frames,
                unrun = tally.unrun,
                size = format_args!("{}x{}", size[0], size[1]),
                format = format.0,
                "DLSS colour check: {}",
                tally.text()
            );
            *tally = Tally::default();
        }
        let free = slots.iter().position(Option::is_none)?;
        slots[free] = Some(Sent { frame, after: u64::MAX });
        Some(free)
    }
}

/// Records the count of `color` (in `NON_PIXEL_SHADER_RESOURCE`), of which DLSS
/// reads `render`.
pub(super) fn record(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    color: *mut c_void,
    render: [u32; 2],
) {
    if !enabled() {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    // SAFETY: a live host resource the caller named; borrowed, not released.
    let Some(source) = (unsafe { ID3D12Resource::from_raw_borrowed(&color) }) else { return };
    // SAFETY: a live D3D12 resource.
    let desc = unsafe { source.GetDesc() };
    let Some(format) = float_format(desc.Format) else { return };
    let size = [render[0].min(desc.Width as u32), render[1].min(desc.Height)];
    if size.contains(&0) || desc.SampleDesc.Count != 1 {
        return;
    }
    let Some(check) = Check::made(host) else { return };
    let Some(heap) = acquire_heap(&host.device) else { return };
    let Some(slot) = check.slot(size, format) else { return };
    crate::cardzones::own(list, "layer: DLSS colour check");
    list.flush_pending_barriers();
    // SAFETY: an open host list; `source` is in NON_PIXEL_SHADER_RESOURCE (the
    // caller declared that use and the barriers are flushed); the counts are a
    // buffer, promoted from the common state, and no other pass has this slot.
    unsafe {
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        host.device.CreateShaderResourceView(source, Some(&srv), heap.GetCPUDescriptorHandleForHeapStart());
        let l = &list.list;
        l.SetDescriptorHeaps(&[Some(heap.clone())]);
        l.SetComputeRootSignature(&check.pass.root);
        l.SetPipelineState(&check.pass.pso);
        l.SetComputeRoot32BitConstants(0, size.len() as u32, size.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        l.SetComputeRootUnorderedAccessView(2, check.counts.GetGPUVirtualAddress() + (slot * SLOT_DWORDS * 4) as u64);
        l.Dispatch(size[0].div_ceil(GROUP), size[1].div_ceil(GROUP), 1);
    }
    state.after_foreign(list);
    list.keep(&heap);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_compiles() {
        if let Err(e) = crate::host::compile(&source(), s!("larp_dlss_colour_check"), s!("cs_5_1")) {
            panic!("colour check compile failed: {e}");
        }
    }

    #[test]
    fn a_frame_is_read_once_the_card_is_done_with_it() {
        let mut sent = Sent { frame: 10, after: u64::MAX };
        // Its list may not be sent yet, whatever has finished.
        assert!(!sent.done(11, (7, 7)));
        // Two frames on it is among the nine started.
        assert!(!sent.done(12, (9, 8)));
        assert!(!sent.done(13, (11, 8)));
        assert!(sent.done(13, (11, 9)));
    }

    #[test]
    fn a_tally_says_how_many_and_where() {
        let mut slot = [0; SLOT_DWORDS];
        let mut tally = Tally::default();
        tally.add(&slot);
        assert_eq!((tally.frames, tally.unrun), (0, 1), "a list that was not run");

        slot[RAN] = 1;
        tally.add(&slot);
        assert_eq!(tally.text(), KINDS.map(|k| format!("{k} none")).join("; "));

        // Infinite, in the third quarter: 6 texels, one at (640, 402).
        let at = (QUARTERS + 2) * ENTRY;
        slot[at..at + ENTRY].copy_from_slice(&[6, 640 | 402 << 16, f32::INFINITY.to_bits(), 2f32.to_bits(), 1f32.to_bits()]);
        tally.add(&slot);
        slot[at] = 2;
        tally.add(&slot);
        assert_eq!(tally.frames, 3);
        let found = &tally.found[1];
        assert_eq!((found.texels, found.frames, found.most, found.quarters), (8, 2, 6, [0, 0, 8, 0]));
        assert!(tally.text().contains(
            "infinite 8 in 2 frames (6 at most; by quarter from the top [0, 0, 8, 0]; at [640, 402] [inf, 2.0, 1.0])"
        ));
    }
}
