//! Keeps the card awake while the title draws next to nothing.
//!
//! Behind its pause menu, on the black screen between two scenes and while a
//! save loads, the title gives the card a few draws a frame. The driver takes
//! the clocks down within half a second and brings them back 200 to 300 ms
//! after the load does (RTX 4080 SUPER, 2026-12-23: the core from 2,745 to
//! 800 MHz and then to 210, the memory from 11,501 to 5,001 and then to 405).
//! The first four or five frames behind every menu took 40 to 57 ms for it and
//! not 22, the first ones behind a black screen up to 96.
//!
//! NVIDIA's low latency mode has a switch that keeps the card at its highest
//! performance state whatever the load, the "boost" of Reflex, and it does not
//! depend on the mode itself. It is given while the frames are that light
//! ([`crate::reflex::lift`]) and taken back once the world is drawn again,
//! whose own load keeps the clocks up. It costs about 20 W there and nothing
//! in play.
//!
//! The boost holds the memory's clock, and the core's only as far as there is
//! something to do: the menu's 77 draws a frame keep it at 2,000 MHz, a black
//! screen's three let it fall to 780. There the card is given something to do
//! ([`Load`]): one group of threads that counts, on a compute queue of its own,
//! which the title's work does not wait for.
//!
//! Not for ever: whoever leaves the game in its menu has an idle card again
//! after [`MOST`], and nothing counts for longer than [`MOST_DARK`].
//! `LARP_CARD_AWAKE=0` turns all of it off, `boost` only the counting.

use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_SHADER_BYTECODE,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Device,
    ID3D12Fence, ID3D12GraphicsCommandList, ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// A frame of fewer draws is a light one: the title's menus have 3 to 80, its
/// world thousands.
const LIGHT: u64 = 500;
/// So many light frames in a row begin a light stretch. A single one is the
/// frame without a picture between two shots of a cutscene, and the clocks
/// only fall some tenths of a second into it.
const BEGINS: u32 = 4;
/// The frames have to be heavy for this long before the card is let go.
const ENDS: Duration = Duration::from_millis(1500);
/// How long one stretch keeps the card awake at most.
const MOST: Duration = Duration::from_secs(180);
/// A frame of fewer draws leaves the card nothing to do: a black screen has 3
/// to 11, a loading screen not many more.
const DARK: u64 = 30;
/// How long one stretch is given something to do at most.
const MOST_DARK: Duration = Duration::from_secs(60);

struct Watch {
    /// The light frames in a row.
    light: u32,
    /// When the light stretch began, and the heavy one after it.
    since: Option<Instant>,
    heavy: Option<Instant>,
    awake: bool,
}

impl Watch {
    const fn new() -> Self {
        Self { light: 0, since: None, heavy: None, awake: false }
    }

    /// A frame of `draws` was presented at `now`: whether the card is to be
    /// kept awake from here on.
    fn frame(&mut self, draws: u64, now: Instant) -> bool {
        if draws < LIGHT {
            self.heavy = None;
            self.light = self.light.saturating_add(1);
            let since = *self.since.get_or_insert(now);
            self.awake = (self.awake || self.light >= BEGINS) && now.duration_since(since) < MOST;
        } else {
            self.light = 0;
            if now.duration_since(*self.heavy.get_or_insert(now)) >= ENDS {
                (self.awake, self.since) = (false, None);
            }
        }
        self.awake
    }

    /// Whether the frame of `draws` presented at `now` leaves an awake card
    /// with nothing to do.
    fn dark(&self, draws: u64, now: Instant) -> bool {
        self.awake && draws < DARK && self.since.is_some_and(|since| now.duration_since(since) < MOST_DARK)
    }
}

/// How often [`COUNTS`] goes round: about 8 ms at 2,700 MHz, for every card
/// alike, since one step waits for the last.
const ROUNDS: u32 = 4_000_000;

/// One group that only counts. Its sum goes to a buffer nobody reads, so that
/// no compiler leaves it out.
const COUNTS: &str = r"
cbuffer Params : register(b0) { uint rounds; };
RWByteAddressBuffer sums : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint x = at.x;
    [loop] for (uint i = 0; i < rounds; i++) x = x * 1664525u + 1013904223u;
    sums.Store(at.x * 4, x);
}
";

/// Something to do for a card that would fall asleep: [`COUNTS`], recorded
/// once and sent again whenever the last one has run.
struct Load {
    queue: ID3D12CommandQueue,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    sent: u64,
    /// What the list needs as long as it is sent.
    _kept: (ID3D12CommandAllocator, ID3D12RootSignature, ID3D12PipelineState, ID3D12Resource),
}

// SAFETY: D3D12's queues, lists, fences and device children may be used from any
// thread; what sends the list holds the lock it is kept under.
unsafe impl Send for Load {}

impl Load {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let code = crate::host::compile(COUNTS, windows::core::s!("main"), windows::core::s!("cs_5_0"))?;
        let root = crate::host::root_signature_from_params(
            device,
            &[
                crate::host::root_param_constants(0, 1),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            ],
        )?;
        // SAFETY: plain creation; the descriptions borrow what is alive here, and
        // the list's program, signature and buffer are kept beside it.
        unsafe {
            let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            let mut sums: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: 256,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut sums,
            )?;
            let sums = sums.ok_or_else(windows::core::Error::empty)?;
            let kind = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, &pso)?;
            list.SetComputeRootSignature(&root);
            list.SetComputeRoot32BitConstant(0, ROUNDS, 0);
            list.SetComputeRootUnorderedAccessView(1, sums.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.Close()?;
            Ok(Self {
                queue,
                list: list.cast()?,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                sent: 0,
                _kept: (allocator, root, pso, sums),
            })
        }
    }

    /// Sends it again unless the last one still runs: whether it was sent.
    fn send(&mut self) -> windows::core::Result<bool> {
        // SAFETY: a closed list whose last run the fence says is over, and objects
        // that live as long as `self`.
        unsafe {
            if self.fence.GetCompletedValue() < self.sent {
                return Ok(false);
            }
            self.queue.ExecuteCommandLists(&[Some(self.list.clone())]);
            self.sent += 1;
            self.queue.Signal(&self.fence, self.sent)?;
        }
        Ok(true)
    }
}

/// Gives the card something to do. Where it cannot be made or sent the first
/// time says so and nothing is tried again.
fn count() {
    static LOAD: Mutex<Option<Option<Load>>> = Mutex::new(None);
    let mut load = LOAD.lock().unwrap_or_else(PoisonError::into_inner);
    let kept = load.get_or_insert_with(|| {
        let host = crate::host::host()?;
        Load::new(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "the card is given nothing to do on black screens"))
            .ok()
    });
    if let Some(Err(e)) = kept.as_mut().map(Load::send) {
        tracing::warn!(error = %e, "the card is given nothing more to do on black screens");
        *kept = None;
    }
}

/// `LARP_CARD_AWAKE`: whether the driver's boost is asked for, and whether the
/// card is given something to do. Both by default.
fn parts() -> (bool, bool) {
    static PARTS: OnceLock<(bool, bool)> = OnceLock::new();
    *PARTS.get_or_init(|| {
        let (boost, load) = parse(&std::env::var("LARP_CARD_AWAKE").unwrap_or_default());
        tracing::info!(boost, load, "the card stays awake behind menus and black screens (LARP_CARD_AWAKE)");
        (boost, load)
    })
}

fn parse(value: &str) -> (bool, bool) {
    match value.trim() {
        "0" | "off" | "false" | "no" => (false, false),
        "boost" => (true, false),
        "load" => (false, true),
        _ => (true, true),
    }
}

/// At every present: how many draws its frame had.
pub(crate) fn frame(draws: u64) {
    static WATCH: Mutex<Watch> = Mutex::new(Watch::new());
    let (boost, load) = parts();
    if !boost && !load {
        return;
    }
    let now = Instant::now();
    let (awake, dark) = {
        let mut watch = WATCH.lock().unwrap_or_else(PoisonError::into_inner);
        (watch.frame(draws, now), watch.dark(draws, now))
    };
    if boost {
        crate::reflex::lift(awake);
    }
    if load && dark {
        count();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames of `draws` for `ms` at 60 a second: what the last one says.
    fn play(w: &mut Watch, at: &mut Instant, draws: u64, ms: u64) -> bool {
        let end = *at + Duration::from_millis(ms);
        let mut awake = w.awake;
        while *at < end {
            awake = w.frame(draws, *at);
            *at += Duration::from_micros(16_667);
        }
        awake
    }

    #[test]
    fn a_menu_keeps_the_card_awake_and_the_world_lets_it_go() {
        let (mut w, mut at) = (Watch::new(), Instant::now());
        assert!(!play(&mut w, &mut at, 6000, 5000));
        assert!(play(&mut w, &mut at, 77, 100), "before the clocks have fallen");
        assert!(play(&mut w, &mut at, 77, 20_000));
        assert!(play(&mut w, &mut at, 6000, 1000), "still while the clocks come back");
        assert!(!play(&mut w, &mut at, 6000, 1000));
        // The next one begins anew.
        assert!(play(&mut w, &mut at, 3, 2100));
    }

    #[test]
    fn one_empty_frame_between_two_shots_changes_nothing() {
        let (mut w, mut at) = (Watch::new(), Instant::now());
        for _ in 0..20 {
            assert!(!play(&mut w, &mut at, 9000, 700));
            assert!(!play(&mut w, &mut at, 0, 17));
        }
    }

    #[test]
    fn a_game_left_in_its_menu_gets_an_idle_card_and_the_next_menu_an_awake_one() {
        let (mut w, mut at) = (Watch::new(), Instant::now());
        assert!(play(&mut w, &mut at, 77, 179_000));
        assert!(!play(&mut w, &mut at, 77, 2000));
        assert!(!play(&mut w, &mut at, 77, 600_000));
        assert!(!play(&mut w, &mut at, 6000, 3000));
        assert!(play(&mut w, &mut at, 77, 1000));
    }

    #[test]
    fn only_a_black_screen_is_given_something_to_do_and_not_for_ever() {
        let (mut w, mut at) = (Watch::new(), Instant::now());
        play(&mut w, &mut at, 6000, 1000);
        assert!(!w.dark(6000, at));
        play(&mut w, &mut at, 77, 1000);
        assert!(!w.dark(77, at), "the menu has its own work");
        play(&mut w, &mut at, 3, 2000);
        assert!(w.dark(3, at));
        play(&mut w, &mut at, 3, 60_000);
        assert!(!w.dark(3, at) && w.awake);
    }

    #[test]
    fn each_part_can_be_had_alone() {
        for (value, parts) in [("", (true, true)), ("1", (true, true)), ("0", (false, false)), (" boost ", (true, false)), ("load", (false, true))] {
            assert_eq!(parse(value), parts, "{value}");
        }
    }

    /// Counts on the PC's own card for 3 s and prints how long one count took.
    #[test]
    #[ignore = "requires a hardware D3D12 adapter"]
    fn a_count_ends_and_is_sent_again() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::D3D12CreateDevice;
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: the default adapter and an out pointer of ours.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.unwrap();
        let mut load = Load::new(&device.unwrap()).unwrap();
        let began = Instant::now();
        while began.elapsed() < Duration::from_secs(3) {
            load.send().unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        println!("{} counts in 3 s", load.sent);
        assert!(load.sent > 20);
    }
}
