//! Optional CPU-side startup experiment. Record just SetPipelineState on a
//! private direct list. Nothing here is submitted or shared with gameplay.
//!
//! The host driver leaves work of its own to a pipeline's first
//! SetPipelineState: 3 to 10 ms for each of about 150 pipelines in the first
//! minute of a world standing still (RTX 4080, driver 621.14), all of them
//! drawn in earlier runs. It runs on the title's recording threads, whose
//! lists the frame waits for, most of all after a camera cut. A startup
//! worker's bind is meant to have it done before the world.

use std::sync::atomic::Ordering;
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, ID3D12CommandAllocator, ID3D12Device, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList6,
};
use windows::core::Interface;

use super::{HostPipeline, Pending, TIER_DRAWN, startup_active};

const SLOW: Duration = Duration::from_millis(1);

/// `LARP_PSO_PREBIND`: which pipelines kept at startup are bound once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// None (default).
    Off,
    /// `drawn`: those an earlier run drew (the others cost the driver's
    /// time and memory, and most are never drawn).
    Drawn,
    /// `1`: all of them, compute included.
    All,
}

impl Mode {
    fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some("1") => Self::All,
            Some(v) if v.eq_ignore_ascii_case("drawn") => Self::Drawn,
            _ => Self::Off,
        }
    }

    fn takes(self, tier: u8) -> bool {
        match self {
            Self::Off => false,
            Self::Drawn => tier == TIER_DRAWN,
            Self::All => true,
        }
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| Mode::parse(std::env::var("LARP_PSO_PREBIND").ok().as_deref()))
}

pub(super) fn enabled() -> bool {
    mode() != Mode::Off
}

/// `LARP_PSO_PREBIND_DRAW` (on unless 0): the bind goes as a title list's
/// does, behind the pipeline's root signature, and one command of its kind
/// follows. The bind alone leaves the driver's work on a mesh pipeline
/// undone: with all 19,042 bound at startup the recorders still found 398
/// binds of 1 ms and more in play, every one a mesh pipeline's and one for
/// each pipeline, as without any bound (442, 26 of them compute).
fn with_a_draw() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::renderopt::enabled_by_default("LARP_PSO_PREBIND_DRAW"))
}

/// The root signature of `p`, ahead of its bind.
///
/// # Safety
/// `list` is an open list of the pipeline's device.
unsafe fn root_first(list: &ID3D12GraphicsCommandList, p: &HostPipeline) {
    // SAFETY: the caller's list; the pipeline holds its root signature.
    unsafe {
        if p.compute { list.SetComputeRootSignature(&p.root) } else { list.SetGraphicsRootSignature(&p.root) }
    }
}

/// One command of `p`'s kind, which is bound: the list is never sent, so
/// nothing runs and no root argument is read.
///
/// # Safety
/// `list` is an open list with `p` bound, and never submitted.
unsafe fn command(list: &ID3D12GraphicsCommandList, p: &HostPipeline) {
    // SAFETY: recording only.
    unsafe {
        if p.compute {
            list.Dispatch(1, 1, 1);
        } else if p.mesh {
            if let Ok(list) = list.cast::<ID3D12GraphicsCommandList6>() {
                list.DispatchMesh(1, 1, 1);
            }
        } else {
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.DrawInstanced(3, 1, 0, 0);
        }
    }
}

fn eligible(pending: &Pending) -> bool {
    startup_active() && mode().takes(pending.preload_tier()) && pending.asked.load(Ordering::Relaxed) == u64::MAX
}

// Drop the list before its allocator. Only successfully closed lists go
// back into the pool, at most one pair per concurrently recording worker.
struct Scratch {
    list: ID3D12GraphicsCommandList,
    allocator: ID3D12CommandAllocator,
    device: ID3D12Device,
}

fn exercise(
    idle: Option<Scratch>,
    pending: &Pending,
    p: &HostPipeline,
    elapsed: &mut Option<Duration>,
) -> Result<Scratch> {
    let mut owner: Option<ID3D12Device> = None;
    // SAFETY: the still-private PSO is alive throughout recording. Query its
    // actual device, including when the host is using a device interposer.
    unsafe { p.pso.GetDevice(&mut owner) }.context("PSO GetDevice")?;
    let device = owner.context("PSO GetDevice returned no device")?;
    let scratch = if let Some(scratch) = idle {
        ensure!(device == scratch.device, "PSO and prebind list have different devices");
        // SAFETY: exclusive ownership, last recording closed and never
        // submitted. Reclaim the allocator before reopening its only list.
        unsafe {
            scratch.allocator.Reset().context("allocator Reset")?;
            scratch.list.Reset(&scratch.allocator, None).context("list Reset")?;
        }
        scratch
    } else {
        // SAFETY: CreateCommandList returns an already open list.
        unsafe {
            let direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(direct).context("CreateCommandAllocator")?;
            let list = device.CreateCommandList(0, direct, &allocator, None).context("CreateCommandList")?;
            Scratch { list, allocator, device }
        }
    };
    // A request may have arrived during setup. Close even an empty list.
    if eligible(pending) {
        // This is the PSO's first bind, so it takes the same turn as a title
        // list's (`FirstBind`). The time is the call's own, without the wait.
        let bind = || {
            let start = Instant::now();
            // SAFETY: an open direct list, never submitted, and a live PSO
            // of its device.
            unsafe {
                if with_a_draw() {
                    root_first(&scratch.list, p);
                }
                scratch.list.SetPipelineState(&p.pso);
                if with_a_draw() {
                    command(&scratch.list, p);
                }
            }
            start.elapsed()
        };
        *elapsed = Some(match &p.bind_hooks.bind_trace {
            Some(trace) => trace.first_bind.run(p.pso.as_raw() as usize, bind),
            None => bind(),
        });
    }
    // SAFETY: exactly one close per open. SetPipelineState returns void,
    // so count a successful warm only if Close also succeeded.
    unsafe { scratch.list.Close() }.context("list Close")?;
    Ok(scratch)
}

#[derive(Default, Clone, Copy)]
struct Totals {
    attempts: u64,
    calls: u64,
    warmed: u64,
    failed: u64,
    slow: u64,
    set_time: Duration,
    max_set: Duration,
    worker_time: Duration,
}

impl Totals {
    fn add(&mut self, elapsed: Option<Duration>, success: bool, worker_time: Duration) {
        self.attempts += 1;
        self.failed += u64::from(!success);
        self.worker_time += worker_time;
        if let Some(time) = elapsed {
            self.calls += 1;
            self.warmed += u64::from(success);
            self.slow += u64::from(time >= SLOW);
            self.set_time += time;
            self.max_set = self.max_set.max(time);
        }
    }

    fn log(self) {
        tracing::info!(
            mode = ?mode(),
            attempts = self.attempts,
            calls = self.calls,
            warmed = self.warmed,
            failed = self.failed,
            slow = self.slow,
            slow_us = SLOW.as_micros() as u64,
            set_us = self.set_time.as_micros() as u64,
            max_set_us = self.max_set.as_micros() as u64,
            worker_us = self.worker_time.as_micros() as u64,
            "PSO prebind: startup totals"
        );
    }
}

#[derive(Default)]
struct Pool {
    idle: Vec<Scratch>,
    active: usize,
    ended: bool,
    totals: Totals,
}

static POOL: LazyLock<Mutex<Pool>> = LazyLock::new(Mutex::default);

/// Binds `p` once if it is one of those ([`eligible`]); whether it was bound.
pub(super) fn record(pending: &Pending, p: &mut HostPipeline) -> bool {
    if !eligible(pending) {
        return false;
    }
    let idle = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.ended || pool.totals.failed != 0 {
            return false;
        }
        pool.active += 1;
        pool.idle.pop()
    };
    // A failed experiment must not turn a valid PSO into a failed make.
    let start = Instant::now();
    let mut elapsed = None;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        exercise(idle, pending, p, &mut elapsed)
    }))
    .unwrap_or_else(|_| Err(anyhow::anyhow!("prebind panicked")));
    let worker_time = start.elapsed();
    let (scratch, error) = match result {
        Ok(scratch) => (Some(scratch), None),
        Err(error) => (None, Some(error)),
    };
    let success = error.is_none();
    let summary = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.totals.add(elapsed, success, worker_time);
        pool.active -= 1;
        if !pool.ended && let Some(scratch) = scratch {
            pool.idle.push(scratch);
        }
        (pool.ended && pool.active == 0).then_some(pool.totals)
    };
    if let Some(error) = error {
        tracing::warn!(error = ?error, key = %pending.key(), "PSO prebind: disabling after failure");
    }
    if let Some(time) = elapsed {
        if success && let Some(trace) = p.bind_hooks.bind_trace.as_mut() {
            trace.prewarmed = true;
        }
        // (`drawn` leaves it to the totals: there can be over a thousand.)
        if time >= SLOW && mode() == Mode::All {
            tracing::info!(
                elapsed_us = time.as_micros() as u64,
                success,
                kind = if p.compute { "compute" } else { "graphics" },
                pso = format_args!("{:p}", p.pso.as_raw()),
                key = %pending.key(),
                blob = p.bind_trace.as_ref().map(|trace| trace.blob.as_str()),
                shaders = %p.name,
                "PSO prebind: slow SetPipelineState"
            );
        }
    }
    if let Some(totals) = summary {
        totals.log();
    }
    success
}

/// Drop idle objects outside both locks, including those of sleeping steady
/// workers. An overlapping last worker discards its own pair and reports
/// the final totals without holding up the transition out of startup.
pub(super) fn finish() {
    if !enabled() {
        return;
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.ended = true;
    let idle = std::mem::take(&mut pool.idle);
    let summary = (pool.active == 0).then_some(pool.totals);
    drop(pool);
    drop(idle);
    if let Some(totals) = summary {
        totals.log();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drawn_mode_takes_only_what_an_earlier_run_drew() {
        for raw in [None, Some(""), Some("0"), Some("off"), Some("2")] {
            assert_eq!(Mode::parse(raw), Mode::Off, "{raw:?}");
        }
        assert_eq!(Mode::parse(Some(" 1 ")), Mode::All);
        assert_eq!(Mode::parse(Some("Drawn\r")), Mode::Drawn);
        for tier in [super::super::TIER_NONE, super::super::TIER_NO_DEPTH_OTHER, TIER_DRAWN] {
            assert!(!Mode::Off.takes(tier));
            assert!(Mode::All.takes(tier));
            assert_eq!(Mode::Drawn.takes(tier), tier == TIER_DRAWN);
        }
    }

    #[test]
    fn setup_failure_cancelled_bind_and_failed_close_have_distinct_counts() {
        let mut totals = Totals::default();
        totals.add(None, false, SLOW);
        totals.add(None, true, SLOW);
        totals.add(Some(SLOW), false, SLOW);
        totals.add(Some(SLOW / 2), true, SLOW);
        assert_eq!((totals.attempts, totals.calls, totals.warmed, totals.failed), (4, 2, 1, 2));
        assert_eq!(totals.slow, 1);
        assert_eq!(totals.max_set, SLOW);
        assert_eq!(totals.set_time, SLOW + SLOW / 2);
        assert_eq!(totals.worker_time, SLOW * 4);
    }
}
