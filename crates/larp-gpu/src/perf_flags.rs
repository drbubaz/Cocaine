//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.
//!
//! Five Wave 4 barrier/heap optimizations are the exception and default OFF
//! ([`opt_in`]): `larp-more-better v0.6.3` (GPL-3.0-or-later,
//! `crates/larp-gpu/src/perf_flags.rs`) found `LARP_HEAP_PASS_CLAIM`,
//! `LARP_STORE_PROVENANCE`, `LARP_DEEP_BARRIERS`, `LARP_COPY_BATCH_BARRIERS`
//! and `LARP_HOST_OFFLOCK_PREP` cause tree / barrier flicker and ships them
//! default-off. Gating them on frame generation alone was not enough: the
//! flicker also shows on AMD / Intel and on native frames when FG toggles
//! mid-session, so they are off whatever frame generation does, and only an
//! explicit `=1` turns one on.
//!
//! `LARP_RT_PARALLEL_BLAS` defaults on only on NVIDIA ([`rt_parallel_blas`]);
//! `=1` opts AMD / Intel in, `=0` turns it off everywhere.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    let on = *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    });
    crate::abtest::pick(var, on)
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_UPLOAD_ARENA_SHARED=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

/// Texture events' upload arenas (`crate::texevents`): one thread makes the
/// next arena while the others wait for it, arenas made and not needed are
/// kept as spares, and the next is made in the background while the current
/// one is in use (`LARP_UPLOAD_ARENA_SHARED`, default on). Off: every
/// thread short of room makes an arena of its own and all but one are let go.
#[inline]
pub(crate) fn upload_arena_shared() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_UPLOAD_ARENA_SHARED", "shared texture upload arenas")
}

/// Heaps of placed buffers (`crate::heaps`): one thread at a time makes a
/// heap of a kind and the others short of room wait for it; upload heaps are
/// made ahead in the background when their room runs low
/// (`LARP_HEAP_GROW_ONE`, default on).
#[inline]
pub(crate) fn heap_grow_one() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_HEAP_GROW_ONE",
        "one heap creation per kind at a time, upload heaps ahead",
    )
}

/// Read-only title textures committed not resident and made resident by the
/// paging queue, the host queues waiting for it (`crate::residency`,
/// `LARP_ASYNC_RESIDENT`, default on).
#[inline]
pub(crate) fn async_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_ASYNC_RESIDENT", "asynchronous residency of new read-only textures")
}

/// Refill spares in the background once a quarter of the arena is used.
#[inline]
pub(crate) fn upload_arena_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_UPLOAD_ARENA_AHEAD", "background texture upload arena refill")
}

/// Near textures and the kept mips go by the card's target without the room
/// for frame generation (`crate::cardmem` `Figures::base_target`,
/// `LARP_NEAR_BASE_TARGET`; off unless 1, until the pictures are compared).
#[inline]
pub(crate) fn near_base_target() -> bool {
    const SWITCH: &str = "LARP_NEAR_BASE_TARGET";
    static ON: OnceLock<bool> = OnceLock::new();
    let on = env_bool_default_off(&ON, SWITCH, "near textures and kept mips apart from the frame generation reserve");
    crate::abtest::pick(SWITCH, on)
}

/// Retain bounded upload capacity across bursts, subject to memory pressure.
#[inline]
pub(crate) fn upload_heap_retain() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_UPLOAD_HEAP_RETAIN", "bounded upload heap reserve")
}

/// Whether a default-ON flag is active (`0`/`off`/`false`/`no` disables).
#[allow(dead_code)]
pub(crate) fn flag_on_default_on(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|v| {
        v != "0"
            && !v.eq_ignore_ascii_case("off")
            && !v.eq_ignore_ascii_case("false")
            && !v.eq_ignore_ascii_case("no")
    })
}

/// Whether a default-OFF opt-in flag is explicitly enabled (`1`/`on`/`true`/`yes`).
#[allow(dead_code)]
fn flag_on_default_off(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_some_and(|v| {
            v == "1"
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes")
        })
}

#[allow(dead_code)]
#[inline]
pub(crate) fn env_bool_default_on(cell: &OnceLock<bool>, var: &'static str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on_default_on(std::env::var(var).ok().as_deref());
        tracing::info!(on, "perf: {label} ({var}, default on)");
        on
    })
}

#[allow(dead_code)]
#[inline]
pub(crate) fn env_bool_default_off(cell: &OnceLock<bool>, var: &'static str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on_default_off(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var}, default off)");
        on
    })
}

/// Whether frame generation (DLSS-G / MFG, FSR FG, XeFG, Streamline FG)
/// currently runs: set by the presenters ([`set_fg_active`]) and read by
/// the HUD-less capture and the Ray Reconstruction VRAM guard.
static FG_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Frame generation turned on (`true`) or off. Cheap to call every present:
/// only a change is logged. Wired by the
/// presenters (`crate::dlssfg`, `crate::fsrfg`, `crate::xefg`) in the
/// post-merge glue.
#[allow(dead_code)]
pub(crate) fn set_fg_active(on: bool) {
    if FG_ACTIVE.swap(on, Ordering::AcqRel) != on {
        tracing::info!(
            fg_active = on,
            "perf: frame generation {}",
            if on { "on" } else { "off" },
        );
    }
}

/// Whether frame generation currently runs ([`set_fg_active`]).
#[inline]
pub(crate) fn fg_active() -> bool {
    FG_ACTIVE.load(Ordering::Acquire)
}

/// What the user said about an opt-in or vendor-gated flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Explicit {
    /// `1` / `on` / `true` / `yes`: on.
    On,
    /// `0` / `off` / `false` / `no`: off.
    Off,
    /// Unset, empty or any other word: the flag's default.
    Auto,
}

fn explicit(value: Option<&str>) -> Explicit {
    match value.map(str::trim) {
        Some(v) if ["1", "on", "true", "yes"].iter().any(|w| v.eq_ignore_ascii_case(w)) => Explicit::On,
        Some(v) if ["0", "off", "false", "no"].iter().any(|w| v.eq_ignore_ascii_case(w)) => Explicit::Off,
        _ => Explicit::Auto,
    }
}

/// Whether `var` is explicitly forced on (`1` / `on` / `true` / `yes`).
/// Reads the environment each call: for cold paths.
#[allow(dead_code)]
pub(crate) fn explicit_on(var: &str) -> bool {
    explicit(std::env::var(var).ok().as_deref()) == Explicit::On
}

/// A flag's value for `choice`: `default` unless the user said `On` / `Off`.
#[inline]
fn resolve(choice: Explicit, default: bool) -> bool {
    match choice {
        Explicit::On => true,
        Explicit::Off => false,
        Explicit::Auto => default,
    }
}

/// A Wave 4 opt-in flag: OFF unless the user sets `1` / `on` / `true` /
/// `yes`, with or without frame generation (`larp-more-better v0.6.3`,
/// GPL-3.0-or-later). The choice is read once.
#[inline]
pub(crate) fn opt_in(cell: &OnceLock<Explicit>, var: &'static str, label: &str) -> bool {
    let choice = *cell.get_or_init(|| {
        let choice = explicit(std::env::var(var).ok().as_deref());
        tracing::info!(on = resolve(choice, false), ?choice, "perf: {label} ({var}, default off; 1 enables)");
        choice
    });
    crate::abtest::pick(var, resolve(choice, false))
}

/// Wave 4: shader store provenance for UAV/depth-twin tracking (default OFF,
/// `1` enables, [`opt_in`]).
#[allow(dead_code)]
#[inline]
pub(crate) fn store_provenance() -> bool {
    static CHOICE: OnceLock<Explicit> = OnceLock::new();
    opt_in(&CHOICE, "LARP_STORE_PROVENANCE", "shader store provenance for UAV/twin tracking")
}

/// Promoted table SRVs whose program reads less than the 16 bytes they are
/// promoted with are bound where they lie, not copied into a padded buffer
/// ahead of each command (`crate::pipeline::host` `promoted_srv_bytes`;
/// default OFF, `1` enables, [`opt_in`]).
#[inline]
pub(crate) fn promoted_srv_exact() -> bool {
    static CHOICE: OnceLock<Explicit> = OnceLock::new();
    opt_in(&CHOICE, "LARP_PROMOTED_SRV_EXACT", "short promoted table SRVs bound where they lie")
}

/// The in-list depth-twin ledger (`crate::barriers` `TwinLedger`,
/// `LARP_TWIN_LEDGER`): a copy of a depth texture into its twin, as the
/// title takes it back into UNORDERED_ACCESS, is left out where the same
/// list copied the pair and since took the texture only through layouts
/// nothing writes it in. Default ON; `0`/`off`/`false`/`no` disables it
/// unconditionally, and `1`/`on`/`true`/`yes` keeps it on. (Note:
/// `barriers::ledger_enabled` still checks `LARP_TWIN_ASKED_GATE` until
/// that guard is lifted.)
#[inline]
pub(crate) fn twin_ledger() -> bool {
    static CHOICE: OnceLock<Explicit> = OnceLock::new();
    let choice = *CHOICE.get_or_init(|| {
        let choice = explicit(std::env::var("LARP_TWIN_LEDGER").ok().as_deref());
        tracing::info!(
            on = twin_ledger_on(choice),
            ?choice,
            "perf: in-list depth-twin ledger (LARP_TWIN_LEDGER, default on; 0 disables)"
        );
        choice
    });
    twin_ledger_on(choice)
}

/// [`twin_ledger`]'s policy: on by default; explicit values win.
#[inline]
fn twin_ledger_on(choice: Explicit) -> bool {
    resolve(choice, true)
}

/// Wave 4: narrowed Enhanced Barriers sync/access scopes (default OFF, `1` enables, [`opt_in`]).
#[allow(dead_code)]
#[inline]
pub(crate) fn deep_barriers() -> bool {
    static CHOICE: OnceLock<Explicit> = OnceLock::new();
    opt_in(&CHOICE, "LARP_DEEP_BARRIERS", "narrowed Enhanced Barriers sync/access scopes")
}

/// Wave 4: collapsed copy-after batch barriers (default OFF, `1` enables, [`opt_in`]).
#[allow(dead_code)]
#[inline]
pub(crate) fn copy_batch_barriers() -> bool {
    static CHOICE: OnceLock<Explicit> = OnceLock::new();
    opt_in(&CHOICE, "LARP_COPY_BATCH_BARRIERS", "collapsed copy-after batch barriers")
}

/// Depth textures' twins given their texture's contents only ahead of the
/// first command that may need them, and not at all where none does
/// (`crate::host::HostList::twin_in`; default OFF, `1` enables, [`opt_in`]).
#[inline]
pub(crate) fn twin_give_late() -> bool {
    static CHOICE: OnceLock<Explicit> = OnceLock::new();
    opt_in(&CHOICE, "LARP_TWIN_GIVE_LATE", "depth twins given their texture's contents at the first need")
}

/// Wave 4: batch graphics prelude lists into ExecuteCommandLists (default ON; `0`/`off` disables).
#[allow(dead_code)]
#[inline]
pub(crate) fn wddm_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_WDDM_BATCH", "batch graphics prelude lists into ExecuteCommandLists")
}

/// Wave 4: immutable submission planning before the host lock (default OFF, `1` enables, [`opt_in`]).
#[allow(dead_code)]
#[inline]
pub(crate) fn host_offlock_prep() -> bool {
    static CHOICE: OnceLock<Explicit> = OnceLock::new();
    opt_in(&CHOICE, "LARP_HOST_OFFLOCK_PREP", "immutable submission planning before host lock")
}

/// Wave 4: reserved switch for GPU ordering of queue fence waits
/// (`LARP_NATIVE_FENCE_WAIT`, default OFF; `1`/`on` enables).
/// Not yet wired into `crate::queue` (see `queue.rs`, which currently waits
/// CPU-side): toggling this flag has no runtime effect until wired.
#[allow(dead_code)]
#[inline]
pub(crate) fn native_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, "LARP_NATIVE_FENCE_WAIT", "GPU ordering for queue fence waits (reserved; unwired)")
}

/// Wave 4: non-blocking release_held + bounded COM reaper (default ON; `0`/`off` disables).
#[allow(dead_code)]
#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_OPT_RELEASE_HELD", "non-blocking release_held + bounded COM reaper")
}

/// Wave 4: bounded completion reaping (default ON; `0`/`off` disables).
#[allow(dead_code)]
#[inline]
pub(crate) fn host_bounded_reap() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_HOST_BOUNDED_REAP", "bounded completion reaping")
}

/// Wave 4: parallel BLAS/TLAS batches & deferred RT barriers
/// (`LARP_RT_PARALLEL_BLAS`). Default ON on NVIDIA only: the deferred RT
/// barriers lean on NVIDIA's acceleration-structure ordering, and AMD /
/// Intel drivers have shown BVH corruption with them. `1` opts AMD / Intel
/// in, `0` turns it off everywhere. The vendor is read each call
/// ([`larp_shader::emit::host_nvidia`], one atomic load), so a call made
/// before the device is up cannot latch the wrong default.
#[allow(dead_code)]
#[inline]
pub(crate) fn rt_parallel_blas() -> bool {
    static CHOICE: OnceLock<Explicit> = OnceLock::new();
    let choice = *CHOICE.get_or_init(|| {
        let choice = explicit(std::env::var("LARP_RT_PARALLEL_BLAS").ok().as_deref());
        tracing::info!(
            ?choice,
            "perf: parallel BLAS/TLAS batches & deferred RT barriers \
             (LARP_RT_PARALLEL_BLAS, default on NVIDIA only; 1 opts AMD/Intel in)"
        );
        choice
    });
    parallel_blas_on(choice, larp_shader::emit::host_nvidia())
}

/// [`rt_parallel_blas`]'s policy: the user's choice, else on for NVIDIA.
#[inline]
fn parallel_blas_on(choice: Explicit, nvidia: bool) -> bool {
    resolve(choice, nvidia)
}

/// Wave 4: cached GPU_UPLOAD LiveBuffer for RT bottom-level tables (default ON; `0`/`off` disables).
#[allow(dead_code)]
#[inline]
pub(crate) fn rt_live_cache() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_RT_LIVE_CACHE", "cached GPU_UPLOAD LiveBuffer for RT tables")
}

/// Wave 4: VEH-protected in-place reads for RT build descriptors (default ON; `0`/`off` disables).
#[allow(dead_code)]
#[inline]
pub(crate) fn rt_fast_read() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_RT_FAST_READ", "VEH-protected in-place reads for RT build descriptors")
}

/// Wave 4: atomic heap-pass frame claim before HEAP_PICKS lock (default OFF, `1` enables, [`opt_in`]).
#[allow(dead_code)]
#[inline]
pub(crate) fn heap_pass_claim() -> bool {
    static CHOICE: OnceLock<Explicit> = OnceLock::new();
    opt_in(&CHOICE, "LARP_HEAP_PASS_CLAIM", "atomic heap-pass frame claim")
}

/// Spin-poll the memory value a queue stands at for up to 250 us
/// (`crate::queue::SPIN_BUDGET`) before falling back to short high-resolution
/// naps (`crate::frame::sleep_coarse`) in `crate::queue::watch_values`
/// (`LARP_FAST_VALUE_WATCH`, default OFF; `1`/`on` enables for A/B). Ported
/// from `larp-more-better v0.6.3` (GPL-3.0-or-later).
#[inline]
pub(crate) fn fast_value_watch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        "LARP_FAST_VALUE_WATCH",
        "spin-poll the memory value a queue stands at before sleeping",
    )
}

/// Wave 6 (LMB v0.6.3): RT pooled transient UAVs (`LARP_RT_TRANSIENT_POOL`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn rt_transient_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_RT_TRANSIENT_POOL", "pooled transient UAVs for RT builds")
}

/// Wave 6 (LMB v0.6.3): chunked incremental RT live tables (`LARP_RT_LIVE_CHUNKED`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn rt_live_chunked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_RT_LIVE_CHUNKED", "chunked incremental RT live tables")
}

/// Wave 6 (LMB v0.6.3): PREFER_FAST_BUILD on dynamic TLAS (`LARP_RT_FAST_BUILD_TLAS`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn rt_fast_build_tlas() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_RT_FAST_BUILD_TLAS", "PREFER_FAST_BUILD for dynamic TLAS")
}

/// Wave 6 (LMB v0.6.3): PREFER_FAST_TRACE on static BLAS (`LARP_RT_PREFER_STATIC_TRACE`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn rt_prefer_static_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_RT_PREFER_STATIC_TRACE", "PREFER_FAST_TRACE for static BLAS")
}

/// Wave 6 (LMB v0.6.3): lean RT barriers (`LARP_RT_LEAN_BARRIERS`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn rt_lean_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_RT_LEAN_BARRIERS", "merge RT compacted-size barrier into after")
}

/// Wave 6 (LMB v0.6.3): sorted RT range overlap tracking (`LARP_BARRIERS_SORTED_RT`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn barriers_sorted_rt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_BARRIERS_SORTED_RT", "O(M log K) sorted RT range overlap tracking")
}

/// Wave 6 (LMB v0.6.3): per-bucket pooled list upload buffers (`LARP_UPLOAD_POOL`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn upload_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_UPLOAD_POOL", "pooled list upload buffers")
}

/// Wave 6 (LMB v0.6.3): deduplicate per-list table constant fills (`LARP_CONSTANTS_ONCE`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn constants_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_CONSTANTS_ONCE", "dedup per-list table constant fills")
}

/// Wave 6 (LMB v0.6.3): 256-slot PlaneRing inside bound view heap (`LARP_PLANE_MAIN_HEAP`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn plane_main_heap() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_PLANE_MAIN_HEAP", "PlaneRing in bound view heap (zero heap swaps)")
}

/// Wave 6 (LMB v0.6.3): O(ended) descriptor view sweep (`LARP_ENDED_VIEW_SWEEP`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn ended_view_sweep() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_ENDED_VIEW_SWEEP", "O(ended) descriptor view sweep")
}

/// Wave 6 (LMB v0.6.3): unified small_and_heap_send copy batch (`LARP_OPT_COPY_BATCH`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_OPT_COPY_BATCH", "unified small_and_heap_send copy batch")
}

/// Wave 6 (LMB v0.6.3): skip twin_in/twin_out when UAV never asked (`LARP_TWIN_ASKED_GATE`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn twin_asked_gate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_TWIN_ASKED_GATE", "skip depth-twin copies when UAV never bound")
}

/// Wave 6 (LMB v0.6.3): 16-shard padded heapfeed IN_FLIGHT (`LARP_HEAPFEED_SHARD_INFLIGHT`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn heapfeed_shard_inflight() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_HEAPFEED_SHARD_INFLIGHT", "16-shard padded heapfeed in-flight counters")
}

/// Wave 6 (LMB v0.6.3): elide per-write _mm_sfence in heapfeed (`LARP_HEAPFEED_FAST`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn heapfeed_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_HEAPFEED_FAST", "elide per-write sfence in heapfeed")
}

/// Wave 6 (LMB v0.6.3): fast promo use_at in draw.rs (`LARP_PROMO_FAST_USE_AT`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn promo_fast_use_at() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_PROMO_FAST_USE_AT", "fast promoted view lookup in draw.rs")
}

/// Wave 6 (LMB v0.6.3): zero-alloc single-read stand in draw.rs (`LARP_SINGLE_READ_STAND`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn single_read_stand() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_SINGLE_READ_STAND", "single-read stand fast path in draw.rs")
}

/// Wave 6 (LMB v0.6.3): fast descriptor shape lookup (`LARP_DESC_SHAPE_FAST`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn desc_shape_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_DESC_SHAPE_FAST", "fast descriptor shape path")
}

/// LMB v0.7.0: precomputed bind plan in draw.rs (`LARP_BIND_PLAN`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn bind_plan() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_BIND_PLAN", "precomputed bind plan in draw.rs")
}

/// LMB v0.7.0: 32-entry descriptor batch copy (`LARP_DESC_BATCH_32`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn desc_batch_32() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_DESC_BATCH_32", "32-entry descriptor batch copy")
}

/// LMB v0.7.0: per-list constant raw SRV cache (`LARP_CONST_RAW_SRV_CACHE`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn const_raw_srv_cache() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_CONST_RAW_SRV_CACHE", "per-list constant raw SRV cache")
}

/// LMB v0.7.0: fast placed-words path in draw.rs (`LARP_PLACED_WORDS_FAST`, default ON).
#[allow(dead_code)]
#[inline]
pub(crate) fn placed_words_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_PLACED_WORDS_FAST", "fast placed-words path in draw.rs")
}

#[cfg(test)]
mod tests {
    use super::{Explicit, explicit, flag_on, parallel_blas_on, resolve, twin_ledger_on};
    use std::ffi::OsStr;

    #[test]
    fn twin_ledger_defaults_on_and_explicit_zero_disables() {
        for unset in [None, Some(""), Some("auto")] {
            assert!(twin_ledger_on(explicit(unset)), "{unset:?}");
        }
        for on in ["1", "on", "true", "yes"] {
            assert!(twin_ledger_on(explicit(Some(on))), "{on:?}");
        }
        for off in ["0", " 0 ", "off", "Off", "false", "no"] {
            assert!(!twin_ledger_on(explicit(Some(off))), "{off:?}");
        }
    }

    #[test]
    fn wave4_opt_in_flags_default_off_and_only_explicit_on_enables() {
        for unset in [None, Some(""), Some("  "), Some("auto"), Some("garbage")] {
            assert_eq!(explicit(unset), Explicit::Auto, "{unset:?}");
            assert!(!resolve(explicit(unset), false), "{unset:?} must leave a Wave 4 flag off");
        }
        for on in ["1", " 1 ", "on", "ON", "true", "yes"] {
            assert_eq!(explicit(Some(on)), Explicit::On, "{on:?}");
            assert!(resolve(explicit(Some(on)), false), "{on:?} must enable a Wave 4 flag");
        }
        for off in ["0", "0 ", "off", "Off", "false", "no"] {
            assert_eq!(explicit(Some(off)), Explicit::Off, "{off:?}");
            assert!(!resolve(explicit(Some(off)), false));
        }
    }

    #[test]
    fn explicit_choices_win_over_any_default() {
        for default in [false, true] {
            assert!(resolve(Explicit::On, default));
            assert!(!resolve(Explicit::Off, default));
            assert_eq!(resolve(Explicit::Auto, default), default);
        }
    }

    #[test]
    fn parallel_blas_defaults_on_nvidia_only_and_one_opts_others_in() {
        assert!(parallel_blas_on(explicit(None), true), "NVIDIA keeps parallel BLAS by default");
        assert!(!parallel_blas_on(explicit(None), false), "AMD / Intel default off");
        assert!(parallel_blas_on(explicit(Some("1")), false), "1 opts AMD / Intel in");
        assert!(!parallel_blas_on(explicit(Some("0")), true), "0 turns NVIDIA off");
        assert!(!parallel_blas_on(explicit(Some("off")), false));
    }

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(!flag_on(Some(OsStr::new(v))), "{v:?} should turn the flag off");
        }
    }

    #[test]
    fn default_on_and_default_off_helpers_parse_consistently() {
        for unset in [None, Some(""), Some("  ")] {
            assert!(super::flag_on_default_on(unset));
            assert!(!super::flag_on_default_off(unset.map(OsStr::new)));
        }
        for on in ["1", " 1 ", "on", "ON", "true", "yes"] {
            assert!(super::flag_on_default_on(Some(on)));
            assert!(super::flag_on_default_off(Some(OsStr::new(on))));
        }
        for off in ["0", "0 ", "off", "OFF", "false", "no"] {
            assert!(!super::flag_on_default_on(Some(off)));
            assert!(!super::flag_on_default_off(Some(OsStr::new(off))));
        }
    }
}
