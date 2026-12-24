//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `LARP_JOB_CORES=all` (off by default) lets the title's job workers run on
//! a hybrid's spare slower cores too ([`widen_job_worker`]).
//!
//! `LARP_CORES` says what is done:
//! - `ccd` (default, also `auto`): on multi-CCD AMD hosts whose preferred L3
//!   domain alone gives the console's fourteen processors (16-core 7950X3D /
//!   9950X3D: the V-Cache CCD; 5950X / 7950X / 9950X: the first CCD
//!   with fourteen allowed processors), the
//!   title's threads and the layer's frame and audio workers share that one
//!   L3 domain, as `fast` placed them in 0.3.0, so the producer/consumer
//!   hand-offs of every frame never cross the Infinity Fabric and never wait
//!   on a CCD the host's V-Cache driver parks. Only background decompression
//!   and in-world pipeline compiles move to the other CCD (at least eight of
//!   its processors), where they cannot evict the frame's L3 or preempt its
//!   threads. Smaller dual-CCD parts (12-core 6+6, whose preferred CCD gives
//!   only twelve processors) keep `split`. Single-CCD (7800X3D, 9800X3D)
//!   and hybrid hosts are placed exactly as `fast`.
//! - `split`: on multi-CCD AMD hosts the title keeps
//!   its preferred L3 domain. When at least eight other logical processors
//!   of the same fast class remain, the layer's frame and audio workers run
//!   there, along with background decompression and in-world compiles.
//!   Otherwise placement is the same as `fast`. A hybrid's E-cores never
//!   count toward the split. `LARP_SMT_POLICY` still controls soft CPU sets.
//! - `fast`: the threads that run the title are bound to the
//!   host's better cores ([`better`]) when those give at least the console's
//!   fourteen processors (a 6P+8E or 8P+16E hybrid's twelve or eight P-core
//!   processors would be oversubscribed: there the title's threads stay free
//!   of hard affinity). On Intel hybrids with 20 or more P + ring E processors
//!   and a smaller P pool, hybrid-auto soft-selects the P pool for identified
//!   Render and Subrender workers. On hard-bound hosts the title shares
//!   its processors with the layer's frame and audio workers. The host's
//!   scheduler spreads them over those cores, ignoring the title's masks.
//!   Background workers have a separate policy below. Host libraries and
//!   driver threads retain the process mask. The process itself is not bound: a thread's mask
//!   must lie inside its process's. A new thread starts with its process's
//!   mask, not its creator's (on Windows; Wine's server does the same), so
//!   each thread is bound by itself, before it runs anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`larp_gpu::on_frame_thread`).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike to the process binds nothing.
//! - `no-lpe`: like `fast`, with a soft CPU-set preference for P and ring E
//!   cores when the title has no hard binding and at least fourteen processors
//!   remain after excluding LP-E cores.
//! - `primary`: like `fast`, with one allowed hardware thread per selected core.
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
//!
//! Outside `free` (unless forced with `LARP_BG_ECORES=1`), spare efficiency
//! cores covered by L3 on a hybrid host can take the
//! layer's background decompression and in-world pipeline workers
//! (`LARP_BG_ECORES=0` keeps them everywhere), whether or not the title's
//! threads are bound (after larp-more-better, GPL-3.0-or-later).
//!
//! Title threads started through the title's thread trampoline are known by
//! their real entry ([`SetThreadPriority`]): the Render and Subrender
//! recording threads ask for `HIGHEST` (+2) and SysDependency job workers
//! drop from +2 to `NORMAL`, so background jobs stop preempting command-list
//! recording (larp-more-better's priority-inversion fix, GPL-3.0-or-later).
//!
//! `LARP_AUDIO_CORES` defaults to `fast` (follow the frame pool). `primary`
//! avoids SMT siblings for audio alone and `all` leaves layer audio workers unbound.
//! With `LARP_CORES=title`, title audio threads keep their translated masks
//! even when `LARP_AUDIO_CORES=primary` is set.
//! `LARP_AUDIO_MMCSS=1` opts APU, DSP and time-critical title threads into
//! Pro Audio. XMA decoders retain their separate `LARP_AUDIO_PRIORITY` policy.
//!
//! The threads that run the title (its main thread, the threads its images
//! create, the layer's threads that run title code) in every mode, and the
//! layer's frame threads where they are bound, opt out of Windows 11 EcoQoS
//! one by one as they start ([`full_speed`]; `LARP_DISABLE_ECOQOS=0` leaves
//! them to the process's own opt-out).
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};
use windows_sys::Win32::System::Threading::THREAD_PRIORITY_TIME_CRITICAL;

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// The host's cores: of each, its efficiency class and its processors.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
    /// relationship and size, flags, efficiency class, 20 reserved bytes,
    /// the group count at 30, the group's mask at 32 and its number at 40.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE).ok_or(NoCores::NotTold)? {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return Err(NoCores::Groups);
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Ok(found)
}

/// The processors under the largest L3 cache(s), restricted to the fastest core class.
///
/// On symmetric multi-CCD CPUs, equally sized L3 domains would otherwise be
/// unioned and disable `fast` placement. Pick the lowest-numbered domain only
/// when it can provide all console processors; otherwise preserve the union.
fn largest_cache_mask(caches: &[(u64, u64)], fast: u64) -> u64 {
    cache_mask_for_process(caches, fast, u64::MAX)
}

fn cache_mask_for_process(caches: &[(u64, u64)], fast: u64, allowed: u64) -> u64 {
    let largest = caches
        .iter()
        .filter(|(_, mask)| *mask & fast != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return 0;
    };
    let mut masks: Vec<u64> = caches
        .iter()
        .filter(|(size, mask)| *size == largest && *mask & fast != 0)
        .map(|(_, mask)| *mask & fast)
        .collect();
    masks.sort_unstable();
    masks.dedup();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() > 1 {
        // Prefer a usable domain among equally large caches. Keep the full
        // mask so select_cores can distinguish a clipped CCD from a small
        // intact one. If none qualify, retain the original fallback.
        for available in [allowed, u64::MAX] {
            if let Some(mask) = masks.iter().copied().find(|mask| {
                (mask & available).count_ones() >= CONSOLE_PROCESSORS as u32
            }) {
                return mask;
            }
        }
    }
    masks.into_iter().fold(0, |all, mask| all | mask)
}

fn fastest_mask(cores: &[(u8, u64)]) -> Option<u64> {
    let fastest = cores.iter().map(|core| core.0).max()?;
    Some(cores.iter().filter(|core| core.0 == fastest).fold(0, |all, core| all | core.1))
}

/// Only known processors sharing L3 with a fast core qualify for offload.
fn shared_l3_mask(cores: &[(u8, u64)], caches: &[(u64, u64)], fast: u64) -> u64 {
    let known = cores.iter().fold(0, |all, &(_, mask)| all | mask);
    caches.iter()
        .filter(|&&(size, mask)| size != 0 && mask & fast != 0)
        .fold(0, |all, &(_, mask)| all | (mask & known))
}

/// The host's better cores, as a mask of their processors: of its cores of
/// the fastest class, those under the largest third-level cache where cache
/// sizes differ, or one sufficiently large domain when equal-sized L3 caches
/// span multiple CCDs; otherwise all of that class. Also return the L3
/// coverage of the fast cores for background placement. `None` where the host
/// does not describe its cores or has several processor groups.
fn better(cores: &[(u8, u64)], allowed: u64) -> Option<(u64, u64, u64, Vec<(u64, u64)>)> {
    /// A cache's entry: its level at 8, its size at 12, its processors'
    /// mask at 40 and their group at 48.
    const ENTRY: usize = 56;
    let fast = fastest_mask(cores)?;
    // (size, the processors under it) of each third-level cache over them.
    let caches: Vec<(u64, u64)> = described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|entry| entry.len() >= ENTRY && entry[8] == 3 && word(entry, 48, 2) == 0)
        .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
        .collect();
    let under = if mode() == Mode::Ccd {
        cache_mask_for_process(&caches, fast, allowed)
    } else {
        largest_cache_mask(&caches, fast)
    };
    let preferred = if under & fast != 0 { under & fast } else { fast };
    // A second equal-class cache domain is not an efficiency core.
    let shared_l3 = shared_l3_mask(cores, &caches, fast);
    Some((preferred, fast, shared_l3, caches))
}

// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
/// What `LARP_CORES` asks for (the module's text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// `ccd` (default): multi-CCD AMD hosts keep every frame thread on one L3
    /// domain and offload only background work to the other CCD
    /// ([`select_cores`]); otherwise `split`.
    Ccd,
    Split,
    Fast,
    /// `no-lpe`: as `fast`, and where the title's threads are not hard-bound
    /// on a 3-tier hybrid (Core Ultra 185H/285H), they and the
    /// layer's frame threads are soft-kept off the L3-less SoC LP-E cores
    /// with `SetThreadSelectedCpuSets` (never a hard affinity). Opt-in.
    NoLpe,
    Primary,
    Title,
    Free,
}

// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later
fn parse_mode(raw: Option<&str>) -> Option<Mode> {
    match raw.unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "ccd" => Some(Mode::Ccd),
        "split" => Some(Mode::Split),
        "fast" => Some(Mode::Fast),
        // Wave 13B: after larp-more-better v0.7.0 Mode::NoLpe, GPL-3.0-or-later.
        "no-lpe" | "nolpe" | "no_lpe" => Some(Mode::NoLpe),
        "primary" => Some(Mode::Primary),
        "title" => Some(Mode::Title),
        "free" => Some(Mode::Free),
        _ => None,
    }
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("LARP_CORES").ok();
        let mode = parse_mode(raw.as_deref()).unwrap_or_else(|| {
            tracing::warn!(?raw, "thread placement: unknown LARP_CORES, using fast (ccd, split, fast, no-lpe, primary, title or free)");
            Mode::Fast
        });
        // Other vendors can have multiple L3 domains without Ryzen CCDs.
        use larp_core::thread_policy::{CpuVendor, cpu_vendor};
        if (matches!(mode, Mode::Ccd | Mode::Split) && cpu_vendor() != CpuVendor::Amd)
            || (mode == Mode::NoLpe && cpu_vendor() != CpuVendor::Intel)
        {
            return Mode::Fast;
        }
        if mode == Mode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// Reads the mode and, in split, fast or primary mode, which processors threads are
/// bound to, and has the layer's frame threads bound as they start. Called
/// once, before any title code runs.
pub fn start() {
    let selected = placement();
    // The GPU's auto policy only calls the frame callback on large hybrids.
    // A real split needs it on homogeneous CCDs too. Keep explicit translator
    // overrides, especially LARP_THIN_CORES=all, and all non-split hosts intact.
    #[cfg(windows)]
    if selected.layer.is_some() && auto_translators(std::env::var("LARP_THIN_CORES").ok().as_deref()) {
        // SAFETY: Windows supports concurrent environment access. This process
        // hasn't started any title lists or cached the translator policy yet.
        unsafe { std::env::set_var("LARP_THIN_CORES", "fast") };
    }
    if let Some(frame) = selected.frame_threads {
        larp_gpu::set_frame_threads(frame);
        larp_gpu::on_frame_thread(frame_thread);
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(report);
    }
    // Background placement is independent of the title binding.
    if background_ecores_mask().is_some() {
        larp_gpu::on_background_thread(bind_background_ecores);
    }
}

#[cfg(any(windows, test))]
fn auto_translators(raw: Option<&str>) -> bool {
    raw.is_none_or(|value| value.trim().is_empty() || value.trim().eq_ignore_ascii_case("auto"))
}

static BACKGROUND_MASK: AtomicU64 = AtomicU64::new(0);

fn spare_cores(allowed: u64, fast: u64) -> u64 {
    let slow = allowed & !fast;
    if slow.count_ones() >= 4 && (allowed & fast).count_ones() >= 4 { slow } else { 0 }
}

fn background_ecores_allowed(free: bool, asked: Option<&str>) -> bool {
    let asked = asked.unwrap_or_default().trim();
    (!free || asked == "1") && !["0", "off", "false", "no"].iter().any(|v| asked.eq_ignore_ascii_case(v))
}

fn background_ecores_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_BG_ECORES").ok();
        let free = std::env::var("LARP_CORES").ok().is_some_and(|v| v.trim().eq_ignore_ascii_case("free"));
        background_ecores_allowed(free, asked.as_deref())
    })
}

fn background_ecores_mask() -> Option<usize> {
    if !background_ecores_enabled() {
        return None;
    }
    let bg = BACKGROUND_MASK.load(Relaxed);
    if bg.count_ones() >= 4 {
        Some(bg as usize)
    } else {
        None
    }
}

/// Background processors available for offload (E-cores or the separate layer pool).
pub(crate) fn background_ecores_count() -> usize {
    background_ecores_mask().map_or(0, |m| m.count_ones() as usize)
}

// Coordinator: call placement::bind_split_background(background) in run.rs background_worker before POLICY.
/// With soft CPU sets the GPU's single background callback is already
/// registered by the app. Also enforce the hard partition on split hosts.
/// Hybrid and single-CCD workers keep their existing soft policy alone.
pub fn bind_split_background(background: bool) {
    let selected = placement();
    if matches!(mode(), Mode::Ccd | Mode::Split) && (selected.layer.is_some() || selected.offload.is_some()) {
        bind_background_ecores(background);
    }
}

/// Bind the current background worker to the separate layer pool or the
/// hybrid's spare E-cores. Undo the binding when bulk loading resumes.
pub(crate) fn bind_background_ecores(ecores_only: bool) {
    let Some(bg_mask) = background_ecores_mask() else { return };
    // Restore the worker's original affinity on bulk loads. Its inherited
    // mask may be narrower than the process-wide mask.
    thread_local! { static OLD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
    let previous = OLD.get();
    if ecores_only == (previous != 0) { return; }
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    let old = set(current_thread(), if ecores_only { bg_mask } else { previous });
    if old == 0 {
        tracing::debug!("thread placement: background affinity request declined");
        return;
    }
    OLD.set(if ecores_only { old } else { 0 });
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if ecores_only && !LOGGED.swap(true, Relaxed) {
        tracing::info!(
            processors = listed(bg_mask as u64),
            count = bg_mask.count_ones(),
            "thread placement: background decompression & in-world pipeline workers offloaded to background processors (LARP_BG_ECORES=1)"
        );
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Placement {
    /// Title mask. Frame threads share it unless a split is active.
    bound: Option<usize>,
    /// Separate frame pool only when the topology allows a hard split.
    layer: Option<usize>,
    title_primary: Option<usize>,
    primary: Option<usize>,
    physical: usize,
    /// Logical processors of the frame pool in split, fast or primary mode where
    /// it differs from the process's: the bound mask's, or the better cores'
    /// when too few to bind (still the pool `<=12T` guards and pool sizing use).
    frame_threads: Option<usize>,
    /// `no-lpe`: the processors (P + ring E) title and frame threads are
    /// soft-kept on when they are not hard-bound ([`no_lpe_mask`]).
    no_lpe: Option<u64>,
    /// Soft P-core selection for identified title recording threads only.
    recording: Option<u64>,
    /// `ccd`: the other CCD's processors, for background decompression and
    /// in-world pipeline compiles only, while every frame thread shares
    /// `bound`'s L3 domain.
    offload: Option<u64>,
}

// The two 20T desktops have different P pools (12 LPs on 6 SMT cores,
// 8 LPs on 8 non-SMT cores). Never infer the P mask from a thread count,
// compress the entire title onto it, or promote a restricted remnant.
fn recording_pool(selected: Placement, allowed: u64, fast: u64, background: u64) -> Option<u64> {
    (selected.bound.is_none()
        && selected.layer.is_none()
        && selected.physical >= 6
        && fast.count_ones() >= 8
        && selected.frame_threads == Some(fast.count_ones() as usize)
        && fast & allowed == fast
        && background.count_ones() >= 8
        && (fast | background).count_ones() >= 20)
        .then_some(fast)
}

/// The soft CPU-set mask `LARP_CORES=no-lpe` keeps threads on: the processors
/// sharing an L3 with the P-cores, when the host has LP-E cores outside it and
/// the rest still give the console's processors. After larp-more-better v0.7.0
/// `no_lpe_plan` + `leaves_the_console_its_processors`, GPL-3.0-or-later.
fn no_lpe_mask(
    is_hybrid: bool,
    p_l3_mask: u64,
    lpe_mask: u64,
    ring_e_present: bool,
    allowed: u64,
) -> Option<u64> {
    let non_lpe = p_l3_mask & allowed;
    let lpe = lpe_mask & allowed;
    (is_hybrid
        && ring_e_present
        && lpe != 0
        && non_lpe != allowed
        && non_lpe.count_ones() >= CONSOLE_PROCESSORS as u32)
        .then_some(non_lpe)
}

fn placement() -> Placement {
    static CHOSEN: OnceLock<Placement> = OnceLock::new();
    *CHOSEN.get_or_init(chosen)
}

fn bound_to() -> Option<usize> {
    placement().bound
}

pub(crate) fn physical_fast_cores() -> usize {
    physical_or_estimate(placement().physical, effective_frame_threads())
}

fn physical_or_estimate(physical: usize, logical: usize) -> usize {
    // Without topology, assume two SMT siblings rather than oversizing the DSP pool.
    if physical == 0 { (logical / 2).max(1) } else { physical }
}

fn select_cores(cores: &[(u8, u64)], allowed: u64, preferred: u64, fast: u64, mode: Mode) -> Placement {
    // A process may have only the second sibling, or only a different L3 domain.
    let mut title = preferred & allowed;
    if title == 0 {
        title = fast & allowed;
    }
    if title == 0 {
        title = allowed;
    }
    // Adapted from NEAT 62c1a15. Only the other fastest-class processors
    // are eligible. An asymmetric 6+6 X3D can split even though its larger
    // cache serves fewer than the console's fourteen logical processors.
    let rest = fast & allowed & !title;
    let multi_ccd = matches!(mode, Mode::Ccd | Mode::Split)
        && rest.count_ones() >= 8
        && cores.iter().all(|&(_, mask)| mask & !fast == 0);
    // `ccd`: a preferred L3 domain that alone gives the console's processors
    // keeps the title and the layer's frame threads together (the render
    // thread's lists are translated, relayed and submitted by them every
    // frame), and the other CCD takes background work only.
    let colocate = mode == Mode::Ccd && multi_ccd && title.count_ones() >= CONSOLE_PROCESSORS as u32;
    // A process affinity override may expose just one sibling on the
    // preferred CCD. Don't squeeze the title onto that remnant.
    let split = multi_ccd
        && !colocate
        && (title == preferred || title.count_ones() >= CONSOLE_PROCESSORS as u32);
    let frame = if split { rest } else { title };
    let primaries = |mask: u64| {
        cores.iter().fold(0, |all, &(_, siblings)| {
            let available = siblings & mask;
            all | (available & available.wrapping_neg())
        })
    };
    let primary = primaries(frame);
    let title_primary = if split { primaries(title) } else { primary };
    let restrict = |mask: u64| (mask != 0 && mask != allowed).then_some(mask as usize);
    // After larp-more-better (GPL-3.0-or-later) placement_for_topology.
    // Outside a split, keep Tequila's protection against oversubscribing
    // small P-core pools. Primary remains an explicit one-thread-per-core opt-in.
    let bound = match mode {
        Mode::Ccd | Mode::Split if split => restrict(title),
        Mode::Ccd | Mode::Split | Mode::Fast | Mode::NoLpe => {
            restrict(title).filter(|mask| mask.count_ones() as usize >= CONSOLE_PROCESSORS)
        }
        Mode::Primary => restrict(primary).or_else(|| restrict(frame)),
        Mode::Title | Mode::Free => None,
    };
    let layer = split.then_some(frame as usize);
    let frame_threads = match mode {
        Mode::Ccd | Mode::Split | Mode::Fast | Mode::NoLpe | Mode::Primary => {
            layer.or(bound).or_else(|| restrict(frame)).map(|mask| mask.count_ones() as usize)
        }
        Mode::Title | Mode::Free => None,
    };
    Placement {
        bound,
        layer,
        title_primary: restrict(title_primary).or(bound),
        primary: restrict(primary),
        physical: primary.count_ones() as usize,
        frame_threads,
        no_lpe: None,
        recording: None,
        offload: (colocate && bound.is_some()).then_some(rest),
    }
}

fn chosen() -> Placement {
    let cores = classed_cores().unwrap_or_default();
    let unbound_mode = matches!(mode(), Mode::Title | Mode::Free);
    let unbound_topology = |background: usize| {
        if unbound_mode && !cores.is_empty() {
            larp_gpu::list::set_stream_topology(cores.len(), background);
        }
    };
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        unbound_topology(0);
        tracing::warn!("thread placement: the host would not say the process's processors; nothing is bound");
        return Placement::default();
    }
    let Some((better, fast, shared_l3, caches)) = better(&cores, allowed as u64) else {
        unbound_topology(0);
        tracing::info!("thread placement: the host does not describe its cores in one group; nothing is bound");
        return Placement::default();
    };
    // Decoupled from `selected.bound` (larp-more-better B4): spare E-cores
    // take background workers in every mode, bound title threads or not.
    let mut selected = select_cores(&cores, allowed as u64, better, fast, mode());
    if mode() == Mode::NoLpe && selected.bound.is_none() {
        selected.no_lpe = larp_core::thread_policy::hybrid_topology().and_then(|t| {
            no_lpe_mask(t.is_hybrid, t.p_l3_mask, t.lpe_mask, !t.ring_e_lps.is_empty(), allowed as u64)
        });
        match selected.no_lpe {
            Some(mask) => tracing::info!(
                non_lpe = listed(mask),
                lpe_excluded = listed(allowed as u64 & !mask),
                "thread placement: LARP_CORES=no-lpe; title and frame threads soft-kept off LP-E cores"
            ),
            None => tracing::info!(
                "thread placement: LARP_CORES=no-lpe; no LP-E cores to exclude (or too few others), placed as fast"
            ),
        }
    }
    // Apply the four-spare threshold after excluding LP-E and unrelated
    // cache domains. An AMD split or CCD offload already names its own
    // equal-class pool.
    let background = match (selected.layer, selected.offload) {
        (Some(layer), _) => layer as u64,
        (None, Some(offload)) => offload,
        (None, None) => spare_cores(allowed as u64 & shared_l3, fast),
    };
    if let (Some(offload), Some(frame)) = (selected.offload, selected.bound) {
        let ccd = larp_core::thread_policy::classify_ccd_layout(&caches, fast & allowed as u64);
        tracing::info!(
            ccd = ccd.map_or("unknown", |c| c.as_str()),
            frame = listed(frame as u64),
            background = listed(offload),
            l3 = %caches
                .iter()
                .map(|&(size, mask)| format!("{} MiB over {}", size >> 20, listed(mask)))
                .collect::<Vec<_>>()
                .join("; "),
            "thread placement: multi-CCD host; title and layer frame threads share one L3 domain \
             (the V-Cache CCD on X3D), background decompression and in-world compiles use the other CCD \
             (LARP_CORES=split restores the hard frame split)"
        );
    }
    use larp_core::thread_policy::{self, CpuVendor, SmtPolicyMode};
    if mode() == Mode::Fast
        && thread_policy::cpu_vendor() == CpuVendor::Intel
        && thread_policy::mode() == SmtPolicyMode::HybridAuto
    {
        selected.recording = recording_pool(selected, allowed as u64, fast, background);
    }
    BACKGROUND_MASK.store(background, Relaxed);
    let background = background_ecores_mask().map(|m| listed(m as u64));
    if unbound_mode {
        unbound_topology(background_ecores_count());
        if background.is_some() {
            tracing::info!(?background, "thread placement: title threads free; background workers offloaded to E-cores");
        }
        return selected;
    }
    let physical = selected.physical;
    // Split decompression shares the translator pool, and a CCD offload pool
    // is of the frame cores' own class. Neither is a spare E-core pool for
    // the list scheduler's streaming-pressure decisions.
    let spare = if selected.layer.is_some() || selected.offload.is_some() { 0 } else { background_ecores_count() };
    larp_gpu::list::set_stream_topology(physical, spare);
    let Some(wanted) = selected.bound else {
        match selected.frame_threads {
            Some(frame) => tracing::info!(
                better = listed(better & allowed as u64),
                recording = ?selected.recording.map(listed),
                frame,
                ?background,
                "thread placement: the better cores give fewer than the console's {CONSOLE_PROCESSORS} processors; \
                 title threads are not hard-bound (the host scheduler prefers them)"
            ),
            None => tracing::info!(
                processors = listed(allowed as u64),
                ?background,
                "thread placement: the host's cores are all alike to the process; nothing is bound"
            ),
        }
        return selected;
    };
    tracing::info!(
        bound = listed(wanted as u64),
        layer = listed(selected.layer.unwrap_or(wanted) as u64),
        split = selected.layer.is_some(),
        free = listed(allowed as u64),
        ?background,
        "thread placement: selected title and background processors"
    );
    selected
}

/// Whose a bound thread is.
#[derive(Clone, Copy)]
enum Side {
    Title,
    Layer,
}

/// Threads bound so far: the title's, the layer's frame threads; and binds
/// the host refused.
static BOUND_THREADS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Bind each worker to its side of the chosen placement.
fn bind(thread: *mut c_void, side: Side) {
    let selected = placement();
    let mask = match side {
        Side::Title => selected.bound,
        Side::Layer => selected.layer.or(selected.bound),
    };
    let Some(mask) = mask else {
        if let Some(no_lpe) = selected.no_lpe {
            let label = match side {
                Side::Title => "title-no-lpe",
                Side::Layer => "frame-no-lpe",
            };
            bind_soft(thread, side, no_lpe, label);
        }
        return;
    };
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
            );
        }
        return;
    }
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

/// Soft CPU sets for a thread without a hard binding.
/// After larp-more-better v0.7.0, GPL-3.0-or-later.
fn bind_soft(thread: *mut c_void, side: Side, mask: u64, label: &'static str) {
    use larp_core::thread_policy::{PlacementOutcome, apply_soft_cpuset_mask_to_thread};
    match apply_soft_cpuset_mask_to_thread(thread, label, mask) {
        PlacementOutcome::Applied => {
            BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
        }
        PlacementOutcome::TemporarilyIneligible => {}
        PlacementOutcome::Unsupported | PlacementOutcome::ApiError => {
            if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    error = %std::io::Error::last_os_error(),
                    label,
                    "thread placement: SetThreadSelectedCpuSets unavailable; leaving the OS default"
                );
            }
        }
    }
}

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum AudioCores {
    Fast,
    Primary,
    All,
}

impl AudioCores {
    fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("primary") => Self::Primary,
            Some("all") => Self::All,
            _ => Self::Fast,
        }
    }

    fn get() -> Self {
        static POLICY: OnceLock<AudioCores> = OnceLock::new();
        *POLICY.get_or_init(|| Self::parse(std::env::var("LARP_AUDIO_CORES").ok().as_deref()))
    }

    fn mask(self, selected: Placement) -> Option<usize> {
        match self {
            Self::Fast => selected.layer.or(selected.bound),
            Self::Primary => selected.primary.or(selected.bound),
            Self::All => None,
        }
    }

    fn overrides_title(self, mode: Mode) -> bool {
        self == Self::Primary && mode != Mode::Title
    }
}

fn bind_audio(thread: *mut c_void, mask: Option<usize>) {
    if let Some(mask) = mask {
        // SAFETY: a host thread handle and a subset of the process mask.
        if unsafe { windows_sys::Win32::System::Threading::SetThreadAffinityMask(thread, mask) } == 0 {
            tracing::debug!("audio: host declined thread affinity");
        }
    }
}

fn disable_thread_power_throttling(thread: *mut c_void) -> bool {
    use windows_sys::Win32::System::Threading::{
        SetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION,
        THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE, ThreadPowerThrottling,
    };
    let keep = THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0,
    };
    // SAFETY: the host borrows the thread handle and the typed state only for this call.
    unsafe {
        SetThreadInformation(thread, ThreadPowerThrottling, (&raw const keep).cast(), size_of_val(&keep) as u32) != 0
    }
}

// The task handle must be reverted by the thread that registered it. Keeping
// the raw pointer in the guard makes it neither Send nor Sync.
pub(crate) struct ProAudio {
    handle: *mut c_void,
    revert: unsafe extern "system" fn(*mut c_void) -> i32,
}

impl Drop for ProAudio {
    fn drop(&mut self) {
        // SAFETY: this guard owns one successful registration on this thread.
        unsafe { (self.revert)(self.handle) };
    }
}

#[cfg(windows)]
fn register_pro_audio() -> Option<ProAudio> {
    type Set = unsafe extern "system" fn(*const u16, *mut u32) -> *mut c_void;
    type Revert = unsafe extern "system" fn(*mut c_void) -> i32;
    // Resolve both exports before acquiring anything. The host caches the DLL.
    static AVRT: OnceLock<Option<(Set, Revert)>> = OnceLock::new();
    let &(set, revert) = AVRT.get_or_init(|| {
        let set = crate::host::function("avrt.dll", "AvSetMmThreadCharacteristicsW")?;
        let revert = crate::host::function("avrt.dll", "AvRevertMmThreadCharacteristics")?;
        // SAFETY: these are the documented signatures of the System32 exports.
        Some(unsafe {
            (std::mem::transmute::<usize, Set>(set), std::mem::transmute::<usize, Revert>(revert))
        })
    }).as_ref()?;
    let mut index = 0;
    // SAFETY: NUL-terminated task name and a writable task index.
    let handle = unsafe { set(windows_sys::w!("Pro Audio"), &mut index) };
    if handle.is_null() {
        None
    } else {
        Some(ProAudio { handle, revert })
    }
}

#[cfg(not(windows))]
fn register_pro_audio() -> Option<ProAudio> {
    None
}

// Keep real-time MMCSS scheduling opt-in on hybrid and small CPUs, where
// boosting more workers can starve the threads they depend on.
pub(crate) fn audio_mmcss() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| priority_opt_in(std::env::var("LARP_AUDIO_MMCSS").ok().as_deref()))
}

/// Keep the returned guard for the whole worker loop. XMA can opt out of
/// priority changes while keeping the console float mode and affinity.
#[must_use]
pub(crate) fn audio_thread(priority: Option<i32>, role: &'static str, mmcss: bool) -> Option<ProAudio> {
    console_float_mode();
    let thread = current_thread();
    bind_audio(thread, AudioCores::get().mask(placement()));
    let priority = priority?;
    let high_qos = disable_thread_power_throttling(thread);
    // SAFETY: the pseudo-handle refers to this worker.
    let raised = unsafe { windows_sys::Win32::System::Threading::SetThreadPriority(thread, priority) != 0 };
    let guard = if mmcss { register_pro_audio() } else { None };
    tracing::info!(role, priority, raised, high_qos, mmcss = guard.is_some(), "audio: worker scheduling");
    guard
}

thread_local! {
    static TITLE_ATTEMPTED: Cell<bool> = const { Cell::new(false) };
    static TITLE_AUDIO: Cell<Option<ProAudio>> = const { Cell::new(None) };
}

fn ensure_title_audio(priority: i32, register: impl FnOnce() -> Option<ProAudio>) {
    // GetThreadPriority returns i32::MAX on error. Never promote that case,
    // or retry a refused registration on subsequent priority requests.
    if priority == THREAD_PRIORITY_TIME_CRITICAL && !TITLE_ATTEMPTED.replace(true) {
        let guard = register();
        static LOGGED: OnceLock<()> = OnceLock::new();
        LOGGED.get_or_init(|| tracing::info!(mmcss = guard.is_some(), "audio: title Pro Audio registration"));
        TITLE_AUDIO.set(guard);
    }
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run and sets the console's floating-point mode. Called first by such a thread.
pub fn title_thread() {
    console_float_mode();
    bind(current_thread(), Side::Title);
    full_speed(current_thread());
}

fn ecoqos_opt_out(asked: Option<&str>) -> bool {
    !asked
        .map(str::trim)
        .is_some_and(|v| ["0", "off", "false", "no", "allow"].iter().any(|k| v.eq_ignore_ascii_case(k)))
}

/// Whether the threads that run the title and the layer's frame threads opt
/// out of Windows 11 EcoQoS one by one (`LARP_DISABLE_ECOQOS`, default on;
/// `=0` leaves them to the process's setting).
fn ecoqos_disabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| ecoqos_opt_out(std::env::var("LARP_DISABLE_ECOQOS").ok().as_deref()))
}

/// The thread's own EcoQoS opt-out (`THREAD_POWER_THROTTLING_EXECUTION_SPEED`
/// controlled and cleared). The process opts out as a whole
/// (`runtime::use_console_timers`); a thread's explicit state takes
/// precedence over the process's and over the scheduler's own QoS guess for
/// a thread of a window in the background, so a recording, submitting or
/// frame thread is never slowed down or steered to an efficiency core for
/// power's sake. No effect on placement or priority.
fn full_speed(thread: *mut c_void) {
    use windows_sys::Win32::System::Threading::{
        SetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        THREAD_POWER_THROTTLING_STATE, ThreadPowerThrottling,
    };
    if !ecoqos_disabled() {
        return;
    }
    let state = THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0,
    };
    // SAFETY: `thread` is the calling thread's pseudo-handle or a handle
    // `CreateThread` just returned (full access); `state` outlives the call.
    // Windows 10 before 1709 and Wine refuse the class: nothing changes.
    unsafe {
        SetThreadInformation(thread, ThreadPowerThrottling, (&raw const state).cast(), size_of_val(&state) as u32);
    }
}

/// MXCSR's flush-to-zero (results) and denormals-are-zero (inputs) bits.
#[cfg(target_arch = "x86_64")]
const FTZ_DAZ: u32 = 0x8000 | 0x0040;

/// Whether title threads get [`FTZ_DAZ`]: on unless `LARP_DENORMALS=keep`.
fn flush_denormals() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let keep = std::env::var("LARP_DENORMALS").is_ok_and(|v| v.trim().eq_ignore_ascii_case("keep"));
        tracing::info!(
            flush = !keep,
            "title threads: denormal floats flushed to zero as on the console (LARP_DENORMALS=keep turns it off)"
        );
        !keep
    })
}

/// Enables the console's denormal handling to avoid slow subnormal arithmetic
/// in the title's mixer and the XMA decoder.
pub(crate) fn console_float_mode() {
    if !flush_denormals() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let mut csr = 0u32;
        // SAFETY: reads and writes this thread's SSE control word; only the
        // two denormal bits change.
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack));
            csr |= FTZ_DAZ;
            std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const csr, options(nostack));
        }
    }
}

/// A title thread's start routine and its parameter, for [`title_start`].
struct Start {
    start: extern "system" fn(*mut c_void) -> u32,
    parameter: *mut c_void,
    recording: Option<u64>,
}

/// Where a title image's new thread starts: the console's floating point
/// mode first, then the title's own start routine.
extern "system" fn title_start(start: *mut c_void) -> u32 {
    // SAFETY: made by `CreateThread` below with `Box::into_raw`, for this
    // thread alone.
    let Start { start, parameter, recording } = *unsafe { Box::from_raw(start.cast::<Start>()) };
    console_float_mode();
    // The title sets audio priority on suspended threads before ResumeThread.
    // MMCSS is caller-only. Read our own priority here, avoiding stale thread
    // IDs, a cross-thread handshake and checks in the packet or sleep paths.
    if audio_mmcss() {
        // SAFETY: the pseudo-handle refers to this newly started thread.
        let priority = unsafe { windows_sys::Win32::System::Threading::GetThreadPriority(current_thread()) };
        ensure_title_audio(priority, register_pro_audio);
    }
    // `no-lpe` binds nothing before start: the thread soft-selects its CPU
    // sets itself, before any title code.
    if let Some(mask) = recording {
        bind_soft(current_thread(), Side::Title, mask, "title-recording");
    } else if placement().no_lpe.is_some() {
        bind(current_thread(), Side::Title);
    }
    let result = start(parameter);
    if TITLE_ATTEMPTED.get() {
        drop(TITLE_AUDIO.take());
    }
    result
}

/// Binds a thread of the layer's that does a frame's work (`larp_gpu::on_frame_thread`).
fn frame_thread() {
    bind(current_thread(), Side::Layer);
    full_speed(current_thread());
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 3]> = Mutex::new([0; 3]);
    let now: [u64; 3] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: bound to the better cores so far: {} title threads, {} of the layer's frame threads; \
         {} binds refused",
        now[0],
        now[1],
        now[2]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    // Read before the thread can run and free its start block.
    let entry = title_entry_rva(start, parameter);
    let (start, parameter, wrapped) = if !start.is_null() {
        // SAFETY: the title passes a thread start routine with this signature.
        let routine = unsafe { std::mem::transmute::<*const c_void, extern "system" fn(*mut c_void) -> u32>(start) };
        let recording = placement().recording.filter(|_| recording_entry(entry));
        let wrapped = Box::into_raw(Box::new(Start { start: routine, parameter, recording }));
        (title_start as *const c_void, wrapped.cast::<c_void>(), Some(wrapped))
    } else {
        (start, parameter, None)
    };
    // Even on unbound hosts a worker can set its own priority immediately.
    // Publish its role (or clear a recycled ID) before it can run. Ask
    // CreateThread for the ID directly to avoid a second GetThreadId call.
    let mut created_id = 0;
    let thread = create(attributes, stack, start, parameter, flags | CREATE_SUSPENDED, &mut created_id);
    if thread.is_null() {
        if let Some(wrapped) = wrapped {
            // SAFETY: Windows did not create a thread to take ownership.
            drop(unsafe { Box::from_raw(wrapped) });
        }
    } else {
        record_thread_entry(created_id, entry);
        if !id.is_null() {
            // SAFETY: the title supplied a writable thread ID output.
            unsafe { id.write_unaligned(created_id) };
        }
        if bound_to().is_some() {
            bind(thread, Side::Title);
        }
        full_speed(thread);
        if flags & CREATE_SUSPENDED == 0 {
            host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread);
        }
    }
    thread
}

/// The title's thread-start trampoline: its parameter is `[real_fn, real_arg, handle]`.
const TITLE_THREAD_TRAMPOLINE: usize = 0x221_5EA0;
/// Subrender command-list recording workers.
const TITLE_SUBRENDER_ENTRY: usize = 0x43C_4140;
/// Render thread (`0x23cefb0` tail-calls `0x23cefe0`).
const TITLE_RENDER_ENTRIES: [usize; 2] = [0x23C_EFB0, 0x23C_EFE0];
/// Shared by SysDependency job workers (+2) and the audio mixer (time critical).
const TITLE_JOB_WORKER_ENTRY: usize = 0x221_C1F0;

fn recording_entry(entry: Option<usize>) -> bool {
    entry.is_some_and(|rva| rva == TITLE_SUBRENDER_ENTRY || TITLE_RENDER_ENTRIES.contains(&rva))
}

/// Real guest entry RVA of a title thread started through the title's
/// trampoline (`title + 0x2215ea0`), else `None`. Ported from larp-more-better
/// (GPL-3.0-or-later) `record_thread_entry`.
fn title_entry_rva(start: *const c_void, parameter: *mut c_void) -> Option<usize> {
    if start.is_null() || parameter.is_null() {
        return None;
    }
    let base = crate::runtime::main_image()?;
    if (start as usize).wrapping_sub(base) != TITLE_THREAD_TRAMPOLINE {
        return None;
    }
    // SAFETY: the title's trampoline takes a live `[real_fn, real_arg, handle]`
    // block, owned by the creator until the new thread starts.
    let real_fn = unsafe { parameter.cast::<usize>().read_unaligned() };
    let rva = real_fn.wrapping_sub(base);
    (rva < crate::runtime::image_size(base)).then_some(rva)
}

/// Entry RVA of each title thread by thread ID (IDs, unlike handles, also
/// match the pseudo-handle a thread uses on itself).
static THREAD_ENTRY_RVA: Mutex<Option<std::collections::HashMap<u32, usize>>> = Mutex::new(None);

fn record_thread_entry(id: u32, entry: Option<usize>) {
    let mut map = THREAD_ENTRY_RVA.lock().unwrap_or_else(|e| e.into_inner());
    // Only these roles change a priority request. A middleware thread
    // reusing a render ID must not inherit HIGHEST (or a job demotion).
    if let Some(rva) = entry.filter(|&rva| recording_entry(Some(rva)) || rva == TITLE_JOB_WORKER_ENTRY) {
        map.get_or_insert_with(std::collections::HashMap::new).insert(id, rva);
    } else if let Some(map) = map.as_mut() {
        map.remove(&id);
    }
}

fn thread_entry_rva(thread: *mut c_void) -> Option<usize> {
    // SAFETY: the title passes a thread handle; a bad one returns 0.
    let id = unsafe { windows_sys::Win32::System::Threading::GetThreadId(thread) };
    if id == 0 {
        return None;
    }
    THREAD_ENTRY_RVA.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&id).copied()
}

/// Console-vs-PC priority inversion: on the console the recording threads
/// own their cores, on a PC wake-boosted SysDependency job workers (+2)
/// preempt them mid command list. Boost Subrender/Render to `HIGHEST` (+2)
/// and drop job workers to `NORMAL`; the title cap ([`title_priority_max`])
/// still applies afterwards. Time-critical (mixer) requests are untouched.
/// Ported from larp-more-better (GPL-3.0-or-later) `SetThreadPriority`.
fn title_priority_for_entry(rva: Option<usize>, priority: i32) -> i32 {
    use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_NORMAL};
    match rva {
        _ if recording_entry(rva) && priority < THREAD_PRIORITY_HIGHEST => THREAD_PRIORITY_HIGHEST,
        Some(TITLE_JOB_WORKER_ENTRY) if priority == THREAD_PRIORITY_HIGHEST => THREAD_PRIORITY_NORMAL,
        _ => priority,
    }
}

/// Whether a priority request marks a job worker: the audio mixer starts at
/// the same entry, but asks for time critical.
fn job_worker(rva: Option<usize>, priority: i32) -> bool {
    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_HIGHEST;
    rva == Some(TITLE_JOB_WORKER_ENTRY) && priority == THREAD_PRIORITY_HIGHEST
}

/// The job workers' processors with `LARP_JOB_CORES=all`: the title's and the
/// `spare` slower ones. `None` leaves them bound like the title's other
/// threads: not asked for, nothing bound, no spare cores, or the spare ones
/// belong to another cache domain (a job's data would cross between the two).
fn job_mask(asked: Option<&str>, selected: Placement, spare: usize) -> Option<usize> {
    let all = asked.is_some_and(|v| v.trim().eq_ignore_ascii_case("all"));
    if !all || selected.layer.is_some() || selected.offload.is_some() {
        return None;
    }
    selected.bound.filter(|bound| spare & !bound != 0).map(|bound| bound | spare)
}

/// Lets a job worker use the spare slower cores (`LARP_JOB_CORES=all`). In
/// play one to two of the thirteen workers are awake but wait for one of the
/// title's processors, while the spare cores are mostly idle. A job takes
/// longer on a slower core, so this stays off until a run shows a gain.
fn widen_job_worker(thread: *mut c_void) {
    static MASK: OnceLock<Option<usize>> = OnceLock::new();
    let mask = *MASK.get_or_init(|| {
        // Choosing the placement also finds the spare cores.
        let selected = placement();
        let asked = std::env::var("LARP_JOB_CORES").ok();
        let mask = job_mask(asked.as_deref(), selected, BACKGROUND_MASK.load(Relaxed) as usize);
        if let Some(mask) = mask {
            tracing::info!(
                processors = listed(mask as u64),
                "thread placement: the title's job workers may use the spare cores too (LARP_JOB_CORES=all)"
            );
        }
        mask
    });
    let Some(mask) = mask else { return };
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        tracing::warn!(
            error = %std::io::Error::last_os_error(),
            "thread placement: the host refused a job worker the spare cores; it stays on the title's"
        );
    }
}

/// A title image's mask for a thread: in [`Mode::Fast`] not passed on (the
/// module's text; the answer is the mask the thread is taken to have, the
/// better cores); in the other modes the host's call as it is.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    match bound_to() {
        Some(bound) => {
            SAID.call_once(|| {
                tracing::debug!(
                    asked = listed(mask as u64),
                    "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
                )
            });
            bound
        }
        None => host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, mask),
    }
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found.iter().filter(|core| core.0 == fastest && core.1 != 0).map(|core| core.1).collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors: these host processors.
    Host(u64),
    /// A mask of console processors on a host with no core for each: the
    /// thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS).filter(|k| mask >> k & 1 == 1).fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity { mask: mask as usize, ..asked };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

/// Effective logical processor count available to frame workers
/// (the layer pool in a split, else the fast or primary pool, or
/// total logical processors).
pub fn effective_frame_threads() -> usize {
    placement()
        .frame_threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get()))
}

/// On a split host, locks and priority requests belong to the title's CCD.
pub(super) fn effective_title_threads() -> usize {
    bound_to().map_or_else(effective_frame_threads, |mask| mask.count_ones() as usize)
}

/// Caps title thread priority requests on 6-core/12-thread and smaller CPUs
/// (`LARP_TITLE_PRIORITY_MAX`, default `1` = `THREAD_PRIORITY_ABOVE_NORMAL` on
/// <=12 logical processors, unclamped on larger CPUs; MiniXS #501).
fn title_priority_max() -> Option<i32> {
    static MAX: OnceLock<Option<i32>> = OnceLock::new();
    *MAX.get_or_init(|| {
        if let Ok(raw) = std::env::var("LARP_TITLE_PRIORITY_MAX") {
            let s = raw.trim();
            if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
                return None;
            }
            if let Ok(v) = s.parse::<i32>() {
                tracing::info!(max_priority = v, "title thread priority cap set via LARP_TITLE_PRIORITY_MAX");
                return Some(v.clamp(-2, 15));
            }
        }
        let logical = effective_title_threads();
        if logical <= 12 {
            tracing::info!(
                max_priority = 1,
                logical,
                "title thread priority capped at ABOVE_NORMAL (+1) on <=12T bound/logical pool (MiniXS #501; LARP_TITLE_PRIORITY_MAX=off disables)"
            );
            Some(1)
        } else {
            None
        }
    })
}

fn priority_opt_in(value: Option<&str>) -> bool {
    value.is_some_and(|s| {
        let s = s.trim();
        s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true")
    })
}

/// Opt-in pending timing on this runtime. Adapted from ka1qux/clancy-larp
/// 9be9ccf (GPL-3.0-or-later). Here list resets can be replayed by helpers,
/// so the runner scopes the boost to the title's actual render phases.
pub fn recording_priority_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| priority_opt_in(std::env::var("LARP_RECORD_PRIORITY").ok().as_deref()))
}

/// Preserve the title's priority cap and any priority change during a phase.
/// In particular, a serial phase can run on a thread with other duties.
pub fn with_recording_priority<T>(record: impl FnOnce() -> T) -> T {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, SetThreadPriority};
    if !recording_priority_enabled() {
        return record();
    }
    // SAFETY: the pseudo-handle is used synchronously on the calling thread.
    let thread = unsafe { GetCurrentThread() };
    record_at_priority(
        title_priority_max(),
        || unsafe { GetThreadPriority(thread) },
        |priority| unsafe { SetThreadPriority(thread, priority) != 0 },
        record,
    )
}

fn record_at_priority<T>(
    cap: Option<i32>,
    get: impl Fn() -> i32,
    set: impl Fn(i32) -> bool,
    record: impl FnOnce() -> T,
) -> T {
    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_HIGHEST;
    let target = cap.map_or(THREAD_PRIORITY_HIGHEST, |max| max.min(THREAD_PRIORITY_HIGHEST));
    let before = get();
    // GetThreadPriority returns i32::MAX on failure, which also skips the raise.
    if before >= target || !set(target) {
        return record();
    }
    struct Restore<F: Fn()>(F);
    impl<F: Fn()> Drop for Restore<F> {
        fn drop(&mut self) {
            (self.0)();
        }
    }
    let _restore = Restore(|| {
        if get() == target && !set(before) {
            static WARNED: OnceLock<()> = OnceLock::new();
            WARNED.get_or_init(|| tracing::warn!("thread placement: could not restore priority after recording"));
        }
    });
    record()
}

/// Clamps non-realtime title `SetThreadPriority` requests to [`title_priority_max`]
/// so high-priority Xbox worker threads cannot starve D3D12/submit threads on 6C/12T,
/// while ALWAYS preserving `THREAD_PRIORITY_TIME_CRITICAL` (`>= 15`) so the title's
/// real-time audio mixer never drops below audio priority (fixes v0.5.0 audio crackle).
pub extern "system" fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32 {
    let adjusted = if priority >= THREAD_PRIORITY_TIME_CRITICAL {
        priority
    } else {
        let rva = thread_entry_rva(thread);
        if job_worker(rva, priority) {
            widen_job_worker(thread);
        }
        let adjusted = title_priority_for_entry(rva, priority);
        if adjusted != priority {
            tracing::debug!(
                entry = format_args!("title+{:#x}", rva.unwrap_or_default()),
                from = priority,
                to = adjusted,
                cap = ?title_priority_max(),
                "thread priority adjusted for PC scheduling"
            );
        }
        adjusted
    };
    set_thread_priority(thread, adjusted, audio_mmcss(), register_pro_audio)
}

fn set_thread_priority(
    thread: *mut c_void,
    priority: i32,
    mmcss: bool,
    register: impl FnOnce() -> Option<ProAudio>,
) -> i32 {
    use windows_sys::Win32::System::Threading::{GetCurrentThreadId, GetThreadId};
    let clamped = if priority >= THREAD_PRIORITY_TIME_CRITICAL {
        priority
    } else {
        match title_priority_max() {
            Some(max_p) if priority > max_p => max_p,
            _ => priority,
        }
    };
    let result = host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32)(thread, clamped);
    if result == 0 {
        return result;
    }
    if priority == THREAD_PRIORITY_TIME_CRITICAL {
        let eco_qos_disabled = disable_thread_power_throttling(thread);
        if AudioCores::get().overrides_title(mode()) {
            bind_audio(thread, placement().title_primary);
        }
        static LOGGED: OnceLock<()> = OnceLock::new();
        LOGGED.get_or_init(|| {
            tracing::info!(eco_qos_disabled, mmcss_opt_in = mmcss, "audio: time-critical title thread")
        });
    }
    // Remote raises after title_start and remote lowerings cannot register or
    // revert MMCSS; both operations must run on the target thread itself.
    // SAFETY: the host accepted this handle. A failed ID query returns zero.
    if mmcss && unsafe { GetThreadId(thread) == GetCurrentThreadId() } {
        if priority < THREAD_PRIORITY_TIME_CRITICAL {
            if TITLE_ATTEMPTED.replace(false) {
                if let Some(guard) = TITLE_AUDIO.take() {
                    drop(guard);
                    // Re-apply the lowered priority in case MMCSS revert restored TIME_CRITICAL.
                    let _ = host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32)(
                        thread, clamped,
                    );
                }
            }
        } else {
            ensure_title_audio(priority, register);
        }
    }
    result
}

/// Keeps Windows wake boosts active when the title tries to disable them.
pub extern "system" fn SetProcessPriorityBoost(process: *mut c_void, disable: i32) -> i32 {
    static KEEP: OnceLock<bool> = OnceLock::new();
    let keep = *KEEP.get_or_init(|| {
        !std::env::var("LARP_PRIORITY_BOOST")
            .is_ok_and(|value| value.trim() == "0" || value.trim().eq_ignore_ascii_case("allow"))
    });
    if keep && disable != 0 {
        tracing::debug!("priority boost: kept Windows wake boosts enabled");
        return 1;
    }
    host!("kernel32.dll", "SetProcessPriorityBoost": extern "system" fn(*mut c_void, i32) -> i32)(process, disable)
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![
            hle_export!(SetThreadGroupAffinity),
            hle_export!(SetThreadAffinityMask),
            hle_export!(CreateThread),
            hle_export!(SetThreadPriority),
            hle_export!(SetProcessPriorityBoost),
        ],
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{AudioCores, CONSOLE_PROCESSORS, Mode, fastest_mask, largest_cache_mask, select_cores};

    pub(crate) fn frame_counts(physical: usize, smt: bool, efficiency: usize) -> (usize, usize) {
        let width = if smt { 2 } else { 1 };
        let mut cores = (0..physical)
            .map(|i| (1, ((1u64 << width) - 1) << (width * i)))
            .collect::<Vec<_>>();
        cores.extend((0..efficiency).map(|i| (0, 1 << (width * physical + i))));
        let allowed = (1 << (width * physical + efficiency)) - 1;
        let fast = fastest_mask(&cores).unwrap();
        let selected = select_cores(&cores, allowed, fast, fast, Mode::Fast);
        (selected.frame_threads.unwrap_or(allowed.count_ones() as usize), selected.physical)
    }

    #[test]
    fn fast_mode_hard_binds_only_console_sized_pools() {
        use super::Placement;
        // (P cores, SMT, E cores) -> (bound, frame pool).
        let run = |physical: usize, smt: bool, efficiency: usize, mode: Mode| -> (Placement, u64) {
            let width = if smt { 2 } else { 1 };
            let mut cores = (0..physical)
                .map(|i| (1u8, ((1u64 << width) - 1) << (width * i)))
                .collect::<Vec<_>>();
            cores.extend((0..efficiency).map(|i| (0u8, 1u64 << (width * physical + i))));
            let allowed = (1u64 << (width * physical + efficiency)) - 1;
            let fast = fastest_mask(&cores).unwrap();
            (select_cores(&cores, allowed, fast, fast, mode), fast)
        };
        // i5-14600K 6P+8E: 12 P processors, not hard-pinned; pool still 12.
        let (p, _) = run(6, true, 8, Mode::Fast);
        assert_eq!(p.bound, None);
        assert_eq!(p.frame_threads, Some(12));
        // Arrow Lake 8P+16E: 8 P processors, not hard-pinned.
        let (p, _) = run(8, false, 16, Mode::Fast);
        assert_eq!(p.bound, None);
        assert_eq!(p.frame_threads, Some(8));
        // i9-14900K 8P+16E: 16 P processors, bound to the P-cores.
        let (p, fast) = run(8, true, 16, Mode::Fast);
        assert_eq!(p.bound, Some(fast as usize));
        assert_eq!(p.frame_threads, Some(16));
        // Exactly the console's 14 binds.
        let (p, fast) = run(7, true, 4, Mode::Fast);
        assert_eq!(p.bound, Some(fast as usize));
        assert_eq!(fast.count_ones() as usize, CONSOLE_PROCESSORS);
        // free and title never bind and leave the pool to the host.
        for mode in [Mode::Free, Mode::Title] {
            let (p, _) = run(8, true, 16, mode);
            assert_eq!((p.bound, p.frame_threads), (None, None));
        }
        // Homogeneous: nothing to prefer.
        let (p, _) = run(8, true, 0, Mode::Fast);
        assert_eq!((p.bound, p.frame_threads), (None, None));
    }

    #[test]
    fn free_core_mode_leaves_background_workers_unbound_unless_forced() {
        assert!(!super::background_ecores_allowed(true, None));
        assert!(!super::background_ecores_allowed(true, Some("0")));
        assert!(super::background_ecores_allowed(true, Some("1")));
        assert!(super::background_ecores_allowed(false, None));
        for value in ["Off", " false ", "NO", "0"] {
            assert!(!super::background_ecores_allowed(false, Some(value)));
        }
    }

    #[test]
    fn recycled_thread_ids_do_not_inherit_priority_adjustments() {
        use super::{TITLE_JOB_WORKER_ENTRY, TITLE_SUBRENDER_ENTRY, record_thread_entry, thread_entry_rva};
        // A dedicated live thread owns this ID throughout the test.
        std::thread::spawn(|| {
            // SAFETY: reads only the calling thread's ID.
            let id = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            for (role, replacement) in [(TITLE_SUBRENDER_ENTRY, None), (TITLE_JOB_WORKER_ENTRY, Some(1))] {
                record_thread_entry(id, Some(role));
                assert_eq!(thread_entry_rva(super::current_thread()), Some(role));
                record_thread_entry(id, replacement);
                assert_eq!(thread_entry_rva(super::current_thread()), None);
            }
        }).join().unwrap();
    }

    #[test]
    fn alder_lake_audio_and_recorders_share_fast_cores_without_background_overlap() {
        let mut cores = smt_cores(8);
        cores.extend((16..24).map(|lp| (0, 1 << lp)));
        let fast = fastest_mask(&cores).unwrap();
        for allowed in [0xff_ffff, 0x7f_fffd] {
            let selected = select_cores(&cores, allowed, fast, fast, Mode::Fast);
            let bg = super::spare_cores(allowed, fast);
            let audio = AudioCores::Fast.mask(selected).unwrap();
            assert_eq!(selected.bound, Some(audio));
            assert_eq!(audio as u64, fast & allowed);
            assert_eq!(selected.frame_threads, Some(audio.count_ones() as usize));
            assert_eq!(selected.physical, 8);
            assert_eq!(bg, allowed & !fast);
            assert_eq!(bg & audio as u64, 0);
            assert_eq!(super::recording_pool(selected, allowed, fast, bg), None);
        }
    }

    #[test]
    fn intel_20t_recorders_and_background_workers_use_disjoint_pools() {
        use super::{recording_pool, spare_cores};
        use larp_core::thread_policy::{SmtPlan, build_cores_from_masks};
        // Physical P, LPs per P, E, expected P mask, expected E mask.
        // Also compare 24T Arrow Lake and 32T 13900K/14900K.
        for (physical, width, e, p_mask, e_mask) in [
            (6, 2, 8, 0xfff, 0xf_f000),
            (8, 1, 12, 0xff, 0xf_ff00),
            (8, 1, 16, 0xff, 0xff_ff00),
            (8, 2, 16, 0xffff, 0xffff_0000),
        ] {
            let mut cores: Vec<_> = (0..physical)
                .map(|i| (1, ((1u64 << width) - 1) << (i * width)))
                .collect();
            cores.extend((0..e).map(|i| (0, 1u64 << (physical * width + i))));
            let allowed = p_mask | e_mask;
            let fast = fastest_mask(&cores).unwrap();
            let selected = select_cores(&cores, allowed, fast, fast, Mode::Fast);
            assert_eq!(fast, p_mask);
            assert_eq!(selected.physical, physical);
            assert_eq!(selected.frame_threads, Some(physical * width));
            assert_eq!(selected.layer, None);
            let caches = [(32 << 20, allowed)];
            let shared = super::shared_l3_mask(&cores, &caches, fast);
            let background = spare_cores(allowed & shared, fast);
            assert_eq!(background, e_mask);
            // The GPU callback registered before placement uses the soft
            // SMT plan. DirectStorage uses our hard mask. They must agree.
            let hardware = build_cores_from_masks(&cores, &caches).unwrap();
            let plan = SmtPlan::from_cores(&hardware, allowed).unwrap();
            let soft = plan.background_lps.iter().fold(0u64, |m, lp| m | (1u64 << lp));
            assert_eq!(soft, background);
            let recording = recording_pool(selected, allowed, fast, background);
            if physical * width >= CONSOLE_PROCESSORS {
                assert_eq!((selected.bound, recording), (Some(p_mask as usize), None));
            } else {
                assert_eq!((selected.bound, recording), (None, Some(p_mask)));
            }
            assert_eq!(background & p_mask, 0);
        }
    }

    #[test]
    fn background_excludes_unknown_and_non_shared_processors_before_counting_spares() {
        let cores: Vec<_> = (0..20).map(|i| (u8::from(i < 8), 1u64 << i)).collect();
        let fast = fastest_mask(&cores).unwrap();
        let caches = [(32, 0x10_0fff), (8, 0xf_f000)];
        let shared = super::shared_l3_mask(&cores, &caches, fast);
        assert_eq!(shared, 0xfff);
        assert_eq!(super::spare_cores(shared, fast), 0xf00);
        assert_eq!(super::spare_cores(shared & !0x100, fast), 0);
        assert_eq!(super::shared_l3_mask(&cores, &[], fast), 0);
    }

    #[test]
    fn recording_preference_respects_role_and_restricted_or_small_pools() {
        use super::{TITLE_JOB_WORKER_ENTRY, TITLE_RENDER_ENTRIES, TITLE_SUBRENDER_ENTRY, recording_entry, recording_pool};
        for entry in TITLE_RENDER_ENTRIES.into_iter().chain([TITLE_SUBRENDER_ENTRY]) {
            assert!(recording_entry(Some(entry)));
        }
        for entry in [None, Some(0), Some(TITLE_JOB_WORKER_ENTRY)] {
            assert!(!recording_entry(entry));
        }
        // E cores first, P cores last. Masking off P cores cannot promote E cores.
        let cores: Vec<_> = (0..20).map(|i| (u8::from(i >= 12), 1u64 << i)).collect();
        let fast = fastest_mask(&cores).unwrap();
        let choose = |allowed| {
            let selected = select_cores(&cores, allowed, fast, fast, Mode::Fast);
            recording_pool(selected, allowed, fast, super::spare_cores(allowed, fast))
        };
        assert_eq!(choose(0xf_ffff), Some(0xff000));
        assert_eq!(choose(0x7_ffff), None);
        assert_eq!(choose(0xf_f00f), None);
        assert_eq!(choose(0xfff), None);
    }

    #[test]
    fn split_is_automatic_and_respects_explicit_worker_policies() {
        use super::{auto_translators, parse_mode};
        for raw in [None, Some(""), Some("auto"), Some(" CCD ")] {
            assert_eq!(parse_mode(raw), Some(Mode::Ccd));
        }
        assert_eq!(parse_mode(Some(" Split ")), Some(Mode::Split));
        assert_eq!(parse_mode(Some("fast")), Some(Mode::Fast));
        assert_eq!(parse_mode(Some("PRIMARY")), Some(Mode::Primary));
        assert_eq!(parse_mode(Some("title")), Some(Mode::Title));
        assert_eq!(parse_mode(Some("free")), Some(Mode::Free));
        assert_eq!(parse_mode(Some("unknown")), None);
        assert!(auto_translators(None));
        assert!(auto_translators(Some(" AUTO ")));
        for raw in ["all", "off", "0", "false", "free", "fast"] {
            assert!(!auto_translators(Some(raw)));
        }
    }

    #[test]
    fn split_partitions_equal_and_asymmetric_ccds_within_process_affinity() {
        let cores: Vec<_> = (0..16).map(|i| (1, 3u64 << (i * 2))).collect();
        let fast = fastest_mask(&cores).unwrap();
        let (first, second) = (0xffff, 0xffff_0000);
        let equal = largest_cache_mask(&[(32, first), (32, second)], fast);
        let split = |allowed| select_cores(&cores, allowed, equal, fast, Mode::Split);
        let both = split(fast);
        assert_eq!((both.bound, both.layer), (Some(0xffff), Some(0xffff_0000)));
        assert_eq!((both.physical, both.frame_threads), (8, Some(16)));
        assert_eq!(AudioCores::Fast.mask(both), both.layer);
        assert_eq!(AudioCores::Primary.mask(both), Some(0x5555_0000));
        assert_eq!(both.title_primary, Some(0x5555));
        assert_eq!(AudioCores::All.mask(both), None);
        let x3d = largest_cache_mask(&[(32, first), (96, second)], fast);
        let reversed = select_cores(&cores, fast, x3d, fast, Mode::Split);
        assert_eq!((reversed.bound, reversed.layer), (both.layer, both.bound));

        // Exactly eight spare threads suffice. Seven fall back to fast.
        let partial = split(0xff_ffff);
        assert_eq!(partial.layer, Some(0xff_0000));
        assert_eq!((partial.physical, partial.frame_threads), (4, Some(8)));
        assert_eq!(split(0x7f_ffff).layer, None);
        let restricted = split(second | 1);
        assert_eq!((restricted.bound, restricted.layer), (None, None));
        assert_eq!(split(second).bound, None);
        assert_eq!(split(second).layer, None);
        for mode in [Mode::Fast, Mode::Primary, Mode::Free, Mode::Title] {
            assert_eq!(select_cores(&cores, fast, equal, fast, mode).layer, None);
        }

        // 7900X3D: six cores per CCD, only one with the larger cache.
        let fast = 0xff_ffff;
        let preferred = largest_cache_mask(&[(96, 0xfff), (32, 0xff_f000)], fast);
        let six = select_cores(&cores[..12], fast, preferred, fast, Mode::Split);
        assert_eq!((six.bound, six.layer), (Some(0xfff), Some(0xff_f000)));
        assert_eq!((six.physical, six.frame_threads), (6, Some(12)));
        // 7900X: two small equal domains still keep their existing union.
        let equal = largest_cache_mask(&[(32, 0xfff), (32, 0xff_f000)], fast);
        let all = select_cores(&cores[..12], fast, equal, fast, Mode::Split);
        assert_eq!((all.bound, all.layer), (None, None));
    }

    #[test]
    fn split_leaves_single_ccd_and_hybrid_frame_pools_unchanged() {
        let mut cores: Vec<_> = (0..8).map(|i| (1, 3u64 << (i * 2))).collect();
        let single = select_cores(&cores, 0xffff, 0xffff, 0xffff, Mode::Split);
        assert_eq!((single.bound, single.layer, single.frame_threads), (None, None, None));
        cores.extend((16..24).map(|i| (0, 1 << i)));
        let fast = fastest_mask(&cores).unwrap();
        let hybrid = select_cores(&cores, 0xff_ffff, fast, fast, Mode::Split);
        assert_eq!((hybrid.bound, hybrid.layer, hybrid.frame_threads), (Some(0xffff), None, Some(16)));
        assert_eq!(super::spare_cores(0xff_ffff, fast), 0xff_0000);
        let small = select_cores(&cores, 0xff_0fff, fast, fast, Mode::Split);
        assert_eq!((small.bound, small.layer, small.frame_threads), (None, None, Some(12)));
    }

    #[test]
    fn background_ecores_are_decoupled_from_binding() {
        // A 6P+8E host is not hard-bound but still has spare E-cores.
        assert_eq!(super::spare_cores(0xf_ffff, 0x0fff), 0xf_f000);
        // Arrow Lake 8P (no SMT) + 16E.
        assert_eq!(super::spare_cores(0xff_ffff, 0xff), 0xff_ff00);
    }

    #[test]
    fn title_entry_priorities_fix_the_console_inversion() {
        use super::{TITLE_JOB_WORKER_ENTRY, TITLE_RENDER_ENTRIES, TITLE_SUBRENDER_ENTRY, title_priority_for_entry};
        assert_eq!(title_priority_for_entry(Some(TITLE_SUBRENDER_ENTRY), 0), 2);
        assert_eq!(title_priority_for_entry(Some(TITLE_SUBRENDER_ENTRY), 2), 2);
        for render in TITLE_RENDER_ENTRIES {
            assert_eq!(title_priority_for_entry(Some(render), 1), 2);
        }
        // SysDependency jobs drop below recording; other job requests pass.
        assert_eq!(title_priority_for_entry(Some(TITLE_JOB_WORKER_ENTRY), 2), 0);
        assert_eq!(title_priority_for_entry(Some(TITLE_JOB_WORKER_ENTRY), 1), 1);
        assert_eq!(title_priority_for_entry(Some(TITLE_JOB_WORKER_ENTRY), 15), 15);
        // Unknown threads and lowerings below the request are untouched.
        assert_eq!(title_priority_for_entry(None, 2), 2);
        assert_eq!(title_priority_for_entry(Some(0x1234), 2), 2);
        assert_eq!(title_priority_for_entry(Some(TITLE_SUBRENDER_ENTRY), 15), 15);
        assert_eq!(super::title_entry_rva(std::ptr::null(), std::ptr::null_mut()), None);
    }

    #[test]
    fn job_workers_use_the_spare_cores_only_when_asked() {
        use super::{Placement, TITLE_JOB_WORKER_ENTRY, TITLE_SUBRENDER_ENTRY, job_mask, job_worker};
        let hybrid = Placement { bound: Some(0xffff), ..Default::default() };
        let spare = 0xff_0000;
        assert_eq!(job_mask(None, hybrid, spare), None);
        assert_eq!(job_mask(Some("0"), hybrid, spare), None);
        assert_eq!(job_mask(Some(" All "), hybrid, spare), Some(0xff_ffff));
        // No spare cores, nothing bound, or the spare ones are another CCD's.
        assert_eq!(job_mask(Some("all"), hybrid, 0), None);
        assert_eq!(job_mask(Some("all"), Placement::default(), spare), None);
        for ccd in [Placement { layer: Some(spare), ..hybrid }, Placement { offload: Some(spare as u64), ..hybrid }] {
            assert_eq!(job_mask(Some("all"), ccd, spare), None);
        }
        // The mixer shares the entry, but asks for time critical.
        assert!(job_worker(Some(TITLE_JOB_WORKER_ENTRY), 2));
        assert!(!job_worker(Some(TITLE_JOB_WORKER_ENTRY), 15));
        assert!(!job_worker(Some(TITLE_SUBRENDER_ENTRY), 2));
        assert!(!job_worker(None, 2));
    }

    #[test]
    fn audio_cores_mode_parsing_defaults_to_fast() {
        for value in [None, Some("fast"), Some("invalid")] {
            assert_eq!(AudioCores::parse(value), AudioCores::Fast);
        }
        assert_eq!(AudioCores::parse(Some(" primary ")), AudioCores::Primary);
        assert_eq!(AudioCores::parse(Some("all")), AudioCores::All);
    }

    #[test]
    fn unknown_topology_estimates_smt_without_overriding_known_core_counts() {
        assert_eq!(super::physical_or_estimate(0, 16), 8);
        assert_eq!(super::physical_or_estimate(0, 1), 1);
        assert_eq!(super::physical_or_estimate(0, 0), 1);
        assert_eq!(super::physical_or_estimate(16, 16), 16);
    }

    #[test]
    fn primary_audio_preserves_translated_title_masks() {
        assert!(!AudioCores::Primary.overrides_title(Mode::Title));
        assert!(AudioCores::Primary.overrides_title(Mode::Fast));
        assert!(!AudioCores::All.overrides_title(Mode::Fast));
    }

    #[test]
    fn primary_mask_extracts_one_logical_cpu_per_physical_fast_core() {
        let uniform: Vec<_> = (0..8).map(|i| (1, 3u64 << (2 * i))).collect();
        let mut hybrid = uniform[..6].to_vec();
        hybrid.extend((12..20).map(|i| (0, 1 << i)));
        let plain: Vec<_> = (0..8).map(|i| (0, 1 << i)).collect();
        for (cores, allowed, fast, primary, physical) in [
            (&uniform, 0xffff, None, Some(0x5555), 8),
            (&hybrid, 0xfffff, None, Some(0x0555), 6),
            (&plain, 0xff, None, None, 8),
            (&uniform, 0x0002, None, None, 1),
            (&uniform, 0x000e, None, Some(0x0006), 2),
            (&hybrid, 0xff002, None, Some(2), 1),
        ] {
            let mask = fastest_mask(cores).unwrap();
            let selected = select_cores(cores, allowed, mask, mask, Mode::Fast);
            assert_eq!(selected.physical, physical);
            assert_eq!(AudioCores::Fast.mask(selected), fast);
            assert_eq!(AudioCores::Primary.mask(selected), primary);
            assert_eq!(AudioCores::All.mask(selected), None);
            let global = select_cores(cores, allowed, mask, mask, Mode::Primary);
            assert_eq!(global.bound, primary);
            assert_eq!(AudioCores::Fast.mask(global), primary);
            assert_eq!(AudioCores::All.mask(global), None);
        }
        assert_eq!(AudioCores::Primary.mask(Default::default()), None);
    }

    #[test]
    fn title_audio_registers_once_and_reverts_only_successful_registrations() {
        use super::{ProAudio, TITLE_AUDIO, ensure_title_audio};
        use std::ffi::c_void;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        static REVERTS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "system" fn revert(_: *mut c_void) -> i32 {
            REVERTS.fetch_add(1, Relaxed);
            1
        }
        for success in [false, true] {
            std::thread::spawn(move || {
                for priority in [2, i32::MAX] {
                    ensure_title_audio(priority, || panic!("unexpected registration"));
                }
                let mut attempts = 0;
                for _ in 0..3 {
                    ensure_title_audio(15, || {
                        attempts += 1;
                        success.then(|| ProAudio { handle: std::ptr::dangling_mut(), revert })
                    });
                }
                assert_eq!(attempts, 1);
                assert_eq!(REVERTS.load(Relaxed), 0);
                drop(TITLE_AUDIO.take());
            }).join().unwrap();
            assert_eq!(REVERTS.load(Relaxed), usize::from(success));
        }
    }

    #[cfg(windows)]
    #[test]
    fn title_audio_mmcss_reverts_on_self_demotion_and_can_register_again() {
        use super::{ProAudio, THREAD_PRIORITY_TIME_CRITICAL, TITLE_ATTEMPTED, current_thread, set_thread_priority};
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        static REVERTS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "system" fn revert(_: *mut std::ffi::c_void) -> i32 {
            REVERTS.fetch_add(1, Relaxed);
            1
        }

        // Use real Windows priority changes on a disposable thread. Only the
        // AVRT calls are simulated so the test also runs without the service.
        std::thread::spawn(|| {
            let thread = current_thread();
            let set = |priority, enabled| {
                set_thread_priority(thread, priority, enabled, || {
                    assert!(enabled);
                    assert_eq!(priority, THREAD_PRIORITY_TIME_CRITICAL);
                    Some(ProAudio { handle: std::ptr::dangling_mut(), revert })
                })
            };
            for (enabled, before) in [(false, 0), (true, 0), (true, 1)] {
                assert_ne!(set(THREAD_PRIORITY_TIME_CRITICAL, enabled), 0);
                assert_eq!(TITLE_ATTEMPTED.get(), enabled);
                assert_eq!(REVERTS.load(Relaxed), before);
                assert_ne!(set(0, enabled), 0);
                assert!(!TITLE_ATTEMPTED.get());
                assert_eq!(REVERTS.load(Relaxed), before + usize::from(enabled));
            }
        }).join().unwrap();
        assert_eq!(REVERTS.load(Relaxed), 2);
    }

    #[cfg(windows)]
    #[test]
    fn suspended_title_audio_registers_on_the_target_before_its_first_instruction() {
        use std::ptr::{null, null_mut};
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{GetExitCodeThread, ResumeThread, WaitForSingleObject};

        extern "system" fn entry(_: *mut std::ffi::c_void) -> u32 {
            u32::from(super::TITLE_ATTEMPTED.get())
        }

        // Each process reads the opt-in once. Exercise all settings without
        // changing the environment under other tests.
        let Ok(expected) = std::env::var("VODKA_TEST_AUDIO_MMCSS") else {
            for value in [None, Some("0"), Some("1")] {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child.args(["--exact", std::thread::current().name().unwrap()])
                    .env("VODKA_TEST_AUDIO_MMCSS", value.unwrap_or("0"))
                    .env_remove("LARP_AUDIO_MMCSS");
                if let Some(value) = value {
                    child.env("LARP_AUDIO_MMCSS", value);
                }
                let output = child.output().unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.contains("1 passed;"),
                    "{stdout}{}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            return;
        };
        for priority in [0, super::THREAD_PRIORITY_TIME_CRITICAL] {
            let thread = super::CreateThread(
                null(), 0, entry as *const _, null_mut(), super::CREATE_SUSPENDED, null_mut(),
            );
            assert!(!thread.is_null());
            let set = super::SetThreadPriority(thread, priority);
            let mut attempted = 0;
            // SAFETY: this test owns the handle. The entry uses no borrowed data
            // and returns whether it attempted MMCSS, independent of OS support.
            let (resumed, wait, read) = unsafe {
                let resumed = ResumeThread(thread);
                let wait = WaitForSingleObject(thread, 5000);
                let read = GetExitCodeThread(thread, &mut attempted);
                CloseHandle(thread);
                (resumed, wait, read)
            };
            assert_ne!(set, 0);
            assert_eq!(resumed, 1);
            assert_eq!(wait, WAIT_OBJECT_0);
            assert_ne!(read, 0);
            assert_eq!(attempted, u32::from(expected == "1" && priority == super::THREAD_PRIORITY_TIME_CRITICAL));
            assert!(!super::TITLE_ATTEMPTED.get());
        }
    }

    #[test]
    fn recording_priority_and_audio_mmcss_require_explicit_opt_in() {
        for value in [None, Some("0"), Some("off"), Some("false"), Some("other")] {
            assert!(!super::priority_opt_in(value));
        }
        for value in [" 1 ", "ON", "true"] {
            assert!(super::priority_opt_in(Some(value)));
        }
    }

    #[test]
    fn recording_priority_respects_title_cap_and_restores_after_nested_phases() {
        use std::cell::Cell;
        for (cap, expected) in [(None, 2), (Some(15), 2), (Some(1), 1), (Some(0), 0), (Some(-2), -2)] {
            let priority = Cell::new(-2);
            let writes = Cell::new(0);
            let get = || priority.get();
            let set = |p| {
                priority.set(p);
                writes.set(writes.get() + 1);
                true
            };
            let result = super::record_at_priority(cap, get, set, || {
                assert_eq!(get(), expected);
                let nested = super::record_at_priority(cap, get, set, get);
                assert_eq!(get(), expected);
                nested
            });
            assert_eq!(result, expected);
            assert_eq!(get(), -2);
            assert_eq!(writes.get(), if expected == -2 { 0 } else { 2 });
        }
    }

    #[test]
    fn recording_priority_leaves_higher_priorities_and_failed_calls_alone() {
        for existing in [2, 15, i32::MAX] {
            let result = super::record_at_priority(None, || existing, |_| panic!("unexpected write"), || 42);
            assert_eq!(result, 42);
        }
        let result = super::record_at_priority(
            None,
            || 0,
            |p| {
                assert_eq!(p, 2);
                false
            },
            || 42,
        );
        assert_eq!(result, 42);
    }

    #[test]
    fn recording_priority_preserves_a_change_during_the_phase() {
        use std::cell::Cell;
        for changed in [-1, 1, 15, i32::MAX] {
            let priority = Cell::new(0);
            super::record_at_priority(
                None,
                || priority.get(),
                |p| {
                    priority.set(p);
                    true
                },
                || {
                    assert_eq!(priority.get(), 2);
                    priority.set(changed);
                },
            );
            assert_eq!(priority.get(), changed);
        }
    }

    #[test]
    fn ecoqos_opt_out_is_default_on_with_an_off_switch() {
        for value in [None, Some(""), Some("1"), Some("on"), Some("TRUE")] {
            assert!(super::ecoqos_opt_out(value));
        }
        for value in ["0", "off", "OFF", "false", "no", " allow "] {
            assert!(!super::ecoqos_opt_out(Some(value)));
        }
    }

    #[test]
    fn full_speed_opt_out_succeeds_on_this_thread() {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION,
            THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE, ThreadPowerThrottling,
        };
        // SAFETY: the calling thread's pseudo-handle, used synchronously.
        let thread = unsafe { GetCurrentThread() };
        super::full_speed(thread);
        let mut state = THREAD_POWER_THROTTLING_STATE {
            Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: 0,
            StateMask: 0,
        };
        // SAFETY: `state` outlives the call.
        let ok = unsafe {
            GetThreadInformation(thread, ThreadPowerThrottling, (&raw mut state).cast(), size_of_val(&state) as u32)
        };
        if ok != 0 {
            assert_eq!(state.ControlMask & THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_EXECUTION_SPEED);
            assert_eq!(state.StateMask & THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0);
        }
    }

    #[test]
    fn background_affinity_respects_classes_and_process_restrictions() {
        assert_eq!(super::spare_cores(0xffff, 0x0fff), 0xf000);
        assert_eq!(super::spare_cores(0x7fff, 0x0fff), 0);
        assert_eq!(super::spare_cores(0xffff, 0xffff), 0);
        assert_eq!(super::spare_cores(0xf001, 0x0fff), 0);
    }

    #[test]
    fn symmetric_l3_domains_choose_one_console_sized_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, second), (32, first)], first | second),
            first
        );
    }

    #[test]
    fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
        let first = 0x0fff;
        let second = 0x0fff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (32, second)], first | second),
            first | second
        );
    }

    #[test]
    fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
        let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
        let second_fourteen = fourteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_fourteen), (32, fourteen)],
                fourteen | second_fourteen
            ),
            fourteen
        );

        let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
        let second_thirteen = thirteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_thirteen), (32, thirteen)],
                thirteen | second_thirteen
            ),
            thirteen | second_thirteen
        );
    }

    #[test]
    fn unequal_l3_sizes_keep_the_largest_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (96, second)], first | second),
            second
        );
    }

    #[test]
    fn a_single_largest_l3_domain_keeps_existing_selection() {
        let larger_cache = 0x0fff;
        let smaller_cache = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(
                &[(96, larger_cache), (32, smaller_cache)],
                larger_cache | smaller_cache
            ),
            larger_cache
        );
    }

    #[test]
    fn selected_l3_mask_is_limited_to_the_fastest_class() {
        let first = 0xffff;
        let fastest = 0x00ff;
        assert_eq!(largest_cache_mask(&[(96, first)], fastest), fastest);
    }

    #[test]
    fn no_l3_cache_data_returns_an_empty_mask() {
        assert_eq!(largest_cache_mask(&[], u64::MAX), 0);
    }

    // Wave 13B: after larp-more-better v0.7.0, GPL-3.0-or-later.
    #[test]
    fn no_lpe_is_opt_in_and_excludes_only_soc_lpe_cores() {
        use super::{no_lpe_mask, parse_mode};
        for raw in ["no-lpe", " NoLpe ", "no_lpe"] {
            assert_eq!(parse_mode(Some(raw)), Some(Mode::NoLpe));
        }
        // The default stays ccd (AMD) / fast (others): no-lpe is never automatic.
        assert_eq!(parse_mode(None), Some(Mode::Ccd));

        // Core Ultra 9 185H: 6P/12T + 8 ring E (shared L3) + 2 LP-E (no L3).
        let allowed = (1u64 << 22) - 1;
        let p_l3 = (1u64 << 20) - 1;
        let lpe = allowed & !p_l3;
        assert_eq!(no_lpe_mask(true, p_l3, lpe, true, allowed), Some(p_l3));
        // Core Ultra 9 285H: 6P/6T + 8 ring E + 2 LP-E keeps exactly 14.
        let allowed = (1u64 << 16) - 1;
        let p_l3 = (1u64 << 14) - 1;
        assert_eq!(no_lpe_mask(true, p_l3, allowed & !p_l3, true, allowed), Some(p_l3));
        // 2-tier i9-12900K (8P/16T + 8E, no LP-E): nothing to exclude.
        let allowed = (1u64 << 24) - 1;
        assert_eq!(no_lpe_mask(true, allowed, 0, true, allowed), None);
        // Lunar Lake 4P + 4 LP-E: too few others for the console's processors.
        let allowed = 0xff;
        assert_eq!(no_lpe_mask(true, 0x0f, 0xf0, false, allowed), None);
        // Uniform Ryzen: never hybrid.
        let allowed = u64::from(u32::MAX);
        assert_eq!(no_lpe_mask(false, allowed, 0, false, allowed), None);
        // A process mask without the LP-E cores leaves nothing to do.
        let allowed = (1u64 << 20) - 1;
        assert_eq!(no_lpe_mask(true, allowed, 0x30_0000, true, allowed), None);
    }

    #[test]
    fn no_lpe_places_like_fast() {
        use super::{fastest_mask, select_cores};
        // 185H: 12 P-core LPs (< 14) are not hard-bound in either mode.
        let mut cores: Vec<(u8, u64)> = (0..6).map(|i| (1u8, 3u64 << (i * 2))).collect();
        cores.extend((12..22).map(|lp| (0u8, 1u64 << lp)));
        let fast = fastest_mask(&cores).unwrap();
        let allowed = (1u64 << 22) - 1;
        let a = select_cores(&cores, allowed, fast, fast, Mode::Fast);
        let b = select_cores(&cores, allowed, fast, fast, Mode::NoLpe);
        assert_eq!((a.bound, a.layer, a.frame_threads), (b.bound, b.layer, b.frame_threads));
        assert_eq!(b.bound, None);
        assert_eq!(b.no_lpe, None);
    }

    /// `cores` of `n` SMT cores (two siblings each) from processor 0, fast class.
    fn smt_cores(n: usize) -> Vec<(u8, u64)> {
        (0..n).map(|i| (1u8, 3u64 << (i * 2))).collect()
    }

    const MIB: u64 = 1024 * 1024;

    #[test]
    fn ccd_keeps_9950x3d_frame_threads_on_the_vcache_ccd_and_offloads_background() {
        use larp_core::thread_policy::{CcdLayout, classify_ccd_layout};
        // Ryzen 9 9950X3D / 7950X3D: CCD0 (0..16) has 96 MiB, CCD1 (16..32) 32 MiB.
        let cores = smt_cores(16);
        let fast = fastest_mask(&cores).unwrap();
        let (ccd0, ccd1) = (0xffffu64, 0xffff_0000u64);
        let caches = [(96 * MIB, ccd0), (32 * MIB, ccd1)];
        let preferred = largest_cache_mask(&caches, fast);
        assert_eq!(preferred, ccd0);
        assert!(matches!(
            classify_ccd_layout(&caches, fast),
            Some(CcdLayout::Asymmetric { vcache, other, .. }) if vcache == ccd0 && other == ccd1
        ));

        let p = select_cores(&cores, fast, preferred, fast, Mode::Ccd);
        // Title and every layer frame thread share the V-Cache CCD (no split).
        assert_eq!((p.bound, p.layer), (Some(ccd0 as usize), None));
        assert_eq!((p.physical, p.frame_threads), (8, Some(16)));
        assert_eq!(p.title_primary, Some(0x5555));
        // Only background work moves to the frequency CCD.
        assert_eq!(p.offload, Some(ccd1));
        assert_eq!(p.offload.unwrap() & preferred, 0);
        // Audio follows the frame threads onto the V-Cache CCD.
        assert_eq!(AudioCores::Fast.mask(p), Some(ccd0 as usize));
        assert_eq!(AudioCores::Primary.mask(p), Some(0x5555));

        // V-Cache die reported second: everything mirrors onto CCD1.
        let caches = [(32 * MIB, ccd0), (96 * MIB, ccd1)];
        let preferred = largest_cache_mask(&caches, fast);
        let mirrored = select_cores(&cores, fast, preferred, fast, Mode::Ccd);
        assert_eq!((mirrored.bound, mirrored.layer, mirrored.offload), (Some(ccd1 as usize), None, Some(ccd0)));

        // Explicit `split` keeps the hard frame split onto the other CCD.
        let split = select_cores(&cores, fast, ccd0, fast, Mode::Split);
        assert_eq!((split.bound, split.layer, split.offload), (Some(ccd0 as usize), Some(ccd1 as usize), None));
        // `fast` matches 0.3.0: frame threads on the V-Cache CCD, background free.
        let fast_mode = select_cores(&cores, fast, ccd0, fast, Mode::Fast);
        assert_eq!((fast_mode.bound, fast_mode.layer, fast_mode.offload), (p.bound, None, None));
        assert_eq!(fast_mode.frame_threads, p.frame_threads);
    }

    #[test]
    fn ccd_keeps_symmetric_16_core_frame_threads_on_one_ccd() {
        use larp_core::thread_policy::{CcdLayout, classify_ccd_layout};
        // Ryzen 9 9950X / 7950X: two equal 32 MiB CCDs.
        let cores = smt_cores(16);
        let fast = fastest_mask(&cores).unwrap();
        let caches = [(32 * MIB, 0xffff), (32 * MIB, 0xffff_0000)];
        assert!(matches!(classify_ccd_layout(&caches, fast), Some(CcdLayout::Symmetric { domains: 2, .. })));
        let preferred = largest_cache_mask(&caches, fast);
        let p = select_cores(&cores, fast, preferred, fast, Mode::Ccd);
        assert_eq!((p.bound, p.layer, p.offload), (Some(0xffff), None, Some(0xffff_0000)));
        assert_eq!(p.frame_threads, Some(16));
    }

    #[test]
    fn ryzen_5950x_uses_second_equal_ccd_when_first_is_clipped() {
        let cores = smt_cores(16);
        let fast = fastest_mask(&cores).unwrap();
        let caches = [(32 * MIB, 0xffff), (32 * MIB, 0xffff_0000)];
        let allowed = fast & !7;
        let preferred = super::cache_mask_for_process(&caches, fast, allowed);
        let p = select_cores(&cores, allowed, preferred, fast, Mode::Ccd);
        assert_eq!(p.bound, Some(0xffff_0000));
        assert_eq!(p.offload, Some(0xfff8));
        assert_eq!(AudioCores::Fast.mask(p), p.bound);
        assert_eq!(super::cache_mask_for_process(&caches, fast, fast & !3), 0xffff);
        let x3d = [(96 * MIB, 0xffff), caches[1]];
        assert_eq!(super::cache_mask_for_process(&x3d, fast, allowed), 0xffff);
    }

    #[test]
    fn alder_lake_12900k_keeps_frame_and_audio_on_p_cores() {
        let mut cores = smt_cores(8);
        cores.extend((16..24).map(|lp| (0, 1u64 << lp)));
        let fast = fastest_mask(&cores).unwrap();
        let all = 0xff_ffff;
        let preferred = super::cache_mask_for_process(&[(30 * MIB, all)], fast, all);
        let p = select_cores(&cores, all, preferred, fast, Mode::Ccd);
        assert_eq!((p.bound, p.layer, p.offload), (Some(0xffff), None, None));
        assert_eq!(AudioCores::Fast.mask(p), p.bound);
        assert_eq!(AudioCores::Primary.mask(p), Some(0x5555));
        assert_eq!(super::spare_cores(all, fast), 0xff_0000);
    }

    #[test]
    fn ccd_respects_process_affinity_and_small_ccds() {
        let cores = smt_cores(16);
        let fast = fastest_mask(&cores).unwrap();
        let (ccd0, ccd1) = (0xffffu64, 0xffff_0000u64);
        // One CCD0 sibling masked off still leaves 15 >= 14 frame processors.
        let p = select_cores(&cores, fast & !2, ccd0, fast, Mode::Ccd);
        assert_eq!((p.bound, p.layer, p.offload), (Some((ccd0 & !2) as usize), None, Some(ccd1)));
        // Fewer than eight other processors: no offload pool, placed as fast.
        let p = select_cores(&cores, 0x7f_ffff, ccd0, fast, Mode::Ccd);
        assert_eq!((p.bound, p.layer, p.offload), (Some(ccd0 as usize), None, None));
        // Process limited to the frequency CCD: nothing to partition.
        let p = select_cores(&cores, ccd1, ccd0, fast, Mode::Ccd);
        assert_eq!((p.bound, p.layer, p.offload), (None, None, None));
        // A remnant of the preferred CCD keeps neither colocation nor split.
        let p = select_cores(&cores, ccd1 | 1, ccd0, fast, Mode::Ccd);
        assert_eq!((p.bound, p.layer, p.offload), (None, None, None));

        // 7900X3D (6+6): the V-Cache CCD gives only twelve processors, so the
        // existing split stays (title on 96 MiB, frame threads on the other).
        let six = smt_cores(12);
        let fast = 0xff_ffff;
        let preferred = largest_cache_mask(&[(96 * MIB, 0xfff), (32 * MIB, 0xff_f000)], fast);
        let p = select_cores(&six, fast, preferred, fast, Mode::Ccd);
        assert_eq!((p.bound, p.layer, p.offload), (Some(0xfff), Some(0xff_f000), None));
        assert_eq!(p, select_cores(&six, fast, preferred, fast, Mode::Split));
        // 7900X: two equal 12-processor CCDs keep their union, unbound.
        let equal = largest_cache_mask(&[(32 * MIB, 0xfff), (32 * MIB, 0xff_f000)], fast);
        let p = select_cores(&six, fast, equal, fast, Mode::Ccd);
        assert_eq!((p.bound, p.layer, p.offload), (None, None, None));
    }

    #[test]
    fn ccd_leaves_single_ccd_x3d_and_intel_hybrid_placement_unchanged() {
        use larp_core::thread_policy::{CcdLayout, classify_ccd_layout};
        // 9800X3D / 7800X3D: one 96 MiB CCD of 8C/16T. Same as fast and split.
        let cores = smt_cores(8);
        let fast = fastest_mask(&cores).unwrap();
        assert_eq!(classify_ccd_layout(&[(96 * MIB, 0xffff)], fast), Some(CcdLayout::Single));
        let preferred = largest_cache_mask(&[(96 * MIB, 0xffff)], fast);
        for mode in [Mode::Ccd, Mode::Split, Mode::Fast] {
            let p = select_cores(&cores, 0xffff, preferred, fast, mode);
            assert_eq!((p.bound, p.layer, p.offload, p.frame_threads), (None, None, None, None), "{mode:?}");
        }

        // i9-13900K class 8P/16T + 16E, one ring L3: E-cores are never a CCD.
        let mut cores = smt_cores(8);
        cores.extend((16..32).map(|lp| (0u8, 1u64 << lp)));
        let fast = fastest_mask(&cores).unwrap();
        assert_eq!(fast, 0xffff);
        let all = 0xffff_ffffu64;
        assert_eq!(classify_ccd_layout(&[(36 * MIB, all)], fast), Some(CcdLayout::Single));
        let ccd = select_cores(&cores, all, fast, fast, Mode::Ccd);
        let fast_mode = select_cores(&cores, all, fast, fast, Mode::Fast);
        assert_eq!(ccd, fast_mode);
        assert_eq!((ccd.bound, ccd.layer, ccd.offload, ccd.frame_threads), (Some(0xffff), None, None, Some(16)));
        // Spare ring E-cores still take background work as before.
        assert_eq!(super::spare_cores(all & super::shared_l3_mask(&cores, &[(36 * MIB, all)], fast), fast), 0xffff_0000);
    }
}
