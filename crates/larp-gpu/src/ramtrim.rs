//! Bounded background trimmer of the driver shader cache's resident pages
//! (`LARP_RAM_TRIM`, default off; `1`/`on`/`true`/`yes` turns it on).
//!
//! Ported from larp-more-better v0.8.0 `crates/larp-gpu/src/ramtrim.rs`
//! (GPL-3.0-or-later), off by default to avoid periodic `VirtualQuery` /
//! `VirtualUnlock` sweeps over mapped DXCache views on systems with ample RAM,
//! and with the walk split out of the Win32 calls so it can be tested.
//!
//! NVIDIA's D3D12 shader cache (`*.nvph` under `NVIDIA\DXCache`, and the
//! `D3DSCache` / `GLCache` / AMD `DXCache` stores) stays mapped as clean,
//! read-only file views (`MEM_MAPPED`) of several GB long after shader
//! warm-up. Those pages count in the process's working set and push Windows
//! to page out the title's and the layer's private pages first.
//!
//! On a lowest-priority thread poked from `crate::host`'s once-a-second
//! sweep, the trimmer walks the address space and calls `VirtualUnlock` on
//! such views in slices of [`SLICE_BYTES`] for at most [`BUDGET`] per poke.
//! `VirtualUnlock` on pages that are not locked takes them out of the
//! working set (they go to the standby list: clean file pages, read back
//! from the file cache at their next touch) without unmapping anything.
//!
//! The trimmer never runs while the layer is making pipelines (the driver's
//! compiler then reads and writes that cache under `NvMemMapStoragex`'s
//! locks): it checks before every slice.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Bytes per `VirtualUnlock` call.
const SLICE_BYTES: usize = 4 << 20;
/// Time a poke may take.
const BUDGET: Duration = Duration::from_millis(2);
/// Mapped views smaller than this are left alone.
const MIN_VIEW_BYTES: usize = 16 << 20;
/// Once a whole pass is done, the next starts after this long, unless the
/// PC is short of memory ([`LOW_RAM_MB`]).
const PASS_INTERVAL: Duration = Duration::from_secs(15);
/// Available physical memory under which passes run back to back.
const LOW_RAM_MB: u64 = 4096;

/// `LARP_RAM_TRIM`: off unless `1`, `on`, `true` or `yes`.
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_enabled(std::env::var("LARP_RAM_TRIM").ok().as_deref());
        tracing::info!(on, "perf: driver shader-cache working-set trimmer (LARP_RAM_TRIM, default off)");
        on
    })
}

fn parse_enabled(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| ["1", "on", "true", "yes"].iter().any(|on| v.eq_ignore_ascii_case(on)))
}

/// Whether `path` (a mapped file's NT path) is one of the drivers' shader
/// caches.
fn is_driver_cache_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".nvph")
        || lower.contains("\\nvidia\\dxcache\\")
        || lower.contains("\\nvidia\\glcache\\")
        || lower.contains("\\d3dscache\\")
        || lower.contains("\\amd\\dxcache\\")
}

/// Whether the layer is making pipelines now (queued or compiling): the
/// driver's compiler is then using its cache.
fn pipelines_busy() -> bool {
    let [_, _, making, waiting] = crate::pipeline::host_counts();
    making != 0 || waiting != 0
}

/// One region of the address space, as the walk sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Region {
    base: usize,
    end: usize,
    /// A committed, read-only mapped view of a driver cache file of at
    /// least [`MIN_VIEW_BYTES`].
    trim: bool,
}

/// Where the walk stands between pokes.
#[derive(Debug)]
struct Walk {
    /// The next address to look at (0: a pass starts).
    cursor: usize,
    /// When the last whole pass ended.
    pass_done: Option<Instant>,
}

/// What one poke did.
#[derive(Debug, Default, PartialEq, Eq)]
struct Tick {
    unlocked: usize,
    /// The pass reached the end of the address space.
    wrapped: bool,
}

impl Walk {
    fn new() -> Self {
        Self { cursor: 0, pass_done: None }
    }

    /// Whether a poke has anything to do: a pass under way, or the last
    /// one long enough ago, or memory short.
    fn due(&self, now: Instant, low_ram: impl FnOnce() -> bool) -> bool {
        self.cursor != 0 || self.pass_done.is_none_or(|t| now.duration_since(t) >= PASS_INTERVAL) || low_ram()
    }

    /// Walks from the cursor until `out_of_time` or `busy` says to stop or
    /// the address space ends. `query` gives the region an address lies in
    /// (`None` past the end); `unlock` is called on each slice.
    fn step(
        &mut self,
        mut out_of_time: impl FnMut() -> bool,
        mut busy: impl FnMut() -> bool,
        mut query: impl FnMut(usize) -> Option<Region>,
        mut unlock: impl FnMut(usize, usize),
    ) -> Tick {
        let mut tick = Tick::default();
        loop {
            if out_of_time() || busy() {
                return tick;
            }
            let Some(region) = query(self.cursor).filter(|r| r.end > r.base && r.end > self.cursor) else {
                self.cursor = 0;
                tick.wrapped = true;
                return tick;
            };
            if region.trim {
                let mut at = self.cursor.max(region.base);
                while at < region.end {
                    if out_of_time() || busy() {
                        // Resumed mid-view at the next poke.
                        self.cursor = at;
                        return tick;
                    }
                    let len = (region.end - at).min(SLICE_BYTES);
                    unlock(at, len);
                    tick.unlocked += len;
                    at += len;
                }
            }
            self.cursor = region.end;
        }
    }
}

static POKE: OnceLock<(Mutex<bool>, Condvar)> = OnceLock::new();
static STARTED: AtomicBool = AtomicBool::new(false);

/// Wakes the trimmer (from `crate::host`'s sweep, at most once a second).
/// Never waits: a poke while the trimmer runs is dropped.
pub(crate) fn poke() {
    if !enabled() || pipelines_busy() {
        return;
    }
    let pair = POKE.get_or_init(|| (Mutex::new(false), Condvar::new()));
    if !STARTED.swap(true, Ordering::AcqRel)
        && let Err(error) = std::thread::Builder::new().name("larp-ramtrim".into()).spawn(worker)
    {
        tracing::warn!(%error, "ramtrim: no thread, the driver cache's pages stay resident");
        return;
    }
    if let Ok(mut pending) = pair.0.try_lock() {
        *pending = true;
        pair.1.notify_one();
    }
}

#[cfg(windows)]
fn worker() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
    // SAFETY: a plain call on this thread.
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
    }
    let Some(pair) = POKE.get() else { return };
    let mut walk = Walk::new();
    let mut total_mib: u64 = 0;
    let mut names = win::Names::default();
    loop {
        {
            let mut pending = pair.0.lock().unwrap_or_else(|e| e.into_inner());
            while !*pending {
                pending = pair.1.wait(pending).unwrap_or_else(|e| e.into_inner());
            }
            *pending = false;
        }
        if pipelines_busy() || !walk.due(Instant::now(), || win::available_ram_mb() < LOW_RAM_MB) {
            continue;
        }
        let began = Instant::now();
        let tick = walk.step(
            || began.elapsed() >= BUDGET,
            pipelines_busy,
            |at| win::region(at, &mut names),
            |at, len| win::unlock(at, len),
        );
        if tick.wrapped {
            walk.pass_done = Some(Instant::now());
            names.clear();
        }
        if tick.unlocked > 0 {
            total_mib += (tick.unlocked as u64) >> 20;
            tracing::debug!(
                slice_mib = tick.unlocked >> 20,
                total_mib,
                "ramtrim: driver shader-cache pages taken out of the working set"
            );
        }
    }
}

#[cfg(not(windows))]
fn worker() {}

#[cfg(windows)]
mod win {
    use super::{MIN_VIEW_BYTES, Region, is_driver_cache_path};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, VirtualQuery,
        VirtualUnlock,
    };
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// Whether each mapped view (by allocation base) is a driver cache's,
    /// for one pass: a view's name is asked once per pass.
    #[derive(Default)]
    pub(super) struct Names(crate::host::FastMap<usize, bool>);

    impl Names {
        pub(super) fn clear(&mut self) {
            self.0.clear();
        }
    }

    pub(super) fn available_ram_mb() -> u64 {
        // SAFETY: a plain struct; `dwLength` set to its size below.
        let mut mem: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        mem.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: as above.
        if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 { mem.ullAvailPhys >> 20 } else { u64::MAX }
    }

    pub(super) fn region(at: usize, names: &mut Names) -> Option<Region> {
        // SAFETY: a plain struct, written by the query.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of this process's own address space.
        let got = unsafe { VirtualQuery(at as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 || mbi.RegionSize == 0 {
            return None;
        }
        let base = mbi.BaseAddress as usize;
        let end = base.saturating_add(mbi.RegionSize);
        let candidate = mbi.State == MEM_COMMIT
            && mbi.Type == MEM_MAPPED
            && mbi.RegionSize >= MIN_VIEW_BYTES
            && mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0
            && mbi.Protect & 0xff == PAGE_READONLY;
        let trim = candidate
            && *names.0.entry(mbi.AllocationBase as usize).or_insert_with(|| {
                let mut name = [0u16; 512];
                // SAFETY: our own process; the buffer's length in characters.
                let n = unsafe {
                    K32GetMappedFileNameW(GetCurrentProcess(), mbi.AllocationBase, name.as_mut_ptr(), name.len() as u32)
                } as usize;
                n > 0 && n <= name.len() && is_driver_cache_path(&String::from_utf16_lossy(&name[..n]))
            });
        Some(Region { base, end, trim })
    }

    pub(super) fn unlock(at: usize, len: usize) {
        // SAFETY: a committed read-only mapped file view of ours; unlocking
        // pages that are not locked only takes them out of the working set.
        unsafe {
            VirtualUnlock(at as *const _, len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trimmer_is_off_unless_asked_for() {
        for off in [
            None,
            Some(""),
            Some("  "),
            Some("0"),
            Some(" 0 "),
            Some("off"),
            Some("OFF"),
            Some("false"),
            Some("no"),
            Some("No"),
            Some("2"),
        ] {
            assert!(!parse_enabled(off), "{off:?}");
        }
        for on in ["1", " 1 ", "on", "ON", "TRUE", "true", "yes", "Yes"] {
            assert!(parse_enabled(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn identifies_driver_cache_paths_only() {
        assert!(is_driver_cache_path(
            r"\Device\HarddiskVolume3\Users\foo\AppData\LocalLow\NVIDIA\PerDriverVersion\DXCache\abc.nvph"
        ));
        assert!(is_driver_cache_path(r"\Device\HarddiskVolume3\Users\foo\AppData\Local\NVIDIA\DXCache\xyz.toc"));
        assert!(is_driver_cache_path(r"\Device\HarddiskVolume3\Users\foo\AppData\Local\NVIDIA\GLCache\xyz.bin"));
        assert!(is_driver_cache_path(r"\Device\HarddiskVolume3\Users\foo\AppData\Local\D3DSCache\foo.val"));
        assert!(!is_driver_cache_path(r"\Device\HarddiskVolume3\game\title_app.exe"));
        assert!(!is_driver_cache_path(r"\Device\HarddiskVolume3\Windows\System32\d3d12.dll"));
    }

    const MIB: usize = 1 << 20;

    fn space() -> Vec<Region> {
        vec![
            Region { base: 0, end: 64 * MIB, trim: false },
            Region { base: 64 * MIB, end: 74 * MIB, trim: true },
            Region { base: 74 * MIB, end: 80 * MIB, trim: false },
            Region { base: 80 * MIB, end: 88 * MIB, trim: true },
        ]
    }

    fn query(space: &[Region]) -> impl FnMut(usize) -> Option<Region> + '_ {
        |at| space.iter().copied().find(|r| r.base <= at && at < r.end)
    }

    #[test]
    fn a_whole_pass_unlocks_only_trimmable_views_in_bounded_slices() {
        let space = space();
        let mut walk = Walk::new();
        let mut slices = Vec::new();
        let tick = walk.step(|| false, || false, query(&space), |at, len| slices.push((at, len)));
        assert!(tick.wrapped);
        assert_eq!(walk.cursor, 0);
        assert_eq!(tick.unlocked, 18 * MIB);
        assert_eq!(
            slices,
            [(64 * MIB, 4 * MIB), (68 * MIB, 4 * MIB), (72 * MIB, 2 * MIB), (80 * MIB, 4 * MIB), (84 * MIB, 4 * MIB)]
        );
        assert!(slices.iter().all(|&(_, len)| len <= SLICE_BYTES));
    }

    #[test]
    fn an_expired_budget_resumes_mid_view_at_the_next_poke() {
        let space = space();
        let mut walk = Walk::new();
        let mut slices = Vec::new();
        // Three checks of the time, then out: two regions and one slice.
        let mut checks = 0;
        let tick = walk.step(
            || {
                checks += 1;
                checks > 3
            },
            || false,
            query(&space),
            |at, len| slices.push((at, len)),
        );
        assert!(!tick.wrapped);
        assert_eq!(slices, [(64 * MIB, 4 * MIB)]);
        assert_eq!(walk.cursor, 68 * MIB);
        let tick = walk.step(|| false, || false, query(&space), |at, len| slices.push((at, len)));
        assert!(tick.wrapped);
        assert_eq!(slices[1], (68 * MIB, 4 * MIB));
        assert_eq!(slices.iter().map(|s| s.1).sum::<usize>(), 18 * MIB);
    }

    #[test]
    fn busy_pipelines_stop_the_walk_before_any_unlock() {
        let space = space();
        let mut walk = Walk::new();
        let tick = walk.step(|| false, || true, query(&space), |_, _| panic!("unlocked while pipelines are made"));
        assert_eq!(tick, Tick::default());
        assert_eq!(walk.cursor, 0);
    }

    #[test]
    fn passes_are_spaced_unless_memory_is_short() {
        let mut walk = Walk::new();
        let now = Instant::now();
        assert!(walk.due(now, || false));
        walk.pass_done = Some(now);
        assert!(!walk.due(now, || false));
        assert!(walk.due(now, || true));
        assert!(walk.due(now + PASS_INTERVAL, || false));
        walk.cursor = 64 * MIB;
        assert!(walk.due(now, || false));
    }
}
