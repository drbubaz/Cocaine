//! OS / D3D12 commit-refusal (`E_OUTOFMEMORY`) emergency reclaim and a single
//! retry (`LARP_COMMIT_GIVE_BACK`, default on).
//!
//! When D3D12 refuses a heap or resource for want of card memory or Windows
//! process commit, one re-entrancy-safe synchronous reclaim pass runs (empty
//! heaps, kept textures, spill caches and free read blocks) and the allocation is tried
//! again exactly once instead of failing (or crashing) outright.
//!
//! Adapted from larp-more-better v0.8.0 (`cardmem/commit.rs`), GPL-3.0-or-later.

use std::cell::Cell;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::HRESULT;

/// `E_OUTOFMEMORY` (`0x8007000E`).
const HR_E_OUTOFMEMORY: i32 = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_NOT_ENOUGH_MEMORY = 8)` (`0x80070008`).
const HR_NOT_ENOUGH_MEMORY: i32 = 0x8007_0008_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_COMMITMENT_LIMIT = 1455)` (`0x800705AF`).
const HR_COMMITMENT_LIMIT: i32 = 0x8007_05AF_u32 as i32;

pub(crate) fn parse_give_back_enabled(value: Option<&OsStr>) -> bool {
    !value.and_then(OsStr::to_str).is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// Whether commit-refusal reclaim + single retry is on
/// (`LARP_COMMIT_GIVE_BACK`, default on; `0|off|false|no` disables).
pub(crate) fn give_back_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_give_back_enabled(std::env::var_os("LARP_COMMIT_GIVE_BACK").as_deref());
        tracing::info!(
            on,
            "card memory: OS/D3D12 commit-refusal reclaim + single retry (LARP_COMMIT_GIVE_BACK)"
        );
        on
    })
}

/// Whether `hr` is an out-of-memory or commit-limit refusal (never
/// `DXGI_ERROR_DEVICE_REMOVED`, `E_INVALIDARG` and the like).
#[inline]
pub(crate) fn is_oom_hresult(hr: HRESULT) -> bool {
    matches!(hr.0, HR_E_OUTOFMEMORY | HR_NOT_ENOUGH_MEMORY | HR_COMMITMENT_LIMIT)
}

thread_local! {
    static GIVING: Cell<bool> = const { Cell::new(false) };
}

struct GivingGuard;

impl GivingGuard {
    fn try_enter() -> Option<Self> {
        GIVING.with(|g| if g.replace(true) { None } else { Some(Self) })
    }
}

impl Drop for GivingGuard {
    fn drop(&mut self) {
        GIVING.with(|g| g.set(false));
    }
}

static COMMIT_REFUSED: AtomicU64 = AtomicU64::new(0);
static COMMIT_RECOVERED: AtomicU64 = AtomicU64::new(0);
static COMMIT_REFUSED_AGAIN: AtomicU64 = AtomicU64::new(0);
static COMMIT_RECLAIMED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Commit-refusal recovery counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CommitStats {
    pub(crate) refused: u64,
    pub(crate) recovered: u64,
    pub(crate) refused_again: u64,
    pub(crate) reclaimed_bytes: u64,
}

pub(crate) fn stats() -> CommitStats {
    CommitStats {
        refused: COMMIT_REFUSED.load(Ordering::Relaxed),
        recovered: COMMIT_RECOVERED.load(Ordering::Relaxed),
        refused_again: COMMIT_REFUSED_AGAIN.load(Ordering::Relaxed),
        reclaimed_bytes: COMMIT_RECLAIMED_BYTES.load(Ordering::Relaxed),
    }
}

fn log_allowed() -> bool {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if last.is_some_and(|at| at.elapsed() < Duration::from_secs(5)) {
        return false;
    }
    *last = Some(Instant::now());
    true
}

/// One synchronous pass per burst. A second allocator must never wait on a
/// reclaim that could need a lock it holds. Fence completion in host::bury
/// owns retirement, and the texture allocator drains its empty blocks
/// immediately after this pass, before retrying the refused allocation.
///
/// Callers must not hold pool mutexes (`card_pool`, `heaps`, `rt` slabs).
pub(crate) fn reclaim_emergency() -> u64 {
    static RECLAIM: Mutex<()> = Mutex::new(());
    let Some(_guard) = GivingGuard::try_enter() else { return 0 };
    let _pass = match RECLAIM.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return 0,
    };
    let current = super::fresh_figures();
    let freed = crate::mips::trim_emergency(current);
    // The urgent tier already covers the heap, slab and RT parts of the
    // spill trim. Only the remaining spill caches need a separate sweep.
    let card = super::trim::trim_urgent(current);
    let _ = crate::pipeline::sweep_cold_now();
    crate::detile_gpu::trim_idle();
    freed.saturating_add(card)
}

/// Runs `attempt` and, on an OOM/commit refusal when `enabled`, runs
/// `reclaim` once and retries `attempt` exactly once. A pure seam so the
/// single-retry semantics are tested without D3D12.
pub(crate) fn retry_once_with<T, E>(
    enabled: bool,
    what: &str,
    bytes: u64,
    is_oom: impl Fn(&E) -> bool,
    reclaim: impl FnOnce() -> u64,
    mut attempt: impl FnMut() -> Result<T, E>,
) -> Result<T, E> {
    let err = match attempt() {
        Ok(v) => return Ok(v),
        Err(e) => e,
    };
    if !is_oom(&err) {
        return Err(err);
    }
    COMMIT_REFUSED.fetch_add(1, Ordering::Relaxed);
    // The background trimmer looks at fresh figures at once.
    super::trim::wake();
    if !enabled || GIVING.with(Cell::get) {
        return Err(err);
    }
    let reclaimed = reclaim();
    match attempt() {
        Ok(v) => {
            COMMIT_RECOVERED.fetch_add(1, Ordering::Relaxed);
            COMMIT_RECLAIMED_BYTES.fetch_add(reclaimed, Ordering::Relaxed);
            if log_allowed() {
                tracing::warn!(
                    what,
                    requested_mb = bytes >> 20,
                    reclaimed_mb = reclaimed >> 20,
                    recovered_total = COMMIT_RECOVERED.load(Ordering::Relaxed),
                    "card memory: D3D12 allocation recovered on single retry after emergency reclaim"
                );
            }
            Ok(v)
        }
        Err(again) => {
            COMMIT_REFUSED_AGAIN.fetch_add(1, Ordering::Relaxed);
            if log_allowed() {
                tracing::warn!(
                    what,
                    requested_mb = bytes >> 20,
                    reclaimed_mb = reclaimed >> 20,
                    refused_again_total = COMMIT_REFUSED_AGAIN.load(Ordering::Relaxed),
                    "card memory: D3D12 allocation still refused after emergency reclaim and single retry"
                );
            }
            Err(again)
        }
    }
}

/// [`retry_once_with`] for a D3D12 call answering `windows::core::Result`.
pub(crate) fn retry_d3d12_oom<T>(
    what: &str,
    bytes: u64,
    attempt: impl FnMut() -> windows::core::Result<T>,
) -> windows::core::Result<T> {
    retry_once_with(
        give_back_on(),
        what,
        bytes,
        |e: &windows::core::Error| is_oom_hresult(e.code()),
        reclaim_emergency,
        attempt,
    )
}

/// Compact summary for the card-memory line.
pub(crate) fn summary_line() -> String {
    let s = stats();
    format!(
        "; commit give-back (LARP_COMMIT_GIVE_BACK={}): {} refused, {} recovered ({} MB reclaimed), {} refused again",
        if give_back_on() { "on" } else { "off" },
        s.refused,
        s.recovered,
        s.reclaimed_bytes >> 20,
        s.refused_again,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const OOM: HRESULT = HRESULT(HR_E_OUTOFMEMORY);
    const INVALID: HRESULT = HRESULT(0x8007_0057_u32 as i32);

    #[test]
    fn give_back_defaults_on_and_matches_only_oom() {
        assert!(parse_give_back_enabled(None));
        assert!(!parse_give_back_enabled(Some(OsStr::new("0"))));
        assert!(is_oom_hresult(OOM));
        assert!(is_oom_hresult(HRESULT(HR_NOT_ENOUGH_MEMORY)));
        assert!(is_oom_hresult(HRESULT(HR_COMMITMENT_LIMIT)));
        assert!(!is_oom_hresult(INVALID));
        assert!(!is_oom_hresult(HRESULT(0x887A_0005_u32 as i32)));
    }

    #[test]
    fn retries_exactly_once_after_one_reclaim() {
        let before = stats();
        let (mut calls, mut reclaims) = (0, 0);
        let got: Result<u32, HRESULT> = retry_once_with(
            true,
            "test",
            1 << 20,
            |e| is_oom_hresult(*e),
            || {
                reclaims += 1;
                7
            },
            || {
                calls += 1;
                if calls == 1 { Err(OOM) } else { Ok(5) }
            },
        );
        assert_eq!((got, calls, reclaims), (Ok(5), 2, 1));
        assert!(stats().recovered > before.recovered);

        let (mut calls, mut reclaims) = (0, 0);
        let got: Result<u32, HRESULT> = retry_once_with(
            true,
            "test",
            0,
            |e| is_oom_hresult(*e),
            || {
                reclaims += 1;
                0
            },
            || {
                calls += 1;
                Err(OOM)
            },
        );
        assert_eq!((got, calls, reclaims), (Err(OOM), 2, 1));
    }

    #[test]
    fn nested_refusals_do_not_reenter_reclaim_or_retry() {
        let guard = GivingGuard::try_enter().unwrap();
        assert_eq!(reclaim_emergency(), 0);
        let mut calls = 0;
        let got: Result<(), HRESULT> = retry_once_with(
            true, "nested", 0, |e| is_oom_hresult(*e), || panic!("nested reclaim"),
            || {
                calls += 1;
                Err(OOM)
            },
        );
        assert_eq!((got, calls), (Err(OOM), 1));
        drop(guard);
        assert!(GivingGuard::try_enter().is_some());
    }

    #[test]
    fn no_retry_when_off_or_not_oom() {
        for (enabled, err) in [(false, OOM), (true, INVALID)] {
            let mut calls = 0;
            let got: Result<u32, HRESULT> = retry_once_with(
                enabled,
                "test",
                0,
                |e| is_oom_hresult(*e),
                || panic!("no reclaim"),
                || {
                    calls += 1;
                    Err(err)
                },
            );
            assert_eq!((got, calls), (Err(err), 1));
        }
    }
}
