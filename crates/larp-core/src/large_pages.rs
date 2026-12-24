//! Host large pages adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
//! Independent host and guest policies default to Auto. Only the fully
//! committed mimalloc arena and whole-release guest slabs are eligible.
//! Guest support adapted from larp-more-better v0.8.0 (GPL-3.0-or-later).
//! Guest write-watch, placeholder and partial-decommit mappings stay untouched.
//! Unavailable privileges or fragmented physical memory leave the allocator
//! on its normal pages, without failing startup.

use std::ffi::OsStr;
#[cfg(windows)]
use std::sync::OnceLock;

pub const ENV: &str = "LARP_LARGE_PAGES";
pub const GUEST_ENV: &str = "LARP_GUEST_LARGE_PAGES";
pub const DEFAULT_LARGE_PAGE_BYTES: usize = 2 << 20;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LargePageMode {
    Off,
    #[default]
    Auto,
    On,
}

pub fn parse_mode(value: Option<&OsStr>) -> LargePageMode {
    parse_policy(ENV, value)
}

fn parse_policy(name: &str, value: Option<&OsStr>) -> LargePageMode {
    if value.is_none() {
        return LargePageMode::default();
    }
    const WORDS: [&str; 9] = ["0", "off", "false", "no", "auto", "1", "on", "true", "yes"];
    match crate::switch::word_in(name, value, &WORDS) {
        Some("auto") => LargePageMode::Auto,
        Some("1" | "on" | "true" | "yes") => LargePageMode::On,
        _ => LargePageMode::Off,
    }
}

/// Result of probing `GetLargePageMinimum()` and enabling `SeLockMemoryPrivilege`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrivilegeProbe {
    pub large_page_min_bytes: usize,
    pub privilege_granted: bool,
    pub last_error: u32,
}

/// Classifies the raw outcome of `AdjustTokenPrivileges` + `GetLastError()` + `GetLargePageMinimum()`.
///
/// `AdjustTokenPrivileges` returns `TRUE` even when `SeLockMemoryPrivilege` is missing from the
/// token, setting `last_err = ERROR_NOT_ALL_ASSIGNED` (`1300`), which must be treated as ungranted.
#[inline]
pub const fn classify_privilege_outcome(
    adjust_ok: bool,
    last_err: u32,
    large_page_min_bytes: usize,
) -> PrivilegeProbe {
    let valid_page_size = large_page_min_bytes == DEFAULT_LARGE_PAGE_BYTES;
    let privilege_granted = adjust_ok && last_err == 0 && valid_page_size;
    PrivilegeProbe {
        large_page_min_bytes,
        privilege_granted,
        last_error: last_err,
    }
}

/// Try once per process. The allocator must take ownership only on success.
///
/// # Safety
/// Pass mimalloc v3's mi_manage_os_memory. A false return must leave the
/// entire allocation free for release, with no retained references.
#[cfg(windows)]
pub unsafe fn init(
    register: unsafe extern "C" fn(*mut std::ffi::c_void, usize, bool, bool, bool, i32) -> bool,
) -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        if parse_mode(std::env::var_os(ENV).as_deref()) == LargePageMode::Off {
            return false;
        }
        win::register_arena(register)
    })
}

#[cfg(windows)]
mod win {
    use super::*;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};

    type Handle = *mut c_void;
    #[repr(C)]
    #[derive(Default)]
    struct Luid {
        low: u32,
        high: i32,
    }
    // TOKEN_PRIVILEGES with exactly one LUID_AND_ATTRIBUTES entry.
    #[repr(C)]
    struct TokenPrivileges {
        count: u32,
        luid: Luid,
        attributes: u32,
    }
    const _: () = assert!(size_of::<TokenPrivileges>() == 16);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> Handle;
        fn GetLastError() -> u32;
        fn SetLastError(error: u32);
        fn CloseHandle(handle: Handle) -> i32;
        fn GetLargePageMinimum() -> usize;
        fn VirtualAlloc(
            address: *mut c_void,
            size: usize,
            flags: u32,
            protection: u32,
        ) -> *mut c_void;
        fn VirtualFree(address: *mut c_void, size: usize, flags: u32) -> i32;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn OpenProcessToken(process: Handle, access: u32, token: *mut Handle) -> i32;
        fn LookupPrivilegeValueW(system: *const u16, name: *const u16, luid: *mut Luid) -> i32;
        fn AdjustTokenPrivileges(
            token: Handle,
            disable_all: i32,
            new: *const TokenPrivileges,
            len: u32,
            previous: *mut TokenPrivileges,
            written: *mut u32,
        ) -> i32;
    }

    struct OwnedToken(Handle);
    impl Drop for OwnedToken {
        fn drop(&mut self) {
            // SAFETY: only constructed from a successful OpenProcessToken.
            unsafe {
                CloseHandle(self.0);
            }
        }
    }

    pub(super) fn enable_lock_memory_privilege() -> PrivilegeProbe {
        static PROBE: OnceLock<PrivilegeProbe> = OnceLock::new();
        *PROBE.get_or_init(probe_privilege)
    }

    fn probe_privilege() -> PrivilegeProbe {
        const TOKEN_ADJUST_PRIVILEGES: u32 = 0x20;
        const SE_PRIVILEGE_ENABLED: u32 = 2;
        // SAFETY: no arguments. Reject unsupported page sizes before opening the token.
        let page = unsafe { GetLargePageMinimum() };
        if page != DEFAULT_LARGE_PAGE_BYTES {
            return classify_privilege_outcome(false, 0, page);
        }
        let mut raw = null_mut();
        // SAFETY: current process pseudo-handle, writable output handle.
        if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES, &mut raw) } == 0
            || raw.is_null()
        {
            // SAFETY: capture the error before the token is closed.
            return classify_privilege_outcome(false, unsafe { GetLastError() }, page);
        }
        let token = OwnedToken(raw);
        let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
        let mut luid = Luid::default();
        // SAFETY: terminated local privilege name, writable LUID.
        if unsafe { LookupPrivilegeValueW(null(), name.as_ptr(), &mut luid) } == 0 {
            // SAFETY: capture the error before the token is closed.
            return classify_privilege_outcome(false, unsafe { GetLastError() }, page);
        }
        let tp = TokenPrivileges {
            count: 1,
            luid,
            attributes: SE_PRIVILEGE_ENABLED,
        };
        // SAFETY: one initialized privilege. No previous-state buffer requested.
        // Check last error immediately, including TRUE with ERROR_NOT_ALL_ASSIGNED.
        unsafe {
            SetLastError(0);
            let ok = AdjustTokenPrivileges(token.0, 0, &tp, 0, null_mut(), null_mut());
            classify_privilege_outcome(ok != 0, GetLastError(), page)
        }
    }

    const MEM_RELEASE: u32 = 0x8000;

    pub(super) fn reserve_large(size: usize) -> Result<std::ptr::NonNull<u8>, u32> {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const MEM_LARGE_PAGES: u32 = 0x2000_0000;
        const PAGE_READWRITE: u32 = 4;
        const ERROR_GEN_FAILURE: u32 = 31;
        // SAFETY: one anonymous, zero-filled reservation and commit. No partial decommit.
        let ptr = unsafe {
            VirtualAlloc(
                null_mut(),
                size,
                MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                PAGE_READWRITE,
            )
        };
        std::ptr::NonNull::new(ptr.cast()).ok_or_else(|| {
            // SAFETY: read the thread-local error immediately on failure.
            match unsafe { GetLastError() } {
                0 => ERROR_GEN_FAILURE,
                error => error,
            }
        })
    }

    pub(super) unsafe fn release(ptr: std::ptr::NonNull<u8>) {
        // SAFETY: the caller owns the entire reservation.
        unsafe { VirtualFree(ptr.as_ptr().cast(), 0, MEM_RELEASE) };
    }

    pub(super) fn register_arena(
        register: unsafe extern "C" fn(*mut c_void, usize, bool, bool, bool, i32) -> bool,
    ) -> bool {
        // A bounded multiple of mimalloc v3's 32 MiB arena granularity.
        const SIZE: usize = 128 << 20;
        if !enable_lock_memory_privilege().privilege_granted {
            return false;
        }
        let Ok(ptr) = reserve_large(SIZE) else {
            return false;
        };
        // SAFETY: fresh 2 MiB-aligned memory, committed, pinned, zero, any NUMA node.
        // On success the allocator uses this memory until process teardown.
        if unsafe { register(ptr.as_ptr().cast(), SIZE, true, true, true, -1) } {
            tracing::info!(
                arena_mb = SIZE >> 20,
                "large pages: registered 2 MiB mimalloc arena"
            );
            true
        } else {
            // SAFETY: registration declined ownership of the entire reservation.
            unsafe { release(ptr) };
            false
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GuestPageFallback {
    Disabled,
    IneligibleSize,
    UnsupportedPageSize,
    PrivilegeUnavailable(u32),
    AllocationFailed(u32),
}

#[cfg(windows)]
fn guest_enabled() -> bool {
    static MODE: OnceLock<LargePageMode> = OnceLock::new();
    *MODE.get_or_init(|| parse_policy(GUEST_ENV, std::env::var_os(GUEST_ENV).as_deref())) != LargePageMode::Off
}

#[cfg(any(windows, test))]
fn guest_slab_size(bytes: usize) -> Option<usize> {
    if bytes < DEFAULT_LARGE_PAGE_BYTES {
        return None;
    }
    bytes.checked_next_multiple_of(DEFAULT_LARGE_PAGE_BYTES)
}

/// Attempts a whole-release guest RAM slab. The caller must own the entire
/// allocation and must never subcommit, decommit, protect, or write-watch it.
#[cfg(windows)]
pub fn try_guest_slab(bytes: usize) -> Result<(std::ptr::NonNull<u8>, usize), GuestPageFallback> {
    use std::sync::atomic::{AtomicU32, Ordering};

    if !guest_enabled() {
        return Err(GuestPageFallback::Disabled);
    }
    let size = guest_slab_size(bytes).ok_or(GuestPageFallback::IneligibleSize)?;
    // A fragmented machine can be slow to reject a locked-page request.
    // Once Windows refuses one, keep subsequent guest allocations on the fast fallback.
    static ALLOCATION_ERROR: AtomicU32 = AtomicU32::new(0);
    let error = ALLOCATION_ERROR.load(Ordering::Relaxed);
    if error != 0 {
        return Err(GuestPageFallback::AllocationFailed(error));
    }
    let probe = win::enable_lock_memory_privilege();
    if probe.large_page_min_bytes != DEFAULT_LARGE_PAGE_BYTES {
        return Err(GuestPageFallback::UnsupportedPageSize);
    }
    if !probe.privilege_granted {
        return Err(GuestPageFallback::PrivilegeUnavailable(probe.last_error));
    }
    match win::reserve_large(size) {
        Ok(ptr) => Ok((ptr, size)),
        Err(error) => {
            ALLOCATION_ERROR.store(error, Ordering::Relaxed);
            Err(GuestPageFallback::AllocationFailed(error))
        }
    }
}

#[cfg(windows)]
struct GuestStartup {
    large_bytes: usize,
    standard_bytes: usize,
    fallback: Option<GuestPageFallback>,
    logged: bool,
}

#[cfg(windows)]
static GUEST_STARTUP: std::sync::Mutex<GuestStartup> = std::sync::Mutex::new(GuestStartup {
    large_bytes: 0,
    standard_bytes: 0,
    fallback: None,
    logged: false,
});

/// Records the guest slab and aperture commits made before first present.
#[cfg(windows)]
pub fn record_guest_commit(standard_bytes: usize, large_bytes: usize, fallback: Option<GuestPageFallback>) {
    let mut startup = GUEST_STARTUP.lock().unwrap_or_else(|e| e.into_inner());
    if startup.logged {
        return;
    }
    startup.standard_bytes = startup.standard_bytes.saturating_add(standard_bytes);
    startup.large_bytes = startup.large_bytes.saturating_add(large_bytes);
    if startup.fallback.is_none() {
        startup.fallback = fallback;
    }
}

/// Logs the guest allocation totals once at first present.
#[cfg(windows)]
#[inline(never)]
pub fn log_guest_startup() {
    const ERROR_NO_SYSTEM_RESOURCES: u32 = 1450;
    const ERROR_PRIVILEGE_NOT_HELD: u32 = 1314;

    let mut startup = GUEST_STARTUP.lock().unwrap_or_else(|e| e.into_inner());
    if startup.logged {
        return;
    }
    startup.logged = true;
    let (large, standard, fallback) = (startup.large_bytes, startup.standard_bytes, startup.fallback);
    drop(startup);
    let reason = match fallback {
        Some(GuestPageFallback::AllocationFailed(ERROR_NO_SYSTEM_RESOURCES)) => "insufficient_system_resources",
        Some(GuestPageFallback::AllocationFailed(ERROR_PRIVILEGE_NOT_HELD) | GuestPageFallback::PrivilegeUnavailable(_)) => "privilege_unavailable",
        Some(GuestPageFallback::AllocationFailed(_)) => "allocation_failed",
        Some(GuestPageFallback::UnsupportedPageSize) => "unsupported_page_size",
        Some(GuestPageFallback::Disabled) => "disabled",
        Some(GuestPageFallback::IneligibleSize) => "ineligible_size",
        None if !guest_enabled() => "disabled",
        None if large == 0 => "no_eligible_slabs",
        None => "none",
    };
    tracing::info!(
        large_page_mib = large as f64 / (1 << 20) as f64,
        standard_4k_mib = standard as f64 / (1 << 20) as f64,
        fallback_reason = reason,
        "guest RAM startup page allocation bytes"
    );
}

/// Releases an entire guest slab.
///
/// # Safety
/// The pointer must be a live base returned by [try_guest_slab] and owned by the caller.
#[cfg(windows)]
pub unsafe fn free_virtual_alloc_large(ptr: std::ptr::NonNull<u8>) {
    // SAFETY: the caller owns the entire live reservation.
    unsafe { win::release(ptr) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_by_default_with_explicit_overrides_and_invalid_values_off() {
        assert_eq!(LargePageMode::default(), LargePageMode::Auto);
        assert_eq!(parse_mode(None), LargePageMode::Auto);
        for value in ["", "0", " OFF ", "no", "false", "unknown"] {
            assert_eq!(parse_mode(Some(OsStr::new(value))), LargePageMode::Off);
        }
        assert_eq!(parse_mode(Some(OsStr::new(" Auto "))), LargePageMode::Auto);
        for value in ["1", "on", "true", "YES"] {
            assert_eq!(parse_mode(Some(OsStr::new(value))), LargePageMode::On);
        }
    }

    #[test]
    fn guest_mode_defaults_to_auto_and_accepts_explicit_overrides() {
        assert_eq!(parse_policy(GUEST_ENV, None), LargePageMode::Auto);
        assert_eq!(parse_policy(GUEST_ENV, Some(OsStr::new(" Auto "))), LargePageMode::Auto);
        assert_eq!(parse_policy(GUEST_ENV, Some(OsStr::new("1"))), LargePageMode::On);
        for off in ["0", "off", "false", "no", "invalid", ""] {
            assert_eq!(parse_policy(GUEST_ENV, Some(OsStr::new(off))), LargePageMode::Off);
        }
    }

    #[test]
    fn guest_slabs_round_only_eligible_sizes_without_overflow() {
        let page = DEFAULT_LARGE_PAGE_BYTES;
        assert_eq!(guest_slab_size(page - 1), None);
        assert_eq!(guest_slab_size(page), Some(page));
        assert_eq!(guest_slab_size(page + 1), Some(2 * page));
        assert_eq!(guest_slab_size(usize::MAX), None);
    }

    #[test]
    fn privilege_classifier_rejects_not_all_assigned_and_bad_page_sizes() {
        // Win32 AdjustTokenPrivileges returns TRUE with ERROR_NOT_ALL_ASSIGNED (1300) when unprivileged!
        let unpriv = classify_privilege_outcome(true, 1300, DEFAULT_LARGE_PAGE_BYTES);
        assert!(!unpriv.privilege_granted);
        assert_eq!(unpriv.last_error, 1300);

        let zero_page = classify_privilege_outcome(true, 0, 0);
        assert!(!zero_page.privilege_granted);

        let small_page = classify_privilege_outcome(true, 0, 4096);
        assert!(!small_page.privilege_granted);

        let non_pow2 = classify_privilege_outcome(true, 0, 3 << 20);
        assert!(!non_pow2.privilege_granted);

        assert!(!classify_privilege_outcome(false, 0, DEFAULT_LARGE_PAGE_BYTES).privilege_granted);
        assert!(!classify_privilege_outcome(true, 0, 4 << 20).privilege_granted);
        let granted = classify_privilege_outcome(true, 0, DEFAULT_LARGE_PAGE_BYTES);
        assert!(granted.privilege_granted);
        assert_eq!(granted.large_page_min_bytes, DEFAULT_LARGE_PAGE_BYTES);
    }
}
