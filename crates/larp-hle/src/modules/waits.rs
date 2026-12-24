//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
//!
//! LARP_WAIT_SPIN_US opts into short non-alertable single-object polling.
//! LARP_AUDIO_PACER_HIRES=0 restores native Sleep at the two audio sites.
//! LARP_SHORT_SLEEP_HIRES=0 restores native non-audio sleeps and single-object timeouts of 1–2 ms.
//! LARP_LOAD_POLL_US sets the timer of the title's loading polls (0: as for its other 1 ms sleeps).
//! LARP_LOAD_HAND_OVER=0 lets the two sleeps around a loading tick's hand-over run their time.
//! LARP_CS_SPIN_FLOOR enables bounded probes for low-spin title locks.
// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
#![allow(non_snake_case)]

use std::hint::spin_loop;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HANDLE, WAIT_TIMEOUT};
use windows_sys::Win32::System::Threading::{
    WaitForSingleObject as host_wait_for_single_object,
    WaitForSingleObjectEx as host_wait_for_single_object_ex,
};

use super::apu::workers;
use crate::{HleModule, hle_export, runtime};

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from::<false>)
}

// Choose the entry point when registering imports. Regular Sleep calls
// skip producer timing. Only eligible short sleeps look up a timer.
#[unsafe(naked)]
extern "system" fn timed_Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from::<true>)
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from<const TIMED: bool>(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image()
        .and_then(|base| caller.checked_sub(base))
        .unwrap_or(0);
    let sleep = || {
        let use_hires = if audio_pacer_wait(place, ms) {
            audio_pacer_hires_enabled()
        } else {
            short_sleep_hires_wait(ms) && short_sleep_hires_enabled()
        };
        let us = if load_poll(place, ms) { load_poll_us() } else { ms.saturating_mul(1000) };
        let slept = use_hires
            && match hand_over_side(place, ms).zip(hand_over_events()) {
                Some((side, events)) => hand_over_sleep(events, side, us),
                None => sleep_precise(us),
            };
        if !slept {
            // SAFETY: unchanged host wait, including unsupported timer hosts.
            unsafe { windows_sys::Win32::System::Threading::Sleep(ms) };
        }
    };
    larp_gpu::framewaits::title_sleep(place, ms, || {
        if TIMED {
            workers::timed_sleep(place, ms, sleep);
        } else {
            sleep();
        }
    });
}

/// Only these two return addresses call the title's Sleep import thunk from
/// audio pacing code. Their opt-out takes precedence over general short waits.
fn audio_pacer_wait(place: usize, ms: u32) -> bool {
    matches!(place, 0x1e9_51bb | 0x43a_e2ad) && (1..=10).contains(&ms)
}

fn audio_pacer_hires_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LARP_AUDIO_PACER_HIRES")
            .ok()
            .is_none_or(|s| s.trim() != "0")
    })
}

/// The places where the title's main thread looks, sleeps and looks again while it loads: until
/// all that it asked its streaming for is there (0x1e1_0090 and its caller 0x1c8_2b20; three of
/// the sleeps come even when nothing is left to wait for), and until its render thread is
/// through, at every tick of a loading screen (0x23c_f6a0).
fn load_poll(place: usize, ms: u32) -> bool {
    ms == 1
        && matches!(
            place,
            0x1e1_011f | 0x1e1_018f | 0x1e1_01d7 | 0x1e1_0287 | 0x1c8_2ba3 | 0x1c8_2c00 | 0x23c_f729
        )
}

/// What the timer is set to for a [`load_poll`]. It ends on the clock's half milliseconds: set
/// to 1000 µs in such a loop it takes 1.57 ms, to 800 µs 1.02 ms, and to 400 µs or less 0.55 ms.
fn load_poll_us() -> u32 {
    static US: OnceLock<u32> = OnceLock::new();
    *US.get_or_init(|| {
        let us = parse_load_poll_us(std::env::var("LARP_LOAD_POLL_US").ok().as_deref());
        tracing::info!(us, "the title's loading polls: timer (LARP_LOAD_POLL_US)");
        us
    })
}

fn parse_load_poll_us(raw: Option<&str>) -> u32 {
    match raw.and_then(|s| s.trim().parse().ok()) {
        None => 800,
        Some(0) => 1000,
        Some(us) => us.min(1000),
    }
}

/// The two sides of the hand-over that every tick goes through while a loading screen is up. The
/// title's main thread posts the tick to its render thread and looks each millisecond whether
/// that has answered (0x23c_f729). The render thread draws the screen, and looks for a post only
/// after each Sleep(2) towards the next picture (0x12_073e). Left to the timers, the main thread
/// slept 2.2 to 3.7 ms of each such tick here, 0.8 to 1.6 s of a load.
fn hand_over_side(place: usize, ms: u32) -> Option<usize> {
    match (place, ms) {
        (0x23c_f729, 1) => Some(0),
        (0x12_073e, 2) => Some(1),
        _ => None,
    }
}

/// An event for each side's sleep, set by the other side when it comes to its own: the render
/// thread has been posted to by then, and the main thread been answered. One wake too many is
/// harmless, both look again.
fn hand_over_events() -> Option<&'static [OwnedHandle; 2]> {
    static EVENTS: OnceLock<Option<[OwnedHandle; 2]>> = OnceLock::new();
    EVENTS
        .get_or_init(|| {
            let on = std::env::var("LARP_LOAD_HAND_OVER").ok().is_none_or(|s| s.trim() != "0");
            tracing::info!(on, "the title's loading ticks: hand-over by events (LARP_LOAD_HAND_OVER)");
            if on { event_pair() } else { None }
        })
        .as_ref()
}

fn event_pair() -> Option<[OwnedHandle; 2]> {
    use windows_sys::Win32::System::Threading::CreateEventW;
    let event = || {
        // SAFETY: default security attributes, auto-reset, not signaled and no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        // SAFETY: a successful CreateEventW transfers one handle.
        (!event.is_null()).then(|| unsafe { OwnedHandle::from_raw_handle(event) })
    };
    Some([event()?, event()?])
}

/// Sleeps at most `us`, until the other side comes to its sleep.
fn hand_over_sleep(events: &[OwnedHandle; 2], side: usize, us: u32) -> bool {
    use windows_sys::Win32::Foundation::WAIT_FAILED;
    // SAFETY: an event of ours, open as long as `events` is.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(events[1 - side].as_raw_handle()) };
    precise_object_wait_us(events[side].as_raw_handle(), us).is_some_and(|status| status != WAIT_FAILED)
}

fn parse_short_sleep_hires(raw: Option<&str>) -> bool {
    raw.is_none_or(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

fn short_sleep_hires_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = parse_short_sleep_hires(std::env::var("LARP_SHORT_SLEEP_HIRES").ok().as_deref());
        if on {
            tracing::info!("high-resolution timers enabled for 1–2 ms sleeps and non-alertable single-object timeouts");
        }
        on
    })
}

/// General high-resolution timer scope.
/// Never alters `Sleep(0)` or longer frame-pacing/idle sleeps.
fn short_sleep_hires_wait(ms: u32) -> bool {
    (1..=2).contains(&ms)
}

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (PR #219).
// Coordinator: GPU residency.rs owns PAGING_EVENT and needs the same TLS OwnedHandle lifetime.
// The TLS owner closes its timer on thread exit, including early wait failures.
struct PacerTimer(OwnedHandle);

impl PacerTimer {
    fn open() -> Option<Self> {
        use windows_sys::Win32::System::Threading::{
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW,
        };
        // SYNCHRONIZE | TIMER_MODIFY_STATE. The unnamed timer auto-resets.
        // SAFETY: default security attributes and no name.
        let timer = unsafe {
            CreateWaitableTimerExW(
                std::ptr::null(),
                std::ptr::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                0x0010_0002,
            )
        };
        // Construct the owner only on success. Eager then_some would drop
        // a null handle when the host lacks high-resolution timers.
        // SAFETY: a successful CreateWaitableTimerExW transfers one handle.
        (!timer.is_null()).then(|| Self(unsafe { OwnedHandle::from_raw_handle(timer) }))
    }

    fn arm(&self, us: u32) -> bool {
        use windows_sys::Win32::System::Threading::SetWaitableTimer;
        let due = -i64::from(us) * 10;
        let timer = self.0.as_raw_handle();
        // SAFETY: the calling thread owns this handle. Negative due times
        // are relative, in 100 ns units. The wait never polls or spins.
        unsafe { SetWaitableTimer(timer, &due, 0, None, std::ptr::null(), 0) != 0 }
    }
}

thread_local! {
    static PACER_TIMER: Option<PacerTimer> = PacerTimer::open();
}

fn sleep_precise(us: u32) -> bool {
    use windows_sys::Win32::System::Threading::INFINITE;
    // Timer creation and arming may change the thread's Win32 error.
    let saved = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    let waited = PACER_TIMER
        .try_with(|timer| timer.as_ref().is_some_and(|timer| {
            // SAFETY: the thread owns the armed timer until the wait returns.
            timer.arm(us) && unsafe { host_wait_for_single_object(timer.0.as_raw_handle(), INFINITE) } == 0
        }))
        .unwrap_or(false);
    unsafe { windows_sys::Win32::Foundation::SetLastError(saved) };
    waited
}

/// Wait for either the original object or the precise deadline. Index zero
/// gives the object priority on ties and preserves WAIT_ABANDONED_0. Never
/// probe first: an auto-reset signal must be consumed exactly once.
fn precise_object_wait(handle: HANDLE, ms: u32) -> Option<u32> {
    precise_object_wait_us(handle, ms * 1000)
}

fn precise_object_wait_us(handle: HANDLE, us: u32) -> Option<u32> {
    use windows_sys::Win32::Foundation::{GetLastError, SetLastError, WAIT_FAILED, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{CancelWaitableTimer, INFINITE, WaitForMultipleObjects};
    let saved = unsafe { GetLastError() };
    let mut error = saved;
    let result = PACER_TIMER.try_with(|timer| {
        let timer = timer.as_ref()?;
        if !timer.arm(us) {
            return None;
        }
        let handles = [handle, timer.0.as_raw_handle()];
        // SAFETY: the array and thread-owned timer live through this synchronous
        // wait. The guest handle has the original single-object wait lifetime.
        let status = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, INFINITE) };
        if status == WAIT_OBJECT_0 + 1 {
            return Some(WAIT_TIMEOUT);
        }
        if status == WAIT_FAILED {
            error = unsafe { GetLastError() };
        }
        // Avoid a redundant expiry after a signal. Rearming resets a timer
        // that raced the cancellation and became signaled.
        unsafe { CancelWaitableTimer(handles[1]) };
        Some(status)
    }).ok().flatten();
    unsafe { SetLastError(error) };
    result
}

#[cfg(test)]
#[test]
fn only_short_audio_pacer_calls_use_the_precise_wait() {
    for place in [0x1e9_51bb, 0x43a_e2ad] {
        assert!(audio_pacer_wait(place, 1));
        assert!(audio_pacer_wait(place, 10));
        assert!(!audio_pacer_wait(place, 0));
        assert!(!audio_pacer_wait(place, 11));
        assert!(!audio_pacer_wait(place, u32::MAX));
        assert!(!audio_pacer_wait(place + 1, 1));
    }
    assert!(!audio_pacer_wait(0x43c_4140, 4));
}

// Coordinator: add LARP_PATCH_INSERTQ, LARP_AUDIO_PACER_HIRES, LARP_WAIT_SPIN_US and LARP_CS_SPIN_FLOOR to manifest.rs RUNTIME_ONLY.
// Keep this host override out of the HLE export table so a denied DLL stays denied.
pub mod spin_floor {
    //! Optional spin before a title critical section's normal blocking enter.
    //! The process keeps the title's requested initialization count and flags.

    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
    use windows_sys::Win32::System::Threading::{
        CRITICAL_SECTION, EnterCriticalSection, GetCurrentProcess, GetProcessAffinityMask,
        TryEnterCriticalSection,
    };

    // The eight busy SysDependency workers, title-main, and one render or
    // housekeeping thread. Reserve eight recorders during overlap.
    const UPDATE_RESERVE: u32 = 10;
    const MAX_FLOOR: u32 = 16_384;
    static FLOOR: AtomicU32 = AtomicU32::new(0);
    static AVAILABLE: AtomicU32 = AtomicU32::new(0);
    const RECORDERS: u32 = 8;
    static TRACKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    pub(super) fn configure() {
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(configure_once);
    }

    fn configure_once() {
        let Some(raw) = std::env::var_os("LARP_CS_SPIN_FLOOR") else {
            return;
        };
        let Some(floor) = raw
            .to_str()
            .and_then(|value| value.trim().parse::<u32>().ok())
            .filter(|&value| value <= MAX_FLOOR)
        else {
            tracing::warn!(value = %raw.to_string_lossy(), "LARP_CS_SPIN_FLOOR requires an integer from 0 through {MAX_FLOOR}");
            return;
        };
        if floor == 0 {
            return;
        }
        let (mut mask, mut system) = (0, 0);
        // SAFETY: both outputs are writable masks for this process.
        if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut mask, &mut system) } == 0 {
            return;
        }
        // Tequila already accounts for the fast-core / L3-domain restriction.
        let logical = mask
            .count_ones()
            .min(crate::modules::placement::effective_title_threads() as u32);
        AVAILABLE.store(logical, Relaxed);
        let floor = larp_core::thread_policy::pause_calibrated_spins(floor);
        FLOOR.store(floor, Relaxed);
        larp_core::phase::enable_run_phases_tracking();
        tracing::info!(
            floor,
            logical_processors = logical,
            "title critical-section spin floor configured"
        );
    }

    fn allowed(
        floor: u32,
        original: u32,
        available: u32,
        recorders: u32,
        render_active: bool,
    ) -> u32 {
        if original <= 1
            && available > UPDATE_RESERVE.saturating_add(if render_active { recorders } else { 0 })
        {
            floor
        } else {
            0
        }
    }

    /// Extra probes for a guest lock with an original spin setting of zero or one.
    fn budget(original: u32) -> u32 {
        let floor = FLOOR.load(Relaxed);
        if floor == 0 || original > 1 {
            return 0;
        }
        // Tequila's run_phases detour is build-dependent. Reserve all eight
        // recorders until we actually observe that detour on this title.
        let rendering = larp_core::phase::in_run_phases();
        let tracked = TRACKING.load(Relaxed);
        if rendering && !tracked {
            TRACKING.store(true, Relaxed);
        }
        allowed(
            floor,
            original,
            AVAILABLE.load(Relaxed),
            RECORDERS,
            !tracked || rendering,
        )
    }

    // Coordinator: in HleResolver::resolve's successful host arm use modules::waits::spin_floor::enter_override(dll, symbol).unwrap_or(address).
    /// Apply only after HostPolicy permits the underlying import, preserving host provenance.
    pub fn enter_override(dll: &str, symbol: &larp_pe::ImportSymbol) -> Option<usize> {
        if FLOOR.load(Relaxed) == 0 {
            return None;
        }
        let larp_pe::ImportSymbol::Name { name, .. } = symbol else {
            return None;
        };
        if name != "EnterCriticalSection" {
            return None;
        }
        let dll = dll.to_ascii_lowercase();
        (matches!(dll.as_str(), "kernel32.dll" | "kernelbase.dll")
            || dll.starts_with("api-ms-win-core-synch-"))
        .then_some(enter as *const () as usize)
    }

    unsafe extern "system" fn enter(lock: *mut CRITICAL_SECTION) {
        // Windows publishes SpinCount in the CRITICAL_SECTION layout. Only use
        // raw zero and one, leaving platform-specific flags and dynamic counts
        // to Windows. TryEnterCriticalSection preserves recursive acquisition.
        // SAFETY: the caller passes an initialized, naturally aligned critical section.
        let original = unsafe {
            std::sync::atomic::AtomicUsize::from_ptr(&raw mut (*lock).SpinCount).load(Relaxed)
        };
        let probes = budget(u32::try_from(original).unwrap_or(u32::MAX));
        if probes != 0 {
            let last_error = unsafe { GetLastError() };
            // One initial try catches uncontended and recursive entry. Only
            // poll the Windows owner field after contention, leaving the owner
            // free to write its cache line and release the section.
            let owner =
                unsafe { std::sync::atomic::AtomicPtr::from_ptr(&raw mut (*lock).OwningThread) };
            if unsafe { TryEnterCriticalSection(lock) } != 0 {
                unsafe { SetLastError(last_error) };
                return;
            }
            for _ in 0..probes {
                if owner.load(Relaxed).is_null() && unsafe { TryEnterCriticalSection(lock) } != 0 {
                    unsafe { SetLastError(last_error) };
                    return;
                }
                std::hint::spin_loop();
            }
            unsafe { SetLastError(last_error) };
        }
        unsafe { EnterCriticalSection(lock) };
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn enter_override_respects_host_policy_and_guest_recursion() {
            configure();
            use crate::{HleResolver, HostPolicy, ImportResolver, Provenance, Resolution};
            use larp_pe::ImportSymbol;
            use windows_sys::Win32::System::Threading::{
                DeleteCriticalSection, InitializeCriticalSectionAndSpinCount, LeaveCriticalSection,
            };

            let symbol = ImportSymbol::Name {
                hint: 0,
                name: "EnterCriticalSection".into(),
            };
            let denied = HleResolver::new(HostPolicy::none());
            assert!(matches!(
                denied.resolve("kernel32.dll", &symbol),
                Resolution::Missing
            ));
            let resolver = HleResolver::default();
            let Resolution::Found {
                address,
                provenance: Provenance::Host,
            } = resolver.resolve("KERNEL32.DLL", &symbol)
            else {
                panic!("missing host critical section");
            };
            let enabled = FLOOR.load(Relaxed) != 0;
            let replacement = enter_override("KERNEL32.DLL", &symbol);
            assert_eq!(replacement.is_some(), enabled);
            assert_eq!(
                replacement.unwrap_or(address) == enter as *const () as usize,
                enabled
            );
            assert_eq!(
                enter_override("api-ms-win-core-synch-l1-2-0.dll", &symbol).is_some(),
                enabled
            );
            assert!(enter_override("other.dll", &symbol).is_none());
            assert!(enter_override("kernelbase.dll", &ImportSymbol::Ordinal(1)).is_none());

            // SAFETY: this thread initializes, recursively enters and balances
            // both acquisitions before destroying its private critical section.
            unsafe {
                let mut lock = CRITICAL_SECTION::default();
                assert_ne!(InitializeCriticalSectionAndSpinCount(&raw mut lock, 0), 0);
                let original = lock.SpinCount;
                enter(&raw mut lock);
                enter(&raw mut lock);
                assert_eq!(lock.RecursionCount, 2);
                assert_eq!(lock.SpinCount, original);
                LeaveCriticalSection(&raw mut lock);
                LeaveCriticalSection(&raw mut lock);
                DeleteCriticalSection(&raw mut lock);
            }
        }

        #[test]
        fn floor_respects_guest_setting_and_recorder_headroom() {
            assert_eq!(allowed(1500, 0, 16, 8, false), 1500);
            assert_eq!(allowed(1500, 1, 16, 5, true), 1500);
            assert_eq!(allowed(1500, 0, 16, 6, true), 0);
            assert_eq!(allowed(1500, 0, 10, 1, false), 0);
            assert_eq!(allowed(1500, 2, 24, 8, false), 0);
            assert_eq!(allowed(0, 0, 16, 1, true), 0);
        }
    }
}

/// Maximum spin window accepted from the environment. Longer windows
/// have already shown diminishing returns and can steal time from workers.
const MAX_WAIT_SPIN_US: u32 = 200;

// Back off after early misses. Bound both kernel transitions and PAUSE
// instructions independently of clock progress, even on a stalled clock.
const MAX_POLLS: u32 = 16;
const MAX_PAUSES_PER_POLL: usize = 512;

/// Parse the opt-in spin window, keeping malformed values and unset values off.
fn parse_wait_spin_us(raw: Option<&str>) -> u32 {
    raw.and_then(|value| value.trim().parse::<u32>().ok())
        .unwrap_or(0)
        .min(MAX_WAIT_SPIN_US)
}

/// The spin window is fixed at module initialization, before title imports are resolved.
fn wait_spin_us() -> u32 {
    static SPIN_US: OnceLock<u32> = OnceLock::new();
    *SPIN_US.get_or_init(|| {
        let raw = std::env::var("LARP_WAIT_SPIN_US").ok();
        let requested = raw
            .as_deref()
            .and_then(|value| value.trim().parse::<u32>().ok());
        let spin_us = parse_wait_spin_us(raw.as_deref());

        if let Some(requested) = requested {
            if requested > MAX_WAIT_SPIN_US {
                tracing::warn!(
                    requested_us = requested,
                    max_us = MAX_WAIT_SPIN_US,
                    "LARP_WAIT_SPIN_US was clamped"
                );
            }
        } else if raw.is_some() {
            tracing::warn!("invalid LARP_WAIT_SPIN_US; wait polling remains disabled");
        }

        if spin_us != 0 {
            tracing::info!(
                spin_us,
                "opt-in title wait polling enabled (non-alertable single-object waits)"
            );
        }
        spin_us
    })
}

/// Poll a waitable object briefly before making the requested blocking wait.
///
/// A zero-timeout wait is not a peek: if the object is signaled, the call
/// performs the normal acquisition/auto-reset and that result belongs to
/// the caller. Only WAIT_TIMEOUT is safe to retry. If the object is signaled
/// after the last poll, it remains signaled for the final blocking wait.
///
/// Keep fractional milliseconds in the blocking wait (Win32 rounds to ms),
/// but charge whole milliseconds lost to preemption against finite timeouts.
#[inline]
fn wait_with_spin(timeout_ms: u32, spin_us: u32, wait: impl FnMut(u32) -> u32) -> u32 {
    poll_then_wait(timeout_ms, spin_us, wait, Instant::now)
}

#[inline]
fn poll_then_wait(
    timeout_ms: u32,
    spin_us: u32,
    mut wait: impl FnMut(u32) -> u32,
    mut clock: impl FnMut() -> Instant,
) -> u32 {
    if timeout_ms == 0 || spin_us == 0 {
        return wait(timeout_ms);
    }

    let start = clock();
    let deadline = start + Duration::from_micros(u64::from(spin_us));
    'poll: for attempt in 0..MAX_POLLS {
        let result = wait(0);
        if result != WAIT_TIMEOUT {
            return result;
        }
        let now = clock();
        let next_poll = now + Duration::from_micros(1 << attempt.min(4));
        if attempt + 1 == MAX_POLLS || next_poll >= deadline {
            break;
        }
        for _ in 0..MAX_PAUSES_PER_POLL {
            spin_loop();
            let now = clock();
            if now >= deadline {
                break 'poll;
            }
            if now >= next_poll {
                continue 'poll;
            }
        }
        break;
    }

    if timeout_ms == u32::MAX {
        return wait(timeout_ms);
    }
    let elapsed_ms = clock().duration_since(start).as_millis();
    if elapsed_ms >= u128::from(timeout_ms) {
        return WAIT_TIMEOUT;
    }
    wait(timeout_ms - elapsed_ms as u32)
}

/// Alertable waits are passed straight through so APC delivery remains exactly
/// the host API's responsibility.
#[inline]
fn wait_ex_with_spin(
    timeout_ms: u32,
    spin_us: u32,
    alertable: i32,
    mut wait: impl FnMut(u32, i32) -> u32,
) -> u32 {
    if alertable != 0 {
        return wait(timeout_ms, alertable);
    }

    wait_with_spin(timeout_ms, spin_us, |timeout| wait(timeout, alertable))
}

#[inline]
fn object_wait(handle: HANDLE, ms: u32, alertable: i32) -> u32 {
    if alertable == 0 && short_sleep_hires_wait(ms) && short_sleep_hires_enabled()
        && let Some(status) = precise_object_wait(handle, ms)
    {
        return status;
    }
    unsafe { host_wait_for_single_object_ex(handle, ms, alertable) }
}

/// The title's WaitForSingleObject, with the optional poll-before-block path.
extern "system" fn WaitForSingleObject(handle: HANDLE, timeout_ms: u32) -> u32 {
    wait_with_spin(timeout_ms, wait_spin_us(), |ms| object_wait(handle, ms, 0))
}

/// The title's WaitForSingleObjectEx; alertable waits are never polled.
extern "system" fn WaitForSingleObjectEx(handle: HANDLE, timeout_ms: u32, alertable: i32) -> u32 {
    wait_ex_with_spin(timeout_ms, wait_spin_us(), alertable, |ms, alert| object_wait(handle, ms, alert))
}

pub(crate) fn module() -> HleModule {
    // Registry construction runs once before the first host import lookup.
    spin_floor::configure();
    // Resolve environment settings before guest threads compete on first Sleep.
    audio_pacer_hires_enabled();
    load_poll_us();
    hand_over_events();
    let precise = short_sleep_hires_enabled();
    let mut export = hle_export!(Sleep);
    if workers::timing_enabled() {
        export.address = timed_Sleep as *const () as usize;
    }
    let mut exports = vec![export];
    if wait_spin_us() != 0 || precise {
        exports.push(hle_export!(WaitForSingleObject));
        exports.push(hle_export!(WaitForSingleObjectEx));
    }

    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{
        CreateEventW, CreateMutexW, ReleaseMutex, SetEvent,
    };

    #[test]
    fn short_sleep_hires_defaults_on_and_is_scoped_to_one_and_two_ms() {
        assert!(parse_short_sleep_hires(None));
        for off in [Some(""), Some("0"), Some("off"), Some("false"), Some("typo")] {
            assert!(!parse_short_sleep_hires(off), "{off:?}");
        }
        for on in ["1", " true ", "ON", "yes"] {
            assert!(parse_short_sleep_hires(Some(on)), "{on}");
        }
        assert!(short_sleep_hires_wait(1));
        assert!(short_sleep_hires_wait(2));
        for ms in [0, 3, 10, 13, 16, u32::MAX] {
            assert!(!short_sleep_hires_wait(ms), "{ms}");
        }
    }

    #[test]
    fn only_the_loading_polls_take_the_wait_of_their_own() {
        for place in [0x1e1_011f, 0x1e1_018f, 0x1e1_01d7, 0x1e1_0287, 0x1c8_2ba3, 0x1c8_2c00, 0x23c_f729] {
            assert!(load_poll(place, 1), "{place:#x}");
            assert!(!load_poll(place + 1, 1), "{place:#x}");
            for ms in [0, 2, 33, u32::MAX] {
                assert!(!load_poll(place, ms), "{place:#x} {ms}");
            }
            assert!(!audio_pacer_wait(place, 1), "{place:#x}");
        }
        assert!(!load_poll(0, 1));
    }

    #[test]
    fn load_poll_setting_never_waits_longer_than_the_title_asks() {
        assert_eq!(parse_load_poll_us(None), 800);
        assert_eq!(parse_load_poll_us(Some("typo")), 800);
        assert_eq!(parse_load_poll_us(Some("0")), 1000);
        assert_eq!(parse_load_poll_us(Some(" 400 ")), 400);
        assert_eq!(parse_load_poll_us(Some("5000")), 1000);
    }

    #[test]
    fn only_the_two_sleeps_of_a_loading_tick_hand_over() {
        assert_eq!(hand_over_side(0x23c_f729, 1), Some(0));
        assert_eq!(hand_over_side(0x12_073e, 2), Some(1));
        for (place, ms) in [(0x23c_f729, 2), (0x12_073e, 1), (0x23c_f72a, 1), (0x12_073f, 2), (0, 1), (0, 2)] {
            assert_eq!(hand_over_side(place, ms), None, "{place:#x} {ms}");
        }
    }

    #[test]
    fn each_side_of_a_hand_over_ends_the_others_sleep() {
        let events = event_pair().unwrap();
        // Nobody on the other side: the sleep runs its time.
        let begun = Instant::now();
        if !hand_over_sleep(&events, 0, 20_000) {
            return; // No high-resolution timer here: the title's own Sleep is used.
        }
        assert!(begun.elapsed() >= Duration::from_millis(15));
        // Both there: each ends long before its ten seconds, whoever comes first.
        for _ in 0..20 {
            let begun = Instant::now();
            std::thread::scope(|s| {
                for side in [0, 1] {
                    s.spawn({
                        let events = &events;
                        move || assert!(hand_over_sleep(events, side, 10_000_000))
                    });
                }
            });
            assert!(begun.elapsed() < Duration::from_secs(5));
        }
    }

    #[test]
    fn thread_local_pacer_preserves_last_error_even_on_fallback() {
        use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
        std::thread::spawn(|| {
            for error in [123, 456] {
                // SAFETY: read and write this test thread's own error slot.
                unsafe { SetLastError(error) };
                let _ = sleep_precise(1000);
                assert_eq!(unsafe { GetLastError() }, error);
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn wait_hooks_follow_timer_and_spin_settings_and_preserve_the_selected_sleep_entry() {
        let module = module();
        let enabled = parse_wait_spin_us(std::env::var("LARP_WAIT_SPIN_US").ok().as_deref()) != 0
            || short_sleep_hires_enabled();
        for name in ["WaitForSingleObject", "WaitForSingleObjectEx"] {
            assert_eq!(module.exports.iter().any(|e| e.name == name), enabled);
        }
        let sleep = module.exports.iter().find(|e| e.name == "Sleep").unwrap();
        let expected = if workers::timing_enabled() {
            timed_Sleep
        } else {
            Sleep
        };
        assert_eq!(sleep.address, expected as *const () as usize);
    }

    #[test]
    fn spin_setting_is_off_by_default_and_bounded() {
        assert_eq!(parse_wait_spin_us(None), 0);
        assert_eq!(parse_wait_spin_us(Some("0")), 0);
        assert_eq!(parse_wait_spin_us(Some(" 50 ")), 50);
        assert_eq!(parse_wait_spin_us(Some("200")), 200);
        assert_eq!(parse_wait_spin_us(Some("201")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("not-a-number")), 0);
    }

    #[test]
    fn signaled_poll_result_is_returned_without_a_second_wait() {
        let mut calls = Vec::new();
        let result = wait_with_spin(100, 50, |timeout| {
            calls.push(timeout);
            WAIT_OBJECT_0
        });

        assert_eq!(result, WAIT_OBJECT_0);
        assert_eq!(calls, [0]);
    }

    #[test]
    fn zero_timeout_is_not_extended_by_the_spin_window() {
        let mut calls = Vec::new();
        let result = wait_with_spin(0, 50, |timeout| {
            calls.push(timeout);
            WAIT_TIMEOUT
        });

        assert_eq!(result, WAIT_TIMEOUT);
        assert_eq!(calls, [0]);
    }

    #[test]
    fn disabled_spin_uses_the_original_timeout_once() {
        let mut calls = Vec::new();
        let result = wait_with_spin(17, 0, |timeout| {
            calls.push(timeout);
            WAIT_TIMEOUT
        });

        assert_eq!(result, WAIT_TIMEOUT);
        assert_eq!(calls, [17]);
    }

    #[test]
    fn final_wait_charges_only_whole_ms_and_preserves_infinite() {
        for (timeout, elapsed_us, remaining) in [
            (17, 199, 17),
            (17, 3_900, 14),
            (17, 17_000, 0),
            (u32::MAX, 17_000, u32::MAX),
        ] {
            let start = Instant::now();
            let mut now = start;
            let mut calls = Vec::new();
            let result = poll_then_wait(
                timeout,
                50,
                |ms| {
                    calls.push(ms);
                    if ms == 0 { WAIT_TIMEOUT } else { WAIT_OBJECT_0 }
                },
                || std::mem::replace(&mut now, start + Duration::from_micros(elapsed_us)),
            );

            if remaining == 0 {
                assert_eq!(result, WAIT_TIMEOUT);
                assert_eq!(calls, [0]);
            } else {
                assert_eq!(result, WAIT_OBJECT_0);
                assert_eq!(calls, [0, remaining]);
            }
        }
    }

    #[test]
    fn polling_is_bounded_even_if_the_clock_stalls() {
        for step in [Duration::ZERO, Duration::from_nanos(500)] {
            let mut now = Instant::now();
            let mut reads = 0;
            let mut calls = Vec::new();
            let result = poll_then_wait(
                u32::MAX,
                MAX_WAIT_SPIN_US,
                |ms| {
                    calls.push(ms);
                    assert!(calls.len() <= MAX_POLLS as usize + 1);
                    if ms == 0 { WAIT_TIMEOUT } else { WAIT_OBJECT_0 }
                },
                || {
                    reads += 1;
                    assert!(reads <= MAX_PAUSES_PER_POLL + 2);
                    now += step;
                    now
                },
            );
            assert_eq!(result, WAIT_OBJECT_0);
            assert_eq!(calls.pop(), Some(u32::MAX));
            let expected = if step.is_zero() {
                1
            } else {
                MAX_POLLS as usize
            };
            assert_eq!(calls.len(), expected);
            assert!(calls.iter().all(|&ms| ms == 0));
        }
    }

    #[test]
    fn signaled_semaphore_consumes_one_permit_per_wait() {
        use windows_sys::Win32::System::Threading::CreateSemaphoreW;
        // SAFETY: unnamed semaphore with two permits, owned by this test.
        let raw = unsafe { CreateSemaphoreW(std::ptr::null(), 2, 2, std::ptr::null()) };
        assert!(!raw.is_null());
        let semaphore = unsafe { OwnedHandle::from_raw_handle(raw) };
        let mut calls = Vec::new();
        for _ in 0..2 {
            let result = wait_with_spin(100, MAX_WAIT_SPIN_US, |ms| {
                calls.push(ms);
                // SAFETY: the semaphore stays open throughout the wait.
                unsafe { host_wait_for_single_object(semaphore.as_raw_handle(), ms) }
            });
            assert_eq!(result, WAIT_OBJECT_0);
        }
        assert_eq!(calls, [0, 0]);
        assert_eq!(unsafe { host_wait_for_single_object(raw, 0) }, WAIT_TIMEOUT);
    }

    #[test]
    fn non_timeout_statuses_are_returned_without_retrying() {
        for status in [0x80, u32::MAX] {
            let mut calls = 0;
            let result = wait_with_spin(17, 50, |_| {
                calls += 1;
                status
            });

            assert_eq!(result, status);
            assert_eq!(calls, 1);
        }
    }

    #[test]
    fn alertable_waits_bypass_polling() {
        let mut calls = Vec::new();
        let result = wait_ex_with_spin(17, 50, 1, |timeout, alertable| {
            calls.push((timeout, alertable));
            WAIT_TIMEOUT
        });

        assert_eq!(result, WAIT_TIMEOUT);
        assert_eq!(calls, [(17, 1)]);
    }

    #[test]
    fn precise_wait_consumes_one_signal_and_rearms_for_timeout() {
        use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 1, std::ptr::null()) };
        assert!(!event.is_null());
        // SAFETY: CreateEventW transferred the non-null handle to this test.
        let _owner = unsafe { OwnedHandle::from_raw_handle(event) };
        unsafe { SetLastError(456) };
        let acquired = precise_object_wait(event, 2);
        assert_eq!(unsafe { GetLastError() }, 456);
        if let Some(status) = acquired {
            assert_eq!(status, WAIT_OBJECT_0);
            assert_eq!(unsafe { host_wait_for_single_object(event, 0) }, WAIT_TIMEOUT);
            assert_eq!(precise_object_wait(event, 1), Some(WAIT_TIMEOUT));
            assert_ne!(unsafe { SetEvent(event) }, 0);
        }
        assert_eq!(WaitForSingleObjectEx(event, 1, 0), WAIT_OBJECT_0);
        assert_eq!(WaitForSingleObject(event, 2), WAIT_TIMEOUT);
    }

    #[test]
    fn precise_wait_preserves_failure_error_after_cancellation() {
        use windows_sys::Win32::Foundation::{ERROR_INVALID_HANDLE, GetLastError, WAIT_FAILED};
        if let Some(result) = precise_object_wait(std::ptr::null_mut(), 1) {
            assert_eq!(result, WAIT_FAILED);
            assert_eq!(unsafe { GetLastError() }, ERROR_INVALID_HANDLE);
        }
    }

    #[test]
    fn auto_reset_event_poll_consumes_the_signal_exactly_once() {
        // SAFETY: create and close an event owned by this test.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        // SAFETY: event is valid and owned by this test.
        assert_ne!(unsafe { SetEvent(event) }, 0);

        let result = wait_ex_with_spin(u32::MAX, 50, 0, |timeout, alertable| unsafe {
            host_wait_for_single_object_ex(event, timeout, alertable)
        });
        assert_eq!(result, WAIT_OBJECT_0);

        // The successful poll was the caller's wait and consumed the auto-reset
        // signal; it must not be consumed a second time.
        // SAFETY: event remains valid until CloseHandle below.
        assert_eq!(
            unsafe { host_wait_for_single_object(event, 0) },
            WAIT_TIMEOUT
        );
        // SAFETY: close the handle created above.
        assert_ne!(unsafe { CloseHandle(event) }, 0);
    }

    #[test]
    fn abandoned_mutex_result_is_returned_and_ownership_is_granted_once() {
        // SAFETY: create and close a mutex owned by this test.
        let mutex = unsafe { CreateMutexW(std::ptr::null(), 0, std::ptr::null()) };
        assert!(!mutex.is_null());

        let mutex_handle = mutex as usize;
        let owner = std::thread::spawn(move || {
            // SAFETY: the parent keeps the mutex handle open until this thread joins.
            assert_eq!(
                unsafe { host_wait_for_single_object(mutex_handle as HANDLE, u32::MAX) },
                WAIT_OBJECT_0
            );
            // Exiting while owning the mutex deliberately makes it abandoned.
        });
        owner.join().expect("mutex owner thread");

        let mut calls = Vec::new();
        let result = wait_ex_with_spin(1_000, 50, 0, |timeout, alertable| {
            calls.push(timeout);
            // SAFETY: the mutex remains valid and is not owned by another thread.
            unsafe { host_wait_for_single_object_ex(mutex, timeout, alertable) }
        });

        assert_eq!(result, 0x80); // WAIT_ABANDONED_0
        assert_eq!(calls, [0]);
        // SAFETY: WAIT_ABANDONED granted ownership to this thread.
        assert_ne!(unsafe { ReleaseMutex(mutex) }, 0);
        // SAFETY: close the mutex created above.
        assert_ne!(unsafe { CloseHandle(mutex) }, 0);
    }

    #[test]
    fn signal_after_the_spin_window_is_seen_by_the_final_wait() {
        // SAFETY: create an event shared with the signaling test thread.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());

        let signal_handle = event as usize;
        let signaler = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            // SAFETY: the parent keeps the event alive until this thread joins.
            assert_ne!(unsafe { SetEvent(signal_handle as HANDLE) }, 0);
        });

        let result = wait_ex_with_spin(1_000, 50, 0, |timeout, alertable| unsafe {
            host_wait_for_single_object_ex(event, timeout, alertable)
        });
        assert_eq!(result, WAIT_OBJECT_0);
        signaler.join().expect("event signaler thread");

        // SAFETY: close the handle created above after the signaler has joined.
        assert_ne!(unsafe { CloseHandle(event) }, 0);
    }
}
