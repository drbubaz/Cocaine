//! Mixer scheduling for the title audio mixer (`0x221c1f0`). Registers the
//! thread in MMCSS `"Pro Audio"` by default unless demoted via
//! `LARP_AUDIO_MIXER_DEMOTE=1`, overridden via `LARP_AUDIO_PRIO`, or opted out
//! via `LARP_AUDIO_MMCSS=0`. MMCSS is thread-local.

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleHandleA, GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentThread, GetCurrentThreadId, GetThreadId, GetThreadPriority, SetThreadPriority,
    THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_TIME_CRITICAL,
};

#[allow(dead_code)]
pub(in crate::modules) const TITLE_MIX_WORKER: usize = 0x221_c1f0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::modules) struct MixerPolicy {
    pub(in crate::modules) priority: i32,
    mmcss: bool,
}

fn mmcss_disabled(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

pub(super) fn mixer_policy(
    rva: usize,
    requested: i32,
    priority: Option<&str>,
    demote: Option<&str>,
) -> Option<MixerPolicy> {
    if rva != TITLE_MIX_WORKER || requested != THREAD_PRIORITY_TIME_CRITICAL {
        return None;
    }
    let explicit = priority.and_then(|s| s.trim().parse().ok());
    let demote = demote.is_some_and(|s| s.trim() == "1");
    Some(MixerPolicy {
        priority: explicit.unwrap_or(if demote {
            THREAD_PRIORITY_ABOVE_NORMAL
        } else {
            requested
        }),
        mmcss: !demote && explicit.is_none(),
    })
}

fn mixer_policy_with_mmcss(
    rva: usize,
    requested: i32,
    priority: Option<&str>,
    demote: Option<&str>,
    mmcss_env: Option<&str>,
) -> Option<MixerPolicy> {
    let mut policy = mixer_policy(rva, requested, priority, demote)?;
    if mmcss_disabled(mmcss_env) {
        policy.mmcss = false;
    }
    Some(policy)
}

pub(in crate::modules) fn title_policy(rva: usize, requested: i32) -> Option<MixerPolicy> {
    if rva != TITLE_MIX_WORKER || requested != THREAD_PRIORITY_TIME_CRITICAL {
        return None;
    }
    let priority = std::env::var("LARP_AUDIO_PRIO").ok();
    let demote = std::env::var("LARP_AUDIO_MIXER_DEMOTE").ok();
    let mmcss = std::env::var("LARP_AUDIO_MMCSS").ok();
    mixer_policy_with_mmcss(
        rva,
        requested,
        priority.as_deref(),
        demote.as_deref(),
        mmcss.as_deref(),
    )
}

type Join = unsafe extern "system" fn(*const u16, *mut u32) -> HANDLE;
type Revert = unsafe extern "system" fn(HANDLE) -> i32;

pub(super) struct AudioClass {
    handle: HANDLE,
    revert: Revert,
}

impl AudioClass {
    pub(super) fn pro_audio() -> Option<Self> {
        static EXPORTS: OnceLock<Option<(Join, Revert)>> = OnceLock::new();
        let &(join, revert) = EXPORTS
            .get_or_init(|| {
                // SAFETY: all DLL and export names are NUL-terminated. The avrt
                // reference is retained for the process lifetime.
                unsafe {
                    let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
                    if !ntdll.is_null()
                        && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
                    {
                        return None;
                    }
                    let name: Vec<_> = "avrt.dll".encode_utf16().chain([0]).collect();
                    let dll = LoadLibraryExW(
                        name.as_ptr(),
                        std::ptr::null_mut(),
                        LOAD_LIBRARY_SEARCH_SYSTEM32,
                    );
                    if dll.is_null() {
                        return None;
                    }
                    let join =
                        GetProcAddress(dll, c"AvSetMmThreadCharacteristicsW".as_ptr().cast())?;
                    let revert =
                        GetProcAddress(dll, c"AvRevertMmThreadCharacteristics".as_ptr().cast())?;
                    Some((
                        std::mem::transmute::<unsafe extern "system" fn() -> isize, Join>(join),
                        std::mem::transmute::<unsafe extern "system" fn() -> isize, Revert>(revert),
                    ))
                }
            })
            .as_ref()?;
        let mut task_index = 0;
        let task: Vec<_> = "Pro Audio".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated task name and an out parameter on this thread.
        let handle = unsafe { join(task.as_ptr(), &mut task_index) };
        (!handle.is_null()).then_some(Self { handle, revert })
    }
}

impl Drop for AudioClass {
    fn drop(&mut self) {
        // SAFETY: the handle stays with the mixer thread that obtained it.
        unsafe { (self.revert)(self.handle) };
    }
}

static MIXER_TID: AtomicU32 = AtomicU32::new(0);
static MIXER_POLICY: OnceLock<MixerPolicy> = OnceLock::new();

#[allow(dead_code)]
pub(in crate::modules) fn note_mixer(thread: HANDLE, policy: MixerPolicy, applied: bool) {
    // SAFETY: the handle was passed to the title priority hook.
    let tid = unsafe { GetThreadId(thread) };
    if tid != 0 {
        MIXER_POLICY.get_or_init(|| policy);
        MIXER_TID.store(tid, Ordering::Release);
    }
    tracing::info!(
        tid,
        priority = policy.priority,
        applied,
        mmcss_requested = policy.mmcss,
        "title audio mixer priority"
    );
}

struct Mixer {
    _class: Option<AudioClass>,
}

thread_local! {
    static TID: u32 = unsafe { GetCurrentThreadId() };
    static CHECKED: Cell<bool> = const { Cell::new(false) };
    static MIXER: RefCell<Option<Mixer>> = const { RefCell::new(None) };
}

pub(super) fn mixer_read() {
    let registered = MIXER_TID.load(Ordering::Acquire);
    if registered != 0 {
        if registered != TID.with(|tid| *tid) {
            return;
        }
        MIXER.with(|mixer| {
            let mut mixer = mixer.borrow_mut();
            if mixer.is_some() {
                return;
            }
            let requested = MIXER_POLICY.get().is_some_and(|p| p.mmcss);
            let class = requested.then(AudioClass::pro_audio).flatten();
            tracing::info!(
                mmcss_requested = requested,
                mmcss_active = class.is_some(),
                "title audio mixer Pro Audio"
            );
            *mixer = Some(Mixer { _class: class });
        });
        return;
    }
    if CHECKED.with(Cell::get) {
        return;
    }
    CHECKED.with(|checked| checked.set(true));
    // Fallback when `placement.rs` has not explicitly registered the mixer TID:
    // the title's mixer thread (`0x221c1f0`) runs at THREAD_PRIORITY_TIME_CRITICAL
    // when issuing XMA advance_read commands.
    // SAFETY: pseudo-handle refers to the calling thread.
    let current_prio = unsafe { GetThreadPriority(GetCurrentThread()) };
    let Some(policy) = title_policy(TITLE_MIX_WORKER, current_prio) else {
        return;
    };
    let applied = if policy.priority != current_prio {
        // SAFETY: pseudo-handle refers to the calling thread.
        unsafe { SetThreadPriority(GetCurrentThread(), policy.priority) != 0 }
    } else {
        true
    };
    let tid = TID.with(|tid| *tid);
    MIXER_POLICY.get_or_init(|| policy);
    MIXER_TID.store(tid, Ordering::Release);
    tracing::info!(
        tid,
        priority = policy.priority,
        applied,
        mmcss_requested = policy.mmcss,
        "title audio mixer priority"
    );
    MIXER.with(|mixer| {
        let mut mixer = mixer.borrow_mut();
        if mixer.is_some() {
            return;
        }
        let class = policy.mmcss.then(AudioClass::pro_audio).flatten();
        tracing::info!(
            mmcss_requested = policy.mmcss,
            mmcss_active = class.is_some(),
            "title audio mixer Pro Audio"
        );
        *mixer = Some(Mixer { _class: class });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_title_mixer_keeps_time_critical_and_requests_mmcss() {
        assert_eq!(
            mixer_policy(TITLE_MIX_WORKER, 15, None, None),
            Some(MixerPolicy {
                priority: 15,
                mmcss: true
            })
        );
        assert_eq!(
            mixer_policy(TITLE_MIX_WORKER, 15, None, Some("0")),
            Some(MixerPolicy {
                priority: 15,
                mmcss: true
            })
        );
        assert_eq!(mixer_policy(TITLE_MIX_WORKER, 2, None, None), None);
        assert_eq!(mixer_policy(0x43c_4140, 15, None, None), None);
        assert_eq!(mixer_policy(TITLE_MIX_WORKER, i32::MAX, None, None), None);
    }

    #[test]
    fn mixer_override_precedes_demotion_and_leaves_mmcss_off() {
        assert_eq!(
            mixer_policy(TITLE_MIX_WORKER, 15, None, Some("1")),
            Some(MixerPolicy {
                priority: 1,
                mmcss: false
            })
        );
        assert_eq!(
            mixer_policy(TITLE_MIX_WORKER, 15, Some("0"), Some("1")),
            Some(MixerPolicy {
                priority: 0,
                mmcss: false
            })
        );
        assert_eq!(
            mixer_policy(TITLE_MIX_WORKER, 15, Some("invalid"), None),
            Some(MixerPolicy {
                priority: 15,
                mmcss: true
            })
        );
    }

    #[test]
    fn mmcss_env_opt_out_disables_mixer_mmcss_without_changing_default() {
        assert_eq!(
            mixer_policy_with_mmcss(TITLE_MIX_WORKER, 15, None, None, None),
            Some(MixerPolicy {
                priority: 15,
                mmcss: true
            })
        );
        for off in ["0", "off", "FALSE", " no "] {
            assert_eq!(
                mixer_policy_with_mmcss(TITLE_MIX_WORKER, 15, None, None, Some(off)),
                Some(MixerPolicy {
                    priority: 15,
                    mmcss: false
                })
            );
        }
        assert_eq!(
            mixer_policy_with_mmcss(TITLE_MIX_WORKER, 15, None, None, Some("1")),
            Some(MixerPolicy {
                priority: 15,
                mmcss: true
            })
        );
    }
}
