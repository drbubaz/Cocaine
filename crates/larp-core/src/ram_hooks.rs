//! One-shot post-warmup memory reclamation hooks (after larp-more-better
//! v0.6.3, GPL-3.0-or-later).
//!
//! The binary crate (`apps/larp`, which owns the `mimalloc` global allocator)
//! registers a cleanup callback (`mi_collect(true)`) that the GPU layer
//! triggers once, off the render thread, after shader warmup and the first
//! world load: the warmup's transient allocations leave mimalloc segments
//! fragmented and committed for the rest of a 6-7 hour session otherwise.

use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

static HOOKS: Mutex<Vec<fn()>> = Mutex::new(Vec::new());
static RAN: AtomicBool = AtomicBool::new(false);

/// Registers a callback to invoke once after warmup finishes. A callback
/// registered after the hooks ran is run at once (the moment has passed).
pub fn register_post_warmup(hook: fn()) {
    let mut guard = HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    if RAN.load(Ordering::Acquire) {
        drop(guard);
        hook();
        return;
    }
    guard.push(hook);
}

/// Whether the post-warmup hooks have run.
pub fn post_warmup_ran() -> bool {
    RAN.load(Ordering::Acquire)
}

/// Runs all registered post-warmup hooks at most once per process.
/// Returns `true` if this call actually fired the hooks.
pub fn run_post_warmup_once() -> bool {
    let hooks = {
        let mut guard = HOOKS.lock().unwrap_or_else(|e| e.into_inner());
        if RAN.swap(true, Ordering::AcqRel) {
            return false;
        }
        std::mem::take(&mut *guard)
    };
    for hook in hooks {
        hook();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static EARLY: AtomicUsize = AtomicUsize::new(0);
    static LATE: AtomicUsize = AtomicUsize::new(0);

    fn early() {
        EARLY.fetch_add(1, Ordering::Relaxed);
    }

    fn late() {
        LATE.fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn post_warmup_runs_at_most_once_and_late_hooks_run_at_once() {
        register_post_warmup(early);
        register_post_warmup(early);
        assert!(!post_warmup_ran());
        assert_eq!(EARLY.load(Ordering::Relaxed), 0);
        assert!(run_post_warmup_once());
        assert!(post_warmup_ran());
        assert_eq!(EARLY.load(Ordering::Relaxed), 2);
        assert!(!run_post_warmup_once());
        assert_eq!(EARLY.load(Ordering::Relaxed), 2);
        register_post_warmup(late);
        assert_eq!(LATE.load(Ordering::Relaxed), 1);
        assert!(!run_post_warmup_once());
        assert_eq!(LATE.load(Ordering::Relaxed), 1);
        assert_eq!(EARLY.load(Ordering::Relaxed), 2);
    }
}
