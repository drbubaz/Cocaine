//! The zones that lasted long, without a profiler (the `slow` feature): one
//! line each in the file `LARP_SLOW_ZONES` names, those of at least
//! `LARP_SLOW_ZONES_US` microseconds (3000). A zone costs two reads of the
//! processor's clock; only a slow one takes a lock, and a thread of its own
//! writes the file.
//!
//! A line: when the zone ended (microseconds since 1970), how long it was
//! (microseconds), the thread's id and name, the zone's name; tabs between.

use std::io::Write;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// 0: not read yet, 1: off, 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);
/// A slow zone's ticks, and the ticks of a millisecond.
static LEAST: AtomicU64 = AtomicU64::new(u64::MAX);
static PER_MS: AtomicU64 = AtomicU64::new(1);
static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn ticks() -> u64 {
    // SAFETY: every x86-64 processor has it.
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[inline(always)]
pub(crate) fn on() -> bool {
    match STATE.load(Relaxed) {
        0 => start(),
        state => state == 2,
    }
}

#[cold]
fn start() -> bool {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let file = std::env::var_os("LARP_SLOW_ZONES").and_then(|path| std::fs::File::create(path).ok());
        let Some(mut file) = file else {
            STATE.store(1, Relaxed);
            return;
        };
        let least = std::env::var("LARP_SLOW_ZONES_US").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(3000);
        let (began, from) = (Instant::now(), ticks());
        std::thread::sleep(Duration::from_millis(20));
        let per_ms = (u128::from(ticks() - from) * 1_000_000 / began.elapsed().as_nanos().max(1)) as u64;
        PER_MS.store(per_ms.max(1), Relaxed);
        LEAST.store(per_ms.saturating_mul(least) / 1000, Relaxed);
        let writer = std::thread::Builder::new().name("larp-slow-zones".into()).spawn(move || {
            loop {
                std::thread::sleep(Duration::from_millis(250));
                let lines = std::mem::take(&mut *LINES.lock().unwrap_or_else(|e| e.into_inner()));
                if !lines.is_empty() {
                    let _ = file.write_all(lines.concat().as_bytes());
                }
            }
        });
        STATE.store(if writer.is_ok() { 2 } else { 1 }, Relaxed);
    });
    STATE.load(Relaxed) == 2
}

/// A zone's name and when it began; its drop is its end.
pub(crate) struct Timed {
    name: &'static str,
    from: u64,
}

impl Timed {
    #[inline(always)]
    pub(crate) fn new(name: &'static str) -> Self {
        Self { name, from: ticks() }
    }
}

impl Drop for Timed {
    #[inline(always)]
    fn drop(&mut self) {
        let took = ticks().saturating_sub(self.from);
        if took >= LEAST.load(Relaxed) {
            note(self.name, took);
        }
    }
}

/// Whether this thread's own variables exist: they do not yet while the
/// system starts the thread, whose memory calls may be zones too.
fn thread_is_up() -> bool {
    let variables: usize;
    // SAFETY: a field of the block every thread of Windows has.
    unsafe { core::arch::asm!("mov {}, gs:[0x58]", out(reg) variables, options(nostack, readonly, preserves_flags)) };
    variables != 0
}

#[cold]
#[inline(never)]
fn note(name: &str, took: u64) {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
    }
    thread_local! {
        static NOTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    // The memory a line needs may itself be a slow zone.
    if !thread_is_up() || NOTING.replace(true) {
        return;
    }
    let ended = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros());
    let us = took.saturating_mul(1000) / PER_MS.load(Relaxed);
    let thread = std::thread::current();
    // SAFETY: a plain query of this thread.
    let id = unsafe { GetCurrentThreadId() };
    let line = format!("{ended}\t{us}\t{id}\t{}\t{name}\n", thread.name().unwrap_or(""));
    LINES.lock().unwrap_or_else(|e| e.into_inner()).push(line);
    NOTING.set(false);
}
