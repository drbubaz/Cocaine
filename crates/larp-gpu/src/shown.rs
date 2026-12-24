//! When each picture really goes to the screen, the generated ones included.
//!
//! The title's presents do not say. DLSS-G presents the pictures it makes, and the title's own, from a thread of its
//! own behind Streamline's swap chain: the frame time graph can be flat while pictures come in pairs, and a player then
//! sees a stutter nothing shows. `LARP_SHOWN_TIMES=1` notes every present made on the system's swap chain and says
//! every few seconds how evenly they came; with a file's name instead it also writes each one there. Off unless asked
//! for: it replaces two entries of DXGI's method table.

use std::ffi::c_void;
use std::io::Write;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};

use windows::Win32::Graphics::Dxgi::{
    DXGI_FRAME_STATISTICS, DXGI_PRESENT, DXGI_PRESENT_PARAMETERS, IDXGISwapChain1_Vtbl, IDXGISwapChain3,
};
use windows::core::{HRESULT, Interface};
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

type Present = unsafe extern "system" fn(*mut c_void, u32, DXGI_PRESENT) -> HRESULT;
type Present1 = unsafe extern "system" fn(*mut c_void, u32, DXGI_PRESENT, *const DXGI_PRESENT_PARAMETERS) -> HRESULT;

/// The swap chain watched (its address; 0: none) and what DXGI's table had.
static CHAIN: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL: OnceLock<(Present, Present1)> = OnceLock::new();
/// The title's own presents since the last line.
static TITLES: AtomicU32 = AtomicU32::new(0);

/// One present on the system's swap chain, in the performance counter's ticks.
#[derive(Clone, Copy)]
struct Shown {
    from: i64,
    to: i64,
    sync: u32,
    /// The newest picture known to be on the screen, and since when.
    on_screen: (u32, i64),
}

static SHOWN: Mutex<Vec<Shown>> = Mutex::new(Vec::new());

fn asked() -> Option<&'static str> {
    static ASKED: OnceLock<Option<String>> = OnceLock::new();
    ASKED
        .get_or_init(|| std::env::var("LARP_SHOWN_TIMES").ok().filter(|v| !matches!(v.trim(), "" | "0")))
        .as_deref()
}

fn now() -> i64 {
    let mut ticks = 0;
    // SAFETY: a writable local.
    unsafe { QueryPerformanceCounter(&mut ticks) };
    ticks
}

fn per_ms() -> f64 {
    static HZ: OnceLock<i64> = OnceLock::new();
    *HZ.get_or_init(|| {
        let mut hz = 0;
        // SAFETY: a writable local.
        unsafe { QueryPerformanceFrequency(&mut hz) };
        hz.max(1)
    }) as f64
        / 1e3
}

fn note(chain: *mut c_void, from: i64, sync: u32, flags: DXGI_PRESENT) {
    const TEST: u32 = 1; // DXGI_PRESENT_TEST shows nothing.
    if chain as usize != CHAIN.load(Relaxed) || flags.0 & TEST != 0 {
        return;
    }
    let to = now();
    let mut stats = DXGI_FRAME_STATISTICS::default();
    // SAFETY: the live swap chain a present was just made on; it is borrowed, not released.
    let known = unsafe {
        IDXGISwapChain3::from_raw_borrowed(&chain).is_some_and(|c| c.GetFrameStatistics(&mut stats).is_ok())
    };
    let on_screen = if known { (stats.PresentCount, stats.SyncQPCTime) } else { (0, 0) };
    let mut shown = SHOWN.lock().unwrap_or_else(PoisonError::into_inner);
    // Nothing takes them away while no line is written (loading): the newest are enough.
    if shown.len() >= 1 << 14 {
        shown.clear();
    }
    shown.push(Shown { from, to, sync, on_screen });
}

unsafe extern "system" fn present(chain: *mut c_void, sync: u32, flags: DXGI_PRESENT) -> HRESULT {
    let from = now();
    // SAFETY: set before the entry was replaced; the caller's own arguments.
    let result = unsafe { (ORIGINAL.get().unwrap_unchecked().0)(chain, sync, flags) };
    note(chain, from, sync, flags);
    result
}

unsafe extern "system" fn present1(
    chain: *mut c_void,
    sync: u32,
    flags: DXGI_PRESENT,
    parameters: *const DXGI_PRESENT_PARAMETERS,
) -> HRESULT {
    let from = now();
    // SAFETY: as in `present`.
    let result = unsafe { (ORIGINAL.get().unwrap_unchecked().1)(chain, sync, flags, parameters) };
    note(chain, from, sync, flags);
    result
}

/// Watches the swap chain just made: the system's one behind Streamline's.
pub(crate) fn watch(chain: &IDXGISwapChain3) {
    if asked().is_none() {
        return;
    }
    let native = crate::streamline::native(chain.as_raw());
    let native = native.unwrap_or_else(|| chain.as_raw());
    // SAFETY: an interface pointer points at its method table's address; every DXGI swap chain has the first
    // extension's methods. The two entries are replaced by functions of their own types.
    unsafe {
        let table = *(native as *const *mut IDXGISwapChain1_Vtbl);
        let (old, old1) = ((*table).base__.Present, (*table).Present1);
        if old as usize != present as *const () as usize {
            if ORIGINAL.get().is_some_and(|o| o.0 as usize != old as usize) {
                tracing::warn!("LARP_SHOWN_TIMES: a swap chain with another method table, its presents are not noted");
                return;
            }
            let _ = ORIGINAL.set((old, old1));
            let mut was = 0;
            let size = size_of::<IDXGISwapChain1_Vtbl>();
            if VirtualProtect(table.cast(), size, PAGE_READWRITE, &mut was) == 0 {
                tracing::warn!("LARP_SHOWN_TIMES: DXGI's method table cannot be written, presents are not noted");
                return;
            }
            (*table).base__.Present = present;
            (*table).Present1 = present1;
            VirtualProtect(table.cast(), size, was, &mut was);
        }
    }
    CHAIN.store(native as usize, Relaxed);
    tracing::info!(behind_streamline = native != chain.as_raw(), "LARP_SHOWN_TIMES: noting every picture given to the screen");
}

/// The title made a present of its own.
#[inline]
pub(crate) fn title_presented() {
    if CHAIN.load(Relaxed) != 0 {
        TITLES.fetch_add(1, Relaxed);
    }
}

/// How evenly pictures came, from the times between them in milliseconds: the middle one, the fifth and ninety-fifth
/// hundredth, the longest, how many took over half again the middle one's, and how many under half of it.
fn evenness(gaps: &mut [f64]) -> Option<(f64, f64, f64, f64, usize, usize)> {
    if gaps.len() < 8 {
        return None;
    }
    gaps.sort_by(f64::total_cmp);
    let at = |share: f64| gaps[((gaps.len() - 1) as f64 * share).round() as usize];
    let middle = at(0.5);
    let late = gaps.iter().filter(|&&g| g > middle * 1.5).count();
    let soon = gaps.iter().filter(|&&g| g < middle * 0.5).count();
    Some((middle, at(0.05), at(0.95), at(1.0), late, soon))
}

/// The line of the report, and the file's.
pub(crate) fn line() {
    let Some(asked) = asked() else { return };
    let titles = TITLES.swap(0, Relaxed);
    let shown = std::mem::take(&mut *SHOWN.lock().unwrap_or_else(PoisonError::into_inner));
    let (Some(first), Some(last)) = (shown.first(), shown.last()) else { return };
    let ms = per_ms();
    let seconds = (last.from - first.from) as f64 / ms / 1e3;
    let mut gaps: Vec<f64> = shown.windows(2).map(|w| (w[1].from - w[0].from) as f64 / ms).collect();
    let stood = shown.iter().map(|s| (s.to - s.from) as f64 / ms).sum::<f64>() / shown.len() as f64;
    // Those whose time on the screen Windows told, each once.
    let mut on_screen: Vec<(u32, i64)> = shown.iter().map(|s| s.on_screen).filter(|s| s.1 != 0).collect();
    on_screen.dedup_by_key(|s| s.0);
    let mut flips: Vec<f64> = on_screen
        .windows(2)
        .filter(|w| w[1].0.wrapping_sub(w[0].0) == 1 && w[1].1 > w[0].1)
        .map(|w| (w[1].1 - w[0].1) as f64 / ms)
        .collect();
    if let Some((middle, soon5, late95, longest, late, soon)) = evenness(&mut gaps) {
        let flips = evenness(&mut flips).map_or_else(String::new, |(m, s5, l95, _, late, soon)| {
            format!("; on the screen {m:.1} ms apart, {s5:.1} to {l95:.1} for nine of ten, {late} late and {soon} soon")
        });
        tracing::info!(
            "pictures given to the screen since the last line: {}, {:.1} a second, {titles} of them the game's; {middle:.1} ms \
             apart, {soon5:.1} to {late95:.1} for nine of ten, the longest {longest:.1}; {late} came late (half again as \
             long) and {soon} soon (under half); a present took {stood:.2} ms, vsync {}{flips}",
            shown.len(),
            (shown.len() - 1) as f64 / seconds.max(1e-3),
            last.sync,
        );
    }
    if asked.trim() != "1" {
        static OUT: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
        let out = OUT.get_or_init(|| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(asked)
                .inspect_err(|e| tracing::warn!(error = %e, "LARP_SHOWN_TIMES: the file could not be opened"))
                .ok()
                .map(Mutex::new)
        });
        if let Some(out) = out {
            // from, took, vsync, the newest picture on the screen and since when; microseconds of one clock.
            let us = |ticks: i64| (ticks as f64 / ms * 1e3) as i64;
            let text: String = shown
                .iter()
                .map(|s| format!("{} {} {} {} {}\n", us(s.from), us(s.to - s.from), s.sync, s.on_screen.0, us(s.on_screen.1)))
                .collect();
            let _ = out.lock().unwrap_or_else(PoisonError::into_inner).write_all(text.as_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_in_pairs_are_not_even() {
        let mut even = vec![10.0; 40];
        assert_eq!(evenness(&mut even), Some((10.0, 10.0, 10.0, 10.0, 0, 0)));
        // Two pictures at once, then a long wait: the average is the same.
        let mut pairs: Vec<f64> = (0..41).map(|i| if i % 2 == 0 { 17.0 } else { 3.0 }).collect();
        let (middle, soon, late, longest, _, short) = evenness(&mut pairs).unwrap();
        assert_eq!((middle, soon, late, longest, short), (17.0, 3.0, 17.0, 17.0, 20));
        assert_eq!(evenness(&mut [1.0; 7]), None);
    }
}
