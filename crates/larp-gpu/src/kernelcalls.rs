//! Diagnostics, for a build that times zones (`larp-tracy`'s features) and
//! `LARP_KERNEL_ZONES=1`: the graphics calls into Windows' kernel and the
//! changes to this process's address space, each a zone, whoever makes them.
//! The driver and D3D12 make their own where no marker of ours is around,
//! and one that lasts holds every thread that waits for the driver's lock.
//!
//! Each of these functions of `win32u.dll` and `ntdll.dll` is a stub of a few
//! instructions. The first are replaced by a jump to a function of this file,
//! which goes on at the stub's own `syscall`. A stub that looks different
//! (another tool was there first) is left alone.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread, GetCurrentThreadId};

/// `mov r10, rcx; mov eax, <number>; test byte ptr [7FFE0308h], 1`, which the
/// jump takes the place of, then `jne +3; syscall; ret; int 2Eh; ret`.
const HEAD: usize = 16;
const STUB: usize = 24;
/// `jmp qword ptr [rip]` and the address it reads.
const JUMP: usize = 14;

fn known(stub: &[u8; STUB]) -> bool {
    const TEST: [u8; 8] = [0xf6, 0x04, 0x25, 0x08, 0x03, 0xfe, 0x7f, 0x01];
    const CALL: [u8; 8] = [0x75, 0x03, 0x0f, 0x05, 0xc3, 0xcd, 0x2e, 0xc3];
    stub[..4] == [0x4c, 0x8b, 0xd1, 0xb8] && stub[8..HEAD] == TEST && stub[HEAD..] == CALL
}

fn jump(to: usize) -> [u8; JUMP] {
    let mut code = [0; JUMP];
    code[..2].copy_from_slice(&[0xff, 0x25]);
    code[6..].copy_from_slice(&to.to_le_bytes());
    code
}

/// What stands in for the stub at `at`: its first instructions, then the rest
/// of it where it is.
fn original(stub: &[u8; STUB], at: usize) -> [u8; HEAD + JUMP] {
    let mut code = [0; HEAD + JUMP];
    code[..HEAD].copy_from_slice(&stub[..HEAD]);
    code[HEAD..].copy_from_slice(&jump(at + HEAD));
    code
}

/// A call that took long: whether its thread worked in it or stood.
struct Ran {
    name: &'static str,
    from: Instant,
    cycles: u64,
}

/// The processor's cycles in a millisecond, 0 until [`install`].
static PER_MS: AtomicU64 = AtomicU64::new(0);

fn cycles() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryThreadCycleTime(thread: windows_sys::Win32::Foundation::HANDLE, cycles: *mut u64) -> i32;
    }
    let mut cycles = 0;
    // SAFETY: a plain query of this thread.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
    cycles
}

impl Ran {
    fn new(name: &'static str) -> Self {
        Self { name, from: Instant::now(), cycles: cycles() }
    }

    fn end(self) {
        let took = self.from.elapsed().as_secs_f64() * 1e3;
        let per_ms = PER_MS.load(Ordering::Relaxed);
        if took >= 5.0 && per_ms != 0 {
            let ran = (cycles() - self.cycles) as f64 / per_ms as f64;
            tracing::info!("kernel call|{}|{took:.1}|{ran:.2}", self.name);
            long(self.name, took);
        }
        if self.name.ends_with("CreateAllocation") {
            asked(took);
        }
        if self.name.contains(": Present") {
            presented(self.name, self.from);
        }
    }
}

/// A graphics call of 5 ms and more: who made it, and when it ended by the
/// clock of the slow zones' file, whose lines name who waited with it.
struct Long {
    ended_us: u128,
    thread: u32,
    name: &'static str,
    ms: f64,
    path: Vec<usize>,
}

/// Those since the last [`line`], as many as it writes at once.
static LONG: Mutex<Vec<Long>> = Mutex::new(Vec::new());
const MOST_LONG: usize = 256;

#[cold]
#[inline(never)]
fn long(name: &'static str, ms: f64) {
    let ended_us = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros());
    let mut frames = [0; FRAMES];
    let n = stack(&mut frames);
    // SAFETY: a plain query of this thread.
    let thread = unsafe { GetCurrentThreadId() };
    let mut all = LONG.lock().unwrap_or_else(|e| e.into_inner());
    if all.len() < MOST_LONG {
        all.push(Long { ended_us, thread, name, ms, path: frames[..n].to_vec() });
    }
}

/// `kernel call path|<ended, us since 1970>|<thread>|<call>|<ms>|<the calls that
/// led there, the innermost first>`, on a thread of its own as in [`line`].
fn long_lines() {
    let all = std::mem::take(&mut *LONG.lock().unwrap_or_else(|e| e.into_inner()));
    if all.is_empty() {
        return;
    }
    let write = move || {
        for one in all {
            let path: Vec<String> = one.path.iter().map(|&at| place(at)).collect();
            tracing::info!("kernel call path|{}|{}|{}|{:.1}|{}", one.ended_us, one.thread, one.name, one.ms, path.join(" "));
        }
    };
    let _ = std::thread::Builder::new().name("larp-kernel-lines".into()).spawn(write);
}

/// When the last presents went to the kernel, generated frames' too, by call.
static PRESENTS: Mutex<Vec<(&'static str, Instant)>> = Mutex::new(Vec::new());

fn presented(name: &'static str, at: Instant) {
    let mut all = PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
    if all.len() < 4096 {
        all.push((name, at));
    }
}

/// How evenly those presents came: their number, the middle and the outer
/// steps from one to the next, and how much a step differs from the one before.
fn presents_line() {
    let mut all = std::mem::take(&mut *PRESENTS.lock().unwrap_or_else(|e| e.into_inner()));
    all.sort_by_key(|p| p.1);
    let mut names: Vec<_> = all.iter().map(|p| p.0).collect();
    names.sort_unstable();
    names.dedup();
    for name in names {
        let at: Vec<Instant> = all.iter().filter(|p| p.0 == name).map(|p| p.1).collect();
        let steps: Vec<f64> = at.windows(2).map(|w| (w[1] - w[0]).as_secs_f64() * 1e3).collect();
        let mut changes: Vec<f64> = steps.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        let mut sorted = steps.clone();
        sorted.sort_by(f64::total_cmp);
        changes.sort_by(f64::total_cmp);
        let of = |v: &[f64], q: f64| v.get((v.len() as f64 * q) as usize).copied().unwrap_or(0.0);
        tracing::info!(
            "kernel presents|{name}|{}|{:.2}|{:.2}|{:.2}|{:.2}|{:.2}| (steps 5 %, 50 %, 95 % ms; change to the next 50 %, 95 %)",
            at.len(),
            of(&sorted, 0.05),
            of(&sorted, 0.5),
            of(&sorted, 0.95),
            of(&changes, 0.5),
            of(&changes, 0.95),
        );
    }
}

/// Who asked the kernel for the card's memory since the last [`line`]: by the
/// calls that led there, how often, for how long in all and at the longest.
struct Asked {
    times: u32,
    ms: f64,
    longest: f64,
    path: Vec<usize>,
}

static ASKED: Mutex<Option<HashMap<u64, Asked>>> = Mutex::new(None);

const FRAMES: usize = 40;

/// The calls that led to the caller's caller, the innermost first, and how
/// many there are.
#[inline(always)]
fn stack(frames: &mut [usize; FRAMES]) -> usize {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn RtlCaptureStackBackTrace(skip: u32, most: u32, frames: *mut usize, hash: *mut u32) -> u16;
    }
    // SAFETY: room for as many frames as asked for.
    unsafe { RtlCaptureStackBackTrace(2, FRAMES as u32, frames.as_mut_ptr(), std::ptr::null_mut()) as usize }
}

fn asked(took: f64) {
    let mut frames = [0; FRAMES];
    let n = stack(&mut frames);
    let key = frames[..n].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &f| (h ^ f as u64).wrapping_mul(0x100_0000_01b3));
    let mut all = ASKED.lock().unwrap_or_else(|e| e.into_inner());
    let one = all.get_or_insert_with(HashMap::new).entry(key).or_insert_with(|| Asked {
        times: 0,
        ms: 0.0,
        longest: 0.0,
        path: frames[..n].to_vec(),
    });
    one.times += 1;
    one.ms += took;
    one.longest = one.longest.max(took);
}

/// How much of the PC's memory the card shares was taken and given back since
/// the last [`line`], in bytes, looked at ten times a second: the kernel stands
/// for some 16 ms at each 256 MiB given back (2026-12-21), whoever waits.
static SHARED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn watch_shared() {
    let mut last = None;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(100));
        let Some([_, [_, now, ..]]) = crate::host::host().and_then(|h| h.video_memory_groups()) else { continue };
        if let Some(last) = last.replace(now) {
            SHARED[usize::from(now < last)].fetch_add(now.abs_diff(last), Ordering::Relaxed);
        }
        SHARED[2].store(now, Ordering::Relaxed);
    }
}

/// The log's lines of [`Asked`], the most often first. Addresses in the
/// program are given from its base, others with their module's name. Written
/// by a thread of their own: a load has hundreds.
pub(crate) fn line() {
    if PER_MS.load(Ordering::Relaxed) == 0 {
        return;
    }
    static WATCH: std::sync::Once = std::sync::Once::new();
    WATCH.call_once(|| drop(std::thread::Builder::new().name("larp-shared-memory".into()).spawn(watch_shared)));
    let [taken, back] = [0, 1].map(|i| SHARED[i].swap(0, Ordering::Relaxed) >> 20);
    let [lists, most, allocators] = crate::allocators::held();
    tracing::info!(
        "kernel memory|{}|{taken}|{back}|{lists}|{most}|{allocators}| (MB of the PC's memory the card shares: in use, taken, \
         given back; lists holding command memory: now, at the most; allocators alive)",
        SHARED[2].load(Ordering::Relaxed) >> 20
    );
    tracing::info!(
        "kernel heaps|{}| (heaps alive / MB free in them: card, upload, read-back, shared, ray tracing's, geometry's, mapped, objects)",
        crate::heaps::alive()
    );
    presents_line();
    long_lines();
    let Some(all) = ASKED.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    let write = || {
        let mut all: Vec<Asked> = all.into_values().collect();
        all.sort_by_key(|a| std::cmp::Reverse(a.times));
        let times: u32 = all.iter().map(|a| a.times).sum();
        tracing::info!("kernel memory calls since the last line: {times} by {} paths", all.len());
        for a in &all {
            let path: Vec<String> = a.path.iter().map(|&at| place(at)).collect();
            tracing::info!("kernel memory path|{}|{:.1}|{:.1}|{}", a.times, a.ms, a.longest, path.join(" "));
        }
    };
    let _ = std::thread::Builder::new().name("larp-kernel-lines".into()).spawn(write);
}

fn place(at: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    let mut name = [0u16; 260];
    let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    // SAFETY: only looks the address up; room for the name as long as said.
    let n = unsafe {
        if GetModuleHandleExW(flags, at as *const u16, &mut module) == 0 {
            return format!("?{at:x}");
        }
        GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) as usize
    };
    let path = String::from_utf16_lossy(&name[..n]);
    let file = path.rsplit('\\').next().unwrap_or("");
    format!("{}+{:x}", file.trim_end_matches(".dll").trim_end_matches(".exe"), at - module as usize)
}

/// Ten arguments, the most any of them takes (`NtMapViewOfSection`).
type Hook = unsafe extern "system" fn(usize, usize, usize, usize, usize, usize, usize, usize, usize, usize) -> usize;

struct Call {
    /// Of `win32u.dll`, or of `ntdll.dll`.
    graphics: bool,
    /// Ends in a zero.
    name: &'static str,
    hook: Hook,
    original: &'static AtomicUsize,
}

macro_rules! calls {
    ($($graphics:literal $name:literal $zone:literal;)*) => {
        [$({
            static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
            // Ten arguments, whatever the call takes: more than its own are
            // words of its caller's frame, passed on unread.
            #[allow(clippy::too_many_arguments)]
            unsafe extern "system" fn hook(
                a: usize, b: usize, c: usize, d: usize, e: usize, f: usize, g: usize, h: usize, i: usize, j: usize,
            ) -> usize {
                let _zone = larp_tracy::zone!($zone);
                let ran = $graphics.then(|| Ran::new($zone));
                // SAFETY: `install` put the stand-in's address there before
                // the jump here; the arguments are the caller's.
                let result =
                    unsafe { std::mem::transmute::<usize, Hook>(ORIGINAL.load(Ordering::Acquire))(a, b, c, d, e, f, g, h, i, j) };
                if let Some(ran) = ran {
                    ran.end();
                }
                result
            }
            Call { graphics: $graphics, name: concat!($name, "\0"), hook, original: &ORIGINAL }
        }),*]
    };
}

/// Puts the jumps in place, once, where `LARP_KERNEL_ZONES=1`; before the
/// device is made, so that no thread is in one of the stubs.
pub(crate) fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !larp_tracy::ZONES || std::env::var_os("LARP_KERNEL_ZONES").is_none_or(|v| v != "1") {
        return;
    }
    ONCE.call_once(|| {
        let (from, began) = (Instant::now(), cycles());
        while from.elapsed().as_millis() < 20 {
            std::hint::spin_loop();
        }
        PER_MS.store((cycles() - began) / 20, Ordering::Relaxed);
        let calls = calls! {
            true "NtGdiDdDDICreateAllocation" "kernel: CreateAllocation";
            true "NtGdiDdDDIDestroyAllocation" "kernel: DestroyAllocation";
            true "NtGdiDdDDIDestroyAllocation2" "kernel: DestroyAllocation2";
            true "NtGdiDdDDIMakeResident" "kernel: MakeResident";
            true "NtGdiDdDDIEvict" "kernel: Evict";
            true "NtGdiDdDDIMapGpuVirtualAddress" "kernel: MapGpuVirtualAddress";
            true "NtGdiDdDDIReserveGpuVirtualAddress" "kernel: ReserveGpuVirtualAddress";
            true "NtGdiDdDDIFreeGpuVirtualAddress" "kernel: FreeGpuVirtualAddress";
            true "NtGdiDdDDIUpdateGpuVirtualAddress" "kernel: UpdateGpuVirtualAddress";
            true "NtGdiDdDDILock" "kernel: Lock";
            true "NtGdiDdDDILock2" "kernel: Lock2";
            true "NtGdiDdDDIUnlock" "kernel: Unlock";
            true "NtGdiDdDDIUnlock2" "kernel: Unlock2";
            true "NtGdiDdDDISubmitCommand" "kernel: SubmitCommand";
            true "NtGdiDdDDISubmitCommandToHwQueue" "kernel: SubmitCommandToHwQueue";
            true "NtGdiDdDDISubmitSignalSyncObjectsToHwQueue" "kernel: SubmitSignalSyncObjectsToHwQueue";
            true "NtGdiDdDDISubmitWaitForSyncObjectsToHwQueue" "kernel: SubmitWaitForSyncObjectsToHwQueue";
            true "NtGdiDdDDISignalSynchronizationObject" "kernel: SignalSynchronizationObject";
            true "NtGdiDdDDISignalSynchronizationObjectFromCpu" "kernel: SignalSynchronizationObjectFromCpu";
            true "NtGdiDdDDISignalSynchronizationObjectFromGpu" "kernel: SignalSynchronizationObjectFromGpu";
            true "NtGdiDdDDISignalSynchronizationObjectFromGpu2" "kernel: SignalSynchronizationObjectFromGpu2";
            true "NtGdiDdDDIWaitForSynchronizationObject" "kernel: WaitForSynchronizationObject";
            true "NtGdiDdDDIWaitForSynchronizationObjectFromCpu" "kernel: WaitForSynchronizationObjectFromCpu";
            true "NtGdiDdDDIWaitForSynchronizationObjectFromGpu" "kernel: WaitForSynchronizationObjectFromGpu";
            true "NtGdiDdDDICreateSynchronizationObject" "kernel: CreateSynchronizationObject";
            true "NtGdiDdDDIDestroySynchronizationObject" "kernel: DestroySynchronizationObject";
            true "NtGdiDdDDIEscape" "kernel: Escape";
            true "NtGdiDdDDIOfferAllocations" "kernel: OfferAllocations";
            true "NtGdiDdDDIReclaimAllocations" "kernel: ReclaimAllocations";
            true "NtGdiDdDDIReclaimAllocations2" "kernel: ReclaimAllocations2";
            true "NtGdiDdDDISetAllocationPriority" "kernel: SetAllocationPriority";
            true "NtGdiDdDDIUpdateAllocationProperty" "kernel: UpdateAllocationProperty";
            true "NtGdiDdDDIQueryAllocationResidency" "kernel: QueryAllocationResidency";
            true "NtGdiDdDDIQueryVideoMemoryInfo" "kernel: QueryVideoMemoryInfo";
            true "NtGdiDdDDIChangeVideoMemoryReservation" "kernel: ChangeVideoMemoryReservation";
            true "NtGdiDdDDITrimProcessCommitment" "kernel: TrimProcessCommitment";
            true "NtGdiDdDDIFlushHeapTransitions" "kernel: FlushHeapTransitions";
            true "NtGdiDdDDIInvalidateCache" "kernel: InvalidateCache";
            true "NtGdiDdDDIQueryAdapterInfo" "kernel: QueryAdapterInfo";
            true "NtGdiDdDDIQueryStatistics" "kernel: QueryStatistics";
            true "NtGdiDdDDIGetDeviceState" "kernel: GetDeviceState";
            true "NtGdiDdDDIQueryClockCalibration" "kernel: QueryClockCalibration";
            true "NtGdiDdDDISetQueuedLimit" "kernel: SetQueuedLimit";
            true "NtGdiDdDDIWaitForIdle" "kernel: WaitForIdle";
            true "NtGdiDdDDIPresent" "kernel: Present";
            true "NtGdiDdDDIPresentMultiPlaneOverlay" "kernel: PresentMultiPlaneOverlay";
            true "NtGdiDdDDIPresentMultiPlaneOverlay2" "kernel: PresentMultiPlaneOverlay2";
            true "NtGdiDdDDIPresentMultiPlaneOverlay3" "kernel: PresentMultiPlaneOverlay3";
            true "NtGdiDdDDIPresentRedirected" "kernel: PresentRedirected";
            true "NtDxgkSubmitPresentToHwQueue" "kernel: PresentToHwQueue";
            true "NtDxgkSubmitPresentBltToHwQueue" "kernel: PresentBltToHwQueue";
            true "NtFlipObjectAddContent" "kernel: PresentAsFlipObject";
            true "NtDxgkNotifyWorkSubmission" "kernel: NotifyWorkSubmission";
            true "NtDxgkPinResources" "kernel: PinResources";
            true "NtGdiDdDDICreateContextVirtual" "kernel: CreateContextVirtual";
            true "NtGdiDdDDICreateHwQueue" "kernel: CreateHwQueue";
            true "NtGdiDdDDIOpenResourceFromNtHandle" "kernel: OpenResourceFromNtHandle";
            true "NtGdiDdDDIShareObjects" "kernel: ShareObjects";
            false "NtAllocateVirtualMemory" "kernel: memory allocated";
            false "NtAllocateVirtualMemoryEx" "kernel: memory allocated";
            false "NtFreeVirtualMemory" "kernel: memory freed";
            false "NtProtectVirtualMemory" "kernel: memory protected";
            false "NtMapViewOfSection" "kernel: a view mapped";
            false "NtUnmapViewOfSection" "kernel: a view unmapped";
        };
        let (mut placed, mut other) = (0, 0);
        // SAFETY: a page of our own, written before it is made executable;
        // stubs whose every byte is the one expected, whose protection is put
        // back; the stand-in is in place before the jump that needs it.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 1 << 14, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            let modules = [windows_sys::w!("ntdll.dll"), windows_sys::w!("win32u.dll")].map(|name| GetModuleHandleW(name));
            if page.is_null() || modules.iter().any(|m| m.is_null()) {
                tracing::warn!("LARP_KERNEL_ZONES: no room or no module");
                return;
            }
            let mut found = Vec::new();
            for (i, call) in calls.iter().enumerate() {
                let Some(at) = GetProcAddress(modules[usize::from(call.graphics)], call.name.as_ptr()) else {
                    other += 1;
                    continue;
                };
                let stub = (at as *const [u8; STUB]).read_unaligned();
                if !known(&stub) {
                    other += 1;
                    continue;
                }
                let code = original(&stub, at as usize);
                let stand_in = page.cast::<u8>().add(i * 32);
                stand_in.copy_from_nonoverlapping(code.as_ptr(), code.len());
                call.original.store(stand_in as usize, Ordering::Release);
                found.push((at as *mut u8, call.hook as usize));
            }
            let mut old = 0;
            if VirtualProtect(page, 1 << 14, PAGE_EXECUTE_READ, &mut old) == 0 {
                tracing::warn!("LARP_KERNEL_ZONES: the stand-ins cannot be run");
                return;
            }
            FlushInstructionCache(GetCurrentProcess(), page, 1 << 14);
            for (at, hook) in found {
                if VirtualProtect(at.cast(), STUB, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                    other += 1;
                    continue;
                }
                at.copy_from_nonoverlapping(jump(hook).as_ptr(), JUMP);
                VirtualProtect(at.cast(), STUB, old, &mut old);
                FlushInstructionCache(GetCurrentProcess(), at.cast(), STUB);
                placed += 1;
            }
        }
        tracing::info!(placed, other, "LARP_KERNEL_ZONES: calls into the kernel are timed");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: [u8; STUB] = [
        0x4c, 0x8b, 0xd1, 0xb8, 0xc7, 0x11, 0, 0, 0xf6, 0x04, 0x25, 0x08, 0x03, 0xfe, 0x7f, 0x01, 0x75, 0x03, 0x0f, 0x05,
        0xc3, 0xcd, 0x2e, 0xc3,
    ];

    #[test]
    fn only_a_stub_with_every_byte_in_place_is_taken() {
        assert!(known(&SAMPLE));
        // Another number is another call; another byte is another tool's jump.
        let mut stub = SAMPLE;
        stub[4] = 0x18;
        assert!(known(&stub));
        stub[0] = 0xe9;
        assert!(!known(&stub));
        let mut stub = SAMPLE;
        stub[STUB - 1] = 0x90;
        assert!(!known(&stub));
    }

    #[test]
    fn the_stand_in_goes_on_at_the_stubs_own_system_call() {
        let code = original(&SAMPLE, 0x7ff8_1234_5000);
        assert_eq!(code[..HEAD], SAMPLE[..HEAD]);
        assert_eq!(code[HEAD..HEAD + 6], [0xff, 0x25, 0, 0, 0, 0]);
        assert_eq!(code[HEAD + 6..], (0x7ff8_1234_5000usize + HEAD).to_le_bytes());
        assert!(HEAD + JUMP <= 32 && JUMP <= HEAD);
    }

    #[test]
    fn a_long_call_is_kept_with_its_end_its_thread_and_its_path() {
        let from = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_micros();
        long("kernel: a test", 7.5);
        let all = LONG.lock().unwrap();
        let one = all.iter().find(|l| l.name == "kernel: a test").unwrap();
        // SAFETY: a plain query of this thread.
        assert_eq!((one.thread, one.ms), (unsafe { GetCurrentThreadId() }, 7.5));
        assert!(one.ended_us >= from && !one.path.is_empty());
    }

    /// The stubs of the Windows this runs on.
    #[test]
    fn this_windows_has_stubs_of_that_shape() {
        // SAFETY: a module every process has; its code is read.
        let stub = unsafe {
            let ntdll = GetModuleHandleW(windows_sys::w!("ntdll.dll"));
            let at = GetProcAddress(ntdll, c"NtFreeVirtualMemory".as_ptr().cast());
            at.map(|at| (at as *const [u8; STUB]).read_unaligned())
        };
        // Wine's are its own, and so may be a security tool's.
        if let Some(stub) = stub.filter(|s| s[..4] == [0x4c, 0x8b, 0xd1, 0xb8]) {
            assert!(known(&stub));
        }
    }
}
