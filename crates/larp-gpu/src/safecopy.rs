// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
//! Reads of title memory in place, without a call into the system (x86_64
//! builds), where we know the pages are readable before touching them.
//!
//! A refresh reads title memory through the kernel
//! (`crate::host::copy_mapped`, `ReadProcessMemory` of our own process) so
//! that a page that is not there (the runtime remapping it, a streamed
//! texture's missing mips) makes the read fail instead of faulting. That is
//! a system call per range: 19,592 a frame in the refresh phase of one run,
//! 75.9 ms with their bytes, and under Wine each one also takes the lock
//! over the process's memory map.
//!
//! Bounded loads and stores are safe for known present view blocks
//! (`crate::watch::read_only_why`) while the runtime cannot remap them
//! (`crate::watch::title_memory_reading_now`). Unknown windows, including
//! ones that may reach a thread stack's guard page, stay with the kernel.
//!
//! Other sources that can be read in place:
//! - a range that lies whole in one of the title's heaps committed at their
//!   reservation, the write-combined heap and the coherent heaps
//!   (`crate::regions::in_committed_heap`), with nothing asked at all: the
//!   title makes each with one call that reserves and commits it readable
//!   and writable, the runtime answers the call with plain committed memory
//!   and maps no view into it (`larp_hle`, `XMemVirtualAlloc`), the
//!   title has no call that changes a protection, and it frees them only as
//!   it ends. Buffer objects' and taken buffers' bytes are read from them
//!   at every close of a lock;
//! - private read-write pages of the permanent graphics heap, verified
//!   separately from its placeholders and views ([`private_heap_span`]);
//! - a range that views the runtime mapped show whole
//!   (`crate::titleviews::shown`), asked while the mapping holds still, for
//!   every reader ([`read`] says why such a view is readable).
//!
//! A vectored handler stays as a backstop: an access violation or in-page
//! error inside a copy range sends the thread to its
//! failure return, and the kernel then reads the range. The reads above
//! expect none; one reader relies on it ([`copy_known`] of memory that
//! may be gone). Guard pages and stack overflows are not taken.

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".section .text,\"xr\"",
    ".p2align 4",
    ".globl larp_read_in_place",
    ".def larp_read_in_place; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place",
    "larp_read_in_place:",
    ".seh_endprologue",
    ".globl larp_read_in_place_at",
    "larp_read_in_place_at:",
    // Only volatile Windows x64 registers. No AVX state on this path.
    "cmp r8, 64",
    "jb 8f",
    "2:",
    "movdqu xmm0, [rdx]",
    "movdqu xmm1, [rdx + 16]",
    "movdqu xmm2, [rdx + 32]",
    "movdqu xmm3, [rdx + 48]",
    "movdqu [rcx], xmm0",
    "movdqu [rcx + 16], xmm1",
    "movdqu [rcx + 32], xmm2",
    "movdqu [rcx + 48], xmm3",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "jz 7f",
    "cmp r8, 64",
    "jae 2b",
    "8:",
    "cmp r8, 32",
    "jb 3f",
    // Head and overlapping tail stay inside the remaining 32..63 bytes.
    "lea r9, [rdx + r8 - 32]",
    "lea r10, [rcx + r8 - 32]",
    "movdqu xmm0, [rdx]",
    "movdqu xmm1, [rdx + 16]",
    "movdqu [rcx], xmm0",
    "movdqu [rcx + 16], xmm1",
    "movdqu xmm0, [r9]",
    "movdqu xmm1, [r9 + 16]",
    "movdqu [r10], xmm0",
    "movdqu [r10 + 16], xmm1",
    "jmp 7f",
    "3:",
    "cmp r8, 16",
    "jb 4f",
    "movdqu xmm0, [rdx]",
    "movdqu xmm1, [rdx + r8 - 16]",
    "movdqu [rcx], xmm0",
    "movdqu [rcx + r8 - 16], xmm1",
    "jmp 7f",
    "4:",
    "cmp r8, 8",
    "jb 5f",
    "mov rax, [rdx]",
    "mov r9, [rdx + r8 - 8]",
    "mov [rcx], rax",
    "mov [rcx + r8 - 8], r9",
    "jmp 7f",
    "5:",
    "cmp r8, 4",
    "jb 6f",
    "mov eax, [rdx]",
    "mov r9d, [rdx + r8 - 4]",
    "mov [rcx], eax",
    "mov [rcx + r8 - 4], r9d",
    "jmp 7f",
    "6:",
    "test r8, r8",
    "jz 7f",
    // First, middle and last are all in range even for a single byte.
    "mov r9, r8",
    "shr r9, 1",
    "mov al, [rdx]",
    "mov r10b, [rdx + r9]",
    "mov r11b, [rdx + r8 - 1]",
    "mov [rcx], al",
    "mov [rcx + r9], r10b",
    "mov [rcx + r8 - 1], r11b",
    "7:",
    ".globl larp_read_in_place_end",
    "larp_read_in_place_end:",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_fault",
    "larp_read_in_place_fault:",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
    ".p2align 4",
    ".globl larp_read_in_place_avx2",
    ".def larp_read_in_place_avx2; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_avx2",
    "larp_read_in_place_avx2:",
    ".seh_endprologue",
    ".globl larp_read_in_place_avx2_at",
    "larp_read_in_place_avx2_at:",
    // Keep the Windows x64 arguments in volatile registers, including on
    // the fault exit. Two cache-line pairs per iteration, in store order.
    "cmp r8, 256",
    "jb 3f",
    "2:",
    "cmp r8, 512",
    "jb 8f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 384]",
    "8:",
    "vmovdqu ymm0, [rdx]",
    "vmovdqu ymm1, [rdx + 32]",
    "vmovdqu ymm2, [rdx + 64]",
    "vmovdqu ymm3, [rdx + 96]",
    "vmovdqu [rcx], ymm0",
    "vmovdqu [rcx + 32], ymm1",
    "vmovdqu [rcx + 64], ymm2",
    "vmovdqu [rcx + 96], ymm3",
    "vmovdqu ymm0, [rdx + 128]",
    "vmovdqu ymm1, [rdx + 160]",
    "vmovdqu ymm2, [rdx + 192]",
    "vmovdqu ymm3, [rdx + 224]",
    "vmovdqu [rcx + 128], ymm0",
    "vmovdqu [rcx + 160], ymm1",
    "vmovdqu [rcx + 192], ymm2",
    "vmovdqu [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "cmp r8, 256",
    "jae 2b",
    "test r8, r8",
    "jz 6f",
    "3:",
    "test r8b, 128",
    "jz 4f",
    "vmovdqu ymm0, [rdx]",
    "vmovdqu ymm1, [rdx + 32]",
    "vmovdqu ymm2, [rdx + 64]",
    "vmovdqu ymm3, [rdx + 96]",
    "vmovdqu [rcx], ymm0",
    "vmovdqu [rcx + 32], ymm1",
    "vmovdqu [rcx + 64], ymm2",
    "vmovdqu [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "4:",
    "test r8b, 64",
    "jz 5f",
    "vmovdqu ymm0, [rdx]",
    "vmovdqu ymm1, [rdx + 32]",
    "vmovdqu [rcx], ymm0",
    "vmovdqu [rcx + 32], ymm1",
    "add rdx, 64",
    "add rcx, 64",
    "5:",
    "test r8b, 32",
    "jz 7f",
    "vmovdqu ymm0, [rdx]",
    "vmovdqu [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "7:",
    // Entry is at least 64 bytes, so even a one-byte remainder has a
    // complete final vector inside the original range.
    "and r8, 31",
    "jz 6f",
    "vmovdqu ymm0, [rdx + r8 - 32]",
    "vmovdqu [rcx + r8 - 32], ymm0",
    "6:",
    "vzeroupper",
    ".globl larp_read_in_place_avx2_end",
    "larp_read_in_place_avx2_end:",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_avx2_fault",
    "larp_read_in_place_avx2_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
    // Copies below 64 bytes with two overlapping loads and stores of the
    // widest size that fits (byte, dword, qword, VEX xmm, ymm), no loop.
    // Adapted from larp-more-better v0.7.0, GPL-3.0-or-later.
    ".p2align 4",
    ".globl larp_read_in_place_small",
    ".def larp_read_in_place_small; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_small",
    "larp_read_in_place_small:",
    ".seh_endprologue",
    "test r8, r8",
    "jz 8f",
    ".globl larp_read_in_place_small_at",
    "larp_read_in_place_small_at:",
    "cmp r8, 16",
    "jae 4f",
    "cmp r8, 8",
    "jae 3f",
    "cmp r8, 4",
    "jae 2f",
    "mov r10, r8",
    "shr r10, 1",
    "movzx eax, byte ptr [rdx]",
    "movzx r9d, byte ptr [rdx + r10]",
    "movzx r11d, byte ptr [rdx + r8 - 1]",
    "mov byte ptr [rcx], al",
    "mov byte ptr [rcx + r10], r9b",
    "mov byte ptr [rcx + r8 - 1], r11b",
    "jmp 8f",
    "2:",
    "mov eax, dword ptr [rdx]",
    "mov r9d, dword ptr [rdx + r8 - 4]",
    "mov dword ptr [rcx], eax",
    "mov dword ptr [rcx + r8 - 4], r9d",
    "jmp 8f",
    "3:",
    "mov rax, qword ptr [rdx]",
    "mov r9, qword ptr [rdx + r8 - 8]",
    "mov qword ptr [rcx], rax",
    "mov qword ptr [rcx + r8 - 8], r9",
    "jmp 8f",
    "4:",
    "cmp r8, 32",
    "ja 5f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmm1, xmmword ptr [rdx + r8 - 16]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "vmovdqu xmmword ptr [rcx + r8 - 16], xmm1",
    "jmp 8f",
    "5:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + r8 - 32]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + r8 - 32], ymm1",
    ".globl larp_read_in_place_small_end",
    "larp_read_in_place_small_end:",
    "vzeroupper",
    "8:",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_small_fault",
    "larp_read_in_place_small_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
    // Compares r8 bytes at rdx (title memory) with those at rcx (ours): 0 if
    // they are the same, 2 if not, 1 if a page faulted. At least 32 bytes, so
    // the last vector, which ends where the range ends, starts inside it.
    ".p2align 4",
    ".globl larp_same_in_place_avx2",
    ".def larp_same_in_place_avx2; .scl 2; .type 32; .endef",
    ".seh_proc larp_same_in_place_avx2",
    "larp_same_in_place_avx2:",
    ".seh_endprologue",
    ".globl larp_same_in_place_avx2_at",
    "larp_same_in_place_avx2_at:",
    "cmp r8, 128",
    "jb 3f",
    "2:",
    "vmovdqu ymm0, [rdx]",
    "vmovdqu ymm1, [rdx + 32]",
    "vmovdqu ymm2, [rdx + 64]",
    "vmovdqu ymm3, [rdx + 96]",
    "vpxor ymm0, ymm0, [rcx]",
    "vpxor ymm1, ymm1, [rcx + 32]",
    "vpxor ymm2, ymm2, [rcx + 64]",
    "vpxor ymm3, ymm3, [rcx + 96]",
    "vpor ymm0, ymm0, ymm1",
    "vpor ymm2, ymm2, ymm3",
    "vpor ymm0, ymm0, ymm2",
    "vptest ymm0, ymm0",
    "jnz 5f",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "cmp r8, 128",
    "jae 2b",
    "3:",
    "cmp r8, 32",
    "jb 4f",
    "vmovdqu ymm0, [rdx]",
    "vpxor ymm0, ymm0, [rcx]",
    "vptest ymm0, ymm0",
    "jnz 5f",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "jmp 3b",
    "4:",
    "test r8, r8",
    "jz 6f",
    "vmovdqu ymm0, [rdx + r8 - 32]",
    "vpxor ymm0, ymm0, [rcx + r8 - 32]",
    "vptest ymm0, ymm0",
    "jnz 5f",
    ".globl larp_same_in_place_avx2_end",
    "larp_same_in_place_avx2_end:",
    "6:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    "5:",
    "vzeroupper",
    "mov eax, 2",
    "ret",
    ".globl larp_same_in_place_avx2_fault",
    "larp_same_in_place_avx2_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    /// Copies `len` bytes from `src` to `dst`; 0 if done, 1 if a page
    /// faulted (part of `dst` may be written).
    fn larp_read_in_place(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn larp_read_in_place_avx2(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// The copy instruction range `[at, end)`, and where a fault in it goes on.
    static larp_read_in_place_at: u8;
    static larp_read_in_place_end: u8;
    static larp_read_in_place_fault: u8;
    static larp_read_in_place_avx2_at: u8;
    static larp_read_in_place_avx2_end: u8;
    static larp_read_in_place_avx2_fault: u8;
    fn larp_read_in_place_small(dst: *mut u8, src: *const u8, len: usize) -> u32;
    static larp_read_in_place_small_at: u8;
    static larp_read_in_place_small_end: u8;
    static larp_read_in_place_small_fault: u8;
    /// Whether `len` (at least 32) bytes at `ours` and `src` are the same: 0
    /// if so, 2 if not, 1 if a page faulted.
    fn larp_same_in_place_avx2(ours: *const u8, src: *const u8, len: usize) -> u32;
    static larp_same_in_place_avx2_at: u8;
    static larp_same_in_place_avx2_end: u8;
    static larp_same_in_place_avx2_fault: u8;
}

#[cfg(target_arch = "x86_64")]
const SMALL_COPY_BELOW: usize = 64;

#[cfg(target_arch = "x86_64")]
fn sse2_cutoff(value: Option<&str>) -> usize {
    // The AVX2 tail backs up into a previous vector. Keep at least 64
    // bytes on entry, even if the override asks for a smaller threshold.
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(SMALL_COPY_BELOW)
}

#[cfg(target_arch = "x86_64")]
fn parse_vex128(value: Option<&str>) -> bool {
    value.is_some_and(|v| ["1", "on", "true", "yes"].iter().any(|on| v.trim().eq_ignore_ascii_case(on)))
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn read_in_place(dst: *mut u8, src: *const u8, len: usize) -> u32 {
    // Coordinator: register LARP_SAFECOPY_SSE2_CUTOFF and LARP_SAFECOPY_VEX128 in pipeline/manifest.rs RUNTIME_ONLY.
    static AVX2: std::sync::OnceLock<Option<(usize, bool)>> = std::sync::OnceLock::new();
    let policy = AVX2.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2").then(|| {
            let cutoff = sse2_cutoff(std::env::var("LARP_SAFECOPY_SSE2_CUTOFF").ok().as_deref());
            let small = parse_vex128(std::env::var("LARP_SAFECOPY_VEX128").ok().as_deref());
            tracing::info!(cutoff, small, "in-place AVX2 copy threshold and small-copy opt-in");
            (cutoff, small)
        })
    });
    // SAFETY: the caller provides writable space and installs the VEH.
    // Both VEX paths require host AVX2 support and the lengths checked here.
    unsafe {
        if let Some((cutoff, small)) = *policy {
            if len >= cutoff {
                return larp_read_in_place_avx2(dst, src, len);
            }
            if small && len < SMALL_COPY_BELOW {
                return larp_read_in_place_small(dst, src, len);
            }
        }
        larp_read_in_place(dst, src, len)
    }
}

#[cfg(target_arch = "x86_64")]
fn install() -> bool {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_IN_PAGE_ERROR, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched and the
        // faulting thread's context.
        unsafe {
            let r = &*(*info).ExceptionRecord;
            let code = r.ExceptionCode;
            if code != EXCEPTION_ACCESS_VIOLATION as NTSTATUS && code != EXCEPTION_IN_PAGE_ERROR as NTSTATUS {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let context = &mut *(*info).ContextRecord;
            let rip = context.Rip as usize;
            let at = std::ptr::addr_of!(larp_read_in_place_at) as usize;
            let end = std::ptr::addr_of!(larp_read_in_place_end) as usize;
            let avx2_at = std::ptr::addr_of!(larp_read_in_place_avx2_at) as usize;
            let avx2_end = std::ptr::addr_of!(larp_read_in_place_avx2_end) as usize;
            if rip >= at && rip < end {
                context.Rip = std::ptr::addr_of!(larp_read_in_place_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            if rip >= avx2_at && rip < avx2_end {
                context.Rip = std::ptr::addr_of!(larp_read_in_place_avx2_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let small_at = std::ptr::addr_of!(larp_read_in_place_small_at) as usize;
            let small_end = std::ptr::addr_of!(larp_read_in_place_small_end) as usize;
            if rip >= small_at && rip < small_end {
                context.Rip = std::ptr::addr_of!(larp_read_in_place_small_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let same_at = std::ptr::addr_of!(larp_same_in_place_avx2_at) as usize;
            let same_end = std::ptr::addr_of!(larp_same_in_place_avx2_end) as usize;
            if rip >= same_at && rip < same_end {
                context.Rip = std::ptr::addr_of!(larp_same_in_place_avx2_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static INSTALLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // SAFETY: the handler reads the exception and moves only a thread that
    // faulted inside a copy range to that routine's failure return.
    *INSTALLED.get_or_init(|| unsafe { !AddVectoredExceptionHandler(1, Some(on_fault)).is_null() })
}

/// Since the last frame-rate line, reads of title memory that went through
/// the kernel, by why, as (reads, bytes): 0 into title memory (a title
/// buffer copy), 1 unused, 2 the runtime was changing the
/// range's mapping, 3 the guards' lock was held, 4 view memory the guards
/// know but do not hold read-only now, 5 memory the guards do not keep.
pub(crate) static NOT_IN_PLACE: [[std::sync::atomic::AtomicU64; 2]; 6] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 6];

/// Counts a read the kernel does, `why` as in [`NOT_IN_PLACE`].
pub(crate) fn not_in_place(why: usize, len: usize) {
    NOT_IN_PLACE[why][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    NOT_IN_PLACE[why][1].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
}

/// How a copy or fill step's first read of title memory went
/// ([`step`]); the index of a row of [`STEPS`].
pub(crate) mod how {
    /// In place: views the runtime mapped show every byte ([`super::read`]).
    pub(crate) const VIEWS: u8 = 0;
    /// In place by the guards' rule (blocks read-only by our hand).
    pub(crate) const GUARDS: u8 = 1;
    /// Done on the card (`host::copy_late`, `host::fill_late`): no
    /// read on the CPU.
    #[cfg(feature = "diagnostics")]
    pub(crate) const CARD: u8 = 2;
    /// Through the kernel: the destination is title memory (a title buffer
    /// copy on the CPU), which is only written through it.
    pub(crate) const TITLE_DST: u8 = 3;
    /// Through the kernel: views do not show every byte and the guards'
    /// rule says no.
    pub(crate) const NOT_SHOWN: u8 = 4;
    /// Through the kernel: the runtime was changing the range's mapping.
    pub(crate) const CHANGING: u8 = 5;
    /// Through the kernel: the copy in place faulted (expected never).
    pub(crate) const FAULTED: u8 = 6;
    /// In place: the source lies whole in a heap of the title's committed
    /// at its reservation, for the run ([`super::read`]).
    pub(crate) const HEAPS: u8 = 7;
    /// No read of title memory (nothing to copy, or a diagnostics copy
    /// mode).
    #[cfg(feature = "diagnostics")]
    pub(crate) const NONE: u8 = 8;
    /// In place in a verified private part of the graphics heap.
    pub(crate) const PRIVATE: u8 = 9;
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 10;
}

/// Outside a step.
#[cfg(feature = "diagnostics")]
const NOT_STEP: u8 = u8::MAX;

#[cfg(feature = "diagnostics")]
thread_local! {
    /// In a copy or fill step: [`how::NONE`] until its first read says how
    /// it went; [`NOT_STEP`] outside one.
    static STEP: std::cell::Cell<u8> = const { std::cell::Cell::new(NOT_STEP) };
}

/// Tracks a step's first read only for diagnostics. As in larpcity/larp#1260,
/// keep the same zero-sized guard at call sites without touching TLS otherwise.
pub(crate) struct Step(());

impl Step {
    /// How the step's first read went ([`how`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn how(&self) -> u8 {
        STEP.with(|s| s.get())
    }
}

impl Drop for Step {
    #[inline]
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        STEP.with(|s| s.set(NOT_STEP));
    }
}

/// Reads of title memory on this thread are a copy or fill step's until
/// what it returns is dropped.
#[inline]
pub(crate) fn step() -> Step {
    #[cfg(feature = "diagnostics")]
    STEP.with(|s| s.set(how::NONE));
    Step(())
}

/// Notes how a read went, if it is a step's first.
#[inline]
pub(crate) fn step_read(how: u8) {
    #[cfg(feature = "diagnostics")]
    STEP.with(|s| {
        if s.get() == how::NONE {
            s.set(how);
        }
    });
    #[cfg(not(feature = "diagnostics"))]
    let _ = how;
}

/// Diagnostics: copy and fill steps since the last line, by producer
/// (`crate::host::StepFrom`) and [`how`] their first read went, as
/// (steps, bytes).
#[cfg(feature = "diagnostics")]
static STEPS: [[[std::sync::atomic::AtomicU64; 2]; how::N]; crate::host::StepFrom::N] =
    [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; how::N] }; crate::host::StepFrom::N];

/// Diagnostics: counts a step of `from` of `len` bytes that went `how`.
#[cfg(feature = "diagnostics")]
pub(crate) fn count_step(from: crate::host::StepFrom, how: u8, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let row = &STEPS[from as usize][usize::from(how).min(how::N - 1)];
    row[0].fetch_add(1, Relaxed);
    row[1].fetch_add(len as u64, Relaxed);
}

/// Diagnostics: the steps' lines, one per producer that made steps, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn steps_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    for from in crate::host::StepFrom::ALL {
        let r: Vec<[f64; 2]> = STEPS[from as usize]
            .iter()
            .map(|r| [r[0].swap(0, Relaxed) as f64 / frames, r[1].swap(0, Relaxed) as f64 / 1e6 / frames])
            .collect();
        let (steps, mb) = r.iter().fold((0.0, 0.0), |(n, b), r| (n + r[0], b + r[1]));
        if steps == 0.0 {
            continue;
        }
        let kernel: f64 = [how::TITLE_DST, how::NOT_SHOWN, how::CHANGING, how::FAULTED]
            .iter()
            .map(|&h| r[usize::from(h)][0])
            .sum();
        let f = |h: u8| {
            let r = r[usize::from(h)];
            format!("{:.0} ({:.2} MB)", r[0], r[1])
        };
        tracing::debug!(
            "  copy and fill steps per frame, {}: {steps:.0} steps, {mb:.2} MB; in place by the runtime's views {}, \
             by the guards' rule {}, in a heap committed at its reservation {}, private graphics heap {}; on the card {}; through the kernel {kernel:.0}: the destination title memory {}, \
             views not showing every byte {}, the runtime changing the mapping {}, the copy in place faulted {}; \
             no read {}",
            from.name(),
            f(how::VIEWS),
            f(how::GUARDS),
            f(how::HEAPS),
            f(how::PRIVATE),
            f(how::CARD),
            f(how::TITLE_DST),
            f(how::NOT_SHOWN),
            f(how::CHANGING),
            f(how::FAULTED),
            f(how::NONE),
        );
    }
}

/// Software-prefetches the leading cache lines of `[src, src + len)` into
/// L1d (`_MM_HINT_T0`) so batch copy loops overlap load latency across
/// items. `PREFETCHT0` is a hint that never faults, nor takes a guard page.
#[inline(always)]
pub(crate) fn prefetch_range(src: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // SAFETY: `prefetcht0` is a read hint that never faults on any
        // address; `wrapping_add` has no in-bounds precondition.
        unsafe {
            _mm_prefetch(src.cast::<i8>(), _MM_HINT_T0);
            if len <= 64 {
                _mm_prefetch(src.wrapping_add(len - 1).cast::<i8>(), _MM_HINT_T0);
            } else if len <= 128 {
                _mm_prefetch(src.wrapping_add(64).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(src.wrapping_add(len - 1).cast::<i8>(), _MM_HINT_T0);
            } else {
                _mm_prefetch(src.wrapping_add(64).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(src.wrapping_add(128).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(src.wrapping_add((len - 1).min(192)).cast::<i8>(), _MM_HINT_T0);
                // Hardware stream prefetchers stop at 4 KiB pages: start the
                // next page's walk when the range straddles one.
                let page_off = (src as usize) & 4095;
                if len > 4096 - page_off {
                    _mm_prefetch(src.wrapping_add(4096 - page_off).cast::<i8>(), _MM_HINT_T0);
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = src;
    }
}

/// Copies `len` bytes of title memory at `src` to `dst` without checking
/// the mapping first. For a source the caller knows
/// committed (the fed heap's memory, `crate::heapfeed`, shown whole by the
/// runtime's views when its card buffer was made, and reserved for the
/// run), or for one that may be gone, where a failed read is the answer
/// (a piece's system copy in the streaming allocator's arena, read by the
/// rectangle expansion at submission: `crate::draw`). False if a page
/// faulted (the vectored handler's backstop; part of `dst` may be
/// written): the caller then reads through the kernel or gives up. `dst`
/// is mapped writable memory of ours of `len` bytes.
pub(crate) fn copy_known(src: *const u8, dst: *mut u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !install() || (src as usize).checked_add(len).is_none() {
            return false;
        }
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; a fault reading the source goes to the failure return.
        unsafe { read_in_place(dst, src, len) == 0 }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        false
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    static PRIVATE_QUERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A successful GetWriteWatch alone proves neither commitment nor the
/// absence of PAGE_GUARD. Query protection on a cold miss, then reuse only
/// the exact private RW run. Never infer protection before the query
/// address, across a hole, or for a neighbouring allocation.
#[cfg(target_arch = "x86_64")]
fn private_heap_span(at: usize) -> Option<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    let mut info = MEMORY_BASIC_INFORMATION::default();
    let size = size_of_val(&info);
    #[cfg(test)]
    PRIVATE_QUERIES.set(PRIVATE_QUERIES.get() + 1);
    let n = crate::vmcalls::timed(
        // SAFETY: the query only inspects the address and fills a local structure.
        || unsafe { VirtualQuery(at as *const _, &mut info, size) },
        |_| crate::vmcalls::Vm::Query,
    );
    if n != size || info.State != MEM_COMMIT || info.Type != MEM_PRIVATE || info.Protect != PAGE_READWRITE {
        return None;
    }
    let base = info.BaseAddress as usize;
    Some((base, base.checked_add(info.RegionSize)?))
}

// Only for the run-long reservations described by `regions::graphics_heap`.
// XMem uses private MEM_WRITE_WATCH memory for non-placeholder heaps.
// These private allocations cannot be replaced by physical-page views,
// and the title has no protection-changing call. Never cache a mapped
// view or an arbitrary window, even one that is readable right now.
#[cfg(target_arch = "x86_64")]
thread_local! {
    static RUNS: std::cell::Cell<[(usize, usize); 4]> = const { std::cell::Cell::new([(0, 0); 4]) };
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn cached_limit(at: usize) -> Option<usize> {
    RUNS.with(|cache| cache.get().into_iter().find(|&(base, limit)| base <= at && at < limit).map(|r| r.1))
}

// VirtualQuery stops at allocation boundaries. Walk adjacent private runs
// under the same mapping hold, without ever reading a partially proven span.
#[cfg(target_arch = "x86_64")]
fn private_graphics_heap(mut at: usize, end: usize) -> bool {
    while at < end {
        if let Some(limit) = cached_limit(at) {
            at = limit;
            continue;
        }
        let Some((base, limit)) = private_heap_span(at) else { return false };
        if at < base || limit <= at {
            return false;
        }
        RUNS.with(|cache| {
            let mut runs = cache.get();
            runs.rotate_right(1);
            runs[0] = (base, limit);
            cache.set(runs);
        });
        at = limit;
    }
    true
}

/// Copies `len` bytes of title memory at `src` to `dst` in place; false if
/// it did not (the source is not known readable, the runtime is changing
/// the range's mapping, or reads in place are off): the caller then reads
/// through the kernel. `dst` is mapped writable memory of ours of `len`
/// bytes.
///
/// A source that views the runtime mapped show whole is read in place,
/// whoever reads it. The guards' rule
/// ([`crate::watch::read_only_why`]) knows readable only what they made
/// read-only themselves; memory nothing guards would go to the kernel. A
/// view the runtime mapped and told of (`crate::titleviews::title_memory_view`) is
/// committed (`xmem` commits a reserved section's pages before it tells;
/// under Wine the section is committed whole) and read-write, or read-only
/// by the guards' hand; it stays so until the runtime changes the mapping,
/// which it does only under [`crate::watch::title_memory_remapping`] and
/// after taking the view out of the table
/// ([`crate::watch::title_memory_remapped`]). The read holds
/// [`crate::watch::title_memory_reading_now`] across the question and the
/// copy, so a view found there stays mapped until the bytes are read.
///
/// What it assumes, as the guards do: the title changes view memory's
/// mapping and protection only through the runtime. If not, the copy
/// faults, the vectored handler sends it to the failure return, and the
/// kernel reads the range (counted as "the copy faulted").
pub(crate) fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    read_with_heap(src, dst, len, crate::regions::in_graphics_heap)
}

/// What [`read`] holds for its source, over the block of title memory around
/// it, for several reads one after the other. One at a time on a thread, and
/// not across anything that maps title memory.
pub(crate) struct Hold {
    at: usize,
    end: usize,
    _held: crate::watch::Reading,
}

impl Hold {
    /// Room for the constants of draws that follow one another, and no more:
    /// a change of mapping inside waits until the hold ends.
    const BLOCK: usize = 1 << 20;

    /// `None` while the runtime changes a mapping in the block.
    pub(crate) fn around(src: usize, len: usize) -> Option<Self> {
        let at = src & !(Self::BLOCK - 1);
        let end = src.checked_add(len)?.max(at.checked_add(Self::BLOCK)?);
        let held = crate::watch::title_memory_reading_now(at, end - at)?;
        Some(Self { at, end, _held: held })
    }

    pub(crate) fn covers(&self, src: usize, len: usize) -> bool {
        src >= self.at && src.checked_add(len).is_some_and(|end| end <= self.end)
    }

    /// [`read`], of a source this covers.
    pub(crate) fn read(&self, src: *const u8, dst: *mut u8, len: usize) -> bool {
        debug_assert!(self.covers(src as usize, len));
        read_held(src, dst, len, Some(self), crate::regions::in_graphics_heap)
    }
}

#[inline]
fn read_with_heap(src: *const u8, dst: *mut u8, len: usize, in_heap: impl FnOnce(usize, usize) -> bool) -> bool {
    read_held(src, dst, len, None, in_heap)
}

/// Under `hold`, or without one under a hold of its own.
#[inline]
fn read_held(src: *const u8, dst: *mut u8, len: usize, hold: Option<&Hold>, in_heap: impl FnOnce(usize, usize) -> bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !install() || (src as usize).checked_add(len).is_none() {
            step_read(how::FAULTED);
            return false;
        }
        // A heap the title committed at its reservation: no view of the
        // runtime's, so nothing there is remapped or guarded and neither is
        // asked.
        if crate::regions::in_committed_heap(src as usize, len) {
            // SAFETY: `dst` is the caller's mapped writable memory of `len`
            // bytes; the source is committed readable memory of the
            // title's for the run (a fault goes to the failure return).
            let done = crate::vmcalls::timed(
                || unsafe { read_in_place(dst, src, len) } == 0,
                |_| crate::vmcalls::Vm::ReadInPlace,
            );
            step_read(if done { how::HEAPS } else { how::FAULTED });
            return done;
        }
        // While the runtime cannot change what the range shows; if it is
        // changing it now, the kernel reads it (and waits for it there).
        let _held = match hold {
            Some(_) => None,
            None => match crate::watch::title_memory_reading_now(src as usize, len) {
                held @ Some(_) => held,
                None => {
                    not_in_place(2, len);
                    step_read(how::CHANGING);
                    return false;
                }
            },
        };
        // A source that views the runtime mapped show whole, asked while
        // the mapping holds still: a step's or any other reader's.
        let at = src as usize;
        let end = at + len;
        // A cached private run cannot contain a mapped view. Recheck the
        // registration even on hits, and keep the mapping hold across the copy.
        let cached = at < end && cached_limit(at).is_some_and(|limit| end <= limit);
        let taken = if !cached && crate::titleviews::shown(at, len) {
            how::VIEWS
        } else if at < end && in_heap(at, end) && (cached || private_graphics_heap(at, end)) {
            how::PRIVATE
        } else if cached && crate::titleviews::shown(at, len) {
            how::VIEWS
        } else {
            // Known readable (0 = read-only by us, 4 = committed non-absent title view
            // memory open for writing; guaranteed never a thread stack guard page).
            let why = crate::watch::read_only_why(src as usize, len);
            if why != 0 && why != 4 {
                not_in_place(2 + usize::from(why), len);
                step_read(how::NOT_SHOWN);
                return false;
            }
            how::GUARDS
        };
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; the source's pages are committed title views or heap pages (never a stack
        // guard page), stay mapped while `_held` (or `hold`) is held, and any unexpected page
        // fault is caught by the VEH backstop.
        let done = crate::vmcalls::timed(
            || unsafe { read_in_place(dst, src, len) } == 0,
            |_| crate::vmcalls::Vm::ReadInPlace,
        );
        step_read(if done { taken } else { how::FAULTED });
        done
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len, hold, in_heap);
        false
    }
}

/// Whether title memory at `src` holds just the bytes of `ours`, compared
/// where they lie. False also where that cannot be said here: outside the
/// heaps the title committed for the run
/// ([`crate::regions::in_committed_heap`]), without AVX2, or if a page
/// faulted. The caller then reads the bytes ([`read`]).
pub(crate) fn same(src: *const u8, ours: &[u8]) -> bool {
    let same = crate::regions::in_committed_heap(src as usize, ours.len()) && same_known(src, ours) == Some(true);
    #[cfg(feature = "diagnostics")]
    if same {
        crate::regions::read_any(src as usize, ours.len());
    }
    same
}

/// [`same`] for a source the caller knows committed; `None` where it cannot
/// be said.
fn same_known(src: *const u8, ours: &[u8]) -> Option<bool> {
    #[cfg(target_arch = "x86_64")]
    {
        if ours.len() < 32 || !std::arch::is_x86_feature_detected!("avx2") || !install() {
            return None;
        }
        // SAFETY: AVX2 and the length are checked above. `ours` is mapped; a
        // fault reading the source goes to the failure return.
        match unsafe { larp_same_in_place_avx2(ours.as_ptr(), src, ours.len()) } {
            0 => Some(true),
            2 => Some(false),
            _ => None,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, ours);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn known_copy_handles_unaligned_sources_and_tails_without_overwriting() {
        let src: [u8; 260] = std::array::from_fn(|i| i as u8);
        for len in [0, 1, 7, 8, 31, 32, 63, 64, 65, 127, 128, 129, 257] {
            let mut dst = [0xcc; 260];
            let _step = step();
            assert!(copy_known(src[1..].as_ptr(), dst[2..].as_mut_ptr(), len));
            assert_eq!(&dst[2..2 + len], &src[1..1 + len]);
            assert_eq!(&dst[..2], &[0xcc; 2]);
            assert!(dst[2 + len..].iter().all(|&x| x == 0xcc));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn mapped_read_respects_remapping_and_retirement() {
        // Use an aligned block of real memory so registration follows the
        // same path as a distinct, non-aliased xmem view.
        const BLOCK: usize = 64 << 10;
        let bytes = vec![0x5au8; 2 * BLOCK];
        let start = bytes.as_ptr().align_offset(BLOCK);
        let src = bytes[start..].as_ptr();
        let at = src as usize;
        let mut dst = [0; 128];
        crate::titleviews::title_memory_view(at, BLOCK, at, 0);
        let guard = step();
        assert!(read(src, dst.as_mut_ptr(), dst.len()));
        assert_eq!(dst, [0x5a; 128]);
        #[cfg(feature = "diagnostics")]
        assert_eq!(guard.how(), how::VIEWS);
        drop(guard);

        dst.fill(0);
        let changing = crate::watch::title_memory_remapping(at, BLOCK);
        assert!(!read(src, dst.as_mut_ptr(), dst.len()));
        crate::titleviews::views_gone(at, BLOCK);
        drop(changing);
        assert!(!read(src, dst.as_mut_ptr(), dst.len()));
        assert_eq!(dst, [0; 128]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_hold_serves_several_reads_and_keeps_changes_out_until_it_ends() {
        const VIEW: usize = 64 << 10;
        let bytes: Vec<u8> = (0..2 * VIEW).map(|i| (i % 251) as u8).collect();
        let start = bytes.as_ptr().align_offset(VIEW);
        let at = bytes[start..].as_ptr() as usize;
        // Another test's change can lie in the same block for a moment.
        let around = |src, len| loop {
            if let Some(hold) = Hold::around(src, len) {
                break hold;
            }
            std::thread::yield_now();
        };
        crate::titleviews::title_memory_view(at, VIEW, at, 0);
        let changing = crate::watch::title_memory_remapping(at, VIEW);
        assert!(Hold::around(at + 100, 64).is_none());
        drop(changing);

        let hold = around(at + 100, 64);
        assert!(hold.covers(at, VIEW));
        assert!(!hold.covers(hold.at - 1, 8) && !hold.covers(hold.end - 7, 8) && !hold.covers(at, usize::MAX));
        let mut dst = [0; 300];
        for (from, len) in [(100, 64), (164, 300), (7, 1), (VIEW - 300, 300)] {
            assert!(hold.read((at + from) as *const u8, dst.as_mut_ptr(), len));
            assert_eq!(dst[..len], bytes[start + from..start + from + len]);
        }
        let changed = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                let changing = crate::watch::title_memory_remapping(at, VIEW);
                changed.store(true, std::sync::atomic::Ordering::SeqCst);
                drop(changing);
            });
            std::thread::sleep(std::time::Duration::from_millis(30));
            assert!(!changed.load(std::sync::atomic::Ordering::SeqCst), "the change waits for the hold");
            drop(hold);
        });
        assert!(changed.load(std::sync::atomic::Ordering::SeqCst));

        // Each read asks for itself whether its source is shown.
        let hold = around(at, 64);
        crate::titleviews::views_gone(at, VIEW);
        assert!(!hold.read(at as *const u8, dst.as_mut_ptr(), 64));
        drop(hold);

        assert!(around(at, 3 * Hold::BLOCK).covers(at, 3 * Hold::BLOCK));
        assert!(Hold::around(usize::MAX - 8, 64).is_none());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn faulting_sources_return_failure_and_the_next_copy_succeeds() {
        let mut dst = [0xcc; 512];
        for len in [1, 8, 32, 63, 64, 128, 256, 512] {
            // The null page is inaccessible. Exercise both the scalar and,
            // where available, AVX2 fault returns with a valid destination.
            assert!(!copy_known(std::ptr::null(), dst.as_mut_ptr(), len));
            assert_eq!(dst, [0xcc; 512]);
        }
        assert!(copy_known([42; 512].as_ptr(), dst.as_mut_ptr(), dst.len()));
        assert_eq!(dst, [42; 512]);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn diagnostics_record_only_the_first_read_on_this_thread() {
        step_read(how::CHANGING);
        assert_eq!(STEP.get(), NOT_STEP);
        let first = step();
        assert_eq!(first.how(), how::NONE);
        step_read(how::VIEWS);
        step_read(how::FAULTED);
        std::thread::spawn(|| {
            let other = step();
            step_read(how::HEAPS);
            assert_eq!(other.how(), how::HEAPS);
        })
        .join()
        .unwrap();
        assert_eq!(first.how(), how::VIEWS);
        drop(first);
        assert_eq!(STEP.get(), NOT_STEP);
        assert_eq!(step().how(), how::NONE);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod copy_tests {
    use super::*;
    const PAGE: usize = 4096;

    struct Fenced {
        base: *mut u8,
        pages: usize,
    }

    impl Fenced {
        fn new(pages: usize) -> Self {
            Self::with_flags(pages, 0)
        }

        fn with_flags(pages: usize, flags: u32) -> Self {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
            };
            let all = (pages + 1) * PAGE;
            // SAFETY: request a fresh mapping with a final page for the fault tests.
            let base = unsafe { VirtualAlloc(std::ptr::null(), all, MEM_RESERVE | MEM_COMMIT | flags, PAGE_READWRITE) } as *mut u8;
            assert!(!base.is_null());
            let mut old = 0;
            // SAFETY: the final page lies within this allocation.
            assert!(unsafe { VirtualProtect(base.add(pages * PAGE).cast(), PAGE, PAGE_NOACCESS, &mut old) } != 0);
            Self { base, pages }
        }

        fn ending(&self, len: usize) -> *mut u8 {
            self.base.wrapping_add(self.pages * PAGE - len)
        }

        fn open(&mut self) -> &mut [u8] {
            // SAFETY: the mapping is exclusively borrowed and excludes the inaccessible page.
            unsafe { std::slice::from_raw_parts_mut(self.base, self.pages * PAGE) }
        }
    }

    impl Drop for Fenced {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: this object owns the entire allocation.
            unsafe { VirtualFree(self.base.cast(), 0, MEM_RELEASE) };
        }
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i.wrapping_mul(131) >> 3) as u8 ^ 0x5C).collect()
    }

    fn has_avx2() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
    }

    #[test]
    fn adjacent_private_runs_require_complete_coverage() {
        RUNS.set([(100, 120), (120, 140), (140, 160), (161, 180)]);
        assert_eq!(cached_limit(99), None);
        assert_eq!(cached_limit(120), Some(140));
        assert_eq!(cached_limit(160), None);
        let before = PRIVATE_QUERIES.get();
        assert!(private_graphics_heap(105, 160));
        assert_eq!(PRIVATE_QUERIES.get(), before);
        assert!(!private_graphics_heap(105, 170));
        assert_eq!(PRIVATE_QUERIES.get(), before + 1);
        RUNS.set([(0, 0); 4]);
    }

    #[test]
    fn overlapping_heap_reads_reuse_one_protection_query() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let mut heap = Fenced::with_flags(16, MEM_WRITE_WATCH);
        let at = heap.base as usize;
        let registered = |start, end| at <= start && end <= at + 16 * PAGE;
        let source = pattern(16 * PAGE);
        heap.open().copy_from_slice(&source);
        let mut bytes = vec![0; 25_100];
        let before = PRIVATE_QUERIES.get();
        for i in 0..506 {
            let offset = i * 79;
            let src = heap.base.wrapping_add(offset);
            assert!(read_with_heap(src, bytes.as_mut_ptr(), bytes.len(), registered));
            assert_eq!(bytes, &source[offset..offset + bytes.len()]);
        }
        assert_eq!(PRIVATE_QUERIES.get() - before, 1);
    }

    #[test]
    fn private_heap_reads_preserve_write_watch_and_fail_closed_at_boundaries() {
        use windows_sys::Win32::System::Memory::{
            GetWriteWatch, MEM_DECOMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READWRITE, ResetWriteWatch,
            VirtualFree, VirtualProtect, VirtualQuery,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let heap = Fenced::with_flags(4, MEM_WRITE_WATCH);
        let at = heap.base as usize;
        // Model a run-long registration without leaving a test address in REGIONS.
        let registered = |start, end| at <= start && end <= at + 5 * PAGE;
        let guard = heap.base.wrapping_add(3 * PAGE);
        let mut old = 0;
        // SAFETY: the fourth page belongs to this allocation. Nothing touches it.
        assert_ne!(unsafe { VirtualProtect(guard.cast(), PAGE, PAGE_GUARD | PAGE_READWRITE, &mut old) }, 0);
        // A first read of a demand-zero page can itself show up in the
        // kernel's answer. Establish a resident, clean test prefix first.
        // SAFETY: only the first three RW pages, before any other reader.
        unsafe {
            heap.base.write_bytes(0, 3 * PAGE);
            assert_eq!(ResetWriteWatch(heap.base.cast(), 3 * PAGE), 0);
        }
        // SAFETY: both bytes lie in private committed read-write pages.
        unsafe {
            heap.base.add(7).write_volatile(41);
            heap.base.add(2 * PAGE + 7).write_volatile(42);
        }
        let mut bytes = vec![0; 3 * PAGE];
        let dst = bytes.as_mut_ptr();
        assert!(!read(heap.base, dst, 64)); // no registration
        let step = step();
        assert!(read_with_heap(heap.base, dst, 3 * PAGE, registered));
        #[cfg(feature = "diagnostics")]
        assert_eq!(step.how(), how::PRIVATE);
        drop(step);
        assert_eq!((bytes[7], bytes[2 * PAGE + 7]), (41, 42));
        assert!(read_with_heap(heap.base.wrapping_add(7), dst, 257, registered));
        assert!(!read_with_heap(heap.base, dst, 257, |_, _| false));
        assert!(!read_with_heap(guard.wrapping_sub(16), dst, 32, registered));
        assert!(!read_with_heap(guard, dst, 1, registered));
        assert!(!read_with_heap(heap.ending(0), dst, 1, registered));
        assert!(!read_with_heap(usize::MAX as *const u8, dst, 2, registered));
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: metadata query only, including the guard bit.
        assert_ne!(unsafe { VirtualQuery(guard.cast(), &mut info, size_of_val(&info)) }, 0);
        assert_ne!(info.Protect & PAGE_GUARD, 0);
        let mut found = [0usize; 3];
        let mut count = found.len();
        let mut gran = 0;
        // SAFETY: room for every page in the queried prefix.
        assert_eq!(unsafe {
            GetWriteWatch(0, heap.base.cast(), 3 * PAGE, found.as_mut_ptr().cast(), &mut count, &mut gran)
        }, 0);
        found[..count].sort_unstable();
        assert_eq!(&found[..count], &[at, at + 2 * PAGE]);
        let changing = crate::watch::title_memory_remapping(at, PAGE);
        assert!(!read_with_heap(heap.base, dst, 64, registered));
        drop(changing);
        // Deliberately break the lifetime assumption after the cache hits.
        // SAFETY: decommit a single owned page. The reservation remains live.
        assert_ne!(unsafe { VirtualFree(heap.base.wrapping_add(PAGE).cast(), PAGE, MEM_DECOMMIT) }, 0);
        assert!(!read_with_heap(heap.base, dst, PAGE + 1, registered));
        assert!(read_with_heap(heap.base, dst, PAGE, registered));
    }

    #[test]
    fn vex128_small_copy_defaults_off_and_parses_on_spellings() {
        assert!(!parse_vex128(None));
        for value in ["1", " on ", "TRUE", "\tYes\n"] {
            assert!(parse_vex128(Some(value)), "{value:?}");
        }
        for value in ["", "0", "off", "false", "no", "2", "enabled"] {
            assert!(!parse_vex128(Some(value)), "{value:?}");
        }
    }

    #[test]
    fn prefetch_range_never_faults_on_inaccessible_or_unmapped_pages() {
        let fenced = Fenced::new(1);
        for len in [0, 1, 64, 65, 128, 129, 4096, 8192] {
            prefetch_range(fenced.ending(1), len);
            prefetch_range(fenced.ending(0), len);
        }
        prefetch_range(std::ptr::null(), 4096);
    }

    #[test]
    fn avx2_cutoff_preserves_a_complete_vector() {
        assert_eq!(sse2_cutoff(None), 256);
        assert_eq!(sse2_cutoff(Some("invalid")), 256);
        assert_eq!(sse2_cutoff(Some(" 64 ")), 64);
        assert_eq!(sse2_cutoff(Some("0")), 64);
        assert_eq!(sse2_cutoff(Some("513")), 513);
    }

    type CopyFn = unsafe extern "C" fn(*mut u8, *const u8, usize) -> u32;

    fn paths(len: usize) -> impl Iterator<Item = (&'static str, CopyFn)> {
        let vector = if !has_avx2() {
            None
        } else if len < SMALL_COPY_BELOW {
            Some(("VEX small", larp_read_in_place_small as CopyFn))
        } else {
            Some(("AVX2", larp_read_in_place_avx2 as CopyFn))
        };
        std::iter::once(("SSE2", larp_read_in_place as CopyFn)).chain(vector)
    }

    #[test]
    fn all_copy_paths_respect_unaligned_ranges_and_tails() {
        assert!(install());
        let source = pattern(2 * PAGE);
        for len in (0..=700).chain([1023, 1024, 1025, PAGE - 1, PAGE, PAGE + 1, 6000]) {
            for (name, copy) in paths(len) {
                for dst_at in 0..40 {
                    let src_at = (dst_at * 5 + len) % 37;
                    let mut got = vec![0xEEu8; len + 96];
                    let mut want = got.clone();
                    want[dst_at..dst_at + len].copy_from_slice(&source[src_at..src_at + len]);
                    // SAFETY: paths checks the ISA and length. Both buffers hold the complete range.
                    let failed = unsafe { copy(got[dst_at..].as_mut_ptr(), source[src_at..].as_ptr(), len) };
                    assert_eq!(failed, 0);
                    assert!(got == want, "{name} len {len} dst {dst_at} src {src_at}");
                }
            }
        }
    }

    #[test]
    fn compare_in_place_sees_every_byte_and_none_beside() {
        if !has_avx2() {
            return;
        }
        let ours = pattern(700);
        for len in (32..=300).chain([383, 384, 385, 512, 600]) {
            for src_at in [0, 1, 17, 31] {
                let mut title = vec![0xEEu8; len + 64];
                title[src_at..src_at + len].copy_from_slice(&ours[5..5 + len]);
                let mut same = |change: Option<usize>| {
                    if let Some(at) = change {
                        title[at] ^= 0x10;
                    }
                    let same = same_known(title[src_at..].as_ptr(), &ours[5..5 + len]);
                    if let Some(at) = change {
                        title[at] ^= 0x10;
                    }
                    same
                };
                assert_eq!(same(None), Some(true), "len {len} src {src_at}");
                for at in 0..len {
                    assert_eq!(same(Some(src_at + at)), Some(false), "len {len} src {src_at} byte {at}");
                }
                assert_eq!(same(Some(src_at + len)), Some(true), "len {len} src {src_at}");
                assert_eq!(src_at.checked_sub(1).map(|at| same(Some(at))), (src_at > 0).then_some(Some(true)));
            }
        }
        // Too short for a vector, and memory no heap is known to hold.
        assert_eq!(same_known(ours.as_ptr(), &ours[..31]), None);
        assert!(!super::same(ours.as_ptr(), &ours));
    }

    #[test]
    fn compare_in_place_stops_at_protected_pages() {
        if !has_avx2() {
            return;
        }
        let mut title = Fenced::new(2);
        let ours = pattern(2 * PAGE);
        title.open().copy_from_slice(&ours);
        for len in (32..=512).chain([1024, PAGE - 1, PAGE, PAGE + 1, 2 * PAGE]) {
            let ours = &ours[2 * PAGE - len..];
            assert_eq!(same_known(title.ending(len), ours), Some(true), "len {len}");
            assert_eq!(same_known(title.ending(0), ours), None, "len {len}");
            if len < 2 * PAGE {
                // The same bytes, but the last one lies on the closed page.
                let shifted: Vec<u8> = ours[1..].iter().copied().chain([0]).collect();
                assert_eq!(same_known(title.ending(len - 1), &shifted), None, "len {len}");
            }
        }
    }

    #[test]
    fn all_copy_paths_stop_at_protected_pages_and_recover_after_faults() {
        assert!(install());
        let mut from = Fenced::new(2);
        let mut to = Fenced::new(2);
        let bytes = pattern(2 * PAGE);
        from.open().copy_from_slice(&bytes);
        for len in (1..=512).chain([1024, PAGE - 1, PAGE, PAGE + 1, 8000]) {
            for (name, copy) in paths(len) {
                let src = from.ending(len);
                let dst = to.ending(len);
                // SAFETY: only these assembly paths touch the protected page.
                // The installed handler directs faults to each path's failure return.
                unsafe {
                    assert_eq!(copy(dst, src.add(1), len), 1, "{name} read {len}");
                    assert_eq!(copy(dst.add(1), src, len), 1, "{name} write {len}");
                    to.open().fill(0xEE);
                    assert_eq!(copy(dst, src, len), 0, "{name} retry {len}");
                }
                let written = to.open();
                let at = bytes.len() - len;
                assert_eq!(&written[at..], &bytes[at..], "{name} len {len}");
                assert!(written[..at].iter().all(|&b| b == 0xEE), "{name} len {len}");
            }
        }
    }
}
