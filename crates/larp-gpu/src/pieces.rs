// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
//! Buffers of streamed memory on the card: pieces of the layer's own
//! buffers, named by addresses of the layer's.
//!
//! **What the title does.** A buffer object (`rage_gpu_buffer`) holds its
//! CPU memory at +0x18 and the address the GPU reads at +0x38 (for bind & 4
//! a constant-view record made from it). The title's `gbuf_create_resource`
//! is the one writer of both for the buffers it creates and those placed in
//! a streamed resource; on the console the two are the same bytes. The
//! streaming allocator's arena (`crate::pager`) holds the system copy of
//! every streamed buffer: the bytes the loader read, final from the place
//! to the release (`crate::streamed`), and a vertex copy's bytes, written
//! at each of its fills.
//!
//! **What is done with it.** The front end replaces `gbuf_create_resource`
//! (`apps/larp` `pieces.rs`): a buffer whose memory lies in the arena
//! gets a piece here ([`make`]), its +0x18 stays the system copy and its
//! +0x38 is the piece's address, and the title's readers of +0x38 as a GPU
//! address (the root view setters, the ray-tracing geometry, its views and
//! resource objects, made from it by the title's own callers) name the
//! piece. Its readers of +0x18 as one are rewritten to read +0x38.
//!
//! - **The address.** A range the front end reserves beside the arena at
//!   start-up, by the same call, and never backs with memory ([`open`]): a
//!   piece's address is a number under the title's 40 bits, held wherever
//!   the title and the layer hold a title address (views, records, the
//!   raw-view directory), told apart by a range test ([`holds`]), and a CPU
//!   access through one faults at once. Each [`LARGE`] bytes of the range
//!   is a slot: a large buffer's, or one of an own buffer's.
//! - **The buffers.** Large buffers: buffers on the card of [`LARGE`]
//!   bytes (one raw-view section, `crate::memory`), which shaders may write
//!   (the compute graph's constants are written by programs), made as they
//!   are needed; pieces take their first [`LARGE`] - [`TAIL`] bytes, so a
//!   read rounded up past a piece at the end (a constant view's size to
//!   256, the packed indices' estimate) stays inside the buffer. A piece
//!   over half of one gets a committed buffer of its own, of its size and
//!   the tail.
//! - **A large buffer's memory** is where its pieces lie. The buffer is a
//!   reserved one (`crate::sparse`, class `Geometry`), its memory mapped in
//!   chunks of [`chunk_size`]: a piece holds the chunks it lies on from its
//!   making until its space is free again, and a chunk no piece holds is
//!   unmapped after the reserved buffers' idle time. So the card holds the
//!   pieces' bytes on [`chunk_size`], not [`LARGE`] bytes a buffer: a drive as a
//!   Series S had 611 MB of pieces in four large buffers, 1,024 MB. Pieces
//!   are placed first fit, which keeps them low and the chunks few. Where
//!   the host cannot do it (`crate::sparse` has from which tier and why)
//!   the buffer is committed whole.
//! - **A piece** is a range of one: on 256 bytes (a constant view's
//!   alignment), its length the buffer's count times stride rounded up to
//!   256. Free space per large buffer: a first-fit list in 256-byte units.
//! - **Bytes up.** At the making the system copy's bytes are read into
//!   upload memory on the making thread (a placed buffer's are final then);
//!   a vertex copy's go up again at each fill ([`filled`]). The copies go
//!   to the copy queue ahead of the next host submission, which runs behind
//!   them (`Host::pieces_send`, [`take`]). Upload bytes waiting are bounded
//!   ([`MOST`]): a making past the bound waits for a submission to take
//!   them, at most a second. Upload memory is made with no lock held,
//!   then installed under a separate cursor lock ([`upload`]). A piece whose
//!   bytes could not go up at its making is given back at once
//!   ([`Went::keeps`]): the title makes a buffer once.
//!   The ready queue has its own lock
//!   ([`PENDING`], VODKA v0.7.7 `d0ac26f`), so a submission's drain never
//!   waits for the piece table. A queued copy pins its sparse mapping
//!   through submission completion.
//! - **A piece lives as long as its buffer object.** It is made where the
//!   title makes the object's resource (`gbuf_create_resource`) and
//!   released where the title ends it: `gbuf_release`, which every buffer
//!   class's destructor reaches while the object has memory or a resource,
//!   and which the title also calls on an object it will make again
//!   ([`ended`], told by the front end's detour). Some placed objects the
//!   title never ends: their headers are file data in a chunk, gone when
//!   the chunk is used again.
//!   Those are released
//!   with the system copy: every piece whose system range meets memory the
//!   streaming allocator takes back, a block or a small page's slots
//!   (`crate::pager`, [`released`]), whatever the memory was handed out
//!   for. Recorded descriptor tables can reach submission after release.
//!   Keep units, sparse spans and dedicated slots for at least three recording
//!   frames, then wait for the submissions seen at that boundary.
//! - **Several buffer objects over the same bytes.** The title makes more
//!   than one buffer object over one range, or over a part of another's (a
//!   geometry's vertex buffer and its meshlet descriptors' buffers; the
//!   instance lists of map data, each a part of the data another object
//!   holds). Each object has a piece of its own, with the bytes as they
//!   are at its making: nothing is concluded from two objects' addresses
//!   meeting, as nothing tells whether the earlier one is still the
//!   title's. The title's CPU code writes no placed buffer's bytes after
//!   the load, so the copies are equal; a program's write through one
//!   object is not seen through another (the compute graph's constants,
//!   the one place the title does that, name their source's piece:
//!   [`alias_source`]). The makings over bytes a live piece has are
//!   counted, with those bytes.
//! - **Found** by address (a bind; the layer's reads, [`system`]), by
//!   system range (the release, the fills) and by buffer object (the
//!   compute graph's constants, [`alias_source`]).
//!
//! **A bind.** Each large or own buffer has one host copy object
//! (`Shadow::pieces`), owned (the card's memory is the only holder) and
//! never refreshed; `crate::shadow` `found` answers an address in the range
//! with it ([`answer`]) before anything else, so every path that reaches
//! the card through a title address serves pieces with no change. Shader
//! writes declared into one mark the piece ([`gpu_written`]): it is the
//! GPU's from then on, and nothing is copied back.
//!
//! **Where the layer itself reads or writes memory at an address it was
//! given**, a piece's address is not memory. A read goes to the piece's
//! system copy ([`readable`]), counted when a program was declared to
//! write the piece; a write is refused and counted ([`refused`]); none is
//! expected. A copy to or from a piece is made on the card (`crate::list`
//! `copy_owned`).
//!
//! Diagnostics builds count it in the frame lines ([`report`]), with the
//! title's premises the design rests on.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::shadow::Shadow;

/// A large buffer's bytes, and a slot of the address range.
pub(crate) const LARGE: u64 = 256 << 20;
/// The bytes at the end of every buffer no piece takes.
const TAIL: u64 = 1 << 20;
/// A piece's alignment and unit.
const UNIT: u64 = 256;
/// The units of a large buffer pieces may take.
const UNITS: u32 = ((LARGE - TAIL) / UNIT) as u32;
/// A piece over this many bytes gets a buffer of its own.
const OWN: u64 = LARGE / 2;
/// Sparse geometry chunks, in bytes. Both divide LARGE into whole tiles.
pub(crate) const CHUNK_NORMAL: u64 = 4 << 20;
pub(crate) const CHUNK_TIGHT: u64 = 2 << 20;
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own.
const UPLOAD: u64 = 32 << 20;
const OWN_UPLOAD: u64 = 8 << 20;
/// The most upload bytes that wait for a submission before a making waits.
const MOST: u64 = 256 << 20;
/// The arena's bytes one entry of the index by system copy stands for.
const REACH: usize = 1 << 16;

fn parse_chunk_override(raw: &str) -> Option<u64> {
    match raw.trim() {
        "1" => Some(1 << 20),
        "2" => Some(2 << 20),
        "4" => Some(4 << 20),
        _ => None,
    }
}

fn chunk_size_for(tight: bool, override_bytes: Option<u64>) -> u64 {
    override_bytes.unwrap_or(if tight { CHUNK_TIGHT } else { CHUNK_NORMAL })
}

/// Latch the chunk size and heap policy together. A size override does not
/// change how many chunks a heap holds. Do not keep a pre-host default.
pub(crate) fn geometry_sizing() -> (u64, bool) {
    static SIZING: OnceLock<(u64, bool)> = OnceLock::new();
    if let Some(&sizing) = SIZING.get() {
        return sizing;
    }
    // Coordinator: register LARP_GEOMETRY_CHUNK_MB in pipeline/manifest.rs RUNTIME_ONLY.
    let override_bytes = std::env::var("LARP_GEOMETRY_CHUNK_MB").ok().and_then(|raw| {
        let parsed = parse_chunk_override(&raw);
        if parsed.is_none() {
            tracing::warn!("LARP_GEOMETRY_CHUNK_MB expects 1, 2 or 4, using automatic sizing");
        }
        parsed
    });
    if crate::host::host().is_none() {
        return (chunk_size_for(false, override_bytes), false);
    }
    *SIZING.get_or_init(|| {
        let tight = crate::heaps::geometry_tight();
        let size = chunk_size_for(tight, override_bytes);
        tracing::info!(chunk_mb = size >> 20, tight, overridden = override_bytes.is_some(), "pieces: geometry sparse chunk size");
        (size, tight)
    })
}

pub(crate) fn chunk_size() -> u64 {
    geometry_sizing().0
}

/// The reserved range: start and length (0 before [`open`]).
static RANGE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The address range `[base, base + len)` was reserved for pieces (by the
/// front end, beside the arena, before the title runs).
pub fn open(base: usize, len: usize) {
    let slots = len as u64 / LARGE;
    RANGE[0].store(base as u64, Relaxed);
    RANGE[1].store(slots * LARGE, Relaxed);
    *SHADOWS.write().unwrap_or_else(|e| e.into_inner()) = vec![None; slots as usize];
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{:#x}", slots * LARGE),
        slots,
        "pieces: buffers of streamed memory are named by addresses in this range"
    );
}

/// The address range could not be reserved: no buffer gets a piece (said).
pub fn not_reserved(len: usize) {
    tracing::warn!(
        len = format_args!("{len:#x}"),
        "pieces: their address range could not be reserved; streamed buffers are served from title memory"
    );
}

/// Whether `[at, at + len)` starts in the range of pieces' addresses.
/// Keep this independent of live allocations. Even gaps and released pieces
/// awaiting GPU completion are reserved addresses, never ordinary CPU memory.
#[inline(always)]
pub fn holds(at: u64, _len: u64) -> bool {
    let (base, size) = (RANGE[0].load(Relaxed), RANGE[1].load(Relaxed));
    at.wrapping_sub(base) < size
}

/// The classes of buffer objects a piece is counted by: the vtables of a
/// buffer placed in a streamed resource (`gbuf_place_from_resource`) and of
/// a vertex buffer (`gbuf_vertex_buffer_create`; in the arena, a vertex
/// copy's). Set by the front end before the title runs.
static CLASSES: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

pub fn classes(placed: usize, vertex: usize) {
    CLASSES[0].store(placed, Relaxed);
    CLASSES[1].store(vertex, Relaxed);
    lod2::install(placed, vertex);
}

// VODKA v0.7.7 f87f5a6 (GPL-3.0-or-later), @0-afk620 #2700,
// adapted from @sanleesam #3217. Opt-in only. The reserve assumes one
// grower and no concurrent resets. Both callers ignore the return. A
// refused append also skips the flag at +0x33 and work at +0x4f2ab60.
mod lod2 {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::Instant;

    // apps/larp::pieces::install checks the complete retail BLAKE3 and
    // the piece entry points before passing both vtables to classes().
    const PLACED: usize = 0x61E_0350;
    const VERTEX: usize = 0x65F_6FB0;
    const ADD: usize = 0x25E_6310;
    const ENTRY: [u8; 8] = [0x56, 0x57, 0x53, 0xB8, 32, 0, 0, 0];
    const FIRST: usize = 0x940_BFF0;
    const END_AT: usize = 0x957_F170;
    const STRIDE: usize = 32;
    const PERMITS: usize = 256;
    const CAPACITY: usize = 47_500;

    #[derive(Clone, Copy)]
    struct Layout {
        add: usize,
        first: usize,
        end_at: usize,
        last: usize,
    }

    impl Layout {
        fn checked(base: usize, size: usize) -> Option<Self> {
            let image_end = base.checked_add(size)?;
            let add = base.checked_add(ADD)?;
            let first = base.checked_add(FIRST)?;
            let end_at = base.checked_add(END_AT)?;
            let span = end_at.checked_sub(first)?;
            let capacity = span / STRIDE;
            if base == 0
                || add.checked_add(ENTRY.len())? > image_end
                || end_at.checked_add(size_of::<usize>())? > image_end
                || !first.is_multiple_of(align_of::<usize>())
                || !end_at.is_multiple_of(align_of::<AtomicUsize>())
                || !span.is_multiple_of(STRIDE)
                || capacity != CAPACITY
                || capacity <= PERMITS
            {
                return None;
            }
            let last = end_at.checked_sub(PERMITS.checked_mul(STRIDE)?)?;
            Some(Self {
                add,
                first,
                end_at,
                last,
            })
        }

        fn check_cursor(self, end: usize) -> Result<(), Refusal> {
            let Self {
                first,
                last,
                end_at,
                ..
            } = self;
            if !(first..last).contains(&end) || !(end - first).is_multiple_of(STRIDE) {
                return Err(
                    if (last..=end_at).contains(&end) && (end - last).is_multiple_of(STRIDE) {
                        Refusal::Capacity
                    } else {
                        Refusal::Cursor
                    },
                );
            }
            Ok(())
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Refusal {
        Capacity,
        Cursor,
        Permit,
    }

    struct Permit<'a>(&'a AtomicUsize);

    impl<'a> Permit<'a> {
        fn take(active: &'a AtomicUsize) -> Result<Self, Refusal> {
            active
                .fetch_update(Ordering::Acquire, Ordering::Relaxed, |n| {
                    n.checked_add(1).filter(|&next| next <= PERMITS)
                })
                .map_err(|_| Refusal::Permit)?;
            Ok(Self(active))
        }
    }

    impl Drop for Permit<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Release);
        }
    }

    fn forward(
        layout: Layout,
        active: &AtomicUsize,
        cursor: impl FnOnce() -> usize,
        original: impl FnOnce(usize) -> usize,
        instance: usize,
    ) -> Result<usize, Refusal> {
        let _permit = Permit::take(active)?;
        layout.check_cursor(cursor())?;
        Ok(original(instance))
    }

    static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
    static LAYOUT: OnceLock<Layout> = OnceLock::new();
    static ACTIVE: AtomicUsize = AtomicUsize::new(0);
    static CAPACITY_DROPS: AtomicU64 = AtomicU64::new(0);
    static CURSOR_DROPS: AtomicU64 = AtomicU64::new(0);
    static PERMIT_DROPS: AtomicU64 = AtomicU64::new(0);

    fn log_due(next: &AtomicU64, now_ms: u64) -> bool {
        next.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |deadline| {
            (now_ms >= deadline).then(|| now_ms.saturating_add(1000))
        })
        .is_ok()
    }

    fn refused(reason: Refusal) -> usize {
        let count = match reason {
            Refusal::Capacity => &CAPACITY_DROPS,
            Refusal::Cursor => &CURSOR_DROPS,
            Refusal::Permit => &PERMIT_DROPS,
        };
        count.fetch_add(1, Ordering::Relaxed);
        static START: OnceLock<Instant> = OnceLock::new();
        static NEXT: AtomicU64 = AtomicU64::new(0);
        if log_due(
            &NEXT,
            START.get_or_init(Instant::now).elapsed().as_millis() as u64,
        ) {
            tracing::warn!(
                ?reason,
                capacity = CAPACITY_DROPS.load(Ordering::Relaxed),
                invalid_cursor = CURSOR_DROPS.load(Ordering::Relaxed),
                permits = PERMIT_DROPS.load(Ordering::Relaxed),
                "instance list: skipped an append"
            );
        }
        0
    }

    extern "system" fn add(instance: usize) -> usize {
        let trampoline = ORIGINAL.load(Ordering::Acquire);
        if trampoline == 0 {
            return 0;
        }
        let Some(&layout) = LAYOUT.get() else {
            return 0;
        };
        // SAFETY: the relay published the displaced entry with this ABI.
        let original: extern "system" fn(usize) -> usize =
            unsafe { std::mem::transmute(trampoline) };
        forward(
            layout,
            &ACTIVE,
            || {
                // SAFETY: exact image, checked bounds and alignment. The cursor
                // is a pointer-sized atomic, sampled only while holding a permit.
                unsafe { AtomicUsize::from_ptr(layout.end_at as *mut usize) }
                    .load(Ordering::Acquire)
            },
            |arg| original(arg),
            instance,
        )
        .unwrap_or_else(refused)
    }

    pub(super) fn install(placed: usize, vertex: usize) {
        if !std::env::var_os("LARP_LOD2_GUARD").is_some_and(|v| v == "1") {
            return;
        }
        let Some(base) = placed
            .checked_sub(PLACED)
            .filter(|&b| vertex.checked_sub(VERTEX) == Some(b))
        else {
            tracing::warn!("LOD-2 guard: unknown vtables");
            return;
        };
        let read_u32 = |at: usize| {
            let mut bytes = [0; 4];
            crate::host::read_title(at as *const u8, &mut bytes)
                .then(|| u32::from_le_bytes(bytes) as usize)
        };
        let layout = read_u32(base + 0x3c)
            .filter(|&pe| pe <= 0x1000 && read_u32(base + pe) == Some(0x4550))
            .and_then(|pe| read_u32(base + pe + 0x50))
            .and_then(|size| Layout::checked(base, size));
        let Some(layout) = layout else {
            tracing::warn!("LOD-2 guard: unsupported image bounds");
            return;
        };
        let mut entry = [0; ENTRY.len()];
        if !crate::host::read_title(layout.add as *const u8, &mut entry)
            || entry != ENTRY
            || LAYOUT.set(layout).is_err()
        {
            tracing::warn!("LOD-2 guard: unexpected entry or already installed");
            return;
        }
        // SAFETY: exact retail image before any title threads, verified
        // non-RIP-relative whole instructions and checked continuation.
        if unsafe { redirect(layout.add) } {
            tracing::info!("LOD-2 guard enabled with {PERMITS} reserved records");
        } else {
            tracing::warn!("LOD-2 guard: no executable relay available");
        }
    }

    // Reduced form of larp-loader's detour for this single fixed entry.
    // The GPU crate has no dependency on the front end or the loader.
    unsafe fn redirect(target: usize) -> bool {
        use windows_sys::Win32::System::{
            Diagnostics::Debug::FlushInstructionCache,
            Memory::{
                MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
                PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
            },
            Threading::GetCurrentProcess,
        };
        const JUMP: [u8; 6] = [0xff, 0x25, 0, 0, 0, 0];
        let mut code = Vec::new();
        code.extend(JUMP);
        code.extend((add as *const () as usize).to_le_bytes());
        let original = code.len();
        code.extend(ENTRY);
        code.extend(JUMP);
        code.extend((target + ENTRY.len()).to_le_bytes());
        // Only claim free allocation-granularity pages in rel32 reach.
        let aligned = target & !0xffff;
        for step in 1..0x8000usize {
            let delta = step << 16;
            for at in [aligned.checked_add(delta), aligned.checked_sub(delta)]
                .into_iter()
                .flatten()
            {
                let Ok(rel) = i32::try_from(at as i64 - (target + 5) as i64) else {
                    continue;
                };
                if at == 0 {
                    continue;
                }
                // SAFETY: newly allocated page is writable only during
                // construction. Publish the copy before redirecting the
                // checked entry, restore protection and flush both ranges.
                unsafe {
                    let page = VirtualAlloc(
                        at as _,
                        code.len(),
                        MEM_COMMIT | MEM_RESERVE,
                        PAGE_READWRITE,
                    );
                    if page.is_null() {
                        continue;
                    }
                    let mut old = 0;
                    std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast(), code.len());
                    if VirtualProtect(page, code.len(), PAGE_EXECUTE_READ, &mut old) == 0
                        || FlushInstructionCache(GetCurrentProcess(), page, code.len()) == 0
                        || VirtualProtect(
                            target as _,
                            ENTRY.len(),
                            PAGE_EXECUTE_READWRITE,
                            &mut old,
                        ) == 0
                    {
                        VirtualFree(page, 0, MEM_RELEASE);
                        return false;
                    }
                    ORIGINAL.store(at + original, Ordering::Release);
                    let entry = std::slice::from_raw_parts_mut(target as *mut u8, ENTRY.len());
                    entry[0] = 0xe9;
                    entry[1..5].copy_from_slice(&rel.to_le_bytes());
                    entry[5..].fill(0xcc);
                    VirtualProtect(target as _, ENTRY.len(), old, &mut old);
                    FlushInstructionCache(GetCurrentProcess(), target as _, ENTRY.len());
                    return true;
                }
            }
        }
        false
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        const BASE: usize = 0x7ffd1ea40000;
        const SIZE: usize = END_AT + 8;

        #[test]
        fn image_must_cover_the_entire_cursor() {
            let layout = Layout::checked(BASE, SIZE).unwrap();
            assert_eq!((layout.last - layout.first) / STRIDE, 47_244);
            for (base, size) in [
                (0, SIZE),
                (BASE + 1, SIZE),
                (BASE, SIZE - 1),
                (usize::MAX - 7, SIZE),
            ] {
                assert!(Layout::checked(base, size).is_none());
            }
        }

        #[test]
        fn corrupt_or_full_cursor_does_not_touch_instance_or_list() {
            let layout = Layout::checked(BASE, SIZE).unwrap();
            let Layout {
                first,
                last,
                end_at,
                ..
            } = layout;
            let active = AtomicUsize::new(0);
            for end in [
                0,
                0x2_6728_2200,
                first - 32,
                first - 1,
                first + 1,
                last - 1,
                last + 1,
                end_at + 32,
                usize::MAX,
                last,
                last + 32,
                end_at,
            ] {
                let cursor = AtomicUsize::new(end);
                let mut instance = 42;
                let mut record = 7;
                let result = forward(
                    layout,
                    &active,
                    || cursor.load(Ordering::Relaxed),
                    |_| {
                        cursor.store(0, Ordering::Relaxed);
                        instance = 0;
                        record = 0;
                        1
                    },
                    123,
                );
                let expected = if [last, last + 32, end_at].contains(&end) {
                    Refusal::Capacity
                } else {
                    Refusal::Cursor
                };
                assert_eq!(result, Err(expected));
                assert_eq!(result.unwrap_or_else(refused), 0);
                assert_eq!(
                    (cursor.load(Ordering::Relaxed), instance, record),
                    (end, 42, 7)
                );
                assert_eq!(active.load(Ordering::Relaxed), 0);
            }
            for end in [first, first + 32, last - 32, first] {
                assert_eq!(forward(layout, &active, || end, |arg| arg + 1, 41), Ok(42));
            }
        }

        #[test]
        fn permits_precede_cursor_load_and_span_recursive_calls() {
            let layout = Layout::checked(BASE, SIZE).unwrap();
            let active = AtomicUsize::new(0);
            let held: Vec<_> = (0..PERMITS)
                .map(|_| Permit::take(&active).unwrap())
                .collect();
            for _ in 0..2 {
                assert_eq!(
                    forward(layout, &active, || panic!(), |_| panic!(), 0),
                    Err(Refusal::Permit)
                );
            }
            drop(held);
            let result = forward(
                layout,
                &active,
                || layout.first,
                |arg| {
                    assert_eq!(active.load(Ordering::Relaxed), 1);
                    forward(
                        layout,
                        &active,
                        || layout.first,
                        |inner| {
                            assert_eq!(active.load(Ordering::Relaxed), 2);
                            inner
                        },
                        arg,
                    )
                    .unwrap()
                },
                usize::MAX,
            );
            assert_eq!(result, Ok(usize::MAX));
            assert_eq!(active.load(Ordering::Relaxed), 0);
            active.store(usize::MAX, Ordering::Relaxed);
            assert!(Permit::take(&active).is_err());
        }

        #[test]
        fn log_first_drop_then_at_most_once_per_second() {
            let next = AtomicU64::new(0);
            assert!(log_due(&next, 0));
            assert!(!log_due(&next, 0));
            assert!(!log_due(&next, 999));
            assert!(log_due(&next, 1000));
            assert!(!log_due(&next, 1999));
        }
    }
}

/// A piece's kind, by its buffer object's class; for the report only.
/// The class of placed buffers is also that of the title's plain buffer
/// objects whose bind has no vertex, index or constant bit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Placed = 0,
    VertexCopy = 1,
    Other = 2,
}

#[cfg(feature = "diagnostics")]
const KINDS: [&str; 3] = ["placed", "vertex copy", "other"];

fn kind_of(vtable: usize) -> Kind {
    if vtable != 0 && vtable == CLASSES[0].load(Relaxed) {
        Kind::Placed
    } else if vtable != 0 && vtable == CLASSES[1].load(Relaxed) {
        Kind::VertexCopy
    } else {
        Kind::Other
    }
}

struct Piece {
    /// Which making this is (an older upload still preparing cannot publish).
    id: u64,
    /// The slot of its buffer, its offset there and its bytes (on 256).
    slot: u32,
    offset: u64,
    len: u64,
    /// The system copy: the buffer object's memory, and the bytes it uses
    /// (count x stride).
    system: usize,
    used: usize,
    object: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    bind: u16,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    kind: Kind,
    /// A program was declared to write it.
    written: bool,
    /// The chunks of its buffer it lies on, where the buffer is a reserved
    /// one: they keep their memory while this is held.
    span: Option<Arc<crate::sparse::Span>>,
    /// A bind was answered from it (diagnostics).
    #[cfg(feature = "diagnostics")]
    bound: bool,
}

impl Piece {
    fn meets(&self, a: usize, b: usize) -> bool {
        self.system < b && a < self.system + self.used.max(1)
    }
}

/// A buffer of pieces: a large one (its free units) or one of its own.
struct Buffer {
    resource: ID3D12Resource,
    /// The slots it takes.
    slots: u32,
    /// A large buffer's free units: first unit → units, apart.
    free: Option<FreeUnits>,
    /// A large buffer that is a reserved one: its memory follows its
    /// pieces' spans.
    sparse: Option<Arc<crate::sparse::Sparse>>,
}

/// What waits for both recording and GPU completion.
enum Rest {
    /// Units of a large buffer, with the chunks the piece held: a list
    /// started before the release may still read them.
    Units(u32, u32, u32, Option<Arc<crate::sparse::Span>>),
    /// An own buffer's slots.
    Own(u32),
}

// As for pool resets, allow lists recorded one or two frames earlier
// to enter the queues before sampling STARTED. Capture each frame only
// once so continuous later submissions cannot starve reclamation.
#[derive(Default)]
struct RecordingGrace {
    frames: VecDeque<(u64, usize)>,
    flights: VecDeque<(u64, usize)>,
}

impl RecordingGrace {
    fn released(&mut self, frame: u64, buffers: u64) {
        let after = frame.saturating_add(buffers.max(3));
        if let Some((at, count)) = self.frames.back_mut()
            && *at == after
        {
            *count += 1;
        } else {
            self.frames.push_back((after, 1));
        }
    }

    fn ready(&mut self, frame: u64, (started, finished): (u64, u64)) -> usize {
        let mut count = 0;
        while let Some(&(after, n)) = self.frames.front() {
            if after > frame {
                break;
            }
            self.frames.pop_front();
            self.flights.push_back((started, n));
        }
        while let Some(&(until, n)) = self.flights.front() {
            if until > finished {
                break;
            }
            self.flights.pop_front();
            count += n;
        }
        count
    }
}

struct Upload<R = ID3D12Resource> {
    buffer: R,
    data: *mut u8,
    used: u64,
}

// SAFETY: the mapped D3D12 buffer is free-threaded. Each cut writes
// only its own range and keeps the mapping alive via its resource.
unsafe impl Send for Upload {}

#[derive(Default)]
struct State {
    /// By first slot.
    buffers: BTreeMap<u32, Buffer>,
    /// Slots taken, by any buffer.
    taken: Vec<bool>,
    /// By address.
    pieces: BTreeMap<u64, Piece>,
    /// By each [`REACH`] bytes of the arena its system copy meets (pieces'
    /// system ranges may meet each other's).
    by_system: crate::host::FastMap<usize, Vec<u64>>,
    /// A buffer object's piece.
    by_object: crate::host::FastMap<usize, u64>,
    resting: VecDeque<Rest>,
    grace: RecordingGrace,
    next_id: u64,
    large_made: u64,
    own_made: u64,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Negative filter for live lookups only. STATE serializes writers. Keep
/// these writes off the cache line used by the immutable reservation test.
#[repr(align(64))]
struct LiveBounds {
    count: AtomicUsize,
    min: AtomicU64,
    end: AtomicU64,
}

static LIVE: LiveBounds = LiveBounds::new();

impl LiveBounds {
    const fn new() -> Self {
        Self { count: AtomicUsize::new(0), min: AtomicU64::new(u64::MAX), end: AtomicU64::new(0) }
    }

    #[inline]
    fn may_hold(&self, at: u64) -> bool {
        // Each failed comparison independently proves a miss. A hit still
        // needs the locked lookup (gaps, or a concurrent release).
        self.count.load(std::sync::atomic::Ordering::Acquire) != 0
            && at >= self.min.load(Relaxed)
            && at < self.end.load(Relaxed)
    }

    fn insert(&self, pieces: &mut BTreeMap<u64, Piece>, at: u64, piece: Piece) {
        let end = at + piece.len.max(UNIT);
        let previous = pieces.insert(at, piece);
        debug_assert!(previous.is_none());
        if at < self.min.load(Relaxed) {
            self.min.store(at, Relaxed);
        }
        if end > self.end.load(Relaxed) {
            self.end.store(end, Relaxed);
        }
        self.count.store(pieces.len(), std::sync::atomic::Ordering::Release);
    }

    fn remove(&self, pieces: &mut BTreeMap<u64, Piece>, at: u64) -> Option<Piece> {
        let piece = pieces.remove(&at)?;
        if at == self.min.load(Relaxed) {
            self.min.store(pieces.first_key_value().map_or(u64::MAX, |(&a, _)| a), Relaxed);
        }
        // GPU allocations are disjoint, so the last start has the largest end.
        if at + piece.len.max(UNIT) == self.end.load(Relaxed) {
            self.end.store(pieces.last_key_value().map_or(0, |(&a, p)| a + p.len.max(UNIT)), Relaxed);
        }
        self.count.store(pieces.len(), std::sync::atomic::Ordering::Release);
        Some(piece)
    }
}
/// Only publication nests locks, always STATE then PENDING. In particular
/// a host drain never waits for the piece table to become available.
static PENDING: Mutex<PendingUploads> = Mutex::new(PendingUploads::new());
/// Signalled when a submission or cancellation made room in PENDING.
static DRAINED: Condvar = Condvar::new();

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The host copy object of each slot (an own buffer's in each of its
/// slots), read at every bind without the state's lock.
static SHADOWS: RwLock<Vec<Option<Arc<Shadow>>>> = RwLock::new(Vec::new());

fn slot_of(address: u64) -> u32 {
    ((address - RANGE[0].load(Relaxed)) / LARGE) as u32
}

fn slot_address(slot: u32) -> u64 {
    RANGE[0].load(Relaxed) + u64::from(slot) * LARGE
}

impl State {
    /// The piece holding `address`.
    fn at(&self, address: u64) -> Option<(&u64, &Piece)> {
        self.pieces.range(..=address).next_back().filter(|(a, p)| address < **a + p.len.max(UNIT))
    }

    fn at_mut(&mut self, address: u64) -> Option<&mut Piece> {
        let (&start, piece) = self.pieces.range_mut(..=address).next_back()?;
        (address < start + piece.len.max(UNIT)).then_some(piece)
    }

    /// The live piece at `address` if it is still making `id`.
    fn current(&self, address: u64, id: u64) -> Option<&Piece> {
        self.pieces.get(&address).filter(|p| p.id == id)
    }

    /// Live pieces whose system range meets `[a, b)`, by address.
    fn meeting(&self, a: usize, b: usize) -> smallvec::SmallVec<[u64; 4]> {
        let mut found = smallvec::SmallVec::new();
        for part in a / REACH..=(b.max(a + 1) - 1) / REACH {
            let Some(there) = self.by_system.get(&part) else { continue };
            // A spanning piece is indexed on every page. Emit it only
            // on the first page shared with this query.
            found.extend(there.iter().copied().filter(|address| {
                self.pieces.get(address).is_some_and(|p| p.system.max(a) / REACH == part && p.meets(a, b))
            }));
        }
        found.sort_unstable();
        found
    }

    // VODKA v0.7.7 #2844 (658fe2e), GPL-3.0-or-later.
    /// The caller releases every returned address under the same lock.
    /// Every piece indexed in a fully returned page overlaps the release.
    /// Take its list once instead of filtering it again for each piece.
    /// `release` still removes crossing pieces from neighbouring pages.
    fn take_for_release(&mut self, a: usize, b: usize) -> Vec<u64> {
        if !a.is_multiple_of(REACH) || !b.is_multiple_of(REACH) {
            return self.meeting(a, b).into_vec();
        }
        let mut pages = (a / REACH..b / REACH).filter_map(|part| self.by_system.remove(&part));
        let mut found = pages.next().unwrap_or_default();
        for page in pages {
            found.extend(page);
        }
        // Match meeting's order and release a piece spanning pages only once.
        found.sort_unstable();
        found.dedup();
        found
    }

    /// What waited for submissions that have now finished is free again.
    fn settle(&mut self) {
        if self.resting.is_empty() {
            return;
        }
        let ready = self.grace.ready(crate::frame::current(), crate::host::submissions());
        for rest in self.resting.drain(..ready) {
            add(SETTLED, 1);
            match rest {
                Rest::Units(slot, first, n, span) => {
                    if let Some(free) = self.buffers.get_mut(&slot).and_then(|b| b.free.as_mut()) {
                        free.give(first, n);
                    }
                    drop(span);
                }
                Rest::Own(slot) => {
                    if let Some(b) = self.buffers.remove(&slot) {
                        let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
                        for s in slot..slot + b.slots {
                            self.taken[s as usize] = false;
                            if let Some(e) = shadows.get_mut(s as usize) {
                                *e = None;
                            }
                        }
                        // Views staged there answer no more.
                        let start = slot_address(slot);
                        crate::descriptor::stage::changed(start, start + u64::from(b.slots) * LARGE);
                        drop(shadows);
                        // Also cover any submission begun during invalidation.
                        // Other recorded lists retain their own Shadow.
                        crate::host::retire(b.resource);
                    }
                }
            }
        }
    }

    /// The first run of `n` free slots.
    fn free_slots(&self, n: u32) -> Option<u32> {
        let mut run = 0;
        for (i, &t) in self.taken.iter().enumerate() {
            run = if t { 0 } else { run + 1 };
            if run == n {
                return Some(i as u32 + 1 - n);
            }
        }
        None
    }

    /// A buffer of `slots` slots, `size` bytes, its host copy over its
    /// slots' addresses; `large` with all its units free.
    fn new_buffer(&mut self, slots: u32, size: u64, large: bool) -> Option<u32> {
        if self.taken.is_empty() {
            self.taken = vec![false; (RANGE[1].load(Relaxed) / LARGE) as usize];
        }
        let Some(slot) = self.free_slots(slots) else {
            add(NO_SLOT, 1);
            said_once(&SAID_SLOTS, "pieces: their address range is full; buffers made from now on are served from title memory (said once; counted)");
            return None;
        };
        let host = crate::host::host()?;
        // A large buffer is a reserved one where the host can (module
        // comment): in the common state, as a committed one is.
        let sparse = if large {
            let sparse = crate::sparse::Sparse::new(
                size,
                chunk_size(),
                windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON,
                crate::sparse::Class::Geometry,
            );
            if sparse.is_none() {
                crate::sparse::whole(crate::sparse::Class::Geometry);
            }
            sparse
        } else {
            None
        };
        let resource = match &sparse {
            Some(s) => {
                crate::host::note_buffer("streamed geometry's pieces, reserved", s.resource(), size);
                Some(s.resource().clone())
            }
            None => host.uav_buffer(crate::hostmem::Pool::Geometry, size),
        };
        let Some(resource) = resource else {
            add(NO_BUFFER, 1);
            said_once(&SAID_BUFFER, "pieces: no buffer on the card for more pieces; buffers made from now on are served from title memory (said once; counted)");
            return None;
        };
        let start = slot_address(slot);
        crate::host::name(&resource, || {
            format!("pieces {start:#x}+{size:#x}, {}", if large { "large" } else { "a piece's own" })
        });
        let shadow = Arc::new(Shadow::pieces(resource.clone(), start, size));
        {
            let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
            for s in slot..slot + slots {
                self.taken[s as usize] = true;
                if let Some(e) = shadows.get_mut(s as usize) {
                    *e = Some(shadow.clone());
                }
            }
            crate::descriptor::stage::changed(start, start + u64::from(slots) * LARGE);
        }
        let free = large.then(FreeUnits::new);
        self.buffers.insert(slot, Buffer { resource, slots, free, sparse });
        if large {
            self.large_made += 1;
            add(LARGE_MADE, 1);
        } else {
            self.own_made += 1;
            add(OWN_MADE, 1);
        }
        Some(slot)
    }

    /// Room for a piece of `len` bytes: its slot and offset, and the chunks
    /// it holds of a reserved buffer. `None` too (counted with no buffer)
    /// where the card has no memory for a chunk it needs.
    fn room(&mut self, len: u64) -> Option<(u32, u64, Option<crate::sparse::Span>)> {
        if len > OWN {
            let size = (len + TAIL).next_multiple_of(1 << 16);
            let slot = self.new_buffer(size.div_ceil(LARGE) as u32, size, false)?;
            return Some((slot, 0, None));
        }
        let n = (len / UNIT) as u32;
        // Keep first-fit within geometry buffers. VODKA's experimental
        // fullest-first placement increased peak VRAM on fast drives.
        let mut found = None;
        for (&slot, b) in &mut self.buffers {
            let Some(free) = b.free.as_mut() else { continue };
            if let Some(first) = free.take(n) {
                found = Some((slot, first));
                break;
            }
        }
        let (slot, first) = match found {
            Some(found) => found,
            None => {
                let slot = self.new_buffer(1, LARGE, true)?;
                let free = self.buffers.get_mut(&slot)?.free.as_mut()?;
                (slot, free.take(n)?)
            }
        };
        let offset = u64::from(first) * UNIT;
        let b = self.buffers.get_mut(&slot)?;
        let span = match &b.sparse {
            Some(sparse) => match sparse.span(offset, len) {
                Some(span) => Some(span),
                None => {
                    if let Some(free) = b.free.as_mut() {
                        free.give(first, n);
                    }
                    add(NO_BUFFER, 1);
                    return None;
                }
            },
            None => None,
        };
        Some((slot, offset, span))
    }

    /// Releases the piece at `address` if it is still the one made as `id`.
    fn give_back(&mut self, address: u64, id: u64, bounds: &LiveBounds) {
        if self.current(address, id).is_some() {
            self.release(address, bounds);
        }
    }

    /// Invalidate staged views immediately. Storage remains pinned through
    /// the recording grace and the corresponding submission boundary.
    fn release(&mut self, address: u64, bounds: &LiveBounds) {
        let Some(p) = bounds.remove(&mut self.pieces, address) else { return };
        crate::descriptor::stage::left(address, address + p.len.max(1));
        for part in p.system / REACH..=(p.system + p.used.max(1) - 1) / REACH {
            if let Some(there) = self.by_system.get_mut(&part) {
                there.retain(|&a| a != address);
                if there.is_empty() {
                    self.by_system.remove(&part);
                }
            }
        }
        if self.by_object.get(&p.object) == Some(&address) {
            self.by_object.remove(&p.object);
        }
        let own = self.buffers.get(&p.slot).is_some_and(|b| b.free.is_none());
        let rest = if own { Rest::Own(p.slot) } else { Rest::Units(p.slot, (p.offset / UNIT) as u32, (p.len / UNIT) as u32, p.span) };
        self.grace.released(crate::frame::current(), crate::slotfree::swap_buffers());
        self.resting.push_back(rest);
    }
}

/// A cut of upload memory: the buffer, the offset in it, where the CPU writes.
type Cut<R = ID3D12Resource> = (R, u64, *mut u8);

impl<R: Clone> Upload<R> {
    fn cut(&mut self, len: u64) -> Option<Cut<R>> {
        let at = self.used;
        let end = at + len.next_multiple_of(16);
        if end > UPLOAD {
            return None;
        }
        self.used = end;
        // SAFETY: the mapping covers UPLOAD bytes and the cut holds the buffer.
        Some((self.buffer.clone(), at, unsafe { self.data.add(at as usize) }))
    }
}

/// Reserve disjoint ranges independently of the piece table. Make and
/// release buffers outside the cursor lock. A racing producer may already
/// have installed a buffer with room while this one was being made.
fn cut_upload<R: Clone>(cursor: &Mutex<Option<Upload<R>>>, len: u64, make: impl FnOnce() -> Option<Upload<R>>) -> Option<Cut<R>> {
    let lock = || cursor.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(cut) = lock().as_mut().and_then(|a| a.cut(len)) {
        return Some(cut);
    }
    let made = make()?;
    let mut current = lock();
    if let Some(cut) = current.as_mut().and_then(|a| a.cut(len)) {
        return Some(cut);
    }
    let old = current.replace(made);
    let cut = current.as_mut()?.cut(len);
    drop(current);
    drop(old);
    cut
}

fn upload(len: u64) -> Option<Cut> {
    static CURSOR: Mutex<Option<Upload>> = Mutex::new(None);
    if len > OWN_UPLOAD {
        let (buffer, data) = crate::host::host()?.upload_buffer(crate::hostmem::Pool::Upload, len)?;
        return Some((buffer, 0, data));
    }
    cut_upload(&CURSOR, len, || {
        let (buffer, data) = crate::host::host()?.upload_buffer(crate::hostmem::Pool::Upload, UPLOAD)?;
        crate::host::name(&buffer, || "the pieces' upload memory".into());
        Some(Upload { buffer, data, used: 0 })
    })
}

// A failed first-fit scan also tells us the longest remaining run.
// Allocations can only shrink it. A return can grow just the joined run.
struct FreeUnits {
    runs: BTreeMap<u32, u32>,
    upper: u32,
}

impl FreeUnits {
    fn new() -> Self {
        Self { runs: BTreeMap::from([(0, UNITS)]), upper: UNITS }
    }

    fn take(&mut self, n: u32) -> Option<u32> {
        if n > self.upper {
            return None;
        }
        let mut longest = 0;
        for (&first, &len) in &self.runs {
            if len >= n {
                self.runs.remove(&first);
                if len > n {
                    self.runs.insert(first + n, len - n);
                }
                if self.runs.is_empty() {
                    self.upper = 0;
                }
                return Some(first);
            }
            longest = longest.max(len);
        }
        self.upper = longest;
        None
    }

    fn give(&mut self, mut first: u32, mut n: u32) {
        if let Some((&a, &len)) = self.runs.range(..first).next_back()
            && a + len == first
        {
            self.runs.remove(&a);
            first = a;
            n += len;
        }
        if let Some(len) = self.runs.remove(&(first + n)) {
            n += len;
        }
        self.upper = self.upper.max(n);
        self.runs.insert(first, n);
    }
}

#[test]
fn fragmented_units_keep_first_fit_after_misses_and_joins() {
    let mut free = FreeUnits::new();
    assert_eq!(free.take(UNITS), Some(0));
    free.give(9, 3);
    free.give(1, 2);
    free.give(5, 2);
    assert_eq!(free.take(3), Some(9));
    assert_eq!(free.take(3), None);
    assert_eq!(free.upper, 2);
    free.give(3, 2);
    assert_eq!(free.take(5), Some(1));
    assert_eq!(free.take(1), Some(6));
    assert_eq!(free.take(1), None);
}

static SAID_SLOTS: std::sync::Once = std::sync::Once::new();
static SAID_BUFFER: std::sync::Once = std::sync::Once::new();

fn said_once(once: &'static std::sync::Once, text: &'static str) {
    once.call_once(|| tracing::warn!("{text}"));
}

/// What became of a piece's bytes ([`go_up`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Went {
    /// On their way up. Or nothing to send: no bytes, or the piece is not
    /// the one that asked any more.
    Up,
    /// Not sent, for want of upload memory: the piece holds whatever its
    /// space held before.
    Nowhere,
    /// The system copy could not be read: zeros went up.
    Zeros,
}

/// How often bytes did not go up, by [`Went`]: without upload memory, and
/// as zeros. Release builds too: what the piece draws is missing or wrong.
static NOT_UP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Went {
    /// Whether [`make`] keeps the piece. The title makes a buffer once, when
    /// it loads the object, and only a vertex copy is filled again. So a
    /// piece made without its bytes draws nothing, or something else, until
    /// the title loads the object again. Given back, its buffer is served
    /// from title memory like one refused a piece: slower, and right.
    fn keeps(self, fall_back: bool) -> bool {
        self == Went::Up || !fall_back
    }

    /// Counts and says that `len` bytes of the system copy at `system` did
    /// not go up into the piece at `address`: the first time, the second,
    /// the fourth and so on.
    #[cold]
    fn say(self, address: u64, system: usize, len: usize) {
        let (count, what) = match self {
            Went::Up => return,
            Went::Nowhere => (&NOT_UP[0], "no upload memory; a buffer's bytes did not go up"),
            Went::Zeros => (&NOT_UP[1], "a buffer's bytes could not be read; zeros went up"),
        };
        let n = count.fetch_add(1, Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                n,
                piece = format_args!("{address:#x}"),
                system = format_args!("{system:#x}"),
                len,
                "pieces: {what} (said at 1, 2, 4, 8 ...)"
            );
        }
    }
}

/// `LARP_PIECES_FALL_BACK` (on unless `0`, `off` or `false`): a piece whose
/// bytes did not go up at its making is given back ([`Went::keeps`]). Off:
/// it is kept without them, as before. Read once.
fn fall_back() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::draw::opt_flag("LARP_PIECES_FALL_BACK"))
}

/// The title creates buffer object `object` (its vtable `vtable`, bind
/// `bind`) over `len` bytes of memory at `system` (`gbuf_create_resource`,
/// replaced by the front end). Memory in the arena gets a piece: its
/// address, which the object's +0x38 holds from now on, its bytes as they
/// are now on their way up. None for memory outside the arena, and
/// (counted) when the card or the range has no room or the bytes could not
/// go up: the buffer is then served from title memory as any other.
pub fn make(object: usize, vtable: usize, system: usize, len: usize, bind: u16) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    if !crate::pager::in_arena(system, len.max(1)) {
        // The object was made before, over memory in the arena, and not
        // ended since: that piece is not its any more.
        if let Some(s) = state().as_mut()
            && let Some(old) = s.by_object.get(&object).copied()
        {
            s.release(old, &LIVE);
            add(REMADE, 1);
        }
        return None;
    }
    let _zone = larp_tracy::zone!("pieces: made");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let kind = kind_of(vtable);
    let plen = (len as u64).max(1).next_multiple_of(UNIT);
    let (address, id) = {
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        s.settle();
        // The same object made again with no end between: its piece is
        // not the title's any more.
        if let Some(&old) = s.by_object.get(&object) {
            s.release(old, &LIVE);
            add(REMADE, 1);
        }
        #[cfg(feature = "diagnostics")]
        let meeting = s.meeting(system, system + len.max(1));
        #[cfg(feature = "diagnostics")]
        if !meeting.is_empty() {
            add(OVER_LIVE, 1);
            let twice: usize = meeting
                .iter()
                .filter_map(|a| s.pieces.get(a))
                .map(|p| (system + len).min(p.system + p.used).saturating_sub(system.max(p.system)))
                .max()
                .unwrap_or(0);
            add(OVER_BYTES, twice as u64);
            for old in &meeting {
                if let Some(p) = s.pieces.get(old) {
                    made_over(*old, p, s.next_id, object, vtable, system, len, bind);
                }
            }
        }
        let Some((slot, offset, span)) = s.room(plen) else {
            add(REFUSED, 1);
            return None;
        };
        let address = slot_address(slot) + offset;
        s.next_id += 1;
        let id = s.next_id;
        LIVE.insert(
            &mut s.pieces,
            address,
            Piece {
                id,
                slot,
                offset,
                len: plen,
                system,
                used: len,
                object,
                bind,
                kind,
                written: false,
                span: span.map(Arc::new),
                #[cfg(feature = "diagnostics")]
                bound: false,
            },
        );
        for part in system / REACH..=(system + len.max(1) - 1) / REACH {
            s.by_system.entry(part).or_default().push(address);
        }
        s.by_object.insert(object, address);
        (address, id)
    };
    add(MADE + kind as usize, 1);
    #[cfg(feature = "diagnostics")]
    made_bind(bind, kind, vtable);
    let went = go_up(address, id, system, len, 0);
    if !went.keeps(fall_back()) {
        if let Some(s) = state().as_mut() {
            s.give_back(address, id, &LIVE);
        }
        add(REFUSED, 1);
        return None;
    }
    add(MADE_BYTES, len as u64);
    #[cfg(feature = "diagnostics")]
    add(MADE_US, began.elapsed().as_micros() as u64);
    Some(address)
}

/// The piece made at `address` was not used after all (the title's
/// creation failed after it): released at once.
pub fn unmade(address: u64) {
    let mut g = state();
    if let Some(s) = g.as_mut() {
        s.release(address, &LIVE);
    }
}

/// The title ends buffer object `object`, whose memory is at `system`
/// (`gbuf_release`, before it runs): its piece is released. An object in
/// the arena with no piece is counted (one refused a piece, or one over a
/// piece's address: the compute graph's).
pub fn ended(object: usize, system: usize) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    match s.by_object.get(&object).copied() {
        Some(address) => {
            s.release(address, &LIVE);
            add(ENDED, 1);
        }
        None if crate::pager::in_arena(system, 1) => add(ENDED_NO_PIECE, 1),
        None => {}
    }
}

/// `len` bytes of the system copy at `system` go up to `at` bytes into the
/// piece `id` at `address`. Only publish if the same piece is still live
/// after preparing the upload.
fn go_up(address: u64, id: u64, system: usize, len: usize, at: u64) -> Went {
    if len == 0 {
        return Went::Up;
    }
    let mut reservation = reserve(&PENDING, &DRAINED, len as u64, || add(WAITS, 1));
    // Overlap fetching the source's first lines with the upload allocation.
    crate::safecopy::prefetch_range(system as *const u8, len);
    let upload = upload(len as u64);
    let Some((buffer, offset, data)) = upload else {
        add(NO_UPLOAD, 1);
        Went::Nowhere.say(address, system, len);
        return Went::Nowhere;
    };
    // SAFETY: the upload memory cut for these `len` bytes.
    let into = unsafe { std::slice::from_raw_parts_mut(data, len) };
    let (read, how) = read_system(system, into);
    match how {
        SystemRead::InPlace => add(IN_PLACE, 1),
        SystemRead::Faulted => add(IN_PLACE_FAULTED, 1),
        SystemRead::Guarded => {}
    }
    if !read {
        add(UNREADABLE, 1);
    }
    let g = state();
    let Some(s) = g.as_ref() else { return Went::Up };
    let Some(piece) = s.current(address, id) else { return Went::Up };
    let Some(destination) = s.buffers.get(&piece.slot) else { return Went::Up };
    let copy = crate::host::CopyUp {
        class: crate::host::CopyClass::Pieces,
        to: destination.resource.clone(),
        from: buffer,
        offset,
        at: piece.offset + at,
        len: len as u64,
    };
    // Do not let release or reuse intervene between validation and publication.
    reservation.publish(copy, piece.span.clone());
    drop(g);
    if read {
        return Went::Up;
    }
    Went::Zeros.say(address, system, len);
    Went::Zeros
}

/// `LARP_PIECES_READ_IN_PLACE` (on unless `0`, `off` or `false`): a
/// piece's system copy in the streaming allocator's arena is read where it
/// is ([`read_system`]). Off, through the guarded reader alone, as before.
/// Read once.
fn read_in_place() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::draw::opt_flag("LARP_PIECES_READ_IN_PLACE");
        if !on {
            tracing::info!("pieces: system copies are read through the kernel (LARP_PIECES_READ_IN_PLACE=0)");
        }
        on
    })
}

/// How a piece's system copy was read ([`read_system`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SystemRead {
    /// Copied where it is, with no call into the system.
    InPlace,
    /// The copy in place faulted, and the guarded reader was asked.
    Faulted,
    /// By the guarded reader alone (`crate::host::read_title`).
    Guarded,
}

/// The `into.len()` bytes of a piece's system copy at `system` into `into`
/// (upload memory of ours: written, never read). Whether every byte was
/// read, and how.
///
/// The system copy is memory of the streaming allocator's arena
/// (`crate::pager`): no heap committed at its reservation and no view the
/// runtime shows, so the guarded reader's copy in place refuses it and
/// every piece made went through the kernel (`ReadProcessMemory`: 0.36
/// CPU-ms a frame on the title's resource thread while a city streams in).
/// The arena is the pager's own reservation: its pages are committed
/// readable and writable or not committed at all, never a guard page. At a
/// piece's making and at a vertex copy's fill the title's thread is inside
/// the call that owns the chunk, so the pages are there, and the bytes are
/// copied where they are (`crate::safecopy::copy_known`). The pager may
/// still take a block back on another thread; the copy then faults, the
/// vectored handler returns it as failed, and the guarded reader is asked
/// as before: it reads through the kernel and writes every byte of `into`
/// again, or says the copy is not readable, which is the pager's contract
/// for an address gone stale. Outside the arena, and with
/// [`read_in_place`] off, the guarded reader alone.
///
/// A copy not all readable goes up as zeros, every byte of `into`: either
/// reader may have written part of it before it stopped, and the rest is
/// whatever the upload memory held before. The piece may still be live
/// (the read can fail for a page not there yet), and its upload is sent
/// all the same.
fn read_system(system: usize, into: &mut [u8]) -> (bool, SystemRead) {
    let in_arena = read_in_place() && crate::pager::in_arena(system, into.len());
    read_system_with(
        system,
        into,
        in_arena,
        |src, dst, len| {
            #[cfg(feature = "diagnostics")]
            crate::regions::read_any(src as usize, len);
            crate::safecopy::copy_known(src, dst, len)
        },
        crate::host::read_title,
    )
}

/// [`read_system`] with whether the copy lies in the arena and in place
/// reads are on (`in_arena`), the copy in place (`in_place`: source,
/// destination, bytes; false if it faulted, part of the destination
/// written) and the guarded reader (`guarded`).
fn read_system_with(
    system: usize,
    into: &mut [u8],
    in_arena: bool,
    in_place: impl FnOnce(*const u8, *mut u8, usize) -> bool,
    guarded: impl FnOnce(*const u8, &mut [u8]) -> bool,
) -> (bool, SystemRead) {
    let how = if !in_arena {
        SystemRead::Guarded
    } else if in_place(system as *const u8, into.as_mut_ptr(), into.len()) {
        return (true, SystemRead::InPlace);
    } else {
        SystemRead::Faulted
    };
    let read = guarded(system as *const u8, into);
    if !read {
        // Never part of a copy beside what the upload memory held before.
        into.fill(0);
    }
    (read, how)
}

/// Only queued bytes leave with a drain. Other producers may still be
/// preparing uploads outside both locks (#3009).
struct PendingUploads<R = ID3D12Resource, S = crate::sparse::Span> {
    copies: Vec<crate::host::CopyUp<R>>,
    // A resource reference alone cannot prevent an unsent mapping from
    // disappearing when a piece is released before the first drain.
    holds: Vec<Arc<S>>,
    preparing: u64,
    queued: u64,
}

impl<R, S> PendingUploads<R, S> {
    const fn new() -> Self {
        Self { copies: Vec::new(), holds: Vec::new(), preparing: 0, queued: 0 }
    }

    fn outstanding(&self) -> u64 {
        self.preparing.saturating_add(self.queued)
    }

    fn busy(&self, len: u64) -> bool {
        let pending = self.outstanding();
        pending != 0 && pending.saturating_add(len) > MOST
    }
}

/// Declared before the final table guard in go_up. A stale piece, failed
/// upload or unwind cancels the charge after releasing both locks.
struct PreparingGuard<'a, R, S> {
    pending: &'a Mutex<PendingUploads<R, S>>,
    drained: &'a Condvar,
    len: u64,
}

impl<R, S> PreparingGuard<'_, R, S> {
    fn publish(&mut self, copy: crate::host::CopyUp<R>, hold: Option<Arc<S>>) {
        debug_assert_eq!(self.len, copy.len);
        let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // Reserve both before appending either, so unwind cannot leave an
        // uncharged copy or a copy without its sparse mapping.
        p.copies.reserve(1);
        if let Some(span) = hold {
            p.holds.reserve(1);
            p.holds.push(span);
        }
        p.copies.push(copy);
        p.preparing -= self.len;
        p.queued += self.len;
        self.len = 0;
    }
}

impl<R, S> Drop for PreparingGuard<'_, R, S> {
    fn drop(&mut self) {
        if self.len != 0 {
            self.pending.lock().unwrap_or_else(|e| e.into_inner()).preparing -= self.len;
            self.drained.notify_all();
        }
    }
}

/// Waits, if upload bytes over the bound wait for a submission, until one
/// took them (at most a second, counted); then charges `len` as preparing.
fn reserve<'a, R, S>(
    pending: &'a Mutex<PendingUploads<R, S>>,
    drained: &'a Condvar,
    len: u64,
    on_wait: impl FnOnce(),
) -> PreparingGuard<'a, R, S> {
    let mut p = pending.lock().unwrap_or_else(|e| e.into_inner());
    if p.busy(len) {
        on_wait();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while p.busy(len) {
            let left = until.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                add(WAIT_TIMEOUTS, 1);
                break;
            }
            p = drained.wait_timeout(p, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
    p.preparing += len;
    PreparingGuard { pending, drained, len }
}

/// Settles finished releases unless another thread holds the piece table:
/// the drain never waits for it.
fn try_settle(table: &Mutex<Option<State>>) {
    let mut g = match table.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::WouldBlock) => return,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
    };
    if let Some(s) = g.as_mut() {
        s.settle();
    }
}

/// The copies waiting for the submission about to start (`Host::pieces_send`,
/// ahead of its lists): every copy published before the swap, even if
/// maintenance had to skip a busy piece table. Their sparse mappings are
/// retired with this submission (`crate::host::retire`), as the host
/// retires the copies' resources.
pub(crate) fn take() -> Vec<crate::host::CopyUp> {
    let mut copies = Vec::new();
    let mut holds = Vec::new();
    drain_into(&STATE, &PENDING, &DRAINED, &mut copies, &mut holds);
    if !holds.is_empty() {
        crate::host::retire(holds);
    }
    copies
}

fn drain_into<R, S>(
    table: &Mutex<Option<State>>,
    pending: &Mutex<PendingUploads<R, S>>,
    drained: &Condvar,
    copies: &mut Vec<crate::host::CopyUp<R>>,
    holds: &mut Vec<Arc<S>>,
) {
    debug_assert!(copies.is_empty() && holds.is_empty());
    try_settle(table);
    let bytes = {
        let mut p = pending.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::swap(copies, &mut p.copies);
        std::mem::swap(holds, &mut p.holds);
        std::mem::take(&mut p.queued)
    };
    if bytes != 0 {
        drained.notify_all();
    }
}

#[cfg(test)]
mod upload_tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    type Queue = PendingUploads<u64, ()>;

    fn copy(from: u64, len: u64) -> crate::host::CopyUp<u64> {
        crate::host::CopyUp { class: crate::host::CopyClass::Pieces, to: 42, from, offset: 0, at: 0, len }
    }

    #[test]
    fn submission_only_releases_queued_bytes_while_producer_prepares() {
        let pending = Mutex::new(Queue::new());
        let drained = Condvar::new();
        let slow = reserve(&pending, &drained, 192 << 20, || unreachable!());
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut fast = reserve(&pending, &drained, 64 << 20, || unreachable!());
                fast.publish(copy(1, 64 << 20), None);
                {
                    let p = pending.lock().unwrap();
                    assert_eq!(p.outstanding(), MOST);
                    assert!(p.busy(1));
                }
                let mut copies = Vec::new();
                for bytes in [64 << 20, 0] {
                    drain_into(&Mutex::new(None), &pending, &drained, &mut copies, &mut Vec::new());
                    assert_eq!(copies.drain(..).map(|c| c.len).sum::<u64>(), bytes);
                }
                let p = pending.lock().unwrap();
                assert_eq!(p.outstanding(), 192 << 20);
                assert!(!p.busy(64 << 20));
                assert!(p.busy((64 << 20) + 1));
                assert!(p.busy(u64::MAX));
            });
        });
        drop(slow);
        assert_eq!(pending.lock().unwrap().outstanding(), 0);
    }

    #[test]
    fn cancellation_wakes_blocked_producer_on_oom_and_unwind() {
        for reason in ["oom", "panic"] {
            let pending = Mutex::new(Queue::new());
            let drained = Condvar::new();
            let (waiting, ready) = mpsc::channel();
            let (done, woke) = mpsc::channel();
            std::thread::scope(|scope| {
                let guard = reserve(&pending, &drained, MOST, || unreachable!());
                scope.spawn(|| {
                    let _next = reserve(&pending, &drained, 1, || waiting.send(()).unwrap());
                    done.send(()).unwrap();
                });
                ready.recv_timeout(Duration::from_secs(2)).unwrap();
                let result = std::panic::catch_unwind(move || {
                    let _guard = guard;
                    if reason == "panic" {
                        panic!("cancel during preparation");
                    }
                });
                assert_eq!(result.is_err(), reason == "panic");
                woke.recv_timeout(Duration::from_millis(750)).unwrap();
            });
            let p = pending.lock().unwrap();
            assert_eq!((p.preparing, p.queued), (0, 0));
            assert!(p.copies.is_empty() && p.holds.is_empty());
        }
    }

    #[test]
    fn lone_oversize_and_soft_timeout_keep_later_batch_charged() {
        let pending = Mutex::new(Queue::new());
        let drained = Condvar::new();
        let slow = reserve(&pending, &drained, MOST + 1, || unreachable!());
        let mut copies = Vec::new();
        drain_into(&Mutex::new(None), &pending, &drained, &mut copies, &mut Vec::new());
        assert!(copies.is_empty());
        let start = Instant::now();
        let mut later = reserve(&pending, &drained, 1, || {});
        assert!(start.elapsed() >= Duration::from_secs(1));
        later.publish(copy(1, 1), None);
        drop(slow);
        assert_eq!(pending.lock().unwrap().outstanding(), 1);
        assert!(pending.lock().unwrap().busy(MOST));
        drain_into(&Mutex::new(None), &pending, &drained, &mut copies, &mut Vec::new());
        assert_eq!(copies[0].len, 1);
        assert_eq!(pending.lock().unwrap().outstanding(), 0);
    }

    #[test]
    fn paused_table_owner_cannot_block_ready_drain_and_late_publication() {
        let mut s = State::default();
        s.grace.flights.extend([(0, 1), (u64::MAX, 1)]);
        s.resting.push_back(Rest::Units(0, 0, 1, None));
        s.resting.push_back(Rest::Units(0, 1, 1, None));
        let table = Mutex::new(Some(s));
        let pending = Mutex::new(Queue::new());
        let drained = Condvar::new();
        reserve(&pending, &drained, 7, || unreachable!()).publish(copy(1, 7), None);
        let (sent, received) = mpsc::channel();
        std::thread::scope(|scope| {
            let mut late = reserve(&pending, &drained, 9, || unreachable!());
            let g = table.lock().unwrap();
            scope.spawn(|| {
                let mut copies = Vec::with_capacity(16);
                drain_into(&table, &pending, &drained, &mut copies, &mut Vec::new());
                sent.send(copies).unwrap();
            });
            // A blocking maintenance lock would time out here. Unwinding
            // releases the table before the scope joins its worker.
            let first = received.recv_timeout(Duration::from_secs(2)).unwrap();
            assert_eq!(first.len(), 1);
            assert_eq!((first[0].from, first[0].len), (1, 7));
            assert_eq!(g.as_ref().unwrap().resting.len(), 2);
            assert_eq!(pending.lock().unwrap().outstanding(), 9);
            late.publish(copy(2, 9), None);
            drop(g);
        });
        let mut copies = Vec::new();
        drain_into(&table, &pending, &drained, &mut copies, &mut Vec::new());
        assert_eq!(copies.len(), 1);
        assert_eq!((copies[0].from, copies[0].len), (2, 9));
        assert_eq!(pending.lock().unwrap().outstanding(), 0);
    }

    #[test]
    fn released_sparse_mapping_survives_reuse_and_fifo_drain_until_retirement() {
        let pending = Mutex::new(Queue::new());
        let drained = Condvar::new();
        let old = Arc::new(());
        let mapping = Arc::downgrade(&old);
        let new = Arc::new(());
        std::thread::scope(|scope| {
            scope.spawn(|| {
                reserve(&pending, &drained, 8, || unreachable!()).publish(copy(1, 8), Some(old.clone()));
            });
        });
        drop(old); // Last logical piece released and settled before the first drain.
        assert_eq!(mapping.strong_count(), 1);
        reserve(&pending, &drained, 4, || unreachable!()).publish(copy(2, 4), Some(new.clone()));
        assert_eq!(pending.lock().unwrap().queued, 12);
        let (mut copies, mut holds) = (Vec::new(), Vec::new());
        drain_into(&Mutex::new(None), &pending, &drained, &mut copies, &mut holds);
        assert_eq!(copies.iter().map(|c| (c.to, c.from, c.len)).collect::<Vec<_>>(), [(42, 1, 8), (42, 2, 4)]);
        assert_eq!(pending.lock().unwrap().outstanding(), 0);
        assert_eq!(holds.len(), 2);
        assert!(Arc::ptr_eq(&holds[1], &new));
        drop(copies);
        assert_eq!(mapping.strong_count(), 1);
        drop(holds); // Completion releases the retired batch.
        assert!(mapping.upgrade().is_none());
        assert_eq!(Arc::strong_count(&new), 1);
    }
}

/// The title finished writing a vertex copy whose vertex buffer uses `len`
/// bytes at `system` (`crate::streamed::filled`): those bytes of its pieces
/// go up again.
pub(crate) fn filled(system: usize, len: usize) {
    if RANGE[1].load(Relaxed) == 0 || len == 0 {
        return;
    }
    let found: smallvec::SmallVec<[(u64, u64, usize, usize, u64); 4]> = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        let (a, b) = (system, system + len);
        let meeting = s.meeting(a, b);
        meeting
            .into_iter()
            .filter_map(|address| {
                let p = s.pieces.get_mut(&address)?;
                #[cfg(feature = "diagnostics")]
                if p.bound {
                    add(FILLED_BOUND, 1);
                    p.bound = false;
                }
                let from = a.max(p.system);
                let to = b.min(p.system + p.used);
                (to > from).then(|| (address, p.id, from, to - from, (from - p.system) as u64))
            })
            .collect()
    };
    if found.is_empty() {
        add(FILLS_NO_PIECE, 1);
    }
    for (address, id, from, n, at) in found {
        go_up(address, id, from, n, at);
        add(FILLS, 1);
        add(FILL_BYTES, n as u64);
    }
}

/// The streaming allocator takes the memory `[system, system + len)` back
/// (`crate::pager`): the pieces whose system copies meet it are released.
pub(crate) fn released(system: usize, len: usize) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    for address in s.take_for_release(system, system + len.max(1)) {
        s.release(address, &LIVE);
        add(RELEASED, 1);
    }
}

#[cfg(test)]
mod system_read_tests {
    use super::*;

    fn source(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i ^ (i >> 8) ^ 0x5a) as u8).collect()
    }

    #[test]
    fn a_system_copy_in_the_arena_is_copied_where_it_is_and_the_kernel_is_not_asked() {
        let src = source(5000);
        let mut into = vec![0xccu8; src.len()];
        let how = read_system_with(
            src.as_ptr() as usize,
            &mut into,
            true,
            |from, to, len| {
                assert_eq!((from, len), (src.as_ptr(), src.len()));
                // SAFETY: the test's buffers, `len` bytes each.
                unsafe { std::ptr::copy_nonoverlapping(from, to, len) };
                true
            },
            |_, _| panic!("the guarded reader was asked for a copy read in place"),
        );
        assert_eq!(how, (true, SystemRead::InPlace));
        assert_eq!(into, src);
    }

    #[test]
    fn a_fault_in_place_asks_the_guarded_reader_which_writes_every_byte_again() {
        let src = source(5000);
        let mut into = vec![0xccu8; src.len()];
        let how = read_system_with(
            src.as_ptr() as usize,
            &mut into,
            true,
            |_, to, len| {
                // Part of the destination is written before the fault.
                // SAFETY: the test's destination, `len` bytes.
                unsafe { std::ptr::write_bytes(to, 0xee, len / 2) };
                false
            },
            |from, into| {
                // SAFETY: the test's source, as long as `into`.
                into.copy_from_slice(unsafe { std::slice::from_raw_parts(from, into.len()) });
                true
            },
        );
        assert_eq!(how, (true, SystemRead::Faulted));
        assert_eq!(into, src, "bytes written before the fault are left in the upload");
    }

    /// A copy that faults in place after part of it is written, with the
    /// guarded reader failing too after part of it: nothing of either part
    /// and nothing the upload memory held before is left, and the upload
    /// of the piece, still live, is published with zeros.
    #[test]
    fn a_copy_neither_reader_can_read_goes_up_as_zeros_for_a_piece_still_live() {
        let src = source(5000);
        // Upload memory used before.
        let mut into = vec![0xddu8; src.len()];
        let pending = Mutex::new(PendingUploads::<u64, ()>::new());
        let drained = Condvar::new();
        let mut reservation = reserve(&pending, &drained, src.len() as u64, || unreachable!());
        let how = read_system_with(
            src.as_ptr() as usize,
            &mut into,
            true,
            |from, to, len| {
                // SAFETY: the test's buffers, `len` bytes each.
                unsafe { std::ptr::copy_nonoverlapping(from, to, len / 2) };
                false
            },
            |_, into| {
                let part = into.len() / 4;
                into[..part].fill(0xee);
                false
            },
        );
        assert_eq!(how, (false, SystemRead::Faulted));
        assert_eq!(into, vec![0u8; src.len()], "part of a copy, or bytes of an earlier upload, would go up");
        // The piece is still live: its upload is published, as `go_up` does.
        let copy = crate::host::CopyUp { class: crate::host::CopyClass::Pieces, to: 42, from: 7, offset: 0, at: 0, len: src.len() as u64 };
        reservation.publish(copy, None);
        drop(reservation);
        let (mut copies, mut holds) = (Vec::new(), Vec::new());
        drain_into(&Mutex::new(None), &pending, &drained, &mut copies, &mut holds);
        assert_eq!(copies.iter().map(|c| (c.to, c.from, c.len)).collect::<Vec<_>>(), [(42, 7, src.len() as u64)]);
        assert_eq!(into, vec![0u8; src.len()]);
        // The guarded reader alone, failing after part of it: zeros too.
        into.fill(0xdd);
        let how = read_system_with(
            src.as_ptr() as usize,
            &mut into,
            false,
            |_, _, _| panic!("read in place outside the arena"),
            |_, into| {
                into[..100].fill(0xee);
                false
            },
        );
        assert_eq!(how, (false, SystemRead::Guarded));
        assert_eq!(into, vec![0u8; src.len()]);
    }

    #[test]
    fn outside_the_arena_or_switched_off_only_the_guarded_reader_reads() {
        let src = source(300);
        let mut into = vec![0u8; src.len()];
        for readable in [true, false] {
            let how = read_system_with(
                src.as_ptr() as usize,
                &mut into,
                false,
                |_, _, _| panic!("read in place outside the arena"),
                |from, into| {
                    assert_eq!(from, src.as_ptr());
                    into.copy_from_slice(&src);
                    readable
                },
            );
            assert_eq!(how, (readable, SystemRead::Guarded));
            // Readable: the bytes. Not: zeros, whatever the reader left.
            assert_eq!(into, if readable { src.clone() } else { vec![0u8; src.len()] });
        }
        // (No arena is open in a test process: the real reader goes the
        // same way.)
        into.fill(0);
        assert_eq!(read_system(src.as_ptr() as usize, &mut into), (true, SystemRead::Guarded));
        assert_eq!(into, src);
    }

    /// With the real copies on real pages, as the pager leaves them: read
    /// in place while committed; a page decommitted under the copy faults
    /// into the kernel's read, which fails without a crash; committed
    /// again, the next read is in place again.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn decommitted_pages_fault_into_the_kernels_read_and_the_next_copy_is_in_place_again() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const PAGE: usize = 4096;
        let real = |system: usize, into: &mut [u8]| {
            read_system_with(system, into, true, crate::safecopy::copy_known, crate::host::read_title)
        };
        // SAFETY: three pages of our own, reserved and committed.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!base.is_null());
        let src = source(3 * PAGE);
        // SAFETY: the pages just committed.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), base, src.len()) };
        let mut into = vec![0xccu8; 3 * PAGE];
        assert_eq!(real(base as usize, &mut into), (true, SystemRead::InPlace));
        assert_eq!(into, src);
        // An unaligned part that ends inside the last page.
        let mut part = vec![0u8; PAGE + 123];
        assert_eq!(real(base as usize + 1000, &mut part), (true, SystemRead::InPlace));
        assert_eq!(part, src[1000..1000 + PAGE + 123]);

        // The pager takes the middle page back.
        // SAFETY: a page of our allocation.
        assert_ne!(unsafe { VirtualFree(base.add(PAGE).cast(), PAGE, MEM_DECOMMIT) }, 0);
        assert_eq!(real(base as usize, &mut into), (false, SystemRead::Faulted));
        assert_eq!(into, vec![0u8; 3 * PAGE], "the page read before the fault is left in the upload");
        // What lies before the page is still read in place.
        let mut first = vec![0u8; PAGE];
        assert_eq!(real(base as usize, &mut first), (true, SystemRead::InPlace));
        assert_eq!(first, src[..PAGE]);

        // Committed again (zeros): readable in place.
        // SAFETY: the page decommitted above, inside our reservation.
        assert!(!unsafe { VirtualAlloc(base.add(PAGE).cast(), PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        assert_eq!(real(base as usize, &mut into), (true, SystemRead::InPlace));
        assert_eq!(into[..PAGE], src[..PAGE]);
        assert_eq!(into[PAGE..2 * PAGE], [0u8; PAGE]);
        assert_eq!(into[2 * PAGE..], src[2 * PAGE..]);
        // SAFETY: our whole allocation, released once.
        assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_size_for_selects_2mib_on_tight_and_honors_valid_overrides() {
        for (tight, default) in [(true, 2 << 20), (false, 4 << 20)] {
            assert_eq!(chunk_size_for(tight, None), default);
            for (raw, mib) in [("1", 1), ("2", 2), ("4", 4), (" 2 ", 2)] {
                let chunk = chunk_size_for(tight, parse_chunk_override(raw));
                assert_eq!(chunk, mib << 20);
                assert!(chunk.is_multiple_of(64 << 10) && LARGE.is_multiple_of(chunk));
            }
            for invalid in ["", "0", "3", "8", "16", "-1", "2MB"] {
                assert_eq!(parse_chunk_override(invalid), None);
                assert_eq!(chunk_size_for(tight, parse_chunk_override(invalid)), default);
            }
        }
    }

    #[test]
    fn upload_cursor_rechecks_after_racing_refill_and_preserves_alignment() {
        let mut bytes = vec![0_u8; UPLOAD as usize];
        let data = bytes.as_mut_ptr();
        let cursor = Mutex::new(None);
        let make = |buffer| Upload { buffer, data, used: 0 };
        let (buffer, offset, ptr) = cut_upload(&cursor, 17, || {
            let first = cut_upload(&cursor, 1, || Some(make(1))).unwrap();
            assert_eq!(first, (1, 0, data));
            Some(make(2))
        }).unwrap();
        assert_eq!((buffer, offset, ptr), (1, 16, data.wrapping_add(16)));
        assert_eq!(cursor.lock().unwrap().as_ref().unwrap().used, 48);
        cursor.lock().unwrap().as_mut().unwrap().used = UPLOAD - 16;
        assert!(cut_upload(&cursor, 17, || None).is_none());
        assert_eq!(cut_upload(&cursor, 16, || unreachable!()).unwrap().1, UPLOAD - 16);
        assert_eq!(cut_upload(&cursor, 1, || Some(make(3))).unwrap(), (3, 0, data));
    }

    #[test]
    fn late_submission_pins_geometry_until_its_own_fence() {
        let mut grace = RecordingGrace::default();
        grace.released(10, 2);
        grace.released(10, 2);
        grace.released(11, 3);
        assert_eq!(grace.ready(12, (60, 60)), 0);
        // A previously recorded list reached submission in the grace window.
        assert_eq!(grace.ready(13, (63, 60)), 0);
        assert_eq!(grace.ready(14, (70, 62)), 0);
        assert_eq!(grace.ready(15, (72, 63)), 2);
        assert_eq!(grace.ready(16, (80, 70)), 1);
        assert_eq!(grace.ready(17, (90, 90)), 0);
        grace.released(18, 8);
        assert_eq!(grace.ready(25, (95, 95)), 0);
        assert_eq!(grace.ready(26, (96, 96)), 1);
    }

    fn piece(address: u64, system: usize, used: usize) -> Piece {
        Piece {
            id: address,
            slot: 0,
            offset: address,
            len: (used as u64).max(1).next_multiple_of(UNIT),
            system,
            used,
            object: address as usize,
            bind: 0,
            kind: Kind::Placed,
            written: false,
            span: None,
            #[cfg(feature = "diagnostics")]
            bound: false,
        }
    }

    fn insert(s: &mut State, bounds: &LiveBounds, address: u64, system: usize, used: usize) {
        bounds.insert(&mut s.pieces, address, piece(address, system, used));
        s.by_object.insert(address as usize, address);
        for part in system / REACH..=(system + used.max(1) - 1) / REACH {
            s.by_system.entry(part).or_default().push(address);
        }
    }

    #[test]
    fn live_bounds_follow_both_edges_and_reopen_after_empty() {
        let mut s = State::default();
        let bounds = LiveBounds::new();
        assert!(!bounds.may_hold(0));
        for i in [4, 1, 8] {
            insert(&mut s, &bounds, i * UNIT, 0, 2 * UNIT as usize);
        }
        assert!(!bounds.may_hold(UNIT - 1));
        assert!(bounds.may_hold(UNIT));
        assert!(bounds.may_hold(10 * UNIT - 1));
        assert!(!bounds.may_hold(10 * UNIT));
        assert!(bounds.may_hold(3 * UNIT) && s.at(3 * UNIT).is_none());
        for i in [1, 8, 8] {
            bounds.remove(&mut s.pieces, i * UNIT);
        }
        assert_eq!(bounds.count.load(Relaxed), 1);
        assert!(!bounds.may_hold(4 * UNIT - 1));
        assert!(!bounds.may_hold(6 * UNIT));
        bounds.remove(&mut s.pieces, 4 * UNIT);
        assert!(!bounds.may_hold(4 * UNIT));
        insert(&mut s, &bounds, 0, 0, 0);
        assert!(bounds.may_hold(UNIT - 1));
        assert!(!bounds.may_hold(UNIT));
    }

    #[test]
    fn concurrent_edge_churn_never_rejects_a_live_piece() {
        let bounds = LiveBounds::new();
        let mut s = State::default();
        insert(&mut s, &bounds, 4 * UNIT, 0, 1);
        let table = Mutex::new(s);
        let start = std::sync::Barrier::new(6);
        std::thread::scope(|scope| {
            for i in 1..=6 {
                let (table, bounds, start) = (&table, &bounds, &start);
                scope.spawn(move || {
                    start.wait();
                    for _ in 0..512 {
                        let at = i * UNIT;
                        if i != 4 {
                            bounds.insert(&mut table.lock().unwrap().pieces, at, piece(at, 0, 1));
                        }
                        assert!(bounds.may_hold(at));
                        assert!(bounds.may_hold(at + UNIT - 1));
                        assert!(bounds.may_hold(4 * UNIT));
                        assert!(!bounds.may_hold(7 * UNIT));
                        if i != 4 {
                            let mut s = table.lock().unwrap();
                            bounds.remove(&mut s.pieces, at).unwrap();
                        }
                    }
                });
            }
        });
        assert_eq!(bounds.count.load(Relaxed), 1);
        assert!(!bounds.may_hold(4 * UNIT - 1));
        assert!(!bounds.may_hold(5 * UNIT));
    }

    #[test]
    fn spanning_piece_meets_partial_queries_once_and_mutation_respects_gaps() {
        let mut s = State::default();
        let bounds = LiveBounds::new();
        insert(&mut s, &bounds, UNIT, 100, 5 * REACH);
        let next = 8 * REACH as u64;
        insert(&mut s, &bounds, next, 3 * REACH, 0);
        let found = s.meeting(2 * REACH + 17, 5 * REACH);
        assert_eq!(found.as_slice(), [UNIT, next]);
        assert!(!found.spilled());
        let end = UNIT + 5 * REACH as u64;
        s.at_mut(end - 1).unwrap().written = true;
        assert!(s.at(UNIT).unwrap().1.written);
        assert!(s.at_mut(end).is_none());
        assert!(!s.at_mut(next).unwrap().written);
    }

    #[test]
    fn a_piece_made_without_its_bytes_is_not_kept() {
        for went in [Went::Up, Went::Nowhere, Went::Zeros] {
            assert_eq!(went.keeps(true), went == Went::Up);
            assert!(went.keeps(false), "off: kept as before");
        }
    }

    #[test]
    fn only_the_piece_that_was_made_is_given_back() {
        let mut s = State::default();
        let bounds = LiveBounds::new();
        insert(&mut s, &bounds, UNIT, 0, 4096);
        insert(&mut s, &bounds, 32 * UNIT, 4096, 4096);
        // (The tests' pieces have their address for an id.)
        s.give_back(UNIT, 32 * UNIT, &bounds);
        s.give_back(2 * UNIT, 2 * UNIT, &bounds);
        assert_eq!((s.pieces.len(), s.resting.len()), (2, 0));
        s.give_back(UNIT, UNIT, &bounds);
        assert!(s.at(UNIT).is_none() && s.at(32 * UNIT).is_some());
        assert_eq!((s.by_object.len(), s.resting.len()), (1, 1));
        // Its space rests like any released piece's: recorded lists may name it.
        assert_eq!(s.by_system[&0], [32 * UNIT]);
        s.give_back(UNIT, UNIT, &bounds);
        assert_eq!(s.resting.len(), 1);
    }

    #[test]
    fn whole_pages_are_taken_once_in_address_order() {
        let mut s = State::default();
        let bounds = LiveBounds::new();
        insert(&mut s, &bounds, 3 * UNIT, REACH - 1, 2);
        insert(&mut s, &bounds, UNIT, 2 * REACH - 1, 2);
        insert(&mut s, &bounds, 2 * UNIT, 2 * REACH, 0);
        insert(&mut s, &bounds, 4 * UNIT, 3 * REACH, 1);
        let expected = s.meeting(REACH, 3 * REACH);
        assert_eq!(expected.as_slice(), [UNIT, 2 * UNIT, 3 * UNIT]);
        let taken = s.take_for_release(REACH, 3 * REACH);
        assert_eq!(taken, expected.as_slice());
        assert!(!s.by_system.contains_key(&1));
        assert!(!s.by_system.contains_key(&2));
        assert_eq!(s.by_system[&0], [3 * UNIT]);
        for address in taken {
            s.release(address, &bounds);
        }
        assert!(!s.by_system.contains_key(&0));
        assert_eq!(s.by_system[&3], [4 * UNIT]);
        assert_eq!(s.by_object.len(), 1);
        let units: Vec<_> = s
            .resting
            .iter()
            .map(|rest| match rest {
                Rest::Units(_, first, _, _) => *first,
                Rest::Own(_) => panic!("expected a piece of the shared buffer"),
            })
            .collect();
        assert_eq!(units, [1, 2, 3]);
    }

    #[test]
    fn partial_page_release_preserves_unrelated_pieces() {
        let mut s = State::default();
        let bounds = LiveBounds::new();
        insert(&mut s, &bounds, UNIT, 0, 4096);
        insert(&mut s, &bounds, 32 * UNIT, 4096, 4096);
        insert(&mut s, &bounds, 64 * UNIT, 8192, 4096);
        assert_eq!(s.take_for_release(0, 4096), [UNIT]);
        assert_eq!(s.take_for_release(8192, REACH), [64 * UNIT]);
        assert_eq!(s.take_for_release(4096, 8192), [32 * UNIT]);
        assert_eq!(s.by_system[&0], [UNIT, 32 * UNIT, 64 * UNIT]);
    }

    #[test]
    fn dense_and_empty_pages_select_the_same_pieces_as_meeting() {
        let mut s = State::default();
        let bounds = LiveBounds::new();
        for i in (0..2048).rev() {
            insert(&mut s, &bounds, (i as u64 + 1) * UNIT, REACH + 32 * i, 32);
        }
        let expected = s.meeting(0, 3 * REACH);
        assert_eq!(expected.len(), 2048);
        assert_eq!(s.take_for_release(0, 3 * REACH), expected.as_slice());
        assert!(s.by_system.is_empty());
        for address in expected {
            s.release(address, &bounds);
        }
        assert_eq!(s.resting.len(), 2048);
        assert!(s.take_for_release(0, 3 * REACH).is_empty());
    }
}

/// The host copy object of the buffer that holds `address`, a piece's
/// address (`crate::shadow` `found`, before anything else); None outside the
/// range or in a slot with no buffer.
#[track_caller]
pub(crate) fn answer(address: u64) -> Option<Arc<Shadow>> {
    if !holds(address, 1) {
        return None;
    }
    let shadow = SHADOWS.read().unwrap_or_else(|e| e.into_inner()).get(slot_of(address) as usize)?.clone();
    #[cfg(feature = "diagnostics")]
    {
        ANSWERED.note(std::panic::Location::caller(), 1);
        if let Some(s) = state().as_mut()
            && let Some(p) = s.at_mut(address)
        {
            p.bound = true;
        }
    }
    shadow
}

/// Diagnostics: an address of the arena reached the card with no piece
/// behind it (`crate::shadow` `found`): answered as any title memory, and
/// counted with its asker.
#[cfg(feature = "diagnostics")]
pub(crate) fn arena_asked(address: u64, at: &'static std::panic::Location<'static>) {
    ARENA_ASKERS.note(at, 1);
    let mut first = FIRST_ARENA.lock().unwrap_or_else(|e| e.into_inner());
    if first.len() < 8 && !first.contains(&(address >> 16)) {
        first.push(address >> 16);
    }
}

/// The system copy of piece address `address`: where the CPU finds the
/// bytes the piece was made from. None for an address with no live piece.
pub fn system(address: u64) -> Option<u64> {
    if !LIVE.may_hold(address) {
        return None;
    }
    let g = state();
    let (a, p) = g.as_ref()?.at(address)?;
    Some(p.system as u64 + (address - a))
}

/// Who reads at an address it was given ([`readable`]).
#[derive(Clone, Copy)]
pub(crate) enum Reader {
    /// A fill of constants or of a list's scratch memory (`HostList::defer_fill`).
    Fill = 0,
    /// A table's constant view off 256 bytes inside a piece (`crate::draw`).
    Constants = 1,
    /// Rectangle expansion (`crate::draw`).
    Rects = 2,
    /// The ray-tracing input's vertex header (`crate::rt`).
    Header = 3,
    /// The packed indices of format 53 (`crate::bvh`).
    PackedIndices = 4,
    /// A `Map` of a resource object at a piece (`crate::resource`).
    Map = 5,
}

#[cfg(feature = "diagnostics")]
const READERS: [&str; 6] = ["fills", "constant views", "rectangles", "vertex headers", "packed indices", "maps"];

/// Where the layer reads `[at, at + len)` (an address it was given): a
/// piece's system copy for a piece's address (counted by reader, and apart
/// where a program was declared to write the piece: its bytes on the card
/// are not the system copy's), else `at`.
pub(crate) fn readable(at: u64, len: u64, reader: Reader) -> u64 {
    if !holds(at, len) {
        return at;
    }
    if !LIVE.may_hold(at) {
        add(READ_NO_PIECE, 1);
        return at;
    }
    let g = state();
    let Some((a, p)) = g.as_ref().and_then(|s| s.at(at)) else {
        add(READ_NO_PIECE, 1);
        return at;
    };
    add(READS + reader as usize, 1);
    if p.written {
        add(READS_WRITTEN + reader as usize, 1);
    }
    p.system as u64 + (at - a)
}

/// [`readable`] for a piece no program was declared to write: None for
/// the address of one that was (its bytes on the card are not the system
/// copy's).
pub(crate) fn readable_unwritten(at: u64, len: u64, reader: Reader) -> Option<u64> {
    if !holds(at, len) {
        return Some(at);
    }
    if !LIVE.may_hold(at) {
        add(READ_NO_PIECE, 1);
        return Some(at);
    }
    let g = state();
    let Some((a, p)) = g.as_ref().and_then(|s| s.at(at)) else {
        add(READ_NO_PIECE, 1);
        return Some(at);
    };
    if p.written {
        return None;
    }
    add(READS + reader as usize, 1);
    Some(p.system as u64 + (at - a))
}

/// Shaders were declared to write `[address, address + len)`, piece
/// addresses (`Shadow::gpu_writes`): the piece is the GPU's from now on.
/// Counted by asker, kind and bind.
#[track_caller]
pub(crate) fn gpu_written(address: u64, len: u64) {
    if !LIVE.may_hold(address) {
        add(WRITES_NO_PIECE, 1);
        return;
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    let Some(p) = s.at_mut(address) else {
        add(WRITES_NO_PIECE, 1);
        return;
    };
    p.written = true;
    #[cfg(feature = "diagnostics")]
    {
        WRITERS.note(std::panic::Location::caller(), 1);
        add(WRITES + p.kind as usize, 1);
        add(WRITE_BYTES, len);
        let bind = p.bind;
        drop(g);
        let mut binds = WRITE_BINDS.lock().unwrap_or_else(|e| e.into_inner());
        *binds.entry(bind).or_default() += 1;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = len;
}

/// A write the layer would make itself at a piece's address.
#[derive(Clone, Copy)]
pub(crate) enum Refused {
    /// The ray-tracing post-build size (`crate::rt`).
    PostBuild = 0,
    /// A list's write of a value (`crate::list` `defer_write_on`).
    ListWrite = 1,
    /// A title copy made in memory, to or from a piece (`crate::host`
    /// `copy_mapped`).
    TitleCopy = 2,
}

const REFUSALS: [&str; 3] = ["post-build sizes", "list writes", "title copies in memory"];

/// A write at a piece's address is refused: counted, the first of each
/// kind said.
pub(crate) fn refused(what: Refused, at: u64, len: u64) {
    add(REFUSED_WRITES + what as usize, 1);
    static SAID: [std::sync::Once; 3] = [const { std::sync::Once::new() }; 3];
    SAID[what as usize].call_once(|| {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            len,
            "pieces: a write of the layer's own at a piece's address is refused ({}; said once per kind, counted)",
            REFUSALS[what as usize]
        )
    });
}

/// A write of ours into title memory the layer makes for the card's work.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
pub(crate) enum Ours {
    /// A list's bottom-of-pipe write (`crate::queue`).
    BottomOfPipe = 0,
    /// A title copy carried out in memory (`crate::host` `copy_mapped`).
    TitleCopy = 1,
}

/// Diagnostics: a write of ours into `[at, at + len)` that meets a live
/// piece's system copy is counted (none expected: the piece does not see
/// it).
#[cfg(feature = "diagnostics")]
pub(crate) fn ours(at: usize, len: usize, kind: Ours) {
    if RANGE[1].load(Relaxed) == 0 || !crate::pager::in_arena(at, len.max(1)) {
        return;
    }
    let meets = state().as_ref().is_some_and(|s| !s.meeting(at, at + len.max(1)).is_empty());
    if meets {
        add(OURS + kind as usize, 1);
    }
}

/// The compute graph's source object `object` (`gbuf_uav_alias_slot_create_q`,
/// replaced by the front end) asks for `size` bytes over its buffer: its
/// piece's address, the memory the title's new buffer is made at. None
/// (counted) for a source with no piece; a size past the piece's end is
/// counted and the piece's address given.
pub fn alias_source(object: usize, size: u64) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    let g = state();
    let s = g.as_ref()?;
    let Some(&address) = s.by_object.get(&object) else {
        add(ALIAS_NO_PIECE, 1);
        return None;
    };
    if s.pieces.get(&address).is_some_and(|p| size > p.len) {
        add(ALIAS_PAST_END, 1);
    }
    Some(address)
}

/// Diagnostics: the ray-tracing input reads the 32 bytes before the vertex
/// buffer at `vb` from `header` (`crate::rt`): counted when `vb` is a
/// piece's and the header lies outside that piece (the format's header is
/// shorter than the input reads).
pub(crate) fn header(header: u64, vb: u64) {
    if !holds(vb, 1) {
        return;
    }
    let g = state();
    let Some(s) = g.as_ref() else { return };
    let same = s.at(vb).is_some_and(|(&start, p)| header >= start && header - start < p.len.max(UNIT));
    if !same {
        add(HEADER_OUTSIDE, 1);
    }
}

// ---- counts (diagnostics) ----

mod at {
    pub(super) const MADE: usize = 0; // by kind, 3
    pub(super) const MADE_BYTES: usize = 3;
    #[cfg(feature = "diagnostics")]
    pub(super) const MADE_US: usize = 4;
    #[cfg(feature = "diagnostics")]
    pub(super) const OVER_LIVE: usize = 5;
    pub(super) const REFUSED: usize = 6;
    pub(super) const NO_SLOT: usize = 7;
    pub(super) const NO_BUFFER: usize = 8;
    pub(super) const LARGE_MADE: usize = 9;
    pub(super) const OWN_MADE: usize = 10;
    pub(super) const RELEASED: usize = 11;
    pub(super) const SETTLED: usize = 12;
    pub(super) const FILLS: usize = 13;
    pub(super) const FILL_BYTES: usize = 14;
    pub(super) const FILLS_NO_PIECE: usize = 15;
    #[cfg(feature = "diagnostics")]
    pub(super) const FILLED_BOUND: usize = 16;
    pub(super) const NO_UPLOAD: usize = 17;
    pub(super) const UNREADABLE: usize = 18;
    pub(super) const WAITS: usize = 19;
    pub(super) const WAIT_TIMEOUTS: usize = 20;
    pub(super) const READS: usize = 21; // by reader, 6
    pub(super) const READS_WRITTEN: usize = 27; // by reader, 6
    pub(super) const READ_NO_PIECE: usize = 33;
    #[cfg(feature = "diagnostics")]
    pub(super) const WRITES: usize = 34; // by kind, 3
    #[cfg(feature = "diagnostics")]
    pub(super) const WRITE_BYTES: usize = 37;
    pub(super) const WRITES_NO_PIECE: usize = 38;
    pub(super) const REFUSED_WRITES: usize = 39; // by kind, 3
    #[cfg(feature = "diagnostics")]
    pub(super) const OURS: usize = 42; // by kind, 2
    pub(super) const ALIAS_NO_PIECE: usize = 44;
    pub(super) const ALIAS_PAST_END: usize = 45;
    pub(super) const HEADER_OUTSIDE: usize = 46;
    #[cfg(feature = "diagnostics")]
    pub(super) const VERTEX_CONSTANT: usize = 47;
    pub(super) const UPLOADED: usize = 48;
    pub(super) const UPLOADED_BYTES: usize = 49;
    pub(super) const REMADE: usize = 50;
    #[cfg(feature = "diagnostics")]
    pub(super) const OVER_BYTES: usize = 51;
    pub(super) const ENDED: usize = 52;
    pub(super) const ENDED_NO_PIECE: usize = 53;
    pub(super) const COPY_WAITS: usize = 54;
    pub(super) const RECTS_GONE: usize = 55;
    pub(super) const IN_PLACE: usize = 56;
    pub(super) const IN_PLACE_FAULTED: usize = 57;
    pub(super) const COUNTS: usize = 58;
}
use at::*;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// The copy queue was told to wait for tile mappings of the pieces'
/// buffers before a submission's copies (`Host::copies_behind_tiles`).
pub(crate) fn copies_waited() {
    add(COPY_WAITS, 1);
}

/// The rectangle expansion found a piece's system copy gone at submission
/// (`crate::draw`): its vertices were zeroed.
pub(crate) fn rects_gone() {
    add(RECTS_GONE, 1);
}

/// The copies a submission sent up (`Host::pieces_send`).
pub(crate) fn sent(copies: &[crate::host::CopyUp]) {
    add(UPLOADED, copies.len() as u64);
    add(UPLOADED_BYTES, copies.iter().map(|c| c.len).sum());
}

/// Counts by where in our code they were asked: the place (a `&'static
/// Location` as an address, 0 while free) and its count. No lock.
#[cfg(feature = "diagnostics")]
struct Askers([(AtomicUsize, AtomicU64); 32]);

#[cfg(feature = "diagnostics")]
impl Askers {
    const fn new() -> Askers {
        Askers([const { (AtomicUsize::new(0), AtomicU64::new(0)) }; 32])
    }

    fn note(&self, at: &'static std::panic::Location<'static>, n: u64) {
        let key = std::ptr::from_ref(at) as usize;
        for slot in &self.0 {
            let held = slot.0.load(Relaxed);
            let ours = held == key
                || (held == 0 && slot.0.compare_exchange(0, key, Relaxed, Relaxed).map_or_else(|now| now == key, |_| true));
            if ours {
                slot.1.fetch_add(n, Relaxed);
                return;
            }
        }
    }

    /// The counts since the last take, largest first, as "where n".
    fn take(&self, frames: f64) -> (f64, String) {
        let mut v: Vec<(String, u64)> = self
            .0
            .iter()
            .filter_map(|slot| {
                let (key, n) = (slot.0.load(Relaxed), slot.1.swap(0, Relaxed));
                // SAFETY: a key is the address of the `&'static Location` it was stored from.
                (key != 0 && n > 0).then(|| (unsafe { &*(key as *const std::panic::Location<'static>) }.to_string(), n))
            })
            .collect();
        v.sort_by(|x, y| y.1.cmp(&x.1));
        let all = v.iter().map(|a| a.1).sum::<u64>() as f64 / frames;
        let named = v.iter().take(8).map(|(at, n)| format!("{at} {:.1}", *n as f64 / frames)).collect::<Vec<_>>().join(", ");
        (all, named)
    }
}

#[cfg(feature = "diagnostics")]
static ANSWERED: Askers = Askers::new();
#[cfg(feature = "diagnostics")]
static ARENA_ASKERS: Askers = Askers::new();
#[cfg(feature = "diagnostics")]
static WRITERS: Askers = Askers::new();
/// The first 64 KiB blocks of the arena asked for with no piece since the
/// last line.
#[cfg(feature = "diagnostics")]
static FIRST_ARENA: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Pieces made by bind bit, since the last line.
#[cfg(feature = "diagnostics")]
static BIND_BITS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Shader writes declared by the piece's bind, since the last line.
#[cfg(feature = "diagnostics")]
static WRITE_BINDS: Mutex<BTreeMap<u16, u64>> = Mutex::new(BTreeMap::new());
/// The classes of the pieces of kind "other" seen, each named once.
#[cfg(feature = "diagnostics")]
static OTHER_CLASSES: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Diagnostics, since the start: buffer objects made over bytes of a live
/// piece, by whether the bytes are the first object's exactly or only meet
/// them, and by whether the first object's header is still as it was made.
#[cfg(feature = "diagnostics")]
static OVER: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The first of them, named.
#[cfg(feature = "diagnostics")]
static OVER_NAMED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Diagnostics: buffer object `object` is made over bytes of the live
/// piece `old` at `address`: counted by what the two are, the first 24
/// named with the title's chain at the second making. A live piece's
/// object was not ended by the title (`ended`); whether it is still there
/// is read from its header: its memory (+0x18) the piece's system copy
/// and, unless it is a constant buffer (whose +0x38 is a view record), its
/// +0x38 the piece's address. A header that changed is a placed object
/// whose chunk was used again with no end.
#[cfg(feature = "diagnostics")]
#[allow(clippy::too_many_arguments)]
fn made_over(address: u64, old: &Piece, made: u64, object: usize, vtable: usize, system: usize, len: usize, bind: u16) {
    let word = |at: usize| {
        let mut held = [0u8; 8];
        crate::host::read_title((old.object + at) as *const u8, &mut held).then(|| u64::from_le_bytes(held))
    };
    let as_made = word(0x18) == Some(old.system as u64) && (old.bind & 4 != 0 || word(0x38) == Some(address));
    let same_bytes = old.system == system && old.used == len;
    let case = usize::from(!same_bytes) * 2 + usize::from(!as_made);
    OVER[case].fetch_add(1, Relaxed);
    static NAMED: AtomicU64 = AtomicU64::new(0);
    if NAMED.fetch_add(1, Relaxed) < 24 {
        OVER_NAMED.lock().unwrap_or_else(|e| e.into_inner()).push(format!(
            "first: object {:#x} {:?} bind {:#x} memory {:#x}+{:#x} made {} makings ago, its header {}; second: \
             object {object:#x} {:?} bind {bind:#x} memory {system:#x}+{len:#x}; by {}",
            old.object,
            old.kind,
            old.bind,
            old.system,
            old.used,
            made.saturating_sub(old.id),
            if as_made { "as it was made" } else { "changed" },
            kind_of(vtable),
            crate::writers::chain_text(&crate::writers::title_chain()),
        ));
    }
}

/// Diagnostics: a piece made with bind `bind`: counted by bit; one with a
/// vertex or index bit and the constant-buffer bit (its +0x38 a record,
/// which the rewritten loads would bind as an address) is named once; a
/// class of kind "other" is named once.
#[cfg(feature = "diagnostics")]
fn made_bind(bind: u16, kind: Kind, vtable: usize) {
    for (bit, n) in BIND_BITS.iter().enumerate() {
        if bind >> bit & 1 != 0 {
            n.fetch_add(1, Relaxed);
        }
    }
    if bind & 3 != 0 && bind & 4 != 0 {
        add(VERTEX_CONSTANT, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                bind = format_args!("{bind:#x}"),
                vtable = format_args!("{vtable:#x}"),
                "pieces: a buffer with a vertex or index bind and the constant-buffer bit has a piece; its +0x38 is a \
                 view record, which the root view loads take for an address (said once; counted)"
            )
        });
    }
    if kind == Kind::Other {
        let mut seen = OTHER_CLASSES.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&vtable) {
            seen.push(vtable);
            tracing::debug!(
                vtable = format_args!("{vtable:#x}"),
                bind = format_args!("{bind:#x}"),
                "pieces: a piece of a buffer object of another class than placed buffers and vertex buffers (said once \
                 per class)"
            );
        }
    }
}

/// The frame lines (diagnostics), with the range open.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let c: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let mb = |i: usize| c[i] as f64 / 1e6 / frames;
    let (live, live_bytes, large, own, resting, waiting) = state().as_ref().map_or((0, 0, 0, 0, 0, 0), |s| {
        (
            s.pieces.len(),
            s.pieces.values().map(|p| p.len).sum::<u64>(),
            s.buffers.values().filter(|b| b.free.is_some()).count(),
            s.buffers.values().filter(|b| b.free.is_none()).count(),
            s.resting.len(),
            PENDING.lock().unwrap_or_else(|e| e.into_inner()).outstanding(),
        )
    });
    tracing::debug!(
        "  pieces per frame: made {:.2} placed, {:.2} vertex copies, {:.2} other ({:.2} MB, {:.2} ms on the making \
         threads); vertex copies' fills {:.2} ({:.3} MB), fills with no piece {:.2}; copies sent up {:.2} ({:.2} MB); \
         released by the allocator {:.2}, at their object's end {:.2} (ends of objects in the arena with no piece \
         {:.2}), at their object's making again {:.2}; spaces free again once the submissions started at their \
         release finished {:.2}; buffer objects made over bytes a live piece has {:.2} ({:.3} MB of such bytes); large \
         buffers made {:.3}, own buffers made {:.3}; now \
         {live} pieces ({} MB), {large} large buffers, {own} own buffers, {resting} spaces waiting, {:.1} MB up \
         waiting; refused (served from title memory) {}: no slot {}, no buffer {}; upload memory refused {}, reads \
         not all there {}, system copies read in place {:.2} (of them faulted and read through the kernel {}), waits \
         for upload memory {:.2} ({:.2} gave up after 1 s)",
        per(MADE),
        per(MADE + 1),
        per(MADE + 2),
        mb(MADE_BYTES),
        c[MADE_US] as f64 / 1e3 / frames,
        per(FILLS),
        mb(FILL_BYTES),
        per(FILLS_NO_PIECE),
        per(UPLOADED),
        mb(UPLOADED_BYTES),
        per(RELEASED),
        per(ENDED),
        per(ENDED_NO_PIECE),
        per(REMADE),
        per(SETTLED),
        per(OVER_LIVE),
        mb(OVER_BYTES),
        per(LARGE_MADE),
        per(OWN_MADE),
        live_bytes >> 20,
        waiting as f64 / 1e6,
        c[REFUSED],
        c[NO_SLOT],
        c[NO_BUFFER],
        c[NO_UPLOAD],
        c[UNREADABLE],
        per(IN_PLACE) + per(IN_PLACE_FAULTED),
        c[IN_PLACE_FAULTED],
        per(WAITS),
        per(WAIT_TIMEOUTS),
    );
    let n = crate::sparse::counts(crate::sparse::Class::Geometry);
    let mib = |b: u64| b as f64 / (1 << 20) as f64;
    // What the live pieces would hold with memory in steps of each size:
    // the steps any piece lies on (the pieces are in address order).
    const STEPS: [u64; 5] = [64 << 10, 256 << 10, 1 << 20, CHUNK_TIGHT, CHUNK_NORMAL];
    let on_steps = state().as_ref().map_or([0; STEPS.len()], |s| {
        let mut held = [0u64; STEPS.len()];
        let mut next = [0u64; STEPS.len()];
        for (&address, p) in &s.pieces {
            for (i, step) in STEPS.iter().enumerate() {
                let first = (address / step).max(next[i]);
                let end = (address + p.len).div_ceil(*step);
                if end > first {
                    held[i] += (end - first) * step;
                    next[i] = end;
                }
            }
        }
        held
    });
    tracing::debug!(
        "  pieces, the large buffers as reserved buffers with memory where pieces lie (tiled resources tier {}; from \
         tier 2): {} alive ({:.0} MB reserved, {:.1} MB with memory in {} chunks of {} MiB mapped); per frame: chunks mapped \
         {:.2}, unmapped {:.2}, the copy queue told to wait for mappings {:.2}; since the start: pieces refused for \
         want of a chunk's memory {} (expected 0), large buffers made whole instead {}; the live pieces lie on {:.0} \
         MB in steps of 64 KiB, {:.0} of 256 KiB, {:.0} of 1 MiB, {:.0} of 2 MiB, {:.0} of 4 MiB (own buffers with them)",
        n.tier,
        n.buffers,
        mib(n.reserved),
        mib(n.held),
        n.mapped,
        chunk_size() >> 20,
        n.maps as f64 / frames,
        n.unmaps as f64 / frames,
        per(COPY_WAITS),
        n.refused,
        n.whole,
        mib(on_steps[0]),
        mib(on_steps[1]),
        mib(on_steps[2]),
        mib(on_steps[3]),
        mib(on_steps[4]),
    );
    let (answered, answerers) = ANSWERED.take(frames);
    let (arena, arena_askers) = ARENA_ASKERS.take(frames);
    let first: Vec<u64> = std::mem::take(&mut *FIRST_ARENA.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::debug!(
        "  pieces per frame, lookups answered from pieces {answered:.0} ({answerers}; a bind kept by a draw's memo or \
         a staged view asks once); arena addresses with no piece \
         answered as title memory {arena:.1} ({arena_askers}; the first blocks: {})",
        first.iter().map(|b| format!("{:#x}", b << 16)).collect::<Vec<_>>().join(", "),
    );
    let (writes, writers) = WRITERS.take(frames);
    let binds: BTreeMap<u16, u64> = std::mem::take(&mut *WRITE_BINDS.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::debug!(
        "  pieces per frame, shader writes declared into pieces {writes:.2} ({writers}; {:.2} MB), by kind {}, by bind \
         {}; into the range with no piece {:.2}",
        mb(WRITE_BYTES),
        KINDS.iter().enumerate().map(|(i, k)| format!("{k} {:.2}", per(WRITES + i))).collect::<Vec<_>>().join(", "),
        binds.iter().map(|(b, n)| format!("{b:#x} {:.2}", *n as f64 / frames)).collect::<Vec<_>>().join(", "),
        per(WRITES_NO_PIECE),
    );
    tracing::debug!(
        "  pieces per frame, the layer's reads at a piece's address, from its system copy: {}; of pieces a program was \
         declared to write (the card's bytes differ): {}; at an address of the range with no piece {:.2}; rectangles \
         whose system copy was gone at submission (not drawn) {:.2}; writes of ours refused (expected 0): {}; \
         writes of ours into a live piece's system copy (expected 0): bottom-of-pipe \
         {:.2}, title copies {:.2}",
        READERS.iter().enumerate().map(|(i, r)| format!("{r} {:.2}", per(READS + i))).collect::<Vec<_>>().join(", "),
        READERS
            .iter()
            .enumerate()
            .map(|(i, r)| format!("{r} {:.2}", per(READS_WRITTEN + i)))
            .collect::<Vec<_>>()
            .join(", "),
        per(READ_NO_PIECE),
        per(RECTS_GONE),
        REFUSALS.iter().enumerate().map(|(i, r)| format!("{r} {:.2}", per(REFUSED_WRITES + i))).collect::<Vec<_>>().join(", "),
        per(OURS),
        per(OURS + 1),
    );
    let bits: Vec<String> = BIND_BITS
        .iter()
        .enumerate()
        .filter_map(|(bit, n)| {
            let n = n.swap(0, Relaxed);
            (n > 0).then(|| format!("{:#x} {:.2}", 1u32 << bit, n as f64 / frames))
        })
        .collect();
    tracing::debug!(
        "  pieces per frame, the title's premises: pieces made by bind bit {}; with a vertex or index bit and the \
         constant-buffer bit {:.2} (expected 0); vertex copies filled again after a lookup answered from them {:.2} (expected 0); \
         ray-tracing vertex headers outside the vertex buffer's piece {:.2}; compute graph sources with no piece \
         {:.2}, asking past their piece's end {:.2}",
        if bits.is_empty() { "none".to_owned() } else { bits.join(", ") },
        per(VERTEX_CONSTANT),
        per(FILLED_BOUND),
        per(HEADER_OUTSIDE),
        per(ALIAS_NO_PIECE),
        per(ALIAS_PAST_END),
    );
    let over: Vec<u64> = OVER.iter().map(|n| n.load(Relaxed)).collect();
    if over.iter().any(|&n| n > 0) {
        tracing::debug!(
            "  pieces, buffer objects made over bytes of a live piece since the start: over the same bytes, the first \
             object's header as it was made {}, changed {}; over other bytes that meet them, as it was made {}, \
             changed {}",
            over[0],
            over[1],
            over[2],
            over[3],
        );
        for line in std::mem::take(&mut *OVER_NAMED.lock().unwrap_or_else(|e| e.into_inner())).iter() {
            tracing::debug!("  pieces, a buffer object made over bytes of a live piece: {line}");
        }
    }
}
