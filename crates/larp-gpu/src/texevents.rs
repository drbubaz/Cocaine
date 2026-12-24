//! Textures driven by the title's events: placed views, and texture
//! objects the title fills. Textures the host writes hold what the host
//! wrote (`crate::texture`), but for a lock of the title's that writes one
//! ([`lock_written`]).
//!
//! A texture the title places in memory and views with device method 0x230
//! changes only at an event of the title's: the view's creation
//! (`tex_init_loaded_q`, `tex_create`), its rewrite with another first
//! level, and the release of its memory (a placed chunk's release, the
//! pager's unmap). Here:
//!
//! - At a 0x230 call with a texture view ([`placed`]) the host texture
//!   holding exactly the levels the view shows is described (a registry
//!   entry by start address), or the entry's own is to be filled again for
//!   the same description and first level, and its upload is queued in
//!   event order. After the call the texture is made by the first that
//!   needs it ([`Hosted`]), and the levels' bytes are read from the address
//!   the view names and detiled into upload memory, by the layer's texture
//!   thread or by the drain that reaches the upload first ([`Late`]): the
//!   title keeps the memory a view names as it is until it releases it.
//! - A submission puts the queued copies on the host queue ahead of its
//!   lists (`Host::texture_send`, [`take`]), then makes the slots the events
//!   wrote. A slot that shows the same texture at other levels keeps
//!   showing it until every list that can read the slot is ordered after
//!   the new texture's copy ([`hold`], on every path that makes a slot).
//! - Every host view of such a record ([`lookup`]) is the entry's texture,
//!   found by address and description; no title memory is read for it.
//! - A release takes the entries starting in the range out, and the slots
//!   showing their textures are made null at the next drain. Releases: a
//!   placed chunk's, the pager's unmap, and a mip handle's release.
//!
//! A view of memory where a texture object lies (one the title created at
//! that address, or one the host writes) is not the registry's ([`takes`]):
//! its texture is the one `crate::resource::texture_at` makes for it, filled
//! at that object's events (below), or brought from the texture the host
//! writes there (`crate::texture::alias`).
//!
//! Streamed mip levels are held under handles (`crate::mips`), not in title
//! memory. A handle's shown texture is an entry of the registry keyed by
//! the handle (no address is a handle): [`lookup`], [`hold`] and [`linger`]
//! serve its views as any entry's; a texture given to a handle
//! before any drain sent its copies waits behind the entry until one does
//! ([`handle_shows`]). Its uploads and card copies
//! are `crate::mips`' own; no title memory is read for it. One host texture
//! may be the entry of several handles at once, or leave the registry and
//! come back under another handle (`crate::mips`, the kept textures): its
//! drain state (`ready`, `sent`) is the texture's and stays true, as nothing
//! writes it once a handle has shown it; `left` is the registry's, true
//! when the last entry holding it has left.
//!
//! Texture objects the title fills (resource objects: created at an
//! address, committed or in a heap, with no target, depth or unordered
//! flag) take their contents from the title's events too
//! (`crate::resource` `evented`), and so do the textures made for views
//! the title places at the memory of its own object there. A host copy of
//! such a texture is filled whole from its memory when it is made
//! ([`object_made`]: at its first use; when it has both a statement and a
//! slot of the view heap waiting for it, whichever comes second, [`feed`]
//! and `crate::descriptor` `WAITING`; the memory holds what the texture's
//! last event left, the initial data its creation tiled in for the first),
//! and again at each event:
//! the last Unmap of the Maps open on it after a lock that may have
//! written ([`object_unmapped`], the lock's mode left by the detour on
//! `tex_unlock`), and the video write-back. Video planes are texture
//! objects the decoder writes through pointers it keeps, with no lock: at
//! the player's write-back of a decoded set ([`video_written`], a detour on
//! `tex_bink_writeback_frame_planes`) each present plane is read whole at
//! its window-B address. Every such upload goes into the host copies of
//! the textures the title fills at the address (the title's own object and
//! the textures placed views of its memory show), ahead of the next
//! submission's lists (`Host::object_send`,
//! [`take_objects`]); from it a host copy is fed ([`serves`]). Until its
//! first event a host copy holds zeros.
//!
//! A texture whose contents are the host's (a target or unordered access
//! flag, or written by a host copy or resolve) is not filled from title
//! memory, with one exception: the title's lock that writes it. The last
//! Unmap of a lock whose mode may write (as `tex_unlock` states it) says the
//! texture's memory holds its contents then, whoever wrote it before; the
//! memory goes up whole into the texture's own host copy as for a texture
//! the title fills, and a host copy made after it is filled from it
//! ([`lock_written`]). The texture stays the host's otherwise.
//!
//! The registry's host textures are made in the copy state and leave each
//! drain in their resting state ([`Hosted::rest`]: shader read; for a
//! loaded handle's, shader read and copy source). No barrier of the title's
//! is passed to them and no list moves them, but for a loaded handle's
//! texture under a resource object of the title's (`crate::resource`
//! `at_handle`): a list moves that one for a use its resting state does
//! not hold, and back before it closes (`HostList::own_use`).
//!
//! The queue's lock protects the queue: upload memory is made with no lock
//! held and installed under the lock afterwards, what was decided before
//! decided again there ([`upload_then`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::View;

const BUFFER: u32 = 1;

// The most upload bytes that wait for a submission ([`upload_bound`]); past
// it an event's bytes are read and detiled at the drain instead.
// `LARP_TEX_UPLOAD_BOUND_MB` (64 to 1024 MiB) sets it; by default 256 MiB,
// 128 MiB on a card under 10 GiB or a PC with 16 GiB of memory or less,
// where a backlog of a fast drive's uploads competes with the streamed
// textures themselves (after larp-more-better v0.6.3, GPL-3.0-or-later).
const DEFAULT_BOUND_MB: u64 = 256;
const SMALL_BOUND_MB: u64 = 128;
const SMALL_CARD: u64 = 10 << 30;
const SMALL_RAM: u64 = 16 << 30;

fn default_bound_mb(dedicated: Option<u64>, ram: Option<u64>) -> u64 {
    let small = dedicated.is_some_and(|d| d != 0 && d < SMALL_CARD) || ram.is_some_and(|r| r != 0 && r <= SMALL_RAM);
    if small { SMALL_BOUND_MB } else { DEFAULT_BOUND_MB }
}

fn parse_upload_bound_mb(raw: Option<&str>, default_mb: u64) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok()).map_or(default_mb, |mb| mb.clamp(64, 1024))
}

fn total_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: a struct of the size it says.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    (ok && m.ullTotalPhys > 0).then_some(m.ullTotalPhys)
}

/// The upload bound in bytes, decided once the card is known.
fn upload_bound() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    if let Some(&bytes) = BYTES.get() {
        return bytes;
    }
    let dedicated = crate::host::host().map(|h| h.adapter_memory());
    let Some(dedicated) = dedicated else {
        // Before the device: the old fixed bound, not remembered.
        return DEFAULT_BOUND_MB << 20;
    };
    *BYTES.get_or_init(|| {
        let default_mb = default_bound_mb(Some(dedicated), total_ram());
        let mb = parse_upload_bound_mb(std::env::var("LARP_TEX_UPLOAD_BOUND_MB").ok().as_deref(), default_mb);
        if mb != DEFAULT_BOUND_MB {
            tracing::info!(bound_mb = mb, default_mb, "texture events: queued upload bound (LARP_TEX_UPLOAD_BOUND_MB)");
        }
        mb << 20
    })
}
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own.
const ARENA: u64 = 32 << 20;
const OWN_UPLOAD: u64 = 8 << 20;
/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
const PLACEMENT: u64 = 512;
/// The host's shader-read state for textures.
const SHADER_READ: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

/// The address a placed view's description names (words 10 and 11).
fn address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

/// Whether `view` is the registry's: a shader view of a texture placed in
/// memory where no texture object lies, or of a mip handle
/// (`crate::mips`).
pub(crate) fn takes(view: &View) -> bool {
    matches!(view, View::Placed(false, r, d) if r[0] != BUFFER
        && (crate::mips::is_handle(address(d)) || crate::resource::object_at(address(d)).is_none()))
}

/// How the levels of a texture of one description, from one first level,
/// go from title memory to the host.
pub(crate) struct Shape {
    /// The console layout of the full description, plane 0.
    layout: larp_formats::texture::Layout,
    /// The title level that is the host texture's level 0.
    base: u32,
    /// The first title level uploaded: the view's first level, or 0 where
    /// the layout does not put the levels from it at the start.
    held: u32,
    /// The host texture's levels.
    levels: u32,
    /// The bytes from the address that hold the uploaded levels: what the
    /// detiling is handed (the whole layout where the levels are one run
    /// per slice).
    size: usize,
    /// The pieces of those bytes read from title memory, (offset, length):
    /// one run from 0. The rest of the `size` bytes is not read.
    runs: Vec<(u64, u64)>,
    /// The bytes of the levels shown: the entry's range.
    len: u64,
    /// The host texture's description (the title's from `base` on).
    desc: [u32; 14],
    footprints: OnceLock<Option<Footprints>>,
    /// Single-subresource queries with zero base offset, shared by all
    /// mip handles of this exact description and first level.
    mip_footprints: OnceLock<Box<[OnceLock<MipFootprint>]>>,
}

pub(crate) type MipFootprint = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64);

/// The uploaded subresources as the host lays them out for a copy (offsets
/// from the upload memory's start), and their bytes.
struct Footprints {
    parts: Vec<crate::texture::Part>,
    subresources: Vec<u32>,
    total: u64,
}

impl Shape {
    /// The console layout of the full description.
    pub(crate) fn layout(&self) -> &larp_formats::texture::Layout {
        &self.layout
    }

    /// The title level that is the host texture's level 0, and the first
    /// title level it holds.
    pub(crate) fn levels(&self) -> (u32, u32) {
        (self.base, self.held)
    }

    /// The footprints, worked out from the description of its host
    /// textures (`host`, [`Hosted`]'s).
    fn footprints(&self, host: &D3D12_RESOURCE_DESC) -> Option<&Footprints> {
        self.footprints.get_or_init(|| footprints(host, self.held - self.base, self.base)).as_ref()
    }

    /// Unlike the packed event layout, each mip needs its exact individual
    /// byte count, including the unpadded last row. Never wait for a driver
    /// call by a detile thread while holding the mip registry's write lock.
    pub(crate) fn mip_footprint(&self, sub: u32, query: impl FnOnce() -> Option<MipFootprint>) -> Option<MipFootprint> {
        // Bound each cached table even for large arrays.
        let cells = self.mip_footprints.get_or_init(|| {
            let count = self.levels.saturating_mul(self.layout.slices.max(1)).min(64);
            (0..count).map(|_| OnceLock::new()).collect()
        });
        let Some(cell) = cells.get(sub as usize) else { return query() };
        if let Some(part) = cell.get() {
            return Some(*part);
        }
        let part = query()?;
        let _ = cell.set(part);
        Some(part)
    }

    /// Whether the levels it shows, at `start`, meet `[from, to)`.
    fn meets(&self, start: u64, from: u64, to: u64) -> bool {
        if self.runs.len() > 1 {
            self.runs.iter().any(|&(at, len)| start + at < to && start + at + len > from)
        } else {
            start < to && start + self.len.max(1) > from
        }
    }
}

/// The footprints of the subresources from `first` on of a texture with
/// the host description `d`, for title levels from `base` on: of one slice
/// (or a 3D texture) every subresource from `first`; of several slices the
/// levels from `first` of each slice.
fn footprints(d: &D3D12_RESOURCE_DESC, first: u32, base: u32) -> Option<Footprints> {
    let host = crate::host::host()?;
    let mips = u32::from(d.MipLevels).max(1);
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    let subresources = mips * slices;
    // The ranges of subresources copied, each (first, count).
    let ranges: Vec<(u32, u32)> = if first == 0 || slices == 1 {
        let first = first.min(subresources - 1);
        vec![(first, subresources - first)]
    } else {
        let first = first.min(mips - 1);
        (0..slices).map(|s| (s * mips + first, mips - first)).collect()
    };
    let mut parts = Vec::with_capacity(subresources as usize);
    let mut subs = Vec::with_capacity(subresources as usize);
    let mut total = 0u64;
    for (start, count) in ranges {
        // (A next range starts on the placement alignment; the first at 0.)
        total = total.next_multiple_of(PLACEMENT);
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
        let mut rows = vec![0u32; count as usize];
        let mut bytes = 0;
        // SAFETY: outputs for `count` subresources.
        unsafe {
            host.device.GetCopyableFootprints(
                d,
                start,
                count,
                0,
                Some(footprints.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                None,
                Some(&mut bytes),
            );
        }
        for (i, (mut footprint, rows)) in footprints.into_iter().zip(rows).enumerate() {
            footprint.Offset += total;
            let sub = start + i as u32;
            let (mip, slice) = if three_d { (sub, 0) } else { (sub % mips, sub / mips) };
            parts.push(crate::texture::Part { mip: base + mip, slice, footprint, rows });
            subs.push(sub);
        }
        total += bytes;
    }
    Some(Footprints { parts, subresources: subs, total })
}

/// The pieces of a texture's memory laid out as `layout` that hold its
/// levels from `first` on, (offset, length), smallest level first in each
/// slice: one run from 0 for one slice (`Layout::bytes_from`), one run per
/// slice for several (slice s at s times the slice's size, its levels from
/// `first` a prefix of it: `tex_mip_commit_levels_q` 0x1443C4850 reads and
/// maps them so per slice). `None` where the layout's slices are not the
/// title's (3D, thick blocks, several samples) and `first` is not 0.
fn runs(layout: &larp_formats::texture::Layout, first: u32) -> Option<Vec<(u64, u64)>> {
    let d = &layout.desc;
    if first == 0 || first >= d.mips {
        return Some(vec![(0, layout.size)]);
    }
    if layout.slices == 1 {
        return Some(vec![(0, layout.bytes_from(first))]);
    }
    if layout.thick || d.dimension == larp_formats::texture::Dimension::Tex3d || d.samples != 1 {
        return None;
    }
    let end = layout.mips[first as usize..]
        .iter()
        .map(|m| match m.tail {
            Some(_) => layout.alignment,
            None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(d.element_bytes),
        })
        .max()
        .unwrap_or(layout.slice_size)
        .min(layout.slice_size);
    Some((0..u64::from(layout.slices)).map(|s| (s * layout.slice_size, end)).collect())
}

/// The textures the title placed in `[base, base + len)`, for the line of
/// the allocator whose arena that is (the textures of resources' chunks:
/// a mip texture is at a handle, not an address): how many, the bytes their
/// levels take there, and the bytes of the 4 KiB pages that lie wholly
/// inside them, textures that touch taken as one run.
pub(crate) fn placed_in(base: u64, len: u64) -> (u64, u64, u64) {
    fn pages((start, end): (u64, u64)) -> u64 {
        (end & !0xFFF).saturating_sub((start + 0xFFF) & !0xFFF)
    }
    with_registry(|r| {
        let (mut textures, mut bytes, mut whole) = (0u64, 0u64, 0u64);
        let mut run: Option<(u64, u64)> = None;
        for (&at, e) in r.entries.range(base..base.saturating_add(len)) {
            let end = at + e.shape.size as u64;
            textures += 1;
            bytes += e.shape.size as u64;
            run = match run {
                Some((start, reached)) if at <= reached => Some((start, reached.max(end))),
                Some(closed) => {
                    whole += pages(closed);
                    Some((at, end))
                }
                None => Some((at, end)),
            };
        }
        whole += run.map_or(0, pages);
        (textures, bytes, whole)
    })
}

/// The shape of a mip handle's texture of description `key` that holds the
/// levels from `first` on (`crate::mips`).
pub(crate) fn handle_shape(key: &[u32; 14], first: u32) -> Option<Arc<Shape>> {
    shape(key, first, true)
}

/// Several textures' runs at one address as one list: sorted, joined where
/// they meet.
fn union(mut all: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    all.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(all.len());
    for (at, len) in all {
        match out.last_mut() {
            Some((a, l)) if *a + *l >= at => *l = (*l).max(at + len - *a),
            _ => out.push((at, len)),
        }
    }
    out
}

/// The hash of the runs of `bytes`: of all of them as one when they are a
/// single run from 0.
fn hash_runs(bytes: &[u8], runs: &[(u64, u64)]) -> blake3::Hash {
    if let [(0, len)] = runs {
        return blake3::hash(&bytes[..*len as usize]);
    }
    let mut h = blake3::Hasher::new();
    for &(at, len) in runs {
        h.update(&bytes[at as usize..(at + len) as usize]);
    }
    h.finalize()
}

/// Whether the host takes block-compressed textures whose top level is no
/// multiple of the block.
fn unaligned_blocks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Some(host) = crate::host::host() else { return false };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS8::default();
        // SAFETY: a plain query into a struct of its size.
        let asked = unsafe {
            host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS8, (&raw mut o).cast(), size_of_val(&o) as u32)
        };
        let on = asked.is_ok() && o.UnalignedBlockTexturesSupported.as_bool();
        tracing::debug!(
            unaligned_blocks = on,
            "texture events: block-compressed host textures that start at a level smaller than the block{}",
            if on { " are made with that level on top" } else { " keep the title's top level" }
        );
        on
    })
}

/// Shapes by description key, first level shown and whether the texture is
/// a mip handle's (`crate::mips`); `None`: the layout library does not know
/// the description.
type ShapeKey = ([u32; 14], u32, bool);

// Keep hits read-only. A stream of distinct descriptions (including failed
// layouts) must not retain every layout and footprint table for the run.
// Live textures own their own Arc and survive FIFO eviction.
const MAX_SHAPES: usize = 4096;
#[derive(Default)]
struct ShapeCache {
    entries: BTreeMap<ShapeKey, Option<Arc<Shape>>>,
    order: VecDeque<ShapeKey>,
}

static SHAPES: Mutex<ShapeCache> = Mutex::new(ShapeCache { entries: BTreeMap::new(), order: VecDeque::new() });

fn cache_shape(cache: &Mutex<ShapeCache>, key: ShapeKey, made: Option<Arc<Shape>>) -> Option<Arc<Shape>> {
    let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
    // A concurrent miss may have populated this key while we built it.
    if let Some(hit) = cache.entries.get(&key) {
        return hit.clone();
    }
    let retired = if cache.order.len() == MAX_SHAPES {
        let oldest = cache.order.pop_front().unwrap();
        cache.entries.remove(&oldest)
    } else {
        None
    };
    cache.order.push_back(key);
    cache.entries.insert(key, made.clone());
    drop(cache);
    drop(retired);
    made
}

fn shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Arc<Shape>> {
    let id = (*key, first, handle);
    if let Some(s) = SHAPES.lock().unwrap_or_else(|e| e.into_inner()).entries.get(&id) {
        return s.clone();
    }
    cache_shape(&SHAPES, id, make_shape(key, first, handle).map(Arc::new))
}

/// The shape of a texture of description `key` whose view shows the levels
/// from `first` on. A placed texture holds them where the layout puts them
/// at the start of its memory (else all levels); a mip handle's texture
/// (`handle`) holds them always, of every slice: its levels come from the
/// handle's reads and card copies, not from title memory.
fn make_shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Shape> {
    let layout = crate::resource::placed_layout(key)?;
    let mips = layout.desc.mips;
    if layout.desc.swizzle.xor() || mips == 0 {
        return None;
    }
    let shown = first > 0 && first < mips;
    let held = if shown && (layout.bytes_from(first) < layout.size || handle) { first } else { 0 };
    let block = layout.desc.block.max(1);
    let top = |n: u32| (n >> held).max(1);
    let unaligned = block > 1 && (top(layout.desc.width) % block != 0 || top(layout.desc.height) % block != 0);
    let base = if held > 0 && unaligned && !unaligned_blocks() { 0 } else { held };
    let size = layout.bytes_from(held);
    let (size, runs) = (size as usize, vec![(0, size)]);
    let len = crate::resource::placed_bytes_from(key, first).unwrap_or(size as u64);
    Some(Shape {
        base,
        held,
        levels: mips - base,
        size,
        runs,
        len,
        desc: crate::resource::placed_desc_from(key, base, mips),
        footprints: OnceLock::new(),
        mip_footprints: OnceLock::new(),
        layout,
    })
}

/// How an event found the registry: no entry at its address, the same
/// description with another first level, another description, the same
/// description and first level.
const NEW: usize = 0;
const LEVELS: usize = 1;
const OTHER: usize = 2;
const AGAIN: usize = 3;
/// The kind of a host texture made for a mip handle (`crate::mips`), in
/// [`Hosted`]'s counts (no event's kind is [`AGAIN`]).
const MIP_HANDLE: usize = 3;

/// A host texture of the registry.
///
/// The event that makes it only describes it. The texture itself is made
/// by the first that needs it ([`Hosted::texture`]): the texture thread,
/// handed the event's upload at once, before it reads the bytes; or, if
/// they come first, the drain that sends the upload or a bind or copy that
/// makes a slot showing it. Nothing of the title's call needs it: the call
/// writes a record, and the levels' footprints follow from the
/// description. Placing a texture in a heap in the title's call took 3.5
/// ms of a 20 ms stretch of the title's serial thread where many views
/// were written (a kernel trace).
pub(crate) struct Hosted {
    /// The host's description of it.
    desc: D3D12_RESOURCE_DESC,
    /// The title's description it is made from ([`Shape`]'s).
    title: [u32; 14],
    /// The texture and its bytes on the card, once made; `None` inside:
    /// the host had no memory for it.
    made: OnceLock<Option<(ID3D12Resource, u64)>>,
    /// The kind of event that made it (not [`AGAIN`]), or [`MIP_HANDLE`].
    kind: usize,
    /// It has had a drain: it is in the shader-read state.
    ready: AtomicBool,
    /// The submission whose lists its first drain's copy went ahead of (0:
    /// not drained yet): a list of a submission before it may run before
    /// the copy ([`hold`]).
    sent: AtomicU64,
    /// Copies into it queued and not drained yet.
    queued: std::sync::atomic::AtomicU32,
    /// Its entry left the registry (released, or replaced by a later event
    /// at its address): a slot held for it is decided again ([`due`]). A
    /// mip handle's texture may be the entry of several handles at once, and
    /// leave and enter again (`crate::mips`, the kept textures): it has left
    /// when the last entry that held it has ([`Hosted::enter`],
    /// [`Hosted::leave`], under the registry's lock).
    left: AtomicBool,
    /// The registry's entries that hold it.
    entries: std::sync::atomic::AtomicU32,
    /// It has been a registry entry, or a slot or a resource object was
    /// made of it: something may read it from now on. `crate::mips`'s
    /// pacing never holds a copy into it, or its exchange, past the drain
    /// that takes them (set under the registry's lock, which an exchange
    /// takes inside the mip queue's: a drain sees it set with the op).
    exposed: AtomicBool,
    /// A texture made early, ahead of the drain (`crate::mips`), until
    /// `made` takes it: locked while it is made, so a drain that asks for
    /// the texture meanwhile waits for that making, not makes another
    /// ([`Hosted::make_early`], [`Hosted::texture`]).
    early: Early<(ID3D12Resource, u64)>,
    /// Where making it early stands, for [`UNDRAINED`].
    early_state: EarlyTrack,
    /// The state each drain leaves it in, where every slot showing it reads
    /// it: the shader-read state ([`SHADER_READ`]); with a copy source too
    /// for a loaded handle's texture ([`Hosted::for_loaded`]).
    rest: D3D12_RESOURCE_STATES,
    /// The heap of the layer's pools its texture was placed in
    /// (`crate::texheap::heap_of`), once made; 0: none of them (a heap of
    /// its own, or not made yet). (LarpCity PR #5691.)
    heap: AtomicU64,
    /// The first title level from which every level's bytes were there at
    /// its last read that went into a copy (`NEVER_READ`,
    /// `NONE_THERE`): its views start there (`LARP_FILLED_LEVELS`, [`find`]);
    /// for `crate::texlevels` too.
    present: std::sync::atomic::AtomicU32,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Hosted {}
// SAFETY: as above.
unsafe impl Sync for Hosted {}

/// Host textures of the registry alive, and their bytes; made and retired
/// by event kind (and those of mip handles), since the start.
static ALIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The same by what a texture takes of its heap: up to each of
/// [`SIZES`], then more; the count and the bytes.
static ALIVE_BY: [[AtomicU64; 2]; SIZES.len() + 1] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; SIZES.len() + 1];
/// The bounds of [`ALIVE_BY`]'s classes, in bytes. A texture placed at the
/// default alignment takes 64 KiB at least (`crate::texheap`).
const SIZES: [u64; 7] = [16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10, 1 << 20, 4 << 20];

/// The class of [`ALIVE_BY`] a texture of `bytes` is in.
fn size_class(bytes: u64) -> usize {
    SIZES.iter().position(|&most| bytes <= most).unwrap_or(SIZES.len())
}
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static RETIRED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Host textures of the registry made, by who needed them first
/// ([`Maker`]), and those the host had no memory for; those made with
/// another description than the one their footprints were worked out from
/// (must be 0).
static MADE_BY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static NOT_MADE: AtomicU64 = AtomicU64::new(0);

/// A thing made early, ahead of the one that needs it
/// ([`Hosted::make_early`]): that one takes it ([`Early::close`]), waiting
/// for one being made, and from then on none is made early. A making
/// early that fails is not kept.
pub(crate) struct Early<T>(Mutex<EarlyState<T>>);

enum EarlyState<T> {
    /// None yet; one may be made.
    Open,
    /// Made, for the one that needs it to take.
    Made(T),
    /// Taken, or none taken: none is made early.
    Closed,
}

impl<T> Early<T> {
    pub(crate) fn new() -> Self {
        Early(Mutex::new(EarlyState::Open))
    }

    /// Makes it with `make`, unless it was made or closed. A `None` from
    /// `make` is not kept: it may be made again.
    pub(crate) fn make(&self, make: impl FnOnce() -> Option<T>) -> MadeEarly {
        // (Held while it is made: a `close` meanwhile waits for it.)
        let mut state = lock(&self.0);
        if !matches!(*state, EarlyState::Open) {
            return MadeEarly::Already;
        }
        match make() {
            Some(made) => {
                *state = EarlyState::Made(made);
                MadeEarly::Made
            }
            None => MadeEarly::NotMade,
        }
    }

    /// The one made early, if any (waiting for one being made); none is
    /// made early from now on.
    pub(crate) fn close(&self) -> Option<T> {
        match std::mem::replace(&mut *lock(&self.0), EarlyState::Closed) {
            EarlyState::Made(made) => Some(made),
            _ => None,
        }
    }
}

/// What [`Hosted::make_early`] did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MadeEarly {
    /// Made it.
    Made,
    /// The host had no memory for it (not kept: the drain asks again).
    NotMade,
    /// It was made, or a drain is making it, already.
    Already,
}

/// Things made early and not drained yet: now, and the most since the
/// start.
#[derive(Default)]
pub(crate) struct Undrained {
    now: AtomicU64,
    most: AtomicU64,
}

impl Undrained {
    pub(crate) const fn new() -> Self {
        Undrained { now: AtomicU64::new(0), most: AtomicU64::new(0) }
    }

    /// Now, and the most since the start.
    pub(crate) fn get(&self) -> (u64, u64) {
        (self.now.load(Relaxed), self.most.load(Relaxed))
    }
}

/// Textures made early and not drained yet (`crate::mips` holds making
/// early back past a limit).
static UNDRAINED: Undrained = Undrained::new();

/// [`UNDRAINED`]'s now and most.
pub(crate) fn early_undrained() -> (u64, u64) {
    UNDRAINED.get()
}

/// Where making one thing early stands, for an [`Undrained`]: not given
/// (0), given to be made early, made early and not drained yet, and dealt
/// with.
#[derive(Default)]
pub(crate) struct EarlyTrack(std::sync::atomic::AtomicU8);

const EARLY_GIVEN: u8 = 1;
const EARLY_UNDRAINED: u8 = 2;
const EARLY_DONE: u8 = 3;

impl EarlyTrack {
    pub(crate) fn give(&self) -> bool {
        self.0.compare_exchange(0, EARLY_GIVEN, Relaxed, Relaxed).is_ok()
    }

    pub(crate) fn not_given(&self) {
        let _ = self.0.compare_exchange(EARLY_GIVEN, 0, Relaxed, Relaxed);
    }

    pub(crate) fn made(&self, undrained: &Undrained) {
        if self.0.compare_exchange(EARLY_GIVEN, EARLY_UNDRAINED, Relaxed, Relaxed).is_ok() {
            let now = undrained.now.fetch_add(1, Relaxed) + 1;
            undrained.most.fetch_max(now, Relaxed);
        }
    }

    pub(crate) fn dealt_with(&self) {
        let _ = self.0.compare_exchange(EARLY_GIVEN, EARLY_DONE, Relaxed, Relaxed);
    }

    pub(crate) fn drained(&self, undrained: &Undrained) {
        if self.0.compare_exchange(EARLY_UNDRAINED, EARLY_DONE, Relaxed, Relaxed).is_ok() {
            undrained.now.fetch_sub(1, Relaxed);
        }
    }
}

pub(crate) fn make_early_counted<T>(
    early: &Early<T>,
    track: &EarlyTrack,
    undrained: &Undrained,
    make: impl FnOnce() -> Option<T>,
) -> MadeEarly {
    early.make(|| {
        let made = make()?;
        track.made(undrained);
        Some(made)
    })
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}
static MADE_UNLIKE: AtomicU64 = AtomicU64::new(0);

/// Who needed a registry texture first and so made it.
#[derive(Clone, Copy)]
pub(crate) enum Maker {
    /// The texture thread, before it reads the levels' bytes.
    Thread = 0,
    /// A drain: its upload, or the read the texture thread had not
    /// reached.
    Drain = 1,
    /// A bind or a copy that makes a slot showing it.
    Slot = 2,
}

impl Hosted {
    #[cfg(test)]
    pub(crate) fn for_compaction_test(heap: u64) -> Arc<Self> {
        let h = Self::described(Default::default(), [0; 14], MIP_HANDLE);
        h.heap.store(heap, Relaxed);
        Arc::new(h)
    }

    #[cfg(test)]
    pub(crate) fn failed_for_test(&self) {
        assert!(self.made.set(None).is_ok());
    }

    /// For the levels of `shape`: described, not made yet. `None`: the
    /// description is no texture's.
    fn make(shape: &Shape, kind: usize) -> Option<Hosted> {
        crate::host::host()?;
        let desc = crate::resource::placed_host_desc(&shape.desc)?;
        Some(Self::described(desc, shape.desc, kind))
    }

    fn described(desc: D3D12_RESOURCE_DESC, title: [u32; 14], kind: usize) -> Hosted {
        Hosted {
            desc,
            title,
            made: OnceLock::new(),
            kind,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            exposed: AtomicBool::new(false),
            early: Early::new(),
            early_state: Default::default(),
            rest: SHADER_READ,
            heap: AtomicU64::new(0),
            present: std::sync::atomic::AtomicU32::new(NEVER_READ),
        }
    }

    /// For the levels of a mip handle's `shape` (`crate::mips`): described,
    /// not made yet. `None`: the description is no texture's.
    pub(crate) fn for_handle(shape: &Shape) -> Option<Arc<Hosted>> {
        Hosted::make(shape, MIP_HANDLE).map(Arc::new)
    }

    /// For a loaded handle's texture of `shape` (`crate::mips`): as
    /// [`Hosted::for_handle`], resting in the shader-read and copy-source
    /// states together, which a view and a copy out of it both read with
    /// no move (`crate::mips::level_image`).
    pub(crate) fn for_loaded(shape: &Shape) -> Option<Arc<Hosted>> {
        let mut hosted = Hosted::make(shape, MIP_HANDLE)?;
        hosted.rest = D3D12_RESOURCE_STATES(SHADER_READ.0 | D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        Some(Arc::new(hosted))
    }

    /// The state each drain leaves it in ([`Hosted::rest`]).
    pub(crate) fn rest(&self) -> D3D12_RESOURCE_STATES {
        self.rest
    }

    /// The host's description of it.
    pub(crate) fn desc(&self) -> &D3D12_RESOURCE_DESC {
        &self.desc
    }

    /// A copy of this one in `texture` (`bytes` on the card, placed in a
    /// fuller heap by `crate::texheap::relocate`, in the copy-destination
    /// state): the same description and resting state, made already, never
    /// drained. `crate::mips` copies every level into it and shows it in
    /// this one's place.
    /// (LarpCity PR #5691: heap compaction.)
    pub(crate) fn moved(&self, texture: ID3D12Resource, bytes: u64) -> Arc<Hosted> {
        let heap = crate::texheap::heap_of(&texture).unwrap_or(0);
        ALIVE[0].fetch_add(1, Relaxed);
        ALIVE[1].fetch_add(bytes, Relaxed);
        let sized = &ALIVE_BY[size_class(bytes)];
        sized[0].fetch_add(1, Relaxed);
        sized[1].fetch_add(bytes, Relaxed);
        MADE[self.kind].fetch_add(1, Relaxed);
        let made = OnceLock::new();
        let _ = made.set(Some((texture, bytes)));
        Arc::new(Hosted {
            desc: self.desc,
            title: self.title,
            made,
            kind: self.kind,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            exposed: AtomicBool::new(false),
            early: Early::new(),
            early_state: Default::default(),
            rest: self.rest,
            heap: AtomicU64::new(heap),
            present: std::sync::atomic::AtomicU32::new(self.present.load(Relaxed)),
        })
    }

    /// The heap of the layer's pools its texture lies in; 0: none.
    /// (LarpCity PR #5691: heap compaction.)
    pub(crate) fn heap(&self) -> u64 {
        self.heap.load(Relaxed)
    }

    /// Its first drain's copy is behind every list: what is in it now is
    /// on the card for any copy out of it.
    /// (LarpCity PR #5691: heap compaction.)
    pub(crate) fn settled(&self) -> bool {
        self.copied_before_any_reader() && self.queued.load(Relaxed) == 0
    }

    /// A drain moved it to the shader-read state, ahead of a submission
    /// that is not yet the one readers may rely on ([`Hosted::set_sent`]
    /// is told that one): a mip handle's texture between its first upload
    /// and the completion of its level set.
    pub(crate) fn drained(&self) {
        self.ready.store(true, Relaxed);
        self.early_drained();
    }

    /// A read of `shape`'s levels at `address` for a copy into it found
    /// `missing` bytes of them not there: the first level from which all
    /// were there is noted ([`complete_from`]). Returns the level noted
    /// before.
    fn read_for_copy(&self, address: u64, shape: &Shape, missing: u64) -> u32 {
        let present = if missing == 0 { shape.held } else { complete_from(address, shape) };
        self.present.swap(present, Relaxed)
    }

    /// The texture, made now if none needed it before (`by`: who asks; one
    /// that asks while another makes it waits for that one's). `None`:
    /// the host had no memory for it, and has none at any later ask.
    pub(crate) fn texture(&self, by: Maker) -> Option<&ID3D12Resource> {
        if matches!(by, Maker::Slot) {
            self.expose();
        }
        self.made
            .get_or_init(|| {
                // One made early is taken; one being made early is waited
                // for. From here on none is made early.
                if let Some(made) = self.early.close() {
                    return Some(made);
                }
                let made = self.make_texture(by);
                if made.is_none() {
                    NOT_MADE.fetch_add(1, Relaxed);
                }
                made
            })
            .as_ref()
            .map(|(texture, _)| texture)
    }

    /// Makes the texture ahead of the drain that needs it (`crate::mips`'s
    /// thread for it), unless it was made or is being made. Unlike
    /// [`Hosted::texture`], a making that fails is not kept: the drain
    /// asks again, as it would have with none made early.
    pub(crate) fn make_early(&self) -> MadeEarly {
        if self.made.get().is_some() {
            return MadeEarly::Already;
        }
        let made = make_early_counted(&self.early, &self.early_state, &UNDRAINED, || self.make_texture(Maker::Thread));
        if made == MadeEarly::Made {
            // Into `made`, unless a drain has taken it there already.
            let _ = self.texture(Maker::Thread);
        }
        made
    }

    pub(crate) fn give_early(&self) -> bool {
        self.early_state.give()
    }

    pub(crate) fn not_given_early(&self) {
        self.early_state.not_given();
    }

    pub(crate) fn early_dealt_with(&self) {
        self.early_state.dealt_with();
    }

    fn early_drained(&self) {
        self.early_state.drained(&UNDRAINED);
    }

    fn make_texture(&self, by: Maker) -> Option<(ID3D12Resource, u64)> {
        let _zone = larp_tracy::zone!("texture events: a host texture for the placement");
        let (texture, bytes) = crate::resource::placed_host_texture(&self.title)?;
        // SAFETY: a live resource. Its allocation size was already returned by the allocator.
        let made = unsafe { texture.GetDesc() };
        // What the footprints go by ([`footprints`]).
        let d = &self.desc;
        let unlike = (made.Dimension, made.Width, made.Height, made.DepthOrArraySize, made.MipLevels)
            != (d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels)
            || (made.Format, made.SampleDesc.Count) != (d.Format, d.SampleDesc.Count);
        if unlike && MADE_UNLIKE.fetch_add(1, Relaxed) == 0 {
            tracing::error!(
                ?made,
                described = ?d,
                "texture events: a host texture was made with another description than the one its levels' \
                 footprints were worked out from (said once; counted)"
            );
        }
        ALIVE[0].fetch_add(1, Relaxed);
        ALIVE[1].fetch_add(bytes, Relaxed);
        let sized = &ALIVE_BY[size_class(bytes)];
        sized[0].fetch_add(1, Relaxed);
        sized[1].fetch_add(bytes, Relaxed);
        MADE[self.kind].fetch_add(1, Relaxed);
        MADE_BY[by as usize].fetch_add(1, Relaxed);
        // For the heaps' compaction (`crate::mips` `compact`).
        // (LarpCity PR #5691.)
        self.heap.store(crate::texheap::heap_of(&texture).unwrap_or(0), Relaxed);
        Some((texture, bytes))
    }

    /// The texture if it was made.
    pub(crate) fn made(&self) -> Option<&ID3D12Resource> {
        self.made.get()?.as_ref().map(|(texture, _)| texture)
    }

    /// Its bytes on the card, if it was made.
    pub(crate) fn bytes(&self) -> Option<u64> {
        self.made.get()?.as_ref().map(|(_, bytes)| *bytes)
    }

    /// The host had no memory for it (it never will).
    pub(crate) fn unmade(&self) -> bool {
        matches!(self.made.get(), Some(None))
    }

    /// Whether something may read it already ([`Hosted::exposed`]'s field).
    pub(crate) fn exposed(&self) -> bool {
        self.exposed.load(Relaxed)
    }

    fn expose(&self) {
        self.exposed.store(true, Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn expose_for_test(&self) {
        self.expose();
    }

    /// An entry of the registry holds it from now on.
    fn enter(&self) {
        self.entries.fetch_add(1, Relaxed);
        self.left.store(false, Relaxed);
    }

    /// An entry that held it left the registry: it has left with the last.
    fn leave(&self) {
        if self.entries.fetch_sub(1, Relaxed) <= 1 {
            self.entries.store(0, Relaxed);
            self.left.store(true, Relaxed);
        }
    }

    /// Whether it has had a drain (it is in the shader-read state).
    pub(crate) fn ready(&self) -> bool {
        self.ready.load(Relaxed)
    }

    /// Its drain is recorded: its copy went ahead of submission `number`'s
    /// lists (the first such number is kept).
    pub(crate) fn set_sent(&self, number: u64) {
        let _ = self.sent.compare_exchange(0, number, Relaxed, Relaxed);
        self.ready.store(true, Relaxed);
    }

    /// Whether every list that runs after a write of a slot now is ordered
    /// after its first copy: the copy is on the queue, and every submission
    /// sent before it has finished (the host's one queue runs them in
    /// order).
    fn copied_before_any_reader(&self) -> bool {
        let sent = self.sent.load(Relaxed);
        sent != 0 && crate::host::finished() + 1 >= sent
    }
}

impl Drop for Hosted {
    fn drop(&mut self) {
        self.early_drained();
        // (One made early that `made` never took is retired as made.)
        let early = self.early.close();
        // (One that left before any needed it was never made.)
        let Some((texture, bytes)) = self.made.take().flatten().or(early) else { return };
        ALIVE[0].fetch_sub(1, Relaxed);
        ALIVE[1].fetch_sub(bytes, Relaxed);
        let by = &ALIVE_BY[size_class(bytes)];
        by[0].fetch_sub(1, Relaxed);
        by[1].fetch_sub(bytes, Relaxed);
        RETIRED[self.kind].fetch_add(1, Relaxed);
        // A running submission may still read it.
        crate::host::retire(texture);
    }
}

/// Events numbered in their order: an entry carries its last event's
/// number, so a doubt about an entry is settled by a later event at its
/// address (a new number there), whatever texture that event made.
static SERIAL: AtomicU64 = AtomicU64::new(1);

/// A texture the title placed, by its start address.
struct Entry {
    key: [u32; 14],
    /// The first level its last event showed.
    first: u32,
    /// Its last event's number ([`SERIAL`]) and kind ([`NEW`] and the others).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    serial: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    kind: usize,
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
    /// For the check: the hash of the bytes read for its last upload, and
    /// the frame of its last event.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    hash: Option<blake3::Hash>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// With the check: the title's return chain of its last event.
    #[cfg(feature = "diagnostics")]
    chain: [u64; crate::writers::DEPTH],
}

/// Exact membership for the descriptor paths that mostly ask about buffer
/// slots. Only the registry writes it. A slot keeps the same cell as long
/// as any flag is set, even across a rebind, release or transfer to a freed
/// hold. Readers never follow a pointer into a map or touch a texture.
mod slots {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(super) const SHOWN: u64 = 1;
    pub(super) const HELD: u64 = 2;
    pub(super) const FREED: u64 = 4;
    pub(super) const WRITTEN: u64 = 8;
    pub(super) const CHANGING: u64 = 16;
    /// With [`SHOWN`]: the texture's memory was released.
    pub(super) const LINGERS: u64 = 32;
    const FLAGS: u64 = SHOWN | HELD | FREED | WRITTEN | CHANGING | LINGERS;
    const BITS: u32 = 15;

    // Multiplication by an odd number permutes u64. The bucket takes the
    // high bits and the tag keeps all remaining bits, leaving room for the
    // flags even for unaligned handles. Zero flags alone mean vacant.
    fn locate(handle: u64) -> (&'static Cell, u64) {
        static TABLE: [Cell; 1 << BITS] = [const { Cell::new() }; 1 << BITS];
        let hash = handle.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (&TABLE[(hash >> (64 - BITS)) as usize], hash << BITS)
    }

    // Overflow cells stay linked and are reused up to the bucket's peak
    // occupancy. OnceLock::get never waits, even during first publication.
    struct Cell {
        word: AtomicU64,
        next: OnceLock<Box<Cell>>,
    }

    impl Cell {
        const fn new() -> Self {
            Self { word: AtomicU64::new(0), next: OnceLock::new() }
        }

        fn read(&self, tag: u64) -> u64 {
            let mut cell = self;
            loop {
                let word = cell.word.load(Ordering::Acquire);
                if word != 0 && word & !FLAGS == tag {
                    return word & FLAGS;
                }
                let Some(next) = cell.next.get() else { return 0 };
                cell = next;
            }
        }

        fn publish(&self, tag: u64, flags: u64) {
            let mut cell = self;
            let mut vacant = None;
            loop {
                let word = cell.word.load(Ordering::Relaxed);
                if word == 0 {
                    vacant.get_or_insert(cell);
                } else if word & !FLAGS == tag {
                    if word & FLAGS != flags {
                        cell.word.store(if flags == 0 { 0 } else { tag | flags }, Ordering::Release);
                    }
                    return;
                }
                let Some(next) = cell.next.get() else { break };
                cell = next;
            }
            // Search past holes before reusing one. Moving a live tag
            // behind a reader's back could give it a false negative.
            if flags != 0 {
                let at = vacant.unwrap_or_else(|| cell.next.get_or_init(|| Box::new(Cell::new())));
                at.word.store(tag | flags, Ordering::Release);
            }
        }
    }

    #[inline]
    pub(super) fn get(handle: u64) -> u64 {
        let (cell, tag) = locate(handle);
        cell.read(tag)
    }

    // A claim for this exact handle requires a locked recheck. Keep the
    // lookup itself lock-free even while the drain holds LINGER.
    #[inline]
    pub(super) fn may_have(handle: u64, flags: u64) -> bool {
        get(handle) & (flags | CHANGING) != 0
    }

    pub(super) fn publish(handle: u64, flags: u64) {
        let (cell, tag) = locate(handle);
        cell.publish(tag, flags);
    }

    #[cfg(test)]
    pub(super) fn collisions<const N: usize>(base: u64) -> [u64; N] {
        let mut handles = (base..).step_by(32).filter(|&h| std::ptr::eq(locate(h).0, locate(base).0));
        std::array::from_fn(|_| handles.next().unwrap())
    }

    #[test]
    fn collisions_reuse_holes_without_moving_live_slots() {
        let cell = Cell::new();
        let (a, b, c) = (0, 1 << BITS, 2 << BITS);
        cell.publish(a, SHOWN);
        cell.publish(b, HELD);
        cell.publish(a, 0);
        cell.publish(b, FREED);
        assert_eq!(cell.read(a), 0);
        assert_eq!(cell.read(b), FREED);
        cell.publish(c, SHOWN | HELD);
        assert_eq!(cell.read(c), SHOWN | HELD);
        assert_eq!(cell.next.get().unwrap().read(b), FREED);
        assert!(cell.next.get().unwrap().next.get().is_none());
        cell.publish(b, 0);
        assert_eq!(cell.read(b), 0);
    }
}

#[derive(Default)]
struct Registry {
    entries: BTreeMap<u64, Entry>,
    /// Title slots whose host slot shows a texture of the registry: by
    /// handle the view it was made from, and by address the handles and
    /// textures.
    // Slot and handle lookups are exact. Only entries and by_address need
    // ordered ranges when the title releases an address interval.
    by_handle: crate::host::FastMap<u64, Shown>,
    /// Kept in handle order for the drain. Changes to the slot and its
    /// holds are one registry transaction, including on overlapping heaps.
    held: BTreeMap<u64, Held>,
    freed: crate::host::FastMap<u64, Freed>,
    /// Title slots whose record a texture event wrote (device 0x230 through
    /// [`placed`]: the title's own view slot of the texture), with that
    /// record's key (`descriptor::record_key`). A record copied into a slot
    /// is not the slot's own ([`hold`]).
    written: crate::host::FastMap<u64, u64>,
    by_address: BTreeMap<u64, Vec<(u64, Arc<Hosted>)>>,
    /// Title slots whose host slot still shows a texture whose memory the
    /// title released ([`release`]): the view it was made from and the
    /// texture, until the slot is made again or made null ([`linger`]). The
    /// console's slot names the released memory until the title writes it.
    lingering: crate::host::FastMap<u64, (Shown, Arc<Hosted>)>,
    /// By mip handle, in the order exchanged: the entries that wait behind
    /// the handle's entry until a drain has sent their texture's copies
    /// ([`handle_shows`], [`handles_sent`]).
    waiting: crate::host::FastMap<u64, Vec<Entry>>,
    /// Where the check goes on.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    cursor: u64,
}

impl Registry {
    fn publish_slot(&self, handle: u64) {
        let mut flags = 0;
        if self.by_handle.contains_key(&handle) {
            flags |= slots::SHOWN;
        } else if self.lingering.contains_key(&handle) {
            flags |= slots::SHOWN | slots::LINGERS;
        }
        if self.held.contains_key(&handle) {
            flags |= slots::HELD;
        }
        if self.freed.contains_key(&handle) {
            flags |= slots::FREED;
        }
        if self.written.contains_key(&handle) {
            flags |= slots::WRITTEN;
        }
        slots::publish(handle, flags);
    }

    /// The slot is made from `view` of the texture `found` has, or (none)
    /// shows no texture of the registry. Reuse its position if the caller
    /// already found it under this same registry lock.
    fn show(&mut self, handle: u64, view: &View, found: &Found, position: Option<usize>) {
        let (Ok((hosted, resolved)), View::Placed(_, resource, desc)) = (&found.texture, view) else {
            self.forget_slot(handle);
            return;
        };
        let at = address(desc);
        let mut words = [0; 10];
        words.copy_from_slice(&desc[..10]);
        let shown =
            Shown { address: at, key: crate::resource::placed_desc_key(resource), view: words, resolved: *resolved };
        // A mip change often rebinds the same slot at the same address.
        // Preserve the reverse index and its allocation in this common case.
        if let Some(old) = self.by_handle.get_mut(&handle)
            && old.address == at
            && let Some(slots) = self.by_address.get_mut(&at)
            && let Some(at) = position
                .filter(|&i| slots.get(i).is_some_and(|(slot, _)| *slot == handle))
                .or_else(|| slots.iter().position(|(slot, _)| *slot == handle))
        {
            *old = shown;
            let texture = &mut slots[at].1;
            if !Arc::ptr_eq(texture, hosted) {
                *texture = hosted.clone();
            }
            // Match forget_slot followed by push, including the order in
            // which the next drain will remake the other copied slots.
            if at + 1 < slots.len() {
                slots[at..].rotate_left(1);
            }
            return;
        }
        self.forget_slot(handle);
        self.by_handle.insert(handle, shown);
        self.by_address.entry(at).or_default().push((handle, hosted.clone()));
    }

    fn forget_slot(&mut self, handle: u64) {
        self.lingering.remove(&handle);
        let Some(Shown { address: at, .. }) = self.by_handle.remove(&handle) else { return };
        if let Some(slots) = self.by_address.get_mut(&at) {
            slots.retain(|(h, _)| *h != handle);
            if slots.is_empty() {
                self.by_address.remove(&at);
            }
        }
    }

    /// No entry at `address` after an event that makes none; the event is
    /// the address's last view write. The staged views' entries of the
    /// views written there before it end (`crate::descriptor::stage::left`).
    fn unplace(&mut self, address: u64) {
        self.remove_entry(address);
        crate::descriptor::stage::left(address, address + 1);
    }

    /// The entry at `address` leaves the registry, and those waiting
    /// behind it (a mip handle's, [`handle_shows`]).
    fn remove_entry(&mut self, address: u64) {
        if let Some(e) = self.entries.remove(&address) {
            e.hosted.leave();
        }
        if !self.waiting.is_empty()
            && let Some(waiting) = self.waiting.remove(&address)
        {
            for e in waiting {
                e.hosted.leave();
            }
        }
    }

    /// The starts of the entries whose range meets `[start, end)`.
    fn meeting(&self, start: u64, end: u64) -> Vec<u64> {
        let mut hit = Vec::new();
        self.each_meeting(start, end, |a, _| hit.push(a));
        hit
    }

    /// [`Registry::meeting`] without a list: `f(start, entry)` for each, in
    /// address order. A placement event (thousands a second while the title
    /// streams) asks it under the registry lock, mostly to find only its own
    /// entry: no allocation and no second lookup per entry met.
    fn each_meeting(&self, start: u64, end: u64, mut f: impl FnMut(u64, &Entry)) {
        if let Some((&a, e)) = self.entries.range(..start).next_back()
            && e.shape.meets(a, start, end)
        {
            f(a, e);
        }
        for (&a, e) in self.entries.range(start..end) {
            f(a, e);
        }
    }
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn with_registry<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Registry::default))
}

/// Publish the result of every single-slot change before unlocking.
/// A decision that can create a hold or show a texture first publishes
/// CHANGING, so a teardown on an overlapping heap (separate descriptor
/// lock) cannot miss an in-progress decision. A miss before that claim
/// orders before the decision. During removal the old flags stay visible
/// until the release store, and mutating hits recheck under the lock.
fn with_slot<R>(handle: u64, f: impl FnOnce(&mut Registry) -> R) -> R {
    with_registry(|r| {
        let result = f(r);
        r.publish_slot(handle);
        result
    })
}

/// An upload waiting for a drain.
struct Pending {
    late: Arc<Late>,
    /// The frame its event came in.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
}

/// A queued upload's bytes. The title leaves the memory a view names as it
/// is from the view's write to the memory's release (on the console the GPU
/// reads it there at every draw), so the bytes need not be read inside the
/// title's call: the texture thread reads and detiles them ([`read_late`]),
/// or the drain that reaches the upload first. A release of the memory
/// marks the upload ([`release`], before the memory goes): a read that ends
/// after the mark is thrown away, and none starts.
struct Late {
    hosted: Arc<Hosted>,
    shape: Arc<Shape>,
    address: u64,
    read_by: ReadBy,
    state: Mutex<Bytes>,
    /// Both readers must finish this event before advancing in queue order.
    settled: Condvar,
    /// Only a blocked head registers a wake. The upload queue owns the
    /// event through settlement. Never keep its worker alive through it.
    deferred: OnceLock<std::sync::Weak<Shard>>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Late {}
// SAFETY: as above.
unsafe impl Sync for Late {}

enum ReadBy {
    Either,
    /// `ours` can run before the write. Only the drain may read its result.
    DrainOnly,
}

enum ReadTurn<'a> {
    Drain,
    Worker,
    Defer(&'a Arc<Shard>),
}

/// A worker owns this charge until publication. Keep it outside the
/// unwinding read so cancellation and panic follow the same refund path.
struct UploadCharge {
    bytes: u64,
    epoch: u64,
}

enum Bytes {
    /// Not read yet.
    Waiting,
    /// One reader owns this event.
    Reading,
    /// Released while reading. The reader still owns its turn until it exits.
    Cancelled,
    /// In upload memory (the buffer and the offset in it; none: they could
    /// not be detiled, no copy), with the bytes counted against [`upload_bound`].
    Read(Option<(ID3D12Resource, u64)>, u64),
    /// Their memory was released first: no copy, only the move to the
    /// shader-read state.
    Dropped,
}

impl Bytes {
    fn pending(&self) -> bool {
        matches!(self, Self::Waiting | Self::Reading | Self::Cancelled)
    }

    fn cancel(&mut self, retired: &mut Vec<ID3D12Resource>) -> Option<u64> {
        let bytes = match self {
            Self::Dropped | Self::Cancelled => return None,
            Self::Read(upload, bytes) => {
                if let Some((buffer, _)) = upload.take() {
                    retired.push(buffer);
                }
                *bytes
            }
            Self::Waiting => 0,
            Self::Reading => {
                *self = Self::Cancelled;
                return Some(0);
            }
        };
        *self = Self::Dropped;
        Some(bytes)
    }
}

// Initialized with the reader pool, never from inside an event lock.
static REPORT_READ_WAITS: OnceLock<bool> = OnceLock::new();

impl Late {
    fn new(hosted: Arc<Hosted>, shape: Arc<Shape>, address: u64, read_by: ReadBy) -> Arc<Late> {
        Arc::new(Late {
            hosted,
            shape,
            address,
            read_by,
            state: Mutex::new(Bytes::Waiting),
            settled: Condvar::new(),
            deferred: OnceLock::new(),
        })
    }

    fn state(&self) -> std::sync::MutexGuard<'_, Bytes> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn read_with(&self, by_drain: bool, read: impl FnOnce(&mut Option<UploadCharge>) -> Bytes) {
        self.read_turn(if by_drain { ReadTurn::Drain } else { ReadTurn::Worker }, read);
    }

    // Register under the state lock, before the drain/release can settle
    // this head. A wake queued before the worker records the address is
    // safe: only that same worker can consume it, on its next turn.
    fn defer(&self, shard: &Arc<Shard>) {
        self.deferred.get_or_init(|| Arc::downgrade(shard));
    }

    fn resume_address(&self) {
        if let Some(shard) = self.deferred.get().and_then(std::sync::Weak::upgrade) {
            shard.resume(self.address);
        }
    }

    // One warning per long drain wait, even on spurious wakes. Reporting
    // takes no event lock. A timeout is never permission to consume bytes:
    // only the reader may leave Reading/Cancelled, including during logging.
    #[cold]
    fn wait_for_worker<'a>(
        &'a self,
        state: std::sync::MutexGuard<'a, Bytes>,
        after: std::time::Duration,
        warn: impl FnOnce(bool),
    ) -> std::sync::MutexGuard<'a, Bytes> {
        let busy = |s: &mut Bytes| matches!(s, Bytes::Reading | Bytes::Cancelled);
        let (state, timeout) = self.settled.wait_timeout_while(state, after, busy)
            .unwrap_or_else(|e| e.into_inner());
        if !timeout.timed_out() || !matches!(*state, Bytes::Reading | Bytes::Cancelled) {
            return state;
        }
        let cancelled = matches!(*state, Bytes::Cancelled);
        drop(state);
        warn(cancelled);
        self.settled.wait_while(self.state(), busy).unwrap_or_else(|e| e.into_inner())
    }

    // Both queues follow registry order per address. False leaves just
    // this address to the drain. A blocking reader waits with only the
    // event mutex, never the shard, registry or upload queue.
    fn read_turn(&self, turn: ReadTurn<'_>, read: impl FnOnce(&mut Option<UploadCharge>) -> Bytes) -> bool {
        let by_drain = matches!(turn, ReadTurn::Drain);
        {
            let mut state = self.state();
            // A drain-only event holds the worker's place even before its
            // read starts. The drain always reaches it before later uploads.
            let wait_for_drain = !by_drain && matches!(self.read_by, ReadBy::DrainOnly);
            while matches!(*state, Bytes::Reading | Bytes::Cancelled)
                || (wait_for_drain && matches!(*state, Bytes::Waiting))
            {
                if let ReadTurn::Defer(shard) = turn {
                    self.defer(shard);
                    return false;
                }
                state = if by_drain && REPORT_READ_WAITS.get() == Some(&true) {
                    self.wait_for_worker(state, std::time::Duration::from_secs(2), |cancelled| {
                        tracing::warn!(
                            address = format_args!("{:#x}", self.address),
                            level = self.shape.base,
                            cancelled,
                            "texture events: drain still waiting for a texture worker after 2 s"
                        );
                    })
                } else {
                    self.settled.wait(state).unwrap_or_else(|e| e.into_inner())
                };
            }
            if !matches!(*state, Bytes::Waiting) {
                return true;
            }
            *state = Bytes::Reading;
        }

        // Keep Reading visible through all metadata updates. A panic on
        // either path must also release the other reader.
        let mut charge = None;
        let (mut next, panic) = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read(&mut charge))) {
            Ok(next) => (next, None),
            Err(error) => (Bytes::Waiting, Some(error)),
        };
        // take() cannot advance the epoch while this read is pending.
        // Sample before locking state to preserve QUEUE -> state ordering.
        #[cfg(debug_assertions)]
        let publication_epoch = charge.as_ref().map(|_| with_queue(|q| q.bytes_epoch));
        let mut state = self.state();
        if let Some(charge) = charge {
            if let Bytes::Read(_, counted) = &mut next
                && matches!(*state, Bytes::Reading)
            {
                // Transfer to the published event under the same lock as
                // discard(). Release or take now owns the accounted bytes.
                #[cfg(debug_assertions)]
                debug_assert_eq!(publication_epoch, Some(charge.epoch));
                *counted = charge.bytes;
            } else {
                // Reading/Cancelled remains reader-owned until settlement.
                // Never acquire QUEUE under state. Recheck for a concurrent
                // cancellation after the refund, before waking either reader.
                drop(state);
                with_queue(|q| q.refund(charge));
                state = self.state();
            }
        }
        let cancelled = matches!(*state, Bytes::Cancelled);
        let dropped = if cancelled {
            *state = Bytes::Dropped;
            Some(next)
        } else {
            *state = next;
            None
        };
        let done = !state.pending();
        self.settled.notify_all();
        drop(state);
        drop(dropped);
        if by_drain {
            if done {
                self.resume_address();
            }
            if let Some(error) = panic {
                std::panic::resume_unwind(error);
            }
            return done;
        }
        if panic.is_some() {
            tracing::warn!("texture events: reader panicked, leaving unread bytes to the drain");
        }
        if done {
            return true;
        }
        // A worker over the upload bound hands this read back to the drain.
        // A later, smaller upload must not overtake it.
        let mut state = self.state();
        while state.pending() {
            if let ReadTurn::Defer(shard) = turn {
                self.defer(shard);
                return false;
            }
            state = self.settled.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        true
    }

    // Only Waiting -> Dropped unblocks an address here. A cancelled
    // reader still owns its turn. Read was already settled, so neither
    // release nor take may send a second wake for a now different head.
    fn discard(&self, retired: &mut Vec<ID3D12Resource>) -> Option<u64> {
        let mut state = self.state();
        let resume = matches!(*state, Bytes::Waiting);
        let freed = state.cancel(retired)?;
        drop(state);
        self.settled.notify_all();
        if resume {
            self.resume_address();
        }
        Some(freed)
    }
}

/// Reads and detiles `late`'s bytes unless done or of no use any more.
/// `by_drain`: a drain reads what the texture thread has not reached; the
/// texture thread leaves an upload over the upload bound to the drain.
fn read_late(late: &Late, by_drain: bool) {
    late.read_with(by_drain, |charge| read_bytes(late, by_drain, charge));
}

fn read_bytes(late: &Late, by_drain: bool, charge: &mut Option<UploadCharge>) -> Bytes {
    let _zone = larp_tracy::zone!("texture events: detile");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // The host texture, if no slot needed it yet: here, on the texture
    // thread, for nearly every one. One the host has no memory for has no
    // copy, and its entry leaves: its views read null.
    if late.hosted.texture(if by_drain { Maker::Drain } else { Maker::Thread }).is_none() {
        if matches!(*late.state(), Bytes::Reading) {
            add(REFUSED, 1);
            let gone = with_registry(|r| {
                let its = r.entries.get(&late.address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &late.hosted));
                if its {
                    r.unplace(late.address);
                }
                its
            });
            if gone {
                told(late.address);
            }
        }
        return Bytes::Read(None, 0);
    }
    if !matches!(*late.state(), Bytes::Reading) {
        add(READ_RELEASED, 1);
        return Bytes::Dropped;
    }
    let footprints = late.shape.footprints(&late.hosted.desc);
    let bound = upload_bound();
    let memory = footprints.and_then(|f| {
        upload_then(
            f.total,
            |q| q.may_upload(late, by_drain, f.total, bound),
            |q, cut| {
                if !by_drain {
                    *charge = Some(q.charge(f.total));
                }
                cut
            },
        )
    });
    let (Some(f), Some((buffer, offset, at))) = (footprints, memory) else {
        // No upload memory: the drain's turn, which goes without the copy.
        return if by_drain { Bytes::Read(None, 0) } else { Bytes::Waiting };
    };
    let mut hash = None;
    let reader = if by_drain { Reader::Drain } else { Reader::Thread };
    let (detiled, _missing) = with_runs(late.address, late.shape.size, &late.shape.runs, reader, |tiled| {
        if check_on() {
            hash = Some(hash_runs(tiled, &late.shape.runs));
        }
        crate::texture::detile_into(&late.shape.layout, tiled, at, &f.parts)
    });
    if !matches!(*late.state(), Bytes::Reading) {
        // Released while it was read: the bytes may be anything.
        add(READ_RELEASED, 1);
        return Bytes::Dropped;
    }
    #[cfg(feature = "diagnostics")]
    add(if by_drain { DRAIN_READ_US } else { LATE_US }, began.elapsed().as_micros() as u64);
    if !detiled {
        add(NOT_DETILED, 1);
        return Bytes::Read(None, 0);
    }
    add(if by_drain { BYTES_AT_DRAIN } else { BYTES_AT_EVENT }, f.total);
    if by_drain {
        add(DEFERRED, 1);
    }
    let before = late.hosted.read_for_copy(late.address, &late.shape, _missing);
    if filled_on() {
        filled_read(late, before);
    }
    // (Bytes not there are counted in diagnostics builds only.)
    if hash.is_some() || _missing > 0 {
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&late.address)
                && Arc::ptr_eq(&e.hosted, &late.hosted)
            {
                if hash.is_some() {
                    e.hash = hash;
                }
                #[cfg(feature = "diagnostics")]
                {
                    let serial = e.serial;
                    not_there(r, (late.address, serial), &late.shape, _missing, by_drain, crate::frame::current());
                }
            }
        });
    }
    Bytes::Read(Some((buffer, offset)), 0)
}

type QueuedRead = (Arc<Late>, crate::list::DetileQueued);

enum ShardWork {
    Read(QueuedRead),
    Resume(u64),
    #[cfg(test)]
    Stop,
}

// Producers enqueue under the registry lock, in the drain's order.
// The shard lock is a leaf: never inspect an event or read under it.
#[derive(Default)]
struct Shard {
    waiting: Mutex<VecDeque<ShardWork>>,
    ready: Condvar,
}

impl Shard {
    fn push(&self, late: Arc<Late>) {
        let queued = (late, crate::list::DetileQueued::new());
        lock(&self.waiting).push_back(ShardWork::Read(queued));
        self.ready.notify_one();
    }

    // External settlement is the only wake for a blocked address. Queue
    // the address itself so neither incoming work nor a wake has to scan
    // other heads. The same mutex protects the predicate and the wait.
    fn resume(&self, address: u64) {
        lock(&self.waiting).push_front(ShardWork::Resume(address));
        self.ready.notify_one();
    }

    fn next(&self) -> ShardWork {
        let mut waiting = lock(&self.waiting);
        loop {
            if let Some(item) = waiting.pop_front() {
                return item;
            }
            waiting = self.ready.wait(waiting).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn pop(&self) -> Arc<Late> {
        let ShardWork::Read((late, _)) = self.next() else {
            unreachable!("a sequential shard never defers an address");
        };
        late
    }

    fn run_deferred(self: &Arc<Self>, mut read: impl FnMut(&Late, &mut Option<UploadCharge>) -> Bytes) {
        // A key means the head is still owned by the drain. Only its
        // followers live here and keep their queue-pressure markers until
        // actually dequeued. The upload queue still owns every event.
        let mut blocked = HashMap::<u64, VecDeque<QueuedRead>>::new();
        let mut try_read = |(late, queued): QueuedRead| {
            drop(queued);
            late.read_turn(ReadTurn::Defer(self), |charge| read(&late, charge))
        };
        'work: loop {
            match self.next() {
                ShardWork::Read(item) => {
                    let address = item.0.address;
                    if let Some(followers) = blocked.get_mut(&address) {
                        followers.push_back(item);
                    } else if !try_read(item) {
                        blocked.insert(address, VecDeque::new());
                    }
                }
                ShardWork::Resume(address) => {
                    let Some(followers) = blocked.get_mut(&address) else {
                        debug_assert!(false, "only a blocked head may resume its address");
                        continue;
                    };
                    while let Some(item) = followers.pop_front() {
                        if !try_read(item) {
                            continue 'work;
                        }
                    }
                    blocked.remove(&address);
                }
                #[cfg(test)]
                ShardWork::Stop => return,
            }
        }
    }

    fn run(self: &Arc<Self>, defer_blocked: bool) {
        if defer_blocked {
            self.run_deferred(|late, charge| read_bytes(late, false, charge));
        } else {
            loop {
                read_late(&self.pop(), false);
            }
        }
    }
}

/// New Windows threads start at NORMAL. Keep that priority and only apply
/// the optional E-core affinity. A failed placement must not strand work.
pub(crate) fn start_texture_worker(name: &str) {
    if std::panic::catch_unwind(|| {
        larp_tracy::thread_name(name);
        crate::host::background_thread(true);
    }).is_err() {
        tracing::warn!("{name}: background worker setup panicked, continuing");
    }
}

fn texture_threads(logical: usize, setting: Option<&str>) -> usize {
    setting
        .and_then(|s| s.trim().parse().ok())
        .filter(|n| (1..=8).contains(n))
        .unwrap_or_else(|| crate::mips::pool_workers(logical))
}

fn shard_index(address: u64, count: usize) -> usize {
    ((address >> 12) ^ (address >> 24)) as usize % count
}

/// Route only over successful starts. With no readers the drain still
/// owns every pending upload and reads it inline.
fn texture_shards() -> &'static [Arc<Shard>] {
    static POOL: OnceLock<Vec<Arc<Shard>>> = OnceLock::new();
    POOL.get_or_init(|| {
        let logical = crate::host::effective_frame_threads();
        let count = texture_threads(logical, std::env::var("LARP_TEXEVENT_THREADS").ok().as_deref());
        static DEFER: OnceLock<bool> = OnceLock::new();
        let defer_blocked = crate::perf_flags::env_bool_default_off(
            &DEFER,
            "LARP_TEXEVENTS_DEFER_BLOCKED",
            "defer blocked texture addresses independently",
        );
        crate::perf_flags::env_bool_default_off(
            &REPORT_READ_WAITS,
            "LARP_TEXEVENTS_WAIT_LOG",
            "report long texture drain waits",
        );
        let mut shards = Vec::with_capacity(count);
        for i in 0..count {
            let shard = Arc::new(Shard::default());
            let reader = shard.clone();
            let name = format!("larp-textures-{i}");
            let builder = std::thread::Builder::new().name(name.clone());
            let run = move || {
                start_texture_worker(&name);
                reader.run(defer_blocked);
            };
            match builder.spawn(run) {
                Ok(_) => shards.push(shard),
                Err(error) => tracing::warn!(%error, i, "texture events: reader unavailable"),
            }
        }
        shards
    })
}

struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    used: u64,
}

#[derive(Default)]
struct Queue {
    uploads: Vec<Pending>,
    /// Title slots the events wrote, to make at the drain.
    mirrors: Vec<u64>,
    /// Title slots showing a texture whose levels with bytes changed, made
    /// again at the drain after its copy (`LARP_FILLED_LEVELS`).
    remakes: Vec<u64>,
    /// Title slots to make null at the drain if their host slot still shows
    /// that texture (its memory was released).
    unbind: Vec<(u64, Arc<Hosted>)>,
    /// Upload bytes waiting, including in-flight worker reservations.
    bytes: u64,
    bytes_epoch: u64,
    arena: Option<Arena>,
    last_cut: Option<std::time::Instant>,
    /// Arenas made and not cut from yet, for the next that is short of room
    /// (`LARP_UPLOAD_ARENA_SHARED`, [`upload_then`]).
    spares: Vec<Arena>,
    /// A thread (or the arena thread, [`make_ahead`]) is making an arena:
    /// a cut short of room waits for it rather than making one of its own.
    making: bool,
}
// SAFETY: D3D12 objects are free-threaded; the arena's mapping is written
// only by the thread that cut the piece.
unsafe impl Send for Queue {}

/// Upload memory a cut lacks ([`Queue::cut`]): a buffer of its own of
/// that many bytes, or a new arena.
enum Want {
    Own(u64),
    Arena,
}

/// Upload memory made for a [`Want`], with no lock held ([`make_upload`]).
enum Made {
    Own(ID3D12Resource, *mut u8),
    Arena(Arena),
}

/// The upload buffer, offset and mapped CPU pointer for a cut.
type Cut = (ID3D12Resource, u64, *mut u8);

/// The upload memory `want` asks for. Called with no lock held: a creation
/// is a driver call.
fn make_upload(want: Want) -> Option<Made> {
    let host = crate::host::host()?;
    Some(match want {
        Want::Own(len) => {
            let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, len)?;
            Made::Own(buffer, data)
        }
        Want::Arena => {
            let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, ARENA)?;
            crate::host::name(&buffer, || "texture events' upload memory".into());
            Made::Arena(Arena { buffer, data, used: 0 })
        }
    })
}

impl Queue {
    // upload_then rechecks this under QUEUE after every arena wait.
    fn may_upload(&self, late: &Late, by_drain: bool, len: u64, bound: u64) -> bool {
        (by_drain || self.bytes == 0 || self.bytes.saturating_add(len) <= bound)
            && matches!(*late.state(), Bytes::Reading)
    }

    fn charge(&mut self, bytes: u64) -> UploadCharge {
        self.bytes += bytes;
        UploadCharge { bytes, epoch: self.bytes_epoch }
    }

    fn refund(&mut self, charge: UploadCharge) {
        if charge.epoch == self.bytes_epoch {
            debug_assert!(self.bytes >= charge.bytes, "upload refund exceeds the queued bytes");
            self.bytes = self.bytes.saturating_sub(charge.bytes);
        }
    }

    fn clear_bytes(&mut self) {
        self.bytes = 0;
        self.bytes_epoch = self.bytes_epoch.wrapping_add(1);
    }

    // Uploads only append until taken as a whole. A competing take can
    // replace the entire queue, so validate the last event by identity.
    fn after_read(&self, read: &Option<(usize, Arc<Late>)>) -> &[Pending] {
        if let Some((last, event)) = read
            && self.uploads.get(*last).is_some_and(|p| Arc::ptr_eq(&p.late, event))
        {
            return &self.uploads[last + 1..];
        }
        &self.uploads
    }

    // Under the registry lock, give both readers the same order, including
    // uploads the worker must wait for without reading.
    fn enqueue(&mut self, late: Arc<Late>, frame: u64, shards: &[Arc<Shard>]) {
        late.hosted.queued.fetch_add(1, Relaxed);
        self.uploads.push(Pending { late: late.clone(), frame });
        if !shards.is_empty() {
            shards[shard_index(late.address, shards.len())].push(late);
        }
    }

    /// `len` bytes of upload memory on [`PLACEMENT`], cut from the arena, or
    /// what must be made first. `made`, memory made for an earlier `Want` of
    /// the same `len`: a buffer of its own is taken; an arena replaces the
    /// current one only if that still lacks room. What is not used any more
    /// (the made arena, or the one it replaced) is handed back, to be let go
    /// after the lock.
    fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>), Want> {
        if len > OWN_UPLOAD {
            return match made {
                Some(Made::Own(buffer, data)) => Ok(((buffer, 0, data), None)),
                _ => Err(Want::Own(len)),
            };
        }
        let len = len.next_multiple_of(PLACEMENT);
        let spare = if self.arena.as_ref().is_none_or(|a| a.used + len > ARENA) {
            match made {
                Some(Made::Arena(a)) => self.arena.replace(a).map(Made::Arena),
                _ => return Err(Want::Arena),
            }
        } else {
            made
        };
        let a = self.arena.as_mut().ok_or(Want::Arena)?;
        let at = a.used;
        a.used += len;
        if self.last_cut.is_none() && self.spares.len() >= SPARES {
            DRAIN_AT.store(0, Release);
        }
        self.last_cut = Some(std::time::Instant::now());
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Ok(((a.buffer.clone(), at, unsafe { a.data.add(at as usize) }), spare))
    }
}

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);
// Published under QUEUE. All event mutations use with_queue. Arena cuts
// and spare creation also run directly under QUEUE, so either can arm
// maintenance independently of the event producers.
// Zero means work now, MAX means no work. A finite deadline avoids
// reacquiring QUEUE every submission just to check an idle arena's age.
// A later cut may postpone trimming. take always rechecks under the lock.
static DRAIN_AT: AtomicU64 = AtomicU64::new(u64::MAX);

fn arena_tick(at: std::time::Instant) -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    at.saturating_duration_since(*START.get_or_init(|| at)).as_millis() as u64
}

fn trim_at(last_cut: Option<std::time::Instant>, spares: usize) -> u64 {
    match last_cut {
        Some(last) if spares >= SPARES => arena_tick(last) + ARENA_IDLE.as_millis() as u64,
        _ => u64::MAX,
    }
}

impl Queue {
    fn drain_at(&self) -> u64 {
        if !self.uploads.is_empty() || !self.mirrors.is_empty() || !self.unbind.is_empty() || !self.remakes.is_empty() {
            return 0;
        }
        trim_at(self.last_cut, self.spares.len())
    }
}

/// Spare arenas kept at most ([`Queue::spares`]): each holds 32 MiB of a
/// heap of upload memory.
const SPARES: usize = 2;
const ARENA_IDLE: std::time::Duration = std::time::Duration::from_secs(10);

/// keep_spare already caps unused arenas at two. After a lull the
/// partially consumed arena also counts against that budget. Each cut
/// holds its own resource reference until the upload retires.
fn trim_idle<T>(active: &mut Option<T>, spares: usize, idle: std::time::Duration) -> Option<T> {
    if spares >= SPARES && idle >= ARENA_IDLE { active.take() } else { None }
}

/// How long a cut short of room waits for another thread's arena before it
/// makes one itself (a creation that never ends must not stop the uploads).
const ARENA_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// What a cut short of arena room does ([`upload_then`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Short {
    /// Installs a spare arena.
    Spare,
    /// Waits for the arena another thread is making.
    Wait,
    /// Makes the arena itself (and says so in [`Queue::making`]).
    Make,
}

/// [`Short`] for a queue with `spares` spare arenas, an arena being made
/// or not, after a wait that `waited_out` or not.
fn short(spares: usize, making: bool, waited_out: bool) -> Short {
    if spares > 0 {
        Short::Spare
    } else if making && !waited_out {
        Short::Wait
    } else {
        Short::Make
    }
}

/// Begin refilling at one quarter of an arena. Once there is a spare,
/// top up to the limit regardless of the current cut position.
fn ahead(used: Option<u64>, spares: usize, making: bool) -> bool {
    if making || spares >= SPARES {
        return false;
    }
    used.is_some_and(|used| spares > 0 || used > ARENA / 4)
}

impl Queue {
    fn make_ahead(&mut self) -> bool {
        let go = crate::perf_flags::upload_arena_ahead()
            && ahead(self.arena.as_ref().map(|a| a.used), self.spares.len(), self.making);
        if go {
            self.making = true;
        }
        go
    }

    /// An arena made ([`make_upload`]) kept as a spare; one past
    /// [`SPARES`] is handed back, to be let go after the lock.
    fn keep_spare(&mut self, arena: Arena) -> Option<Arena> {
        if self.spares.len() < SPARES {
            self.spares.push(arena);
            if self.last_cut.is_some() && self.spares.len() >= SPARES {
                DRAIN_AT.store(0, Release);
            }
            None
        } else {
            Some(arena)
        }
    }
}

/// Woken when an arena being made ([`Queue::making`]) is there or failed.
static ARENA_MADE: std::sync::Condvar = std::sync::Condvar::new();

/// Reserve and publish an upload under one lock. Driver calls happen
/// outside it. After each unlock, recheck both the caller's condition and
/// the available space. An oversized upload always gets its own buffer.
fn upload_then<R>(len: u64, may: impl Fn(&Queue) -> bool, then: impl FnOnce(&mut Queue, Cut) -> R) -> Option<R> {
    upload_then_with(len, crate::perf_flags::upload_arena_shared(), may, then, make_upload)
}

fn upload_then_with<R>(
    len: u64,
    shared: bool,
    may: impl Fn(&Queue) -> bool,
    then: impl FnOnce(&mut Queue, Cut) -> R,
    mut make: impl FnMut(Want) -> Option<Made>,
) -> Option<R> {
    let mut waiting = None;
    let mut failed = false;
    // COM releases can enter the driver. Retire arenas after unlocking.
    let mut gone: Vec<Arena> = Vec::new();
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let want = loop {
        let q = g.get_or_insert_with(Queue::default);
        if !may(q) {
            drop(g);
            drop(gone);
            return None;
        }
        match q.cut(len, None) {
            Ok((cut, _)) => {
                // Do not immediately repeat a refused allocation on the worker.
                let ahead = shared && !failed && q.make_ahead();
                let r = then(q, cut);
                drop(g);
                drop(gone);
                if ahead {
                    make_ahead();
                }
                return Some(r);
            }
            Err(want @ Want::Own(_)) => break want,
            Err(want) if !shared => break want,
            // A timed-out maker can finish alongside us. After failure take
            // any space it supplied, without waiting or allocating again.
            Err(Want::Arena) if failed && q.spares.is_empty() => return None,
            Err(Want::Arena) => match short(
                q.spares.len(),
                q.making,
                waiting.get_or_insert_with(std::time::Instant::now).elapsed() >= ARENA_WAIT,
            ) {
                Short::Spare => {
                    let spare = q.spares.pop().expect("a spare arena");
                    gone.extend(q.arena.replace(spare));
                }
                Short::Wait => {
                    g = ARENA_MADE
                        .wait_timeout(g, std::time::Duration::from_millis(100))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                Short::Make => {
                    // Waited out another's making: this one is made beside
                    // it, and `making` stays the other's.
                    let mine = !q.making;
                    q.making = true;
                    drop(g);
                    let made = make(Want::Arena);
                    g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                    let q = g.get_or_insert_with(Queue::default);
                    if mine {
                        q.making = false;
                    }
                    if let Some(Made::Arena(arena)) = made {
                        gone.extend(q.keep_spare(arena));
                    } else {
                        failed = true;
                    }
                    ARENA_MADE.notify_all();
                }
            },
        }
    };
    drop(g);
    drop(gone);
    // With sharing disabled, another caller can still install an arena.
    let made = make(want);
    if made.is_none() && len > OWN_UPLOAD {
        return None;
    }
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Queue::default);
    if !may(q) {
        drop(g);
        drop(made);
        return None;
    }
    let (cut, spare) = q.cut(len, made).ok()?;
    let r = then(q, cut);
    drop(g);
    drop(spare);
    Some(r)
}

/// Makes the next arena on the arena thread (started at the first), kept as
/// a spare ([`Queue::spares`]); [`Queue::making`] is set by the caller and
/// cleared here. Without the thread, nothing is made ahead.
fn make_ahead() {
    static THREAD: OnceLock<Option<std::sync::mpsc::SyncSender<()>>> = OnceLock::new();
    let thread = THREAD.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::sync_channel::<()>(1);
        let work = move || {
            crate::host::frame_thread();
            for () in receive {
                let made = make_upload(Want::Arena);
                let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                let q = g.get_or_insert_with(Queue::default);
                q.making = false;
                let extra = match made {
                    Some(Made::Arena(arena)) => q.keep_spare(arena),
                    _ => None,
                };
                drop(g);
                ARENA_MADE.notify_all();
                drop(extra);
            }
        };
        match std::thread::Builder::new().name("larp-upload-arenas".into()).spawn(work) {
            Ok(_) => Some(send),
            Err(e) => {
                tracing::warn!("texture events: no arena thread, arenas are made when one runs out: {e}");
                None
            }
        }
    });
    let sent = thread.as_ref().is_some_and(|send| send.try_send(()).is_ok());
    if !sent {
        with_queue(|q| q.making = false);
        ARENA_MADE.notify_all();
    }
}

fn with_queue<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Queue::default);
    let result = f(q);
    DRAIN_AT.store(q.drain_at(), Release);
    result
}

/// One event at a time: its registry decision, host texture and upload.
static EVENT: Mutex<()> = Mutex::new(());

const WARM_READ: usize = 256 << 10;

thread_local! {
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Who reads title memory through [`with_runs`] (counted apart where pages
/// are not there): an entry's read by the texture thread, by a drain (one
/// it reached first, over the upload bound, or again after a write of
/// ours), a texture object's host copy at its event or making, the check's
/// hash.
#[derive(Clone, Copy)]
enum Reader {
    Thread,
    Drain,
    Object,
    #[cfg(feature = "diagnostics")]
    Check,
}

/// `f` with `size` bytes from `address` of which only the pieces `runs`
/// (offset, length) are read from title memory (pages not there read as
/// zeros; counted by `reader`); the bytes between them are whatever this
/// thread's buffer held, and nothing may look at them. Also returns, in
/// diagnostics builds, the bytes of the runs that were not there (by
/// 64 KiB block, `crate::texture::mapped_bytes`; 0 in other builds).
fn with_runs<R>(address: u64, size: usize, runs: &[(u64, u64)], reader: Reader, f: impl FnOnce(&[u8]) -> R) -> (R, u64) {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        let bytes = &mut read[..size];
        let mut missing = 0;
        for &(at, len) in runs {
            let (at, len) = (at as usize, len as usize);
            let Some(piece) = bytes.get_mut(at..at + len) else { continue };
            let from = address + at as u64;
            if !crate::host::read_title(from as *const u8, piece) {
                add(UNREADABLE + reader as usize, 1);
                if cfg!(feature = "diagnostics") || filled_on() {
                    missing += (len as u64).saturating_sub(crate::texture::mapped_bytes(from as *const u8, len));
                }
                // The piecewise copy skips what is not there: zeros first,
                // not the bytes of an earlier read of this thread's.
                piece.fill(0);
                crate::host::copy_mapped(piece.as_mut_ptr(), from as *const u8, len, false);
            }
        }
        let result = f(bytes);
        if read.capacity() > WARM_READ {
            read.clear();
            read.shrink_to(WARM_READ);
        }
        (result, missing)
    })
}

/// Diagnostics: the levels an entry shows were not all there at its read
/// (`missing` bytes of them, read as zeros): counted, and followed until a
/// later event at the address or the entry's release ([`NOT_THERE`]), so
/// the report says how long such zeros were shown. Called with the
/// registry's lock held.
#[cfg(feature = "diagnostics")]
fn not_there(r: &Registry, entry: (u64, u64), shape: &Shape, missing: u64, at_drain: bool, frame: u64) {
    if missing == 0 {
        return;
    }
    add(MISSING_READS, 1);
    add(MISSING_BYTES, missing);
    let shown: u64 = shape.runs.iter().map(|r| r.1).sum();
    let seen = format!(
        "{missing:#x} of the {shown:#x} bytes of its shown levels not there at its {} read",
        if at_drain { "drain's" } else { "event's" },
    );
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            entry = %described(r, entry.0, frame),
            seen = %seen,
            "texture events: the levels an entry shows were not all there at its read (zeros shown until a later \
             event at its address or its release; followed)"
        );
    }
    follow(NOT_THERE, entry, None, frame, seen);
}

/// The first title level of `shape` from which every level's
/// bytes at `address` are there now (by 64 KiB block,
/// `crate::texture::mapped_bytes`), the levels from `l` on being the pieces
/// [`runs`] gives for `l` (the smaller levels first in each slice). Where
/// the layout's slices are not the title's (3D, thick), all or nothing.
/// `NONE_THERE`: not even the smallest level.
fn complete_from(address: u64, shape: &Shape) -> u32 {
    let there = |pieces: &[(u64, u64)]| {
        pieces.iter().all(|&(at, len)| crate::texture::mapped_bytes((address + at) as *const u8, len as usize) >= len)
    };
    (shape.held..shape.layout.desc.mips.max(shape.held + 1))
        .find(|&level| match runs(&shape.layout, level) {
            Some(pieces) => there(&pieces),
            None => level == shape.held && there(&shape.runs),
        })
        .unwrap_or(NONE_THERE)
}

/// `LARP_FILLED_LEVELS` (on; `=0` or `=off` disables it), ported from DILIH's
/// `DILIH_FILLED_LEVELS` and `DILIH_FILLED_WATCH`: a placed texture whose read
/// found pages of its finer levels not there (zeros, black) is shown from the
/// first level whose bytes were all there ([`find`], [`shown_from`]); its slots
/// are made again when that level changes ([`filled_read`]), and its memory is
/// looked at again every [`WATCH_FRAMES`] frames until all its levels are there,
/// read again once more of them are ([`filled_watch`]).
fn filled_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::enabled_by_default("LARP_FILLED_LEVELS");
        tracing::info!(on, "textures: views start at the first level whose bytes are there (LARP_FILLED_LEVELS)");
        on
    })
}

/// The first title level a view of an entry shows: `held`, or with
/// [`filled_on`] the first level whose bytes were there at its last read
/// (`present`) where that is a later level below `end` (the host
/// texture's last level + 1, in title levels).
fn shown_from(held: u32, present: u32, end: u32) -> u32 {
    if filled_on() { shown_from_levels(held, present, end) } else { held }
}

fn shown_from_levels(held: u32, present: u32, end: u32) -> u32 {
    if present > held && present < end { present } else { held }
}

/// A texture's first level with all bytes there at its last read
/// ([`Hosted`]'s `present`): no read of it went into a copy yet.
pub(crate) const NEVER_READ: u32 = u32::MAX;
/// Its last read found not even the smallest level's bytes all there.
pub(crate) const NONE_THERE: u32 = u32::MAX - 1;

/// Frames between looks at the memory of textures that lack levels.
const WATCH_FRAMES: u64 = 8;
/// Textures looked at in one pass: at least (or all, if fewer lack levels)...
const WATCH_MOST_MIN: usize = 256;
/// ...and at most, half the backlog in between ([`watch_batch`]).
const WATCH_MOST_MAX: usize = 1024;
/// A pass's time on the drain, at most (microseconds): a large backlog of
/// textures that lack levels cannot stall a submission.
const WATCH_BUDGET_US: u64 = 500;

/// The entries whose last read lacked levels ([`filled_watch`]): their
/// starts, each with the frame it was first found lacking, and where the
/// last pass stopped.
///
/// Ported from larp-more-better v0.6.1 (GPL-3.0-or-later, its A1 rotating
/// watch). The set was walked from its lowest address each pass, at most
/// [`WATCH_MOST_MIN`] a pass: with more low-address textures lacking levels
/// for good (streamed out, never complete), those at higher addresses were
/// never looked at again and stayed on a coarse level (blurry or black
/// mips that popped only when the title read them again). A pass now
/// begins past the last one's end and wraps, so every entry is looked at.
struct LackingWatch {
    entries: BTreeMap<u64, u64>,
    cursor: Option<u64>,
}

impl LackingWatch {
    const fn new() -> Self {
        Self { entries: BTreeMap::new(), cursor: None }
    }

    /// `address` lacks levels, first found so at `frame` unless already
    /// watched. The count watched.
    fn insert(&mut self, address: u64, frame: u64) -> usize {
        self.entries.entry(address).or_insert(frame);
        self.entries.len()
    }

    /// `address` has all its levels: watched no more. The frames it was
    /// watched and the count left, if it was.
    fn complete(&mut self, address: u64, frame: u64) -> Option<(u64, usize)> {
        let first = self.entries.remove(&address)?;
        if self.entries.is_empty() {
            self.cursor = None;
        }
        Some((frame.saturating_sub(first), self.entries.len()))
    }

    /// Up to `most` starts from just past the cursor, wrapping to the
    /// lowest: each with whether it was reached by the wrap.
    fn take_batch(&self, most: usize) -> Vec<(u64, bool)> {
        let want = most.min(self.entries.len());
        let mut out = Vec::with_capacity(want);
        if want == 0 {
            return out;
        }
        match self.cursor {
            Some(last) => {
                use std::ops::Bound::{Excluded, Included, Unbounded};
                out.extend(self.entries.range((Excluded(last), Unbounded)).take(want).map(|(&a, _)| (a, false)));
                let rest = want - out.len();
                out.extend(self.entries.range((Unbounded, Included(last))).take(rest).map(|(&a, _)| (a, true)));
            }
            None => out.extend(self.entries.keys().take(want).map(|&a| (a, false))),
        }
        out
    }

    /// A pass ended at `last` (the last entry it looked at, so entries a
    /// budget cut short are first next time): those `done` (complete, or
    /// gone from the registry) are watched no more. The count left.
    fn commit_scan(&mut self, last: Option<u64>, done: &[u64]) -> usize {
        for address in done {
            self.entries.remove(address);
        }
        if self.entries.is_empty() {
            self.cursor = None;
        } else if let Some(last) = last {
            self.cursor = Some(last);
        }
        self.entries.len()
    }
}

/// Textures a pass looks at for `lacking` watched: all up to
/// [`WATCH_MOST_MIN`], then half the backlog up to [`WATCH_MOST_MAX`].
fn watch_batch(lacking: usize) -> usize {
    if lacking <= 2 * WATCH_MOST_MIN {
        lacking.min(WATCH_MOST_MIN)
    } else {
        (lacking / 2).clamp(WATCH_MOST_MIN, WATCH_MOST_MAX)
    }
}

static LACKING: Mutex<LackingWatch> = Mutex::new(LackingWatch::new());
/// Mirror of the count [`LACKING`] watches, so a complete read takes no
/// lock while nothing is watched.
static LACKING_COUNT: AtomicU64 = AtomicU64::new(0);
/// Since the start: reads that lacked levels, slots made again for a change
/// of the first level with bytes, reads again for levels come since.
static FILLED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn lacking() -> std::sync::MutexGuard<'static, LackingWatch> {
    LACKING.lock().unwrap_or_else(|e| e.into_inner())
}

/// After `late`'s read ([`read_late`]), whose texture noted `before` as its
/// first level with bytes at the read before: one that lacks levels is
/// watched, and if the level its views start at changed, the slots showing
/// it are made again at the drain that sends this copy: the staged views
/// that answer for its address answer no more and its kept copies end
/// (`crate::descriptor::stage::placed_mip_changed`; larp-more-better v0.6.1,
/// GPL-3.0-or-later, A1: `left` alone kept the staged SRVs of the old first
/// level answering, and a draw that found one by its record went on showing
/// the coarser or black level until something else moved it).
fn filled_read(late: &Late, before: u32) {
    let (held, end) = (late.shape.held, late.shape.base + late.shape.levels);
    let now = late.hosted.present.load(Relaxed);
    if now != held {
        let total = lacking().insert(late.address, crate::frame::current());
        LACKING_COUNT.store(total as u64, Relaxed);
        let n = FILLED[0].fetch_add(1, Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                reads = n,
                remade = FILLED[1].load(Relaxed),
                read_again = FILLED[2].load(Relaxed),
                address = format_args!("{:#x}", late.address),
                held,
                first_with_bytes = now,
                "textures: a read found levels without bytes; its views start at the first level with bytes (LARP_FILLED_LEVELS; said at powers of two)"
            );
        }
    } else if LACKING_COUNT.load(Relaxed) > 0 {
        let mut l = lacking();
        if l.complete(late.address, crate::frame::current()).is_some() {
            LACKING_COUNT.store(l.entries.len() as u64, Relaxed);
        }
    }
    if shown_from_levels(held, before, end) == shown_from_levels(held, now, end) {
        return;
    }
    let slots = slots_showing(&[late.address]);
    crate::descriptor::stage::placed_mip_changed(late.address);
    FILLED[1].fetch_add(slots.len() as u64, Relaxed);
    with_queue(|q| q.remakes.extend(slots));
}

/// Every [`WATCH_FRAMES`] frames (at a drain): the entries whose last read
/// lacked levels are looked at again, a batch at a time from where the last
/// pass stopped ([`LackingWatch`]), and one with more levels there now is
/// read again, as an event of the same view would ([`placed`]).
fn filled_watch() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let last = LAST.load(Relaxed);
    if frame < last + WATCH_FRAMES || LAST.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let addresses = {
        let l = lacking();
        l.take_batch(watch_batch(l.entries.len()))
    };
    if addresses.is_empty() {
        return;
    }
    let began = std::time::Instant::now();
    let over_budget = || began.elapsed().as_micros() as u64 >= WATCH_BUDGET_US;
    let mut done = Vec::new();
    let mut last_looked = None;
    for (i, (address, _wrapped)) in addresses.into_iter().enumerate() {
        if i > 0 && i % 16 == 0 && over_budget() {
            break;
        }
        last_looked = Some(address);
        let Some((shape, hosted)) = with_registry(|r| r.entries.get(&address).map(|e| (e.shape.clone(), e.hosted.clone())))
        else {
            done.push(address);
            continue;
        };
        let present = hosted.present.load(Relaxed);
        if present == shape.held {
            done.push(address);
            continue;
        }
        // (Not read yet, or a read queued: that read notes the levels.)
        if present == NEVER_READ || hosted.queued.load(Relaxed) > 0 {
            continue;
        }
        if complete_from(address, &shape) >= present {
            continue;
        }
        let _one = EVENT.lock().unwrap_or_else(|e| e.into_inner());
        with_registry(|r| {
            if !r.entries.get(&address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &hosted)) {
                return;
            }
            FILLED[2].fetch_add(1, Relaxed);
            let late = Late::new(hosted.clone(), shape.clone(), address, ReadBy::Either);
            let shards = texture_shards();
            with_queue(|q| q.enqueue(late, frame, shards));
        });
        // A read queued is the heavier path: look at the budget at once.
        if over_budget() {
            break;
        }
    }
    let left = lacking().commit_scan(last_looked, &done);
    LACKING_COUNT.store(left as u64, Relaxed);
}

/// Diagnostics, `crate::draw` `readable`: a stage binds `view` (a placed
/// view of the registry's): its levels against those its host texture has
/// bytes of (`crate::texlevels`).
#[cfg(feature = "diagnostics")]
fn drawn(view: &View, e: &Entry) {
    let View::Placed(_, _, desc) = view else { return };
    let mips = e.shape.layout.desc.mips;
    let first = crate::resource::first_mip(desc);
    let end = if desc[5] == u32::MAX { mips } else { first.saturating_add(desc[5]).min(mips) };
    let held = e.shape.held;
    let shown = first.max(held);
    let present = e.hosted.present.load(Relaxed);
    let kind = if present == NEVER_READ {
        if e.hosted.ready() { crate::texlevels::NEVER } else { crate::texlevels::NOT_DRAINED }
    } else if present > shown {
        crate::texlevels::MISSING
    } else if e.hosted.ready() {
        crate::texlevels::FULL
    } else {
        crate::texlevels::NOT_DRAINED
    };
    let tex = || {
        let (width, height, slices, levels, format) = crate::resource::ResourceDesc::brief_of(&e.key);
        crate::texlevels::Tex {
            address: address(desc),
            bytes: e.shape.len,
            width,
            height,
            slices,
            mips: levels,
            format,
            registry: true,
        }
    };
    crate::texlevels::bound(kind, first < held, tex, (first, end), held, present);
}

/// Diagnostics, `crate::draw` `readable`: a stage binds a view of the
/// texture object `resource`: of a host copy the title's events feed,
/// whether pages were not there at its last fill (`crate::texlevels`). A
/// use of one no statement fed is counted by `crate::texture::used`.
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn_object(resource: crate::object::This) {
    if resource.is_null() || !crate::resource::evented(resource) {
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let missing = with_objects(|o| o.seen.get(&(resource as usize)).map_or(0, |s| s.missing));
    let kind = match crate::resource::host_copy_fed(resource) {
        Some(true) if missing > 0 => crate::texlevels::OBJ_MISSING,
        Some(true) => crate::texlevels::OBJ_FED,
        _ => return,
    };
    let (width, height, slices, mips, format) = desc.brief();
    let tex = || crate::texlevels::Tex {
        address: memory as u64,
        bytes: crate::resource::texture_layout(&desc).and_then(|t| t.planes.first().map(|p| p.layout.size)).unwrap_or(0),
        width,
        height,
        slices,
        mips,
        format,
        registry: false,
    };
    crate::texlevels::bound(kind, false, tex, (0, mips), 0, 0);
}

/// The entries other than the one at `address` that a placement of `len`
/// bytes there meets ([`placed`]): whether there is one, and (diagnostics)
/// each with its event, for [`follow`].
#[derive(Default)]
struct Overlaps {
    any: bool,
    #[cfg(feature = "diagnostics")]
    list: Vec<(u64, u64)>,
}

impl Overlaps {
    fn any(&self) -> bool {
        self.any
    }
}

/// [`Overlaps`] of a placement at `address` of `len` bytes, under the
/// registry lock: allocates only in diagnostics, and only for an overlap.
fn overlapping(r: &Registry, address: u64, len: u64) -> Overlaps {
    let mut out = Overlaps::default();
    r.each_meeting(address, address + len.max(1), |a, _e| {
        if a != address {
            out.any = true;
            #[cfg(feature = "diagnostics")]
            out.list.push((a, _e.serial));
        }
    });
    out
}

/// Device method 0x230 wrote `view` (a texture view the registry takes,
/// [`takes`]): the levels it shows go up, into the host texture made for
/// them or into the entry's own. Called before the record is written, so a
/// copy of the record finds the entry.
pub(crate) fn placed(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    // (Thousands a second while the title streams: the profile's long
    // frames are runs of these.)
    let _zone = larp_tracy::zone!("texture events: a view placed");
    let _one = EVENT.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let address = address(desc);
    // A mip slot's texture object before its first levels: no memory
    // (`tex_mip_slot_texture_create_unplaced` 0x14501F1A0 views GPU
    // address 0, with 15 levels and 4095 slices, unclamped). The title
    // reads it only after the swap-in gave it a handle and wrote the view
    // again; until then its slot is null.
    if address == 0 {
        add(NO_MEMORY, 1);
        return;
    }
    // (A handle's views are `crate::mips::view`'s.)
    if crate::mips::is_handle(address) {
        return;
    }
    // A loaded texture of a resource's chunks is at a handle: a view in a
    // resource's chunk is counted (`crate::mips::arena_texture`, must be 0),
    // and served as before.
    if crate::pager::in_arena(address as usize, 1) {
        crate::mips::arena_texture(address, true, resource);
    }
    let key = crate::resource::placed_desc_key(resource);
    let first = crate::resource::first_mip(desc);
    let serial = SERIAL.fetch_add(1, Relaxed);
    let Some(shape) = shape(&key, first, false) else {
        add(NO_LAYOUT, 1);
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    };
    let (kind, refill, others) = with_registry(|r| {
        let found = match r.entries.get(&address) {
            Some(e) if e.key == key && e.first == first => (AGAIN, Some(e.hosted.clone())),
            Some(e) if e.key == key => (LEVELS, None),
            Some(_) => (OTHER, None),
            None => (NEW, None),
        };
        // Other entries this event's range meets, with their events (kept
        // for diagnostics only: else just whether there is one).
        let others = overlapping(r, address, shape.len);
        if others.any() {
            add(OVERLAPS, 1);
        }
        (found.0, found.1, others)
    });
    add(EVENTS + kind, 1);
    let refilled = refill.is_some();
    let hosted = match refill {
        Some(h) => h,
        // (Described here; made by the first that needs it, [`Hosted`].)
        None => match Hosted::make(&shape, kind) {
            Some(h) => Arc::new(h),
            None => {
                add(REFUSED, 1);
                with_registry(|r| r.unplace(address));
                told(address);
                return;
            }
        },
    };
    if shape.footprints(&hosted.desc).is_none() {
        add(REFUSED, 1);
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    }
    // (Its bytes are read after this call: `Late`.)
    let hash = None;
    let frame = crate::frame::current();
    #[cfg(feature = "diagnostics")]
    let chain = if check_on() { crate::writers::title_chain() } else { Default::default() };
    with_registry(|r| {
        if !refilled {
            hosted.enter();
            hosted.expose();
            let replaced = r.entries.insert(
                address,
                Entry {
                    key,
                    first,
                    serial,
                    kind,
                    shape: shape.clone(),
                    hosted: hosted.clone(),
                    hash,
                    frame,
                    #[cfg(feature = "diagnostics")]
                    chain,
                },
            );
            if let Some(old) = replaced {
                old.hosted.leave();
            }
            told(address);
        } else if let Some(e) = r.entries.get_mut(&address)
            && Arc::ptr_eq(&e.hosted, &hosted)
        {
            (e.hash, e.frame, e.serial, e.kind) = (hash, frame, serial, kind);
            #[cfg(feature = "diagnostics")]
            {
                e.chain = chain;
            }
        }
        // Each overlap is followed until one of the two entries has a later
        // event or leaves; so are shown levels not there at the read.
        #[cfg(feature = "diagnostics")]
        {
            for &other in &others.list {
                follow(OVERLAP, other, Some((address, serial)), frame, String::new());
            }
        }
        // Under the registry's lock: the queue's order is the registry's.
        let late = Late::new(hosted, shape, address, ReadBy::Either);
        let _zone = larp_tracy::zone!("texture events: the placement handed to the reader");
        let shards = texture_shards();
        with_queue(|q| q.enqueue(late, frame, shards));
    });
    #[cfg(not(feature = "diagnostics"))]
    let _ = others;
    #[cfg(feature = "diagnostics")]
    add(EVENT_US, began.elapsed().as_micros() as u64);
}

/// The record of an event, of key `key` (as `crate::descriptor::host`
/// `HostHeap::mirror` reads it), is about to be written at `handle`: the
/// title's own slot of the texture ([`hold`]). Noted with the record
/// written under the lock every making holds over its read of the record
/// and its judgement (`crate::descriptor` `event_record`), so a making
/// that reads the record finds it noted, and one that reads the record
/// before finds the note before.
pub(crate) fn slot_writing(handle: u64, key: u64) {
    with_slot(handle, |r| r.written.insert(handle, key));
}

/// The record of an event was written at `handle` ([`slot_writing`]): its
/// slot is made at the next drain, after the event's copy.
pub(crate) fn slot_written(handle: u64) {
    with_queue(|q| q.mirrors.push(handle));
}

/// Tests: whether `handle` was queued for a drain mirror, taking it (and
/// its note as written) back out (VODKA v0.7.7 7b81822).
#[cfg(test)]
pub(crate) fn take_test_mirror(handle: u64) -> bool {
    with_slot(handle, |r| r.written.remove(&handle));
    with_queue(|q| {
        let before = q.mirrors.len();
        q.mirrors.retain(|&h| h != handle);
        q.mirrors.len() != before
    })
}

/// A placed texture view the registry leaves at its 0x230 call, because a
/// texture object lies at its address (counted).
#[cfg(feature = "diagnostics")]
pub(crate) fn left(view: &View) {
    if let View::Placed(false, resource, desc) = view
        && resource[0] != BUFFER
    {
        match crate::resource::object_at(address(desc)) {
            Some(crate::resource::ObjectAt::HostWritten) => add(LEFT_HOST_WRITTEN, 1),
            Some(crate::resource::ObjectAt::Created) => add(LEFT_CREATED, 1),
            None => {}
        }
    }
}

/// The entry at `address` is another's, or none, from now on: a staged view
/// of it (`crate::descriptor::stage`) is made again at its next use.
fn told(address: u64) {
    if crate::mips::is_handle(address) {
        crate::descriptor::stage::mips_changed(&[address]);
    } else {
        crate::descriptor::stage::changed(address, address + 1);
    }
}

/// Why [`lookup`] found no host texture for a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// No entry at the view's address.
    NoEntry,
    /// An entry of another description (or a view that is not of a
    /// texture's levels).
    Other,
    /// The view names address 0: a mip slot's texture before it has memory
    /// ([`placed`]).
    NoMemory,
    /// The view is of a mip handle with no texture yet: its creation view,
    /// written before its reads (`crate::mips`).
    Creation,
}

/// Diagnostics, since the last line: copies drained by the frames from
/// their event (0, 1, 2, 3-4, 5-8, more), of an entry's first copy and of
/// a later one; the most frames; stage binds' picks of a registry texture
/// with a copy queued and not drained (its first, a later one), and picks
/// in all.
#[cfg(feature = "diagnostics")]
static WAITS: [[AtomicU64; 6]; 2] = [const { [const { AtomicU64::new(0) }; 6] }; 2];
#[cfg(feature = "diagnostics")]
static WAIT_MOST: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static PICKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Diagnostics: a copy drained `frames` after its event; `later`: the
/// entry had had a drain before (a refill).
#[cfg(feature = "diagnostics")]
fn waited(frames: u64, later: bool) {
    let bucket = match frames {
        0..=2 => frames as usize,
        3..=4 => 3,
        5..=8 => 4,
        _ => 5,
    };
    WAITS[usize::from(later)][bucket].fetch_add(1, Relaxed);
    WAIT_MOST.fetch_max(frames, Relaxed);
}

/// Diagnostics: a stage bind reads `view` (`crate::draw` `readable`): if
/// it is a registry texture with a copy queued and not drained, counted
/// (the copy goes ahead of the submission the bind's list is in, so the
/// draw reads it; what the count shows is how often a draw is recorded
/// between an event and its drain).
#[cfg(feature = "diagnostics")]
pub(crate) fn picked(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    if resource[0] == BUFFER {
        return;
    }
    let key = crate::resource::placed_desc_key(resource);
    let Some((ready, queued)) = with_registry(|r| {
        r.entries.get(&address(desc)).filter(|e| e.key == key).map(|e| {
            drawn(view, e);
            (e.hosted.ready(), e.hosted.queued.load(Relaxed))
        })
    }) else {
        return;
    };
    PICKS[2].fetch_add(1, Relaxed);
    if queued > 0 {
        PICKS[usize::from(ready)].fetch_add(1, Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
fn waits_report(frames: f64) {
    let w = WAITS.each_ref().map(|k| k.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames));
    let most = WAIT_MOST.swap(0, Relaxed);
    let picks = PICKS.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames);
    let row = |k: &[f64; 6]| format!("{:.1}/{:.1}/{:.1}/{:.1}/{:.1}/{:.1}", k[0], k[1], k[2], k[3], k[4], k[5]);
    tracing::debug!(
        "  texture events' copies per frame by frames from the event to the drain (0/1/2/3-4/5-8/more): an entry's \
         first {}, a later one {}; the most {most} frames; stage binds' picks of a registry texture {:.1}, of them \
         with a copy queued and not drained: its first {:.1}, a later one {:.1}",
        row(&w[0]),
        row(&w[1]),
        picks[2],
        picks[0],
        picks[1],
    );
}

/// Whether the registry's entry for `view` (at its address, of its
/// description) has had its first copy drained; `None`: no such entry.
/// Counts nothing, unlike [`lookup`].
pub(crate) fn peek_ready(view: &View) -> Option<bool> {
    let View::Placed(false, resource, desc) = view else { return None };
    let key = crate::resource::placed_desc_key(resource);
    with_registry(|r| r.entries.get(&address(desc)).filter(|e| e.key == key).map(|e| e.hosted.ready()))
}

/// The host texture and view description for a record of the registry's
/// (`View::Placed`): the entry's at the view's address if it has the
/// view's description, with the view's levels moved to the host texture's
/// and clamped to the levels it holds. Else why not (counted): no entry, one
/// of another description, no memory (address 0, not counted here), a mip
/// handle with no texture yet.
pub(crate) fn lookup(view: &View) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
    with_registry(|r| find(r, view)).take()
}

/// What the registry has for a record ([`find`]): the texture and the view
/// words, or why none; counted when a slot or a view is made from it
/// ([`Found::take`]), not when it is only judged ([`hold`]).
pub(crate) struct Found {
    texture: Result<(Arc<Hosted>, [u32; 10]), Miss>,
    /// The count a miss adds to.
    miss: Option<usize>,
    /// The view's first level is not the entry's.
    clamped: bool,
}

impl Found {
    fn none(miss: Miss, count: Option<usize>) -> Found {
        Found { texture: Err(miss), miss: count, clamped: false }
    }

    /// The texture and the view words, counted.
    pub(crate) fn take(self) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
        if self.clamped {
            add(CLAMPED, 1);
        }
        if let Some(count) = self.miss {
            add(count, 1);
        }
        self.texture
    }
}

/// [`lookup`], in the registry as it stands under its lock.
fn find(r: &Registry, view: &View) -> Found {
    let View::Placed(false, resource, desc) = view else { return Found::none(Miss::Other, None) };
    let address = address(desc);
    find_entry(r.entries.get(&address), address, crate::resource::placed_desc_key(resource), desc)
}

/// Resolve the view from the same entry that the hold decision examines.
/// A matching entry can still yield a refused view, so preserve both.
fn find_entry(entry: Option<&Entry>, address: u64, key: [u32; 14], desc: &[u32; 16]) -> Found {
    if address == 0 {
        return Found::none(Miss::NoMemory, None);
    }
    let e = match entry {
        Some(e) if e.key == key => e,
        Some(_) => return Found::none(Miss::Other, Some(NO_TEXTURE_OTHER)),
        None if crate::mips::is_handle(address) => return Found::none(Miss::Creation, Some(CREATION_NULL)),
        None => return Found::none(Miss::NoEntry, Some(NO_TEXTURE_NONE)),
    };
    let clamped = e.first != crate::resource::first_mip(desc);
    let Ok(mut words) = <[u32; 10]>::try_from(&desc[..10]) else {
        return Found { texture: Err(Miss::Other), miss: None, clamped };
    };
    let held = shown_from(e.shape.held, e.hosted.present.load(Relaxed), e.shape.base + e.shape.levels);
    // (A view with no levels, multisampled, is left as it was where it held all.)
    if held > 0 && !from_level(&mut words, e.shape.base, held, e.shape.levels) && e.shape.held > 0 {
        return Found { texture: Err(Miss::Other), miss: Some(NO_TEXTURE_OTHER), clamped };
    }
    Found { texture: Ok((e.hosted.clone(), words)), miss: None, clamped }
}

/// Moves a texture view's levels (description words) to a host texture
/// whose level 0 is the title's level `base`, which has `levels` levels and
/// was filled from title level `held` on: the most detailed level and the
/// level count, clamped to the levels filled, and the minimum level clamp.
/// False for a view that is not of a texture.
fn from_level(w: &mut [u32; 10], base: u32, held: u32, levels: u32) -> bool {
    // Where the minimum level clamp is, by view dimension (1D, 1D array,
    // 2D, 2D array, 3D, cube, cube array); the most detailed level and the
    // level count are words 4 and 5 in all of them.
    let clamp_at = match w[1] {
        2 | 8 | 9 => 6,
        3 | 10 => 8,
        4 => 7,
        5 => 9,
        _ => return false,
    };
    let levels = levels.max(1);
    let (first, count) = (w[4], w[5]);
    let host_first = first.max(held).saturating_sub(base).min(levels - 1);
    w[5] = if count == u32::MAX {
        u32::MAX
    } else {
        first.saturating_add(count).saturating_sub(base).saturating_sub(host_first).clamp(1, levels - host_first)
    };
    w[4] = host_first;
    let clamp = f32::from_bits(w[clamp_at]);
    w[clamp_at] = (clamp - base as f32).max(0.0).to_bits();
    true
}

/// The title slot at `handle`, noted by [`hold`] as showing the texture it
/// judged, was not made of it (the host had no memory for it, or the view
/// does not fit it): it reads null and shows no texture of the registry.
pub(crate) fn unshown(handle: u64) {
    if slots::may_have(handle, slots::SHOWN) {
        with_slot(handle, |r| r.forget_slot(handle));
    }
}

/// The title slot at `handle` shows no texture of the registry any more.
pub(crate) fn not_shown(handle: u64) {
    if !slots::may_have(handle, slots::SHOWN | slots::HELD) {
        return;
    }
    let old = with_slot(handle, |r| {
        r.forget_slot(handle);
        r.held.remove(&handle)
    });
    if let Some(h) = old {
        h.given_up(GAVE_UP_OTHER_VIEW);
    }
}

/// The record at `handle` names a view that is not the registry's, or none:
/// a hold of the slot for a registry texture is over.
pub(crate) fn not_held(handle: u64) {
    give_up(handle, GAVE_UP_OTHER_VIEW);
}

fn give_up(handle: u64, why: usize) {
    if slots::may_have(handle, slots::HELD)
        && let Some(h) = with_slot(handle, |r| r.held.remove(&handle))
    {
        h.given_up(why);
    }
}

/// The view a title slot's host slot was made from, when it shows a
/// texture of the registry: the view's address, its resource description
/// key and its view description words.
struct Shown {
    address: u64,
    key: [u32; 14],
    view: [u32; 10],
    /// Actual SRV words after applying the entry's base, present levels
    /// and minimum LOD clamp. These can change without a new record
    /// (VODKA v0.7.7 7b81822).
    resolved: [u32; 10],
}

/// What a slot showed when its host slot is to be made from a record of the
/// registry ([`hold`]): the texture it is to show (a refill, or a copy of a
/// record of the same entry); nothing of the registry (never made, made
/// null, a creation view's null, a view that is not the registry's); a
/// texture of the registry, but the record is not the slot's own (copied
/// into it) and does not name the mip handle the slot shows; another texture (another dimension, format, slices or
/// description); the same texture at the same address (at other levels: an
/// in-place swap or drop; at the same levels: dropped and loaded again, or
/// released and placed again, since the slot was made), at another address
/// (a fresh range).
const SHOWED_SAME: usize = 0;
const SHOWED_NOTHING: usize = 1;
const SHOWED_COPIED: usize = 2;
const SHOWED_OTHER: usize = 3;
const SHOWED_IN_PLACE: usize = 4;
const SHOWED_MOVED: usize = 5;
#[cfg(feature = "diagnostics")]
const SHOWED: usize = 6;

/// Why a hold ended without its flip: the slot shows nothing of the
/// registry now (made null since; made from its record at once); its record is copied or of
/// another texture now; its record names a view that is not the registry's,
/// or none; the texture it waited for left the registry; its record names
/// again the view the slot shows (written back); the drain's making of a due
/// slot found it still held (no shader-visible heap at the handle: none of
/// the others, so 0).
const GAVE_UP_NOTHING: usize = 0;
const GAVE_UP_OTHER: usize = 1;
const GAVE_UP_OTHER_VIEW: usize = 2;
const GAVE_UP_NO_TEXTURE: usize = 3;
const GAVE_UP_REVERTED: usize = 4;
const GAVE_UP_NOT_MADE: usize = 5;

/// A title slot whose host slot keeps showing the texture it showed
/// ([`hold`]).
struct Held {
    /// The record it is held from (the key `crate::descriptor::host`'s
    /// `made` has for it) and the texture that record shows.
    key: u64,
    hosted: Arc<Hosted>,
    /// Submissions started and the frame when the hold began.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    started: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// The drain is making it now ([`due`]).
    due: bool,
    /// It showed nothing when the hold began: its making once the copy
    /// runs first is its flip, as the others' is.
    nothing: bool,
}

impl Held {
    /// Counted as a flip.
    fn flipped(&self) {
        add(FLIPS, 1);
        #[cfg(feature = "diagnostics")]
        {
            let subs = crate::host::started().saturating_sub(self.started);
            let frames = crate::frame::current().saturating_sub(self.frame);
            add(HELD_SUBMISSIONS, subs);
            add(HELD_FRAMES, frames);
            HELD_MOST[0].fetch_max(subs, Relaxed);
            HELD_MOST[1].fetch_max(frames, Relaxed);
        }
    }

    fn given_up(&self, why: usize) {
        add(GIVEN_UP + why, 1);
    }
}

/// Diagnostics, since the last line: the most submissions and frames a
/// slot was held for.
#[cfg(feature = "diagnostics")]
static HELD_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

// `HoldFor` / `Judged::Unchanged`: ported from VODKA v0.7.7 7b81822 ("batch
// texture descriptor remakes with Hold::Unchanged skip"), GPL-3.0-or-later;
// Copyright (C) skuzadev and VODKA contributors.

/// Why a registry record's slot is being made ([`hold_for`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HoldFor {
    /// A draw (or a heap pass) reads the slot.
    Draw,
    /// The title (or the layer) wrote the record.
    Write,
    /// A submission's drain makes the slot again. `same_key`: the slot was
    /// last made from this very record; `force_level_refresh`: its
    /// texture's first level with bytes changed.
    Drain { same_key: bool, force_level_refresh: bool },
}

/// What [`hold_for`] decided.
pub(crate) enum Judged {
    /// The published descriptor is current: a drain's remake of a slot made
    /// from this record, of the same ready texture with the same resolved
    /// words. Leave both made keys intact.
    Unchanged,
    /// As [`hold`] decides.
    Hold(Hold),
}

/// What [`hold`] decided for a making of a registry record.
pub(crate) enum Hold {
    /// The slot keeps showing what it shows.
    Keep,
    /// The slot is made from the record now, of what the registry had for
    /// it when that was decided ([`Found`]); with a texture of the registry
    /// to show, counted once it is made ([`slot_made`]).
    Make(Option<Making>, Found),
}

/// A making [`hold`] let through: what the slot showed (`SHOWED_SAME` and
/// the others), and whether a list that may run before the new texture's
/// copy was unfinished then (`early`; `Some(true)`: the copy was not sent
/// and nothing was running on the card, so no list could read the slot
/// before it).
#[derive(Clone, Copy)]
pub(crate) struct Making {
    class: usize,
    early: Option<bool>,
    /// Diagnostics (`crate::texlevels::exposed`): the slot's handle; the
    /// first submission whose lists the new texture's copy goes ahead of;
    /// for "another texture", whether the slot's old view is the new one
    /// but for its address, and its old texture still in the registry; for
    /// "nothing", what the slot was made from before; the new view's
    /// address, first level and description, and the address the slot
    /// showed.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    diag: MakingSeen,
}

#[cfg(not(feature = "diagnostics"))]
type MakingSeen = ();
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct MakingSeen {
    handle: u64,
    before_sub: u64,
    moved: Option<bool>,
    before: u8,
    address: u64,
    first: u32,
    key: [u32; 14],
    old_address: Option<u64>,
}

/// Whether a write that shows `new` in a slot now comes before every list
/// that can read the slot is ordered after its copy: `None` if not; else
/// whether nothing runs on the card (the copy not sent yet, every
/// submission started has finished).
fn exposure(new: &Hosted) -> Option<bool> {
    (!new.copied_before_any_reader()).then(|| crate::host::finished() >= crate::host::started())
}

/// Counts a write that came while a list could run before the copy (a
/// making or a hold begun), apart when nothing ran.
fn exposed(class: usize, early: Option<bool>) {
    match early {
        Some(false) => add(EXPOSED + class, 1),
        Some(true) => add(IDLE + class, 1),
        None => {}
    }
}

/// A making [`hold`] let through made the slot from a texture of the
/// registry (`crate::descriptor::host` `HostHeap::mirror`): counted, once.
pub(crate) fn slot_made(m: Making) {
    add(SLOT_MADE + m.class, 1);
    exposed(m.class, m.early);
    #[cfg(feature = "diagnostics")]
    if m.early == Some(false) && m.class != SHOWED_SAME {
        let d = m.diag;
        let in_flight = crate::texlevels::in_flight(d.handle, d.before_sub);
        let name = || {
            let (width, height, slices, mips, format) = crate::resource::ResourceDesc::brief_of(&d.key);
            format!(
                "{:#x} first level {} of {width}x{height}x{slices} format {format} levels {mips}; the slot showed {}",
                d.address,
                d.first,
                d.old_address.map_or("nothing of the registry".to_owned(), |a| format!("a texture at {a:#x}")),
            )
        };
        crate::texlevels::exposed(m.class, false, d.moved, d.before, in_flight, name);
    }
}

/// Diagnostics: the first submission whose lists `new`'s copy goes ahead
/// of: its drain's, or the next one if it has not been drained.
#[cfg(feature = "diagnostics")]
fn copy_before(new: &Hosted) -> u64 {
    match new.sent.load(Relaxed) {
        0 => crate::host::started() + 1,
        sent => sent,
    }
}

/// Whether a slot's view `old` (its resource description key and view
/// words) is `new` but for its address: the same description and view
/// (dimension, format, slices, first level). A fresh range's swap-in names
/// the texture so: a fresh -> fresh load's swap-in view the previous level
/// count over the new range, a fresh -> in-place load's at the new base, a
/// drop to fresh's the submit view's levels over the new range; the old
/// memory stays mapped until the release view two frames on.
/// At the same address it is the view the slot shows, written again
/// for a host texture made since: a drop and a load back to the levels
/// shown, both before the slot was made from the drop's record (the title
/// swaps one texture twice in a frame), or before the drop's
/// hold ended.
fn same_but_place(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    // The dimensions [`same_texture`] takes: 2D, 2D array, 3D, cube, cube
    // array.
    old_key == new_key
        && old[0] == new[0]
        && old[1] == new[1]
        && matches!(new[1], 4 | 5 | 8 | 9 | 10)
        && (!matches!(new[1], 5 | 10) || (old[6], old[7]) == (new[6], new[7]))
        && crate::resource::first_mip(old) == crate::resource::first_mip(new)
}

/// Whether the host slot of the title slot at `handle`, about to be made
/// from the record `key` naming `view` (a record of the registry's,
/// [`takes`]), keeps showing what it shows instead (`crate::descriptor::
/// host` `HostHeap::mirror`, every path that makes a slot: the drain's,
/// a bind's (`for_draw`), a copy's).
///
/// The host writes a slot from the CPU, and the root signatures declare
/// their tables' descriptors volatile: a list reads the slot when it runs.
/// A list of a submission sent before the copy into the new texture can run
/// after the write and before the copy: it would read the new texture
/// unfilled and in the copy state. Such a write waits while the slot shows
/// the same texture at other levels, or at the same levels at another
/// address or in a host texture made since (the title's own slot rewritten
/// by a mip swap-in or drop, a fresh range's swap-in, a drop and a load
/// back, [`same_but_place`]), which every list can read:
/// the slot is held on it
/// until the new texture's copy is on the queue and every submission sent
/// before it has finished ([`Hosted`]'s `sent`); then the drain makes it
/// ([`due`]). A slot that showed nothing is held as it is in the same way:
/// the title's lists sent before the write do not bind it, but a program
/// that picks its textures by index reads whatever slot its data names, and
/// no list's binds show which. The new texture is a piece of a heap that
/// stays (`crate::texheap`) and holds what the texture before it held, so
/// read before its copy it shows that texture's texels: seen by the user as
/// textures flashing garbage where they load in, in a driven run with
/// nothing kept and the heaps not growing (`crate::cardmem`), 1.8 such
/// makings a frame, and not with them held. A slot that showed another
/// texture, or a record copied into it, is made at once, as the console's
/// write is: a slot of another texture is the title's to reuse once no list
/// reads it, and every list sent after the write is ordered after the copy.
///
/// A record at the mip handle the slot shows (`crate::mips`) is not such a
/// write, whoever wrote it: a handle names one texture, so the slot shows
/// that texture at another residency, and it is held as the title's own
/// slot is. The layer makes every slot showing a handle again when the
/// handle's texture is exchanged (`Host::mips_send`), the copied entries of
/// the title's tables among them (`crate::descriptor` `copy_simple`), from
/// records the title did not write then: lists sent before read those slots,
/// and made at once they read the new texture before the copy of the levels
/// it keeps.
///
/// What a slot shows includes a texture whose memory the title released
/// since ([`linger`]): the console's slot names that memory until this
/// write. A record with no texture yet (a creation view's) leaves such a
/// slot as it is. A slot the title freed since shows nothing
/// ([`slot_freed`]): the record written there next is another view's, and
/// is made as from nothing. (Until the title's pool has the slot back its
/// host slot keeps what it showed at the free: [`freed_held`], asked before
/// this.)
///
/// The slot is made of the texture judged here ([`Hold::Make`]'s
/// [`Found`]), read under the same lock: a mip handle's texture is
/// exchanged by a storage worker (`crate::mips` `complete`) or made the
/// entry by a drain ([`handles_sent`]), and a second reading after the
/// decision could find the next one with no hold. A mip handle's texture
/// that no drain has sent waits behind its entry and is not found here
/// ([`handle_shows`]).
///
/// A slot made is noted under that texture in the same step (by handle and
/// by address, [`Registry`]'s `by_handle`), or as showing nothing of the
/// registry when there is none. So a change of the registry comes either
/// before the judgement, which sees it, or after the note, and finds the
/// slot: an exchange of a mip handle's texture ([`handle_shows`],
/// [`handles_sent`]) makes it again ([`slots_showing_batch`]), and a release lets
/// it linger on the texture ([`release`]), both under the lock over the
/// made keys (`crate::descriptor::host` `HostHeap::remake`,
/// `HostHeap::unmake_shown`), which the making holds until the slot is
/// written. A making that finds the texture cannot be shown takes the note
/// back ([`unshown`]).
pub(crate) fn hold(handle: u64, key: u64, view: &View, for_draw: bool) -> Hold {
    // In a batched drain remake (`crate::descriptor::drain_batch`) the
    // reason carries the batch's level refresh. Whether the slot was made
    // from this very record is known only under the host heap's made lock,
    // so `same_key` is false here and the drain never skips: it judges as
    // a write does.
    let reason = match (for_draw, crate::descriptor::drain_remake_refresh()) {
        (true, _) => HoldFor::Draw,
        (false, Some(force_level_refresh)) => HoldFor::Drain { same_key: false, force_level_refresh },
        (false, None) => HoldFor::Write,
    };
    match hold_for(handle, key, view, reason) {
        Judged::Hold(hold) => hold,
        // Only `HoldFor::Drain { same_key: true, .. }` may skip.
        Judged::Unchanged => unreachable!("a making that cannot skip was judged unchanged"),
    }
}

/// [`hold`] for `reason`: a drain's remake of a slot made from this very
/// record (`same_key`), with no level refresh forced, of the same ready
/// texture whose resolved words are what the slot shows, is
/// [`Judged::Unchanged`] (nothing is rotated, noted or made).
pub(crate) fn hold_for(handle: u64, key: u64, view: &View, reason: HoldFor) -> Judged {
    let View::Placed(false, resource, desc) = view else {
        return Judged::Hold(Hold::Make(None, Found::none(Miss::Other, None)));
    };
    let for_draw = matches!(reason, HoldFor::Draw);
    let address = address(desc);
    let new_key = crate::resource::placed_desc_key(resource);
    with_slot(handle, |r| {
        let mut may_skip = matches!(reason, HoldFor::Drain { same_key: true, force_level_refresh: false });
        if let Some(h) = r.held.get(&handle) {
            if h.key == key && !h.due {
                if for_draw {
                    add(HELD_BINDS, 1);
                }
                return Judged::Hold(Hold::Keep);
            }
            // A due flip or a hold for a different record still needs cleanup.
            may_skip = false;
        }
        // A free may have won since mirror checked freed_held. The
        // record read before the free must not replace its held texture.
        if r.freed.contains_key(&handle) {
            return Judged::Hold(Hold::Keep);
        }
        slots::publish(handle, slots::CHANGING);
        // What the slot is made of if it is made: read under the lock the
        // decision is taken under.
        let entry = r.entries.get(&address);
        let texture = find_entry(entry, address, new_key, desc);
        // What the slot shows: a texture of the registry, or one whose
        // memory the title released since (`released`), which the slot
        // shows until it is made again or its lists have finished.
        let (showing, released, position) = match r.by_handle.get(&handle) {
            Some(s) => {
                let slot = r.by_address.get(&s.address)
                    .and_then(|v| v.iter().enumerate().find(|(_, (h, _))| *h == handle));
                (slot.map(|(_, (_, old))| (s, old)), false, slot.map(|(i, _)| i))
            }
            None => (r.lingering.get(&handle).map(|(s, old)| (s, old)), true, None),
        };
        let Some(new) = entry.filter(|e| e.key == new_key).map(|e| &e.hosted) else {
            if let Some(h) = r.held.remove(&handle) {
                h.given_up(GAVE_UP_NO_TEXTURE);
            }
            // No texture yet: keep a released texture until the lists
            // finish or a record with a texture comes. Otherwise make null.
            if released && showing.is_some() {
                add(LINGER_KEPT, 1);
                return Judged::Hold(Hold::Keep);
            }
            r.show(handle, view, &texture, position);
            return Judged::Hold(Hold::Make(None, texture));
        };
        let own = r.written.get(&handle) == Some(&key);
        // The record names the mip handle the slot shows: the same texture
        // by its name, the slot's own record or not.
        let same_mip_handle = |s: &Shown| s.address == address && crate::mips::is_handle(address);
        let class = match showing {
            None => SHOWED_NOTHING,
            Some((_, old)) if Arc::ptr_eq(old, new) => SHOWED_SAME,
            Some((s, _)) if !own && !same_mip_handle(s) => SHOWED_COPIED,
            Some((s, _)) if same_texture(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            // (At the same address too: the texture's levels dropped and
            // loaded again, or its memory released and given out again for
            // the same view, since the slot was made. The record names the
            // view the slot shows, of a host texture made since and not
            // filled yet.)
            Some((s, _)) if same_but_place(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            Some(_) => SHOWED_OTHER,
        };
        // Hosted::made is write-once. Compare the resolved words too:
        // present may change before the forced refresh reaches this drain.
        // An unready view still has work (including mips::needed).
        if may_skip
            && class == SHOWED_SAME
            && !released
            && new.ready()
            && let Some((shown, _)) = showing
            && shown.address == address
            && let Ok((_, words)) = &texture.texture
            && shown.resolved == *words
        {
            return Judged::Unchanged;
        }
        let new = new.clone();
        if released && showing.is_some() {
            add(LINGER_MADE + usize::from(matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED)), 1);
        }
        // Judged on the entry's texture while a newer one of the handle
        // waits for the drain that sends it ([`handle_shows`]).
        #[cfg(feature = "diagnostics")]
        if !r.waiting.is_empty() && r.waiting.contains_key(&address) {
            add(HANDLE_MADE_WAITING, 1);
        }
        // The same texture at two residencies, a volume's ([`same_texture`]).
        if desc[1] == 8 && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED) {
            add(VOLUME_SAME, 1);
        }
        #[cfg(feature = "diagnostics")]
        let diag = {
            let shown = showing.map(|(s, _)| s);
            let moved = matches!(class, SHOWED_OTHER | SHOWED_MOVED).then_some(shown).flatten().and_then(|s| {
                (s.address != address && same_but_place(&s.key, &s.view, &new_key, desc)).then(|| {
                    r.entries.get(&s.address).is_some_and(|e| showing.is_some_and(|(_, o)| Arc::ptr_eq(o, &e.hosted)))
                })
            });
            MakingSeen {
                handle,
                before_sub: copy_before(&new),
                moved,
                before: if own { crate::texlevels::BEFORE_OWN } else { crate::texlevels::BEFORE_COPIED },
                address,
                first: crate::resource::first_mip(desc),
                key: new_key,
                old_address: shown.map(|s| s.address),
            }
        };
        #[cfg(not(feature = "diagnostics"))]
        let diag = ();
        // Held on what it shows (below), or made of `texture` and noted so.
        let early = if class == SHOWED_SAME { None } else { exposure(&new) };
        let keep = early.is_some() && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED | SHOWED_NOTHING);
        if keep {
            let held = &mut r.held;
            match held.get_mut(&handle) {
                Some(h) => {
                    if !Arc::ptr_eq(&h.hosted, &new) {
                        add(HELD_NEWER, 1);
                    }
                    (h.key, h.hosted, h.due) = (key, new, false);
                    h.nothing &= class == SHOWED_NOTHING;
                }
                None => {
                    held.insert(
                        handle,
                        Held {
                            key,
                            hosted: new,
                            started: crate::host::started(),
                            frame: crate::frame::current(),
                            due: false,
                            nothing: class == SHOWED_NOTHING,
                        },
                    );
                    exposed(class, early);
                    #[cfg(feature = "diagnostics")]
                    if early == Some(false) {
                        let in_flight = crate::texlevels::in_flight(handle, diag.before_sub);
                        crate::texlevels::exposed(class, true, diag.moved, 0, in_flight, String::new);
                    }
                }
            }
            if for_draw {
                add(HELD_BINDS, 1);
            }
            return Judged::Hold(Hold::Keep);
        }
        r.show(handle, view, &texture, position);
        if let Some(h) = r.held.remove(&handle) {
            match class {
                SHOWED_IN_PLACE | SHOWED_MOVED => h.flipped(),
                SHOWED_NOTHING if h.nothing => h.flipped(),
                SHOWED_NOTHING => h.given_up(GAVE_UP_NOTHING),
                // (The same texture: a later record names what it waited for.)
                SHOWED_SAME => h.flipped(),
                _ => h.given_up(GAVE_UP_OTHER),
            }
        }
        Judged::Hold(Hold::Make(Some(Making { class, early, diag }), texture))
    })
}

/// Whether a slot's view `old` (its resource description key and view
/// words) and the view `new` written there are one texture at two
/// residencies: the same view dimension (2D, 2D array, 3D, cube, cube
/// array), format and slices; the same resource description, or one with
/// its levels shifted (a cube's rewrite passes the description shifted right
/// by the first level); other levels shown. Of
/// the title's own slot, such a pair is a mip swap-in or drop: a slot the
/// title frees and gives to another texture of the same description shows
/// nothing from the free on ([`slot_freed`]), and is not compared.
///
/// The dimensions are those the title's level rewrite writes
/// (`desc_rewrite_texture_srv_mip_range`, and the layer's `rewrite_view`
/// in its place: 2D, 2D array, 3D, cube), with the cube array. A volume's
/// depth is in the slices' half-word of the description, which a shifted
/// description halves: a volume is the same texture only with its
/// description unshifted. No rewrite writes a 1D view, and the level a 1D
/// view shows is not read (`crate::resource::first_mip`): 1D views are not
/// compared.
fn same_texture(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    let dimension = new[1];
    if old[0] != new[0] || old[1] != dimension || !matches!(dimension, 4 | 5 | 8 | 9 | 10) {
        return false;
    }
    // Arrays: the first slice (face) and the count.
    if matches!(dimension, 5 | 10) && (old[6], old[7]) != (new[6], new[7]) {
        return false;
    }
    // The description's words but size and levels: dimension, alignment,
    // format, samples, layout, flags; slices (the low half of word 7).
    if [0, 2, 3, 8, 9, 10, 11, 12].iter().any(|&i| old_key[i] != new_key[i]) || old_key[7] & 0xFFFF != new_key[7] & 0xFFFF {
        return false;
    }
    if old_key == new_key {
        return crate::resource::first_mip(old) != crate::resource::first_mip(new);
    }
    let (old_levels, new_levels) = (old_key[7] >> 16, new_key[7] >> 16);
    let (big, small, shift) = if old_levels > new_levels {
        (old_key, new_key, old_levels - new_levels)
    } else {
        (new_key, old_key, new_levels.saturating_sub(old_levels))
    };
    // Width (word 4; word 5 its high half) and height (word 6).
    (1..16).contains(&shift)
        && big[5] == 0
        && small[5] == 0
        && (big[4] >> shift).max(1) == small[4]
        && (big[6] >> shift).max(1) == small[6]
}

/// The held slots whose texture's copy now runs before every list that can
/// read them, or whose texture left the registry, marked due: the drain
/// makes each again (`Host::texture_send`, at every submission), and
/// [`hold`] decides it from its record.
pub(crate) fn due() -> Vec<u64> {
    with_registry(|r| {
        let mut due = Vec::new();
        for (&handle, h) in &mut r.held {
            if h.hosted.left.load(Relaxed) || h.hosted.copied_before_any_reader() {
                h.due = true;
                due.push(handle);
            }
        }
        due
    })
}

/// A slot that shows a texture whose memory the title released.
struct Lingering {
    /// The submission whose lists were the last sent when the drain heard
    /// of it.
    number: u64,
    /// The frame then.
    since: u64,
    /// The submission after the last started once [`linger_frames`] frames
    /// had gone by and nothing was queued ahead
    /// (`crate::slotfree::may_stamp`); 0 until then.
    stamp: u64,
    handle: u64,
    hosted: Arc<Hosted>,
}

impl Lingering {
    /// Two-phase (W5A): stamps the linger once `wait` frames have gone by
    /// since it began (`frame`) and `can_stamp`, with the submission after
    /// the last `started`; whether it is over: stamped, and that submission
    /// `finished`. The old test named submission `number` of `wait` frames
    /// before, while up to 64 submissions queued on `crate::submitahead`'s
    /// line (not counted yet) could still pick the slot by index and read
    /// the released texture's host copy as nothing. A stamp is always past
    /// `started`, so a linger is never stamped and over in one call.
    fn step(&mut self, frame: u64, started: u64, finished: u64, wait: u64, can_stamp: bool) -> bool {
        if self.stamp == 0 && can_stamp && self.since.saturating_add(wait) <= frame {
            self.stamp = started.saturating_add(1).max(self.number);
        }
        self.stamp != 0 && self.number <= finished && self.stamp <= finished
    }
}

static LINGER: Mutex<Vec<Lingering>> = Mutex::new(Vec::new());
static LINGERING: AtomicU64 = AtomicU64::new(0);

/// Frames a slot keeps a released texture at the least: the title's own
/// wait between a range's last view and its free (`g_frame_render_counter +
/// 2`), which assumed double buffering; [`linger_frames`] raises it.
const LINGER_FRAMES: u64 = 2;

/// Frames a slot keeps a released texture before its stamp: the swap
/// chain's buffers, at least three (and never under [`LINGER_FRAMES`]).
fn linger_frames_for(buffers: u64) -> u64 {
    buffers.max(3).max(LINGER_FRAMES)
}

fn linger_frames() -> u64 {
    linger_frames_for(crate::slotfree::swap_buffers())
}

/// The slot at `handle` shows `hosted`, whose memory the title released
/// (the drain ahead of submission `number`, `Host::texture_drain`). The
/// console's slot goes on naming that memory until the title writes the
/// slot again, and a list that picks the slot by index reads the old
/// texture till then. So the host slot keeps the texture (the layer's own
/// copy): until it is made from a record ([`hold`] takes the released
/// texture for what the slot shows, and a record of the same texture is
/// held on it until its copy runs before every reader), or else until
/// [`linger_frames`] frames have gone by, nothing is queued ahead, and the
/// submission after the last started then (and so submission `number`) and
/// every one before it have finished ([`lingered`], [`Lingering::step`]).
pub(crate) fn linger(handle: u64, hosted: Arc<Hosted>, number: u64) {
    add(LINGER_BEGUN, 1);
    LINGER.lock().unwrap_or_else(|e| e.into_inner()).push(Lingering {
        number,
        since: crate::frame::current(),
        stamp: 0,
        handle,
        hosted,
    });
    LINGERING.fetch_add(1, Relaxed);
}

/// The slots of [`linger`] whose time is over (`finished`: the last
/// submission finished), with the texture each showed: the drain makes
/// each null if it still shows it and its linger is still over then
/// ([`linger_over`]). One held on its released texture stays
/// until its hold ends (the flip makes it), and so does one the title freed
/// until `crate::slotfree` gives it back ([`slot_returning`] makes it); one
/// made from a record since is not among them.
pub(crate) fn lingered(finished: u64) -> Vec<(u64, Arc<Hosted>)> {
    if LINGERING.load(Relaxed) == 0 {
        return Vec::new();
    }
    let frame = crate::frame::current();
    let (started, wait, can_stamp) = (crate::host::started(), linger_frames(), crate::slotfree::may_stamp());
    let mut over = Vec::new();
    {
        let mut all = LINGER.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < all.len() {
            let one = &mut all[i];
            if one.step(frame, started, finished, wait, can_stamp)
                && !slots::may_have(one.handle, slots::HELD | slots::FREED)
            {
                over.push(all.swap_remove(i));
            } else {
                i += 1;
            }
        }
    }
    if over.is_empty() {
        return Vec::new();
    }
    with_registry(|r| {
        let mut ended = over.len() as u64;
        let mut done = Vec::with_capacity(over.len());
        for one in over {
            let handle = one.handle;
            // A hold may have begun since the scan. Keep the linger and
            // its texture until a later drain in that case.
            if r.held.contains_key(&handle) || r.freed.contains_key(&handle) {
                LINGER.lock().unwrap_or_else(|e| e.into_inner()).push(one);
                ended -= 1;
                continue;
            }
            if r.lingering.get(&handle).is_some_and(|(_, h)| Arc::ptr_eq(h, &one.hosted)) {
                r.lingering.remove(&handle);
                r.publish_slot(handle);
            }
            // One made again since shows what the registry records for it.
            if !r.by_handle.contains_key(&handle) {
                done.push((handle, one.hosted));
            }
        }
        LINGERING.fetch_sub(ended, Relaxed);
        done
    })
}

/// Whether the linger of the slot at `handle`, over by [`lingered`], is
/// still over: the slot is not held ([`hold`]), not held as freed
/// ([`freed_held`]), and shows no texture of the registry. [`lingered`]
/// decides with no making kept out, and the drain makes the slot null
/// later; asked again by that null under the lock every making holds over
/// its judgement (`crate::descriptor::host` `HostHeap::unmake_shown`), so a
/// hold begun or a making of a registry texture between the two keeps the
/// slot.
pub(crate) fn linger_over(handle: u64) -> bool {
    with_registry(|r| {
        !r.by_handle.contains_key(&handle) && !r.held.contains_key(&handle) && !r.freed.contains_key(&handle)
    })
}

/// Whether the host slot of the title slot at `handle` still shows a texture
/// whose memory the title released ([`linger`]) although one of the same
/// description is placed at its address since: the words the slot was made
/// from name that one now.
pub(crate) fn placed_again(handle: u64) -> bool {
    slots::may_have(handle, slots::LINGERS)
        && with_registry(|r| {
            r.lingering
                .get(&handle)
                .is_some_and(|(shown, _)| r.entries.get(&shown.address).is_some_and(|e| e.key == shown.key))
        })
}

/// A making of the slot at `handle` off a bind found its record as the slot
/// was made (`crate::descriptor::host` `HostHeap::mirror`): the title wrote
/// back the view the slot shows, and a hold of the slot for another record
/// is over.
pub(crate) fn record_as_made(handle: u64) {
    give_up(handle, GAVE_UP_REVERTED);
}

/// After the drain made the due slot at `handle` again: one still due was
/// not made (no shader-visible heap has the handle: every other making
/// ends the hold), and the hold is given up.
pub(crate) fn tried(handle: u64) {
    if slots::may_have(handle, slots::HELD) {
        with_slot(handle, |r| {
            if r.held.get(&handle).is_some_and(|h| h.due)
                && let Some(h) = r.held.remove(&handle)
            {
                h.given_up(GAVE_UP_NOT_MADE);
            }
        });
    }
}

/// Diagnostics: the drain's makings of due slots took `us`.
pub(crate) fn flips_took(_us: u64) {
    add(FLIP_US, _us);
}

/// The title gave the placed chunk `[start, start + len)` (window-B
/// address) back to the pager (`crate::streamed::released`).
pub(crate) fn released(start: usize, len: usize) {
    let _ = release(start as u64, len as u64, RELEASES);
}

/// GPU memory `[at, at + len)` of the streaming allocator's arena went
/// back (`crate::pager`: a release of GPU chunks, or the mip code's unmap).
/// Called with the allocator's lock held. Release the objects lock
/// before taking the staged views' locks, then the registry and queue.
pub fn unmapped(at: usize, len: usize) {
    let _ = release(at as u64, len as u64, UNMAPS);
}

/// The title is giving the view slot at `handle` back to its pool of
/// single views (`crate::descriptor` `view_slot_freeing`, before the free):
/// it is no texture's slot from here on. The pool gives out the slot freed
/// last, with no frame count, so
/// the record written there next is as a rule another texture's, and while
/// the title streams often one of the same description: compared with what
/// the slot showed ([`same_texture`], [`same_but_place`]) it would pass for
/// that texture at another residency. So the slot shows nothing of the
/// registry from here on, its record is no longer its own, and a hold of it
/// ([`hold`]) is over.
///
/// The title waits for no GPU work at the free itself: a streamed
/// resource's slots go once the streamer's keep-alive has run out, the
/// frames that drew it finished; a material's parameter change and the mip
/// record3 release free one with frames in flight, whose lists pick the
/// slot by an index in their data, some of them recorded after the free.
/// The console's slot names the old memory
/// for them until it is written again. So a slot that showed a texture of
/// the registry, or a released one, keeps showing it ([`freed_held`]) while
/// `crate::slotfree` keeps the slot from the title's pool, which it does
/// until those lists have run; it ends the hold just before it gives the
/// slot back ([`slot_returning`]). Where `desc_view_pool_free` is not
/// detoured this is never called.
pub(crate) fn slot_freed(handle: u64) {
    // Include the title's own written record, even before its first making.
    if slots::get(handle) == 0 {
        return;
    }
    let began = crate::host::started();
    let frame = crate::frame::current();
    let old = with_slot(handle, |r| {
        slots::publish(handle, slots::CHANGING);
        r.written.remove(&handle);
        let lingering = r.lingering.get(&handle).map(|(_, hosted)| hosted.clone());
        let shows = r.by_handle.get(&handle).and_then(|s| {
            let slots = r.by_address.get(&s.address)?;
            slots.iter().find(|(h, _)| *h == handle).map(|(_, hosted)| hosted.clone())
        });
        r.forget_slot(handle);
        // (One released before is with the drain or lingers already.)
        if let Some(hosted) = &shows {
            with_queue(|q| q.unbind.push((handle, hosted.clone())));
        }
        let showed = shows.or(lingering);
        if showed.is_some() {
            add(FREED_SHOWING, 1);
        }
        if r.freed.contains_key(&handle) {
            // Freed again while held back from the pool: the title freed
            // it twice (must be 0).
            add(FREED_RENEWED, 1);
        } else if let Some(showed) = showed {
            r.freed.insert(handle, Freed { began, frame, showed });
            add(FREED_BEGUN, 1);
        }
        r.held.remove(&handle)
    });
    if let Some(h) = old {
        h.given_up(GAVE_UP_OTHER_VIEW);
        add(FREED_HELD, 1);
    }
}

/// `crate::slotfree` is about to give the slot at `handle` back to the
/// title's pool: the lists that may pick it by an index from before the
/// free have run. A hold of it ([`slot_freed`]) ends, and its host slot is
/// made from its record, which names no view (null), before the texture it
/// showed is let go. After the push the pool may give the slot to a view on
/// any thread, whose making finds no hold and is made as from nothing.
pub(crate) fn slot_returning(handle: u64) {
    if !slots::may_have(handle, slots::FREED) {
        return;
    }
    let Some(f) = with_slot(handle, |r| r.freed.remove(&handle)) else { return };
    add(FREED_ENDED, 1);
    #[cfg(feature = "diagnostics")]
    {
        let subs = crate::host::started().saturating_sub(f.began);
        let frames = crate::frame::current().saturating_sub(f.frame);
        add(FREED_SUBMISSIONS, subs);
        add(FREED_FRAMES, frames);
        FREED_MOST[0].fetch_max(subs, Relaxed);
        FREED_MOST[1].fetch_max(frames, Relaxed);
    }
    crate::descriptor::mirror_now(handle);
    drop(f);
}

/// A title slot the title freed ([`slot_freed`]) while it showed a texture
/// of the registry or a released one: its host slot keeps showing that
/// texture ([`freed_held`]) until `crate::slotfree` gives the slot back to
/// the title's pool ([`slot_returning`]).
struct Freed {
    /// Submissions started and the frame at the free.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    began: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// The texture the slot shows, kept alive while it does.
    #[allow(dead_code)]
    showed: Arc<Hosted>,
}

/// Diagnostics, since the last line: the most submissions and frames a
/// freed slot was held for.
#[cfg(feature = "diagnostics")]
static FREED_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the host slot of the title slot at `handle` keeps showing what
/// it showed when the title freed the slot ([`slot_freed`]), instead of
/// being made from the record there now, naming `view` (none: no view, as
/// after the free). Asked by every making that would change the slot,
/// before anything else is judged.
///
/// While the hold stands `crate::slotfree` keeps the slot from the title's
/// pool, so the record names no view and the slot is kept: lists that pick
/// it by an index from before the free may still run, and the console's
/// slot names the old memory for them. A view there would be the title's
/// write into a slot it freed (counted, must be 0): the hold ends and the
/// slot is made from it, as the console's slot shows it from the write on.
pub(crate) fn freed_held(handle: u64, view: Option<&View>, for_draw: bool) -> bool {
    let flags = slots::get(handle);
    if flags & (slots::FREED | slots::CHANGING) == 0 {
        return false;
    }
    if view.is_some() {
        if with_slot(handle, |r| r.freed.remove(&handle)).is_some() {
            add(FREED_WRITTEN, 1);
        }
        return false;
    }
    if flags == slots::CHANGING && !with_registry(|r| r.freed.contains_key(&handle)) {
        return false;
    }
    if for_draw {
        add(FREED_BINDS, 1);
    }
    true
}

/// The mip handle `handle` was released (`crate::mips::release`): its
/// entry leaves, and the slots showing its texture show a released texture
/// from here on ([`linger`]).
pub(crate) fn handle_released(handle: u64) {
    let _ = release(handle, 1, HANDLE_RELEASES);
}

/// The mip handle `handle` (`crate::mips`) shows `hosted`, of `shape`, of
/// description `key` from title level `first` on, from now on (its
/// exchange, queued behind the texture's copies under the ops queue's
/// lock). `hosted` may be the entry of other handles already, or one that
/// left the registry and is kept (`crate::mips`, the kept textures): it is
/// in the registry again.
///
/// What a making finds at the handle ([`find`], [`hold`]) is the entry's
/// texture. A storage worker exchanges at any time, a drain's among them:
/// after the drain took the queued ops (`Host::mips_send`) the new
/// texture's copies go ahead of the next submission's lists, not this one's,
/// and a slot this drain made of it (a record the events wrote, a slot made
/// again, a due flip) would be read by this submission's lists unfilled and
/// in the copy state, with no hold if it showed nothing or another texture.
/// So a texture no drain has sent ([`Hosted::set_sent`]) does not replace
/// the entry: it waits behind it ([`Registry`]'s `waiting`), and makings go
/// on showing the entry's texture, whose copies are ahead of every list
/// sent from here on, until the drain that sends the new texture's copies
/// makes it the entry ([`handles_sent`]) and then the slots that show the
/// handle again ([`slots_showing_batch`]) under [`hold`], which keeps each on the
/// old texture until the new one's copy runs before every list that can
/// read it. A making on a bind or a copy shows the older texture too: the
/// slot it writes is read by every list that names it, those of a
/// submission in its drain among them.
///
/// A texture already sent (a kept one drained before) replaces the entry
/// at once, and those waiting before it are passed over; so does any
/// texture at a handle with no entry yet (its first: no older texture to
/// show; the records written before it are its creation view, null).
/// Either way a staged view of the handle is made again at its next use.
pub(crate) fn handle_shows(handle: u64, key: [u32; 14], first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>) {
    let serial = SERIAL.fetch_add(1, Relaxed);
    let frame = crate::frame::current();
    let replaced = with_registry(|r| {
        let waits = hosted.sent.load(Relaxed) == 0 && r.entries.contains_key(&handle);
        hosted.enter();
        let entry = Entry {
            key,
            first,
            serial,
            kind: LEVELS,
            shape,
            hosted,
            hash: None,
            frame,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        };
        if waits {
            r.waiting.entry(handle).or_default().push(entry);
            add(HANDLE_WAITED, 1);
            return false;
        }
        entry.hosted.expose();
        if let Some(old) = r.entries.insert(handle, entry) {
            old.hosted.leave();
        }
        if let Some(passed) = r.waiting.remove(&handle) {
            add(HANDLE_PASSED, passed.len() as u64);
            for e in passed {
                e.hosted.leave();
            }
        }
        true
    });
    if replaced {
        told(handle);
    }
}

/// Publish a drain's completed exchanges in queue order. Each handle
/// advances only through the matching texture. Notify watchers outside
/// the registry lock (larpcity/larp#5698).
pub(crate) fn handles_sent(sent: &[(u64, Arc<Hosted>)]) {
    if sent.is_empty() {
        return;
    }
    let mut changed = with_registry(|r| {
        // First publications and already-sent textures have no waiting
        // entry. Nothing can join the queue while this lock is held.
        let mut changed = Vec::with_capacity(sent.len().min(r.waiting.len()));
        for (handle, hosted) in sent {
            if r.waiting.is_empty() {
                break;
            }
            if handle_sent_in(r, *handle, hosted) {
                changed.push(*handle);
            }
        }
        changed
    });
    // All exchanges above run in queue order under one registry lock.
    // Only the final entry can be observed, even if a handle advanced
    // several times. Keep first-notification order outside that lock.
    distinct_handles(&mut changed, None);
    crate::descriptor::stage::mips_changed(&changed);
}

fn handle_sent_in(r: &mut Registry, handle: u64, hosted: &Arc<Hosted>) -> bool {
    let Some(waiting) = r.waiting.get_mut(&handle) else { return false };
    let Some(at) = waiting.iter().position(|e| Arc::ptr_eq(&e.hosted, hosted)) else { return false };
    // Take the matching entry directly from the drain. Avoid allocating
    // a temporary Vec for every exchange (usually just the one entry).
    let entry = {
        let mut ahead = waiting.drain(..=at);
        let Some(entry) = ahead.next_back() else { return false };
        add(HANDLE_PASSED, ahead.len() as u64);
        for e in ahead {
            e.hosted.leave();
        }
        entry
    };
    if waiting.is_empty() {
        r.waiting.remove(&handle);
    }
    // (The handle's entry leaves only at its release, which takes
    // those waiting with it.)
    let Some(shown) = r.entries.get_mut(&handle) else {
        entry.hosted.leave();
        return false;
    };
    entry.hosted.expose();
    std::mem::replace(shown, entry).hosted.leave();
    add(HANDLE_SENT, 1);
    true
}

/// Collects every distinct title slot showing a texture at any of `addresses`,
/// preserving first-seen order without repeating duplicate addresses or slots
/// (larpcity/larp#5399).
fn collect_slots_showing<T>(
    addresses: &[u64],
    by_address: &BTreeMap<u64, Vec<(u64, T)>>,
) -> Vec<u64> {
    let mut seen_addrs = crate::host::FastSet::default();
    let mut seen_slots = crate::host::FastSet::default();
    let mut out = Vec::new();
    for &address in addresses {
        if !seen_addrs.insert(address) {
            continue;
        }
        if let Some(entries) = by_address.get(&address) {
            for &(slot, _) in entries {
                if seen_slots.insert(slot) {
                    out.push(slot);
                }
            }
        }
    }
    out
}

/// All distinct title slots whose host slot shows a texture at any of
/// `addresses` (a mip handle's, `crate::mips`), gathered under one registry
/// lock (larpcity/larp#5399).
pub(crate) fn slots_showing_batch(addresses: &[u64]) -> Remakes {
    // A mip handle's exchange changes the levels its slots show: a forced
    // level refresh (VODKA v0.7.7 7b81822).
    Remakes::new(slots_showing(addresses), true)
}

/// [`slots_showing_batch`]'s slots.
fn slots_showing(addresses: &[u64]) -> Vec<u64> {
    if addresses.is_empty() {
        return Vec::new();
    }
    with_registry(|r| collect_slots_showing(addresses, &r.by_address))
}

/// `len` bytes of the upload memory the registry's copies are cut from: the
/// buffer, the offset in it, where the CPU writes them (`crate::mips`).
pub(crate) fn upload_memory(len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
    upload_then(len, |_| true, |_, cut| cut)
}

/// The memory `[start, start + len)` holds no texture any more: the entries
/// starting there leave the registry, their queued uploads are dropped,
/// and the slots showing textures of the range show released textures from
/// here on ([`linger`], from the next drain). The entries removed.
fn release(start: u64, len: u64, why: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    add(why, 1);
    let end = start.saturating_add(len);
    with_objects(|o| o.release_range(start, end));
    // The staged views' entries of every view written of the range end,
    // whether or not the registry has an entry there.
    crate::descriptor::stage::left(start, end);
    // A final upload-buffer release can enter the driver. Hold the
    // cancelled buffers until both registry and queue are unlocked.
    let mut retired = Vec::new();
    with_registry(|r| {
        let gone: Vec<u64> = r.entries.range(start..end).map(|(a, _)| *a).collect();
        for a in &gone {
            r.remove_entry(*a);
            told(*a);
        }
        add(REMOVED, gone.len() as u64);
        if r.entries.range(..start).next_back().is_some_and(|(a, e)| e.shape.meets(*a, start, end)) {
            add(OVERLAP_LEFT, 1);
        }
        let addresses: Vec<u64> = r.by_address.range(start..end).map(|(a, _)| *a).collect();
        let mut unbind = Vec::new();
        for a in addresses {
            for (handle, hosted) in r.by_address.remove(&a).unwrap_or_default() {
                // Still SHOWN: no membership change during the handover.
                if let Some(shown) = r.by_handle.remove(&handle) {
                    r.lingering.insert(handle, (shown, hosted.clone()));
                    r.publish_slot(handle);
                }
                unbind.push((handle, hosted));
            }
        }
        with_queue(|q| {
            // Before the memory goes: a read of it that has not ended is
            // thrown away (`read_late`), and none starts.
            let mut freed = 0;
            for p in q.uploads.iter().filter(|p| (start..end).contains(&p.late.address)) {
                if let Some(bytes) = p.late.discard(&mut retired) {
                    freed += bytes;
                    add(DROPPED, 1);
                }
            }
            q.bytes = q.bytes.saturating_sub(freed);
            q.unbind.extend(unbind);
        });
        gone.len() as u64
    })
}

/// A write of the layer's own into title memory `[at, at + len)`
/// (`crate::watch::writing`): an entry whose range it meets is counted and
/// uploaded again at the next drain. `at` may be the pager's CPU window.
pub(crate) fn ours(at: usize, len: usize) {
    ours_read_by(at, len, false);
}

/// A completed DirectStorage fill of title memory `[at, at + len)`
/// (including a partial write on failure): as [`ours`], but its bytes are
/// in, so the texture threads may detile them ahead of the drain
/// (`LARP_TEXEVENTS_OURS_ASYNC`, default on).
pub fn storage_wrote(at: usize, len: usize) {
    crate::watch::storage_wrote(at, len);
}

/// Whether a completed storage write's textures are detiled by the texture
/// threads (`LARP_TEXEVENTS_OURS_ASYNC`, default on; after larp-more-better
/// v0.6.3, GPL-3.0-or-later). Off: only the drain reads them, at the next
/// submission, on the submitting thread.
pub(crate) fn ours_async() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_TEXEVENTS_OURS_ASYNC", "detile completed storage writes on the texture threads")
}

/// [`ours`]; `background`: the write is complete (no reader can see it half
/// done), so either reader may take it ([`ReadBy::Either`]).
pub(crate) fn ours_read_by(at: usize, len: usize, background: bool) {
    if len == 0 {
        return;
    }
    for from in [Some(at), crate::streamed::alias(at)].into_iter().flatten() {
        let (start, end) = (from as u64, (from as u64).saturating_add(len as u64));
        with_registry(|r| {
            let hit = r.meeting(start, end);
            if hit.is_empty() {
                return;
            }
            let shards = texture_shards();
            with_queue(|q| {
                for a in hit {
                    let Some(e) = r.entries.get(&a) else { continue };
                    add(OWN_WRITES, 1);
                    // Followed until the entry has a later event or leaves.
                    #[cfg(feature = "diagnostics")]
                    follow(
                        OWN_WRITE,
                        (a, e.serial),
                        None,
                        crate::frame::current(),
                        format!("write {start:#x}+{:#x}", end - start),
                    );
                    let read_by = if background { ReadBy::Either } else { ReadBy::DrainOnly };
                    let late = Late::new(e.hosted.clone(), e.shape.clone(), a, read_by);
                    q.enqueue(late, crate::frame::current(), shards);
                }
            });
        });
    }
}

// The Bink staging pool (`LARP_BINK_POOL`, default on; after
// larp-more-better v0.6.3, GPL-3.0-or-later).
//
// Video planes (512x512 looping billboards, 1080p movies) are written back
// whole every decoded frame. Cut from the shared upload arenas they churn
// 32 MiB arenas under the queue lock with every other texture event; here
// each plane takes a buffer of its own from a small pool of power-of-two
// buckets, reused once the submission that copied from it has finished.
// A buffer is busy from its take until [`take_objects`] hands its upload to
// a submission (stamped with the next submission's number) and that
// submission is finished ([`crate::host::finished`]).

const VIDEO_POOL_MIN_BUCKET: u64 = 64 << 10;
const VIDEO_POOL_MAX_BUCKET: u64 = 4 << 20;
const VIDEO_POOL_MAX_ENTRIES: usize = 32;
const VIDEO_POOL_MAX_BYTES: u64 = 24 << 20;

fn parse_bink_pool(raw: Option<&str>) -> bool {
    !matches!(raw.map(str::trim), Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO"))
}

fn bink_pool_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_bink_pool(std::env::var("LARP_BINK_POOL").ok().as_deref());
        if !on {
            tracing::info!("texture events: the video planes' staging pool is off (LARP_BINK_POOL=0)");
        }
        on
    })
}

/// The pool bucket for a plane of `size` bytes; `None` past the largest.
fn video_pool_bucket(size: u64) -> Option<u64> {
    if size == 0 || size > VIDEO_POOL_MAX_BUCKET {
        return None;
    }
    Some(size.max(VIDEO_POOL_MIN_BUCKET).next_power_of_two())
}

/// One pooled buffer: its bucket, what it holds (an upload buffer and its
/// mapping), and until when it is busy: `None` while its upload waits for a
/// submission, `Some(n)` until submission `n` is finished.
struct StagingEntry<T> {
    cap: u64,
    buf: T,
    busy_until: Option<u64>,
}

/// The pool's entries, bounded in count and bytes; only idle entries are
/// evicted.
struct StagingPool<T> {
    entries: Vec<StagingEntry<T>>,
    total_bytes: u64,
    max_entries: usize,
    max_bytes: u64,
}

impl<T> StagingPool<T> {
    const fn new(max_entries: usize, max_bytes: u64) -> Self {
        Self { entries: Vec::new(), total_bytes: 0, max_entries, max_bytes }
    }

    fn idle(entry: &StagingEntry<T>, finished: u64) -> bool {
        entry.busy_until.is_some_and(|n| n <= finished)
    }

    /// An idle buffer of `bucket`, marked busy.
    fn try_acquire(&mut self, bucket: u64, finished: u64) -> Option<&T> {
        let entry = self.entries.iter_mut().find(|e| e.cap == bucket && Self::idle(e, finished))?;
        entry.busy_until = None;
        Some(&entry.buf)
    }

    /// Adds a new busy buffer, evicting idle ones to stay in the bounds;
    /// false (not pooled) when busy ones fill them.
    fn insert(&mut self, cap: u64, buf: T, finished: u64) -> bool {
        let mut i = 0;
        while i < self.entries.len()
            && (self.entries.len() >= self.max_entries || self.total_bytes.saturating_add(cap) > self.max_bytes)
        {
            if Self::idle(&self.entries[i], finished) {
                let removed = self.entries.swap_remove(i);
                self.total_bytes = self.total_bytes.saturating_sub(removed.cap);
            } else {
                i += 1;
            }
        }
        if self.entries.len() < self.max_entries && self.total_bytes.saturating_add(cap) <= self.max_bytes {
            self.total_bytes += cap;
            self.entries.push(StagingEntry { cap, buf, busy_until: None });
            return true;
        }
        false
    }

    /// The entries `is` names, still waiting, are busy until `until`.
    fn sent(&mut self, mut is: impl FnMut(&T) -> bool, until: u64) {
        for e in &mut self.entries {
            if e.busy_until.is_none() && is(&e.buf) {
                e.busy_until = Some(until);
            }
        }
    }
}

/// A pooled upload buffer and its persistent mapping.
struct VideoStaging {
    buffer: ID3D12Resource,
    data: *mut u8,
}
// SAFETY: D3D12 resources are free-threaded; the mapping is written only by
// the thread that took the buffer while it is busy.
unsafe impl Send for VideoStaging {}

static VIDEO_STAGING: Mutex<StagingPool<VideoStaging>> =
    Mutex::new(StagingPool::new(VIDEO_POOL_MAX_ENTRIES, VIDEO_POOL_MAX_BYTES));
/// Planes served from the pool and those that made a buffer, since the start.
static VIDEO_POOL_HITS: AtomicU64 = AtomicU64::new(0);
static VIDEO_POOL_MISSES: AtomicU64 = AtomicU64::new(0);

/// Staging for a video plane of `size` bytes from the pool, or a new pooled
/// buffer; `None` (the arena's turn) past the largest bucket or with no
/// device.
fn take_video_staging(size: u64) -> Option<Cut> {
    let bucket = video_pool_bucket(size)?;
    let finished = crate::host::finished();
    {
        let mut pool = lock(&VIDEO_STAGING);
        if let Some(s) = pool.try_acquire(bucket, finished) {
            VIDEO_POOL_HITS.fetch_add(1, Relaxed);
            return Some((s.buffer.clone(), 0, s.data));
        }
    }
    let host = crate::host::host()?;
    let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, bucket)?;
    if data.is_null() {
        return None;
    }
    crate::host::name(&buffer, || "texture events' video plane staging".into());
    VIDEO_POOL_MISSES.fetch_add(1, Relaxed);
    // Not pooled when busy buffers fill the bounds: then it is used once.
    lock(&VIDEO_STAGING).insert(bucket, VideoStaging { buffer: buffer.clone(), data }, finished);
    Some((buffer, 0, data))
}

/// A taken buffer whose plane was not uploaded after all: idle at once.
fn video_staging_unused(buffer: &ID3D12Resource) {
    use windows::core::Interface;
    let mut pool = lock(&VIDEO_STAGING);
    pool.sent(|s| s.buffer.as_raw() == buffer.as_raw(), 0);
}

/// The uploads [`take_objects`] hands to the submission being made: pooled
/// buffers among them are busy until it (at most the next one started) is
/// finished.
fn video_staging_sent<'a>(buffers: impl Iterator<Item = &'a ID3D12Resource>) {
    use windows::core::Interface;
    let mut pool = lock(&VIDEO_STAGING);
    if pool.entries.iter().all(|e| e.busy_until.is_some()) {
        return;
    }
    let raws: Vec<_> = buffers.map(|b| b.as_raw()).collect();
    let until = crate::host::started() + 1;
    pool.sent(|s| raws.contains(&s.buffer.as_raw()), until);
}

/// Why the video write-back did nothing (`tex_bink_writeback_frame_planes`,
/// read by the front end's detour after the function ran).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoSkip {
    /// The player has no plane textures of its own (byte player+408 is not
    /// 0): it decodes nothing and no texture is drawn.
    NoTextures,
    /// The player is not playing (byte player+452 is not 9): no frame is
    /// decoded.
    NotPlaying,
    /// The set index (player+108) is past the sets a player has.
    SetIndex,
}

/// The write-back did nothing, and why (counted).
pub fn video_skipped(why: VideoSkip) {
    add(
        match why {
            VideoSkip::NoTextures => VIDEO_SKIP_NO_TEXTURES,
            VideoSkip::NotPlaying => VIDEO_SKIP_NOT_PLAYING,
            VideoSkip::SetIndex => VIDEO_SKIP_SET,
        },
        1,
    );
}

/// An upload into a title texture object's host copy, which the lists'
/// state tracking moves ([`take_objects`]).
pub(crate) struct ObjectUpload {
    pub(crate) host: Arc<crate::resource::HostTexture>,
    /// The upload memory, and per subresource the footprint of its bytes
    /// in it.
    pub(crate) buffer: ID3D12Resource,
    pub(crate) copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for ObjectUpload {}

/// What last filled the host copies of the textures at an address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
enum Fill {
    /// A host copy was made, filled from what the memory holds (what the
    /// texture's last event left there).
    #[default]
    Made,
    /// The resource whose last Unmap closed locks that may have written.
    Unmap(usize),
    /// The video write-back of plane `plane` (Y, cR, cB, A, H) of set `set`.
    Video { plane: u32, set: u32 },
}

/// The texture memory at an address, by its window-B address: what its last
/// event read.
#[derive(Default)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct Filled {
    // The title object that supplied this event. Placed views share
    // the bytes, and an older object may outlive reuse of its address.
    owner: usize,
    fill: Fill,
    /// Whether an event of the title's (an Unmap after a write, a video
    /// write-back) has filled the memory: only then does a host copy made
    /// later take its contents from it and count as fed.
    told: bool,
    /// The first title level the last event showed (0: all), and the pieces
    /// of the memory that hold its levels ([`runs`]; none: all `size`).
    from: u32,
    runs: Vec<(u64, u64)>,
    /// Events at the address so far.
    events: u64,
    /// The bytes the last event's textures take (the runs lie in them),
    /// the hash of the runs read (with the check), its frame, and the frame
    /// of the last check at a use.
    size: usize,
    hash: Option<blake3::Hash>,
    frame: u64,
    checked: u64,
}

/// How a title texture is detiled into its host copy: for the host copy it
/// was worked out for.
struct Fed {
    host: std::sync::Weak<crate::resource::HostTexture>,
    layout: larp_formats::texture::Layout,
    /// By the first level uploaded (0: all).
    footprints: Vec<(u32, Arc<Footprints>)>,
}

/// A title texture's lock pairing: the frames of the Maps open (oldest
/// first; an Unmap closes the newest), and whether a lock among them may
/// have written.
#[derive(Default)]
struct Open {
    maps: Vec<u64>,
    written: bool,
    /// A lock among them stated a mode that may write (an Unmap with no
    /// mode is taken as a write for a texture the title fills only).
    stated: bool,
}

impl Open {
    /// Whether a Map open now is recent: not one kept by its title.
    fn recent(&self, frame: u64) -> bool {
        self.maps.last().is_some_and(|&f| f + KEPT_OPEN >= frame)
    }
}

/// Frames after which a Map still open is taken for one its title keeps
/// (a pointer kept for reading; not read in the title): an Unmap after a
/// write whose remaining open Maps are all older is then the event
/// although they stay open (counted).
const KEPT_OPEN: u64 = 2;

#[derive(Default)]
struct Objects {
    filled: BTreeMap<u64, Filled>,
    /// By resource.
    fed: std::collections::HashMap<usize, Fed>,
    /// By resource: Maps not yet closed by an Unmap.
    open: std::collections::HashMap<usize, Open>,
    /// Recent players and the plane addresses of their last write-back.
    last_set: VecDeque<VideoSet>,
    /// With diagnostics: what is known of each title texture, by resource.
    #[cfg(feature = "diagnostics")]
    seen: std::collections::HashMap<usize, Seen>,
}

struct VideoSet {
    player: usize,
    set: u32,
    planes: smallvec::SmallVec<[u64; 5]>,
}

impl Objects {
    fn video_set(&mut self, video: VideoSet) -> bool {
        // There is no player destruction callback. Plane releases remove
        // entries, and a small history also bounds players with no planes.
        const PLAYERS: usize = 64;
        let old = self.last_set.iter().position(|v| v.player == video.player)
            .and_then(|i| self.last_set.remove(i));
        let same = old.is_some_and(|v| v.set == video.set);
        if self.last_set.len() == PLAYERS {
            self.last_set.pop_front();
        }
        self.last_set.push_back(video);
        same
    }

    fn release_range(&mut self, start: u64, end: u64) {
        while let Some((&address, _)) = self.filled.range(start..end).next() {
            self.filled.remove(&address);
        }
        self.last_set.retain(|v| !v.planes.iter().any(|a| (start..end).contains(a)));
    }

    fn release_object(&mut self, key: usize, address: Option<u64>) {
        self.fed.remove(&key);
        self.open.remove(&key);
        #[cfg(feature = "diagnostics")]
        self.seen.remove(&key);
        if let Some(address) = address
            && self.filled.get(&address).is_none_or(|p| p.owner == key)
        {
            self.filled.remove(&address);
            self.last_set.retain(|v| !v.planes.contains(&address));
        }
    }
}

static OBJECTS: Mutex<Option<Objects>> = Mutex::new(None);

fn with_objects<R>(f: impl FnOnce(&mut Objects) -> R) -> R {
    let mut g = OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Objects::default))
}

/// Whether a host copy has ever been fed by an event: until then
/// [`serves`] answers without a lock.
static ANY_FED: AtomicBool = AtomicBool::new(false);

/// The lock mode `rage_tex_lock` +60 calls read (`tex_lock` never passes it
/// to Map).
const READ_LOCK: u8 = 1;

thread_local! {
    /// The mode of the lock `tex_unlock` is closing on this thread (0:
    /// none): the detour in `apps/larp` `hooks.rs` leaves it for the
    /// Unmap the function makes.
    static UNLOCKING: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// The calling thread enters `tex_unlock` 0x144E8ABE0 with a lock of
/// `mode` (`rage_tex_lock` +60: 1 read, 2 write, 3 read-write, 4 discard,
/// 5 no-overwrite), or (`None`) has left it. The Unmap it makes takes the
/// mode ([`object_unmapped`]).
pub fn unlocking(mode: Option<u8>) {
    UNLOCKING.set(mode.unwrap_or(0));
}

/// What is known of a title texture (diagnostics: `crate::resource::describe_at`,
/// the check's names).
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Seen {
    creation: Option<crate::resource::Creation>,
    /// The title's return chain at its creation.
    chain: [u64; crate::writers::DEPTH],
    maps: u64,
    /// Unmaps of a read lock, of a lock that may write, with no mode.
    unmaps: [u64; 3],
    /// Uploads at its events (its making included), and the frame of the
    /// last.
    fills: u64,
    filled: u64,
    /// The bytes of its last fill's read that were not there.
    missing: u64,
}

/// Diagnostics: a title texture as [`Seen`] has it.
#[cfg(feature = "diagnostics")]
pub(crate) fn seen(resource: crate::object::This) -> String {
    let frame = crate::frame::current();
    with_objects(|o| match o.seen.get(&(resource as usize)) {
        None => "nothing seen of it".into(),
        Some(s) => format!(
            "created {} (the title's return chain {}), maps {} ({} open), unmaps of a read lock {}, of a lock that \
             may write {}, with no lock mode {}, uploads at its events {} (the last {} frames ago)",
            s.creation.map_or("before the texture events", |c| c.name()),
            crate::writers::chain_text(&s.chain),
            s.maps,
            o.open.get(&(resource as usize)).map_or(0, |e| e.maps.len()),
            s.unmaps[0],
            s.unmaps[1],
            s.unmaps[2],
            s.fills,
            if s.fills > 0 { frame.saturating_sub(s.filled) } else { 0 },
        ),
    })
}

/// A title texture was created (`kind`); counted if the title fills it.
pub(crate) fn object_created(resource: crate::object::This, kind: crate::resource::Creation) {
    if crate::resource::title_fills(resource) {
        add(OBJECT_CREATED + kind.index(), 1);
    }
    // A new object of the title's at this memory: what an earlier object's
    // events said of the bytes there says nothing of this one's (seen in a run:
    // streamed textures created where another object had been filled by an
    // event were taken as filled at their making).
    if kind != crate::resource::Creation::PlacedView {
        if let Some((memory, _)) = crate::resource::texture_memory(resource) {
            with_objects(|o| {
                o.filled.remove(&(memory as u64));
            });
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let chain = crate::writers::title_chain();
        with_objects(|o| {
            o.seen.insert(resource as usize, Seen { creation: Some(kind), chain, ..Seen::default() });
        });
    }
}

/// The title released texture `resource`: what was kept for it goes.
pub(crate) fn object_released(resource: crate::object::This) {
    // Resource::drop still owns the backing at this point.
    let address = crate::resource::texture_memory(resource).map(|(memory, _)| memory as u64);
    with_objects(|o| o.release_object(resource as usize, address));
}

/// A Map of texture `resource` gave the title its memory.
pub(crate) fn object_mapped(resource: crate::object::This) {
    let frame = crate::frame::current();
    with_objects(|o| {
        o.open.entry(resource as usize).or_default().maps.push(frame);
        #[cfg(feature = "diagnostics")]
        if let Some(s) = o.seen.get_mut(&(resource as usize)) {
            s.maps += 1;
        }
    });
}

/// The title unmapped texture `resource`. The last Unmap of the Maps open
/// on it, if one of their locks may have written (any mode but read; an
/// Unmap with no mode, one not made by `tex_unlock`, counts as a write for a
/// texture the title fills), is the event: the texture's memory goes up
/// whole into every host copy of a texture the title fills there (its own,
/// and for the title's object at an address those of the textures views
/// placed at its memory show), ahead of the next submission's lists. Neither
/// Map nor Unmap names what was written (the Scaleform path maps every level
/// as subresource 0), so the whole texture goes, never less than was
/// written. One the host writes or wrote goes into its own host copy if a
/// lock among them stated a mode that may write ([`lock_written`]); with no
/// mode stated it is not uploaded (counted).
pub(crate) fn object_unmapped(resource: crate::object::This) {
    let mode = UNLOCKING.get();
    let flagged = !crate::resource::title_fills(resource);
    let wrote = crate::texture::host_wrote(resource as usize);
    let host_side = flagged || wrote;
    add(UNMAPS_SEEN, 1);
    match mode {
        0 => add(UNMAP_NO_MODE + usize::from(host_side), 1),
        READ_LOCK => add(UNMAP_READ, 1),
        _ => {}
    }
    let written = mode != READ_LOCK;
    let stated = mode != 0 && mode != READ_LOCK;
    let frame = crate::frame::current();
    let last = with_objects(|o| {
        #[cfg(feature = "diagnostics")]
        if let Some(s) = o.seen.get_mut(&(resource as usize)) {
            s.unmaps[match mode {
                READ_LOCK => 0,
                0 => 2,
                _ => 1,
            }] += 1;
        }
        let key = resource as usize;
        match o.open.get_mut(&key) {
            // An Unmap with no Map seen: the last.
            None => Some((written, stated)),
            Some(e) => {
                e.maps.pop();
                e.written |= written;
                e.stated |= stated;
                let w = (e.written, e.stated);
                if e.maps.is_empty() {
                    o.open.remove(&key);
                    Some(w)
                } else if w.0 && !e.recent(frame) {
                    // The Maps left open are older than this one's: kept
                    // by their title (counted), not part of this write.
                    add(UNMAP_KEPT_OPEN, 1);
                    e.written = false;
                    e.stated = false;
                    Some(w)
                } else {
                    None
                }
            }
        }
    });
    let Some((written, stated)) = last else {
        add(UNMAP_NOT_LAST, 1);
        return;
    };
    if !written {
        return;
    }
    if host_side {
        add(UNMAP_HOST, 1);
        if stated {
            lock_written(resource, mode, flagged, wrote);
        }
        return;
    }
    if !crate::resource::evented(resource) {
        add(UNMAP_NOT_EVENTED, 1);
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    add(UNMAPS_WRITTEN, 1);
    let address = memory as u64;
    let found = if crate::resource::addressed(resource) {
        crate::resource::textures_at(address)
    } else {
        vec![crate::resource::AtAddress {
            resource,
            placed: false,
            desc,
            host: crate::resource::host_copy_made(resource),
        }]
    };
    if feed(address, found, Fill::Unmap(resource as usize), &UNMAP_COUNTS, 0) == 0 {
        add(UNMAP_NO_HOST, 1);
    }
}

/// The last Unmap of texture `resource` after a lock whose mode may write
/// (`mode`, the closing one's), of a texture whose contents are the host's
/// by its flags (`flagged`: target or unordered access) or because a host
/// copy or resolve wrote it (`wrote`). The lock is the title's statement
/// that the texture's memory holds its contents now, whoever wrote it
/// before: the memory goes up whole into the texture's own host copy, ahead
/// of the next submission's lists (`Host::object_send` moves the copy from
/// the state the queue leaves it in to the copy state and back), and from
/// now on a host copy made after such an event is filled from the memory
/// at its making (`crate::resource::follow_locks`). The texture stays the
/// host's otherwise: the host wrote it stays said (a copy into it recorded
/// before this Unmap and submitted after it lands after this upload, as on
/// the console).
///
/// What the layer cannot know: which bytes the lock wrote. Where a GPU
/// writer (a draw, dispatch or host copy) wrote bytes the CPU did not write
/// again, title memory does not hold them and the upload replaces them with
/// what the memory held. Counted with diagnostics as a list that recorded
/// the texture in a write state since its last such upload (a barrier into
/// a write state with no writer behind it counts too), the first named.
/// Depth and multisampled textures are left out
/// ([`crate::resource::lock_excluded`]).
fn lock_written(resource: crate::object::This, mode: u8, flagged: bool, wrote: bool) {
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    if let Some(why) = crate::resource::lock_excluded(resource) {
        add(LOCK_EXCLUDED, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::debug!(
                resource = ?resource,
                shape = %crate::resource::shape(resource),
                mode,
                "texture events: a lock wrote a {why} texture the host writes; not uploaded (left out by design)"
            );
        }
        return;
    }
    let first = crate::resource::follow_locks(resource);
    let address = memory as u64;
    // Recorded before the host copy is looked for: one made from here on is
    // filled from this memory at its making (`object_made`).
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.owner = resource as usize;
        p.fill = Fill::Unmap(resource as usize);
        p.told = true;
    });
    let host = crate::resource::host_copy_made(resource);
    if wrote {
        add(LOCK_OF_HOST_WROTE, 1);
    }
    #[cfg(feature = "diagnostics")]
    let list_wrote = host.as_ref().is_some_and(|h| h.take_list_write());
    #[cfg(not(feature = "diagnostics"))]
    let list_wrote = false;
    if first {
        static NAMED: AtomicU64 = AtomicU64::new(0);
        if NAMED.fetch_add(1, Relaxed) < 64 {
            #[cfg(feature = "diagnostics")]
            let seen = seen(resource);
            #[cfg(not(feature = "diagnostics"))]
            let seen = "(its creation chain: diagnostics builds)";
            tracing::debug!(
                resource = ?resource,
                at = format_args!("{address:#x}"),
                shape = %crate::resource::shape(resource),
                condition = match (flagged, wrote) {
                    (true, true) => "its flags (target or unordered access) and a host copy or resolve into it",
                    (true, false) => "its flags (target or unordered access)",
                    _ => "a host copy or resolve into it (host_wrote)",
                },
                mode,
                host_copy = %host.as_ref().map_or_else(
                    || "none yet (its making fills it)".to_string(),
                    |h| format!("made, in host layouts {:?}", h.layouts())
                ),
                seen = %seen,
                "texture events: the first lock that writes a texture the host writes or wrote: its lock writes go into \
                 its host copy from now on"
            );
        }
    }
    if list_wrote {
        add(LOCK_GPU_WROTE, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                resource = ?resource,
                shape = %crate::resource::shape(resource),
                host_wrote = wrote,
                mode,
                "texture events: a lock wrote a texture a list recorded in a write state since its last upload at a \
                 lock (or since its host copy was made): what a GPU writer left where the lock did not write is \
                 replaced by title memory's bytes"
            );
        }
    }
    let Some(host) = host else {
        add(LOCK_NO_HOST, 1);
        return;
    };
    let t = crate::resource::AtAddress { resource, placed: false, desc, host: Some(host) };
    feed(address, vec![t], Fill::Unmap(resource as usize), &LOCK_COUNTS, 0);
}

/// The host copy `host` of texture `resource`, whose contents come from the
/// title's events, was just made (`crate::resource` `hosted`, under its
/// lock): it is filled whole from the texture's memory, which holds what
/// its last event left there, ahead of the next submission's lists, and is
/// fed from then on. One the host wrote is left to the host.
pub(crate) fn object_made(resource: crate::object::This, host: &Arc<crate::resource::HostTexture>) {
    if crate::texture::host_wrote(resource as usize) {
        add(MADE_HOST_WROTE, 1);
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    // Until an event of the title's has filled this memory, its making says
    // nothing of when the bytes are complete (seen in a run: streamed textures
    // made for placed views were filled at making and changed some 70 frames
    // later with no event): the copy holds zeros until the first event.
    let Some(from) = with_objects(|o| o.filled.get(&(memory as u64)).filter(|p| p.told).map(|p| p.from)) else {
        return;
    };
    let kind = crate::resource::creation(resource);
    add(OBJECT_MADE + kind.index(), 1);
    let t = crate::resource::AtAddress {
        resource,
        placed: kind == crate::resource::Creation::PlacedView,
        desc,
        host: Some(host.clone()),
    };
    feed(memory as u64, vec![t], Fill::Made, &MADE_COUNTS, from);
    crate::descriptor::stage::note_published();
}

/// Where one class of event counts its uploads: textures uploaded, their
/// bytes, and textures not uploaded, each two (by kind: a texture placed
/// views show, the title's own object).
/// `host_wrote`: whether a texture the host wrote is uploaded too (a
/// lock's write, [`lock_written`]) rather than left to the host.
struct Counts {
    textures: usize,
    bytes: usize,
    left: usize,
    host_wrote: bool,
}

const VIDEO_COUNTS: Counts =
    Counts { textures: VIDEO_TEXTURES, bytes: VIDEO_BYTES, left: VIDEO_LEFT, host_wrote: false };
const UNMAP_COUNTS: Counts =
    Counts { textures: UNMAP_TEXTURES, bytes: UNMAP_BYTES, left: UNMAP_LEFT, host_wrote: false };
const MADE_COUNTS: Counts = Counts { textures: MADE_TEXTURES, bytes: MADE_BYTES, left: MADE_LEFT, host_wrote: false };
const LOCK_COUNTS: Counts = Counts { textures: LOCK_TEXTURES, bytes: LOCK_BYTES, left: LOCK_LEFT, host_wrote: true };

/// The texture memory at `address` (window B) goes up whole, read once,
/// into the host copy of every texture of `found` (textures the title fills
/// whose memory starts there, each detiled in its own layout), ahead of the
/// next submission's lists ([`take_objects`]):
/// at the event, never deferred. Each host copy uploaded is fed from then
/// on ([`serves`]). Not uploaded (counted by kind): a texture with
/// no host copy (its making fills it), one the host wrote (unless `counts`
/// takes those: a lock's write), one with no
/// console layout, a texture made for placed views that does not take its
/// contents from this memory's events. No event is skipped as a repeat.
/// With `from` above 0 only the levels from `from` of each slice go, and
/// only their runs of the memory are read ([`runs`]; a texture whose slices
/// are not the title's goes whole). The textures uploaded.
///
/// A texture of `found` with no host copy and slots waiting for one
/// (`crate::descriptor` `WAITING`) gets its copy here, once the statement is
/// recorded and with no lock of the objects' held: its making fills it from
/// the statement ([`object_made`]) and notes it made, so the next submission
/// makes those slots and then sends the fill, both ahead of its lists.
fn feed(address: u64, found: Vec<crate::resource::AtAddress>, fill: Fill, counts: &Counts, from: u32) -> usize {
    let mut unmade = Vec::new();
    let uploaded = feed_made(address, found, fill, counts, from, &mut unmade);
    for resource in unmade {
        if crate::resource::host_copy_stated(resource) {
            #[cfg(feature = "diagnostics")]
            crate::descriptor::MAKINGS[crate::descriptor::COPY_AT_STATEMENT].fetch_add(1, Relaxed);
        }
    }
    uploaded
}

/// [`feed`] of the textures that have a host copy; `unmade` takes those that
/// have none.
fn feed_made(
    address: u64,
    found: Vec<crate::resource::AtAddress>,
    fill: Fill,
    counts: &Counts,
    from: u32,
    unmade: &mut Vec<crate::object::This>,
) -> usize {
    // An Unmap identifies its writer even when multiple title objects
    // share the address. Video events name only the plane's address.
    let owner = match fill {
        Fill::Unmap(key) => key,
        Fill::Video { .. } => found.iter().rev().find(|t| !t.placed).or_else(|| found.first()).map_or(0, |t| t.resource as usize),
        Fill::Made => 0, // Keep the existing event's owner.
    };
    let mut jobs = Vec::with_capacity(found.len());
    for t in found {
        let kind = usize::from(!t.placed);
        let Some(host) = t.host else {
            add(counts.left + kind, 1);
            unmade.push(t.resource);
            continue;
        };
        if !counts.host_wrote && crate::texture::host_wrote(t.resource as usize)
            || t.placed && !crate::resource::evented(t.resource)
        {
            add(counts.left + kind, 1);
            continue;
        }
        let key = t.resource as usize;
        let known = with_objects(|o| {
            o.fed.get(&key).filter(|f| std::ptr::eq(f.host.as_ptr(), Arc::as_ptr(&host))).map(|f| f.layout.clone())
        });
        let layout = known.or_else(|| {
            let layout = crate::resource::texture_layout(&t.desc)?.planes.first()?.layout.clone();
            if layout.desc.swizzle.xor() {
                return None;
            }
            with_objects(|o| {
                o.fed.insert(key, Fed { host: Arc::downgrade(&host), layout: layout.clone(), footprints: Vec::new() })
            });
            Some(layout)
        });
        let Some(layout) = layout else {
            add(counts.left + kind, 1);
            continue;
        };
        if from >= layout.desc.mips {
            add(counts.left + kind, 1);
            continue;
        }
        // The levels from `from` of each slice, where its slices are the
        // title's; else all of it.
        let (first, runs) = match runs(&layout, from) {
            Some(r) => (from, r),
            None => (0, vec![(0, layout.size)]),
        };
        let cached = with_objects(|o| {
            o.fed.get(&key).and_then(|f| f.footprints.iter().find(|(at, _)| *at == first).map(|(_, f)| f.clone()))
        });
        let footprints = cached.or_else(|| {
            // SAFETY: a live resource.
            let f = Arc::new(footprints(&unsafe { host.texture.GetDesc() }, first, 0)?);
            with_objects(|o| {
                if let Some(fed) = o.fed.get_mut(&key) {
                    fed.footprints.push((first, f.clone()));
                }
            });
            Some(f)
        });
        let Some(footprints) = footprints else {
            add(counts.left + kind, 1);
            continue;
        };
        jobs.push((t.resource, kind, host, layout, footprints, runs));
    }
    if jobs.is_empty() {
        stated(address, fill, from, owner);
        return 0;
    }
    let size = jobs.iter().map(|(_, _, _, layout, _, _)| layout.size as usize).max().unwrap_or(0);
    let runs = union(jobs.iter().flat_map(|(.., runs)| runs.iter().copied()).collect());
    let video = matches!(fill, Fill::Video { .. }) && bink_pool_on();
    let mut hash = None;
    let mut fed = Vec::with_capacity(jobs.len());
    let ((), _missing) = with_runs(address, size, &runs, Reader::Object, |tiled| {
        if check_on() {
            hash = Some(hash_runs(tiled, &runs));
        }
        for (resource, kind, host, layout, f, _) in jobs {
            // A host copy fed already that misses an event keeps the last
            // one's contents: counted apart. Video planes take a pooled
            // staging buffer of their own (`LARP_BINK_POOL`).
            let staging = if video {
                take_video_staging(f.total).or_else(|| upload_then(f.total, |_| true, |_, cut| cut))
            } else {
                upload_then(f.total, |_| true, |_, cut| cut)
            };
            let Some((buffer, offset, data)) = staging else {
                add(if host.fed() { EVENT_LOST } else { counts.left + kind }, 1);
                continue;
            };
            if !crate::texture::detile_into(&layout, &tiled[..layout.size as usize], data, &f.parts) {
                if video {
                    video_staging_unused(&buffer);
                }
                add(NOT_DETILED, 1);
                if host.fed() {
                    add(EVENT_LOST, 1);
                }
                continue;
            }
            let copies = f
                .parts
                .iter()
                .zip(&f.subresources)
                .map(|(p, &sub)| {
                    let mut footprint = p.footprint;
                    footprint.Offset += offset;
                    (sub, footprint)
                })
                .collect();
            add(counts.textures + kind, 1);
            add(counts.bytes + kind, f.total);
            // Queued before the host copy is said fed: a list that finds it
            // fed is submitted after this upload's drain.
            OBJECT_UPLOADS.push(ObjectUpload { host: host.clone(), buffer, copies });
            fed.push((resource, host));
        }
    });
    let uploaded = fed.len();
    if uploaded == 0 {
        stated(address, fill, from, owner);
        return 0;
    }
    for (_resource, host) in fed {
        if !host.feed() {
            ANY_FED.store(true, Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        {
            let frame = crate::frame::current();
            with_objects(|o| {
                if let Some(s) = o.seen.get_mut(&(_resource as usize)) {
                    s.fills += 1;
                    s.filled = frame;
                    s.missing = _missing;
                }
            });
        }
    }
    let frame = crate::frame::current();
    with_objects(|o| {
        let p = if matches!(fill, Fill::Made) {
            // A placed copy must neither take ownership nor resurrect an
            // event whose memory went away while it was being uploaded.
            let Some(p) = o.filled.get_mut(&address) else { return };
            p
        } else {
            let p = o.filled.entry(address).or_default();
            p.owner = owner;
            p.told = true;
            p
        };
        p.fill = fill;
        p.from = from;
        p.runs = runs;
        p.events += 1;
        p.size = size;
        p.hash = hash;
        p.frame = frame;
        p.checked = 0;
    });
    uploaded
}

/// Whether an event of the title's has said the memory of texture object
/// `resource` written ([`Filled`] `told`): a host copy made from here on is
/// filled from it ([`object_made`]).
pub(crate) fn object_told(resource: crate::object::This) -> bool {
    crate::resource::texture_memory(resource)
        .is_some_and(|(memory, _)| with_objects(|o| o.filled.get(&(memory as u64)).is_some_and(|p| p.told)))
}

/// An event of the title's (`fill`, from level `from`) said the memory at
/// `address` written and no texture there was uploaded (none has a host
/// copy yet, or none could take it). The statement stands whoever heard it:
/// a host copy made from here on is filled from this memory at its making
/// ([`object_made`]), as after an event that uploaded. A texture the title
/// makes, locks, fills and unlocks before its first use is such a one.
/// Nothing is read, so the check has no hash of this event.
fn stated(address: u64, fill: Fill, from: u32, owner: usize) {
    if matches!(fill, Fill::Made) {
        return;
    }
    let frame = crate::frame::current();
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.owner = owner;
        p.fill = fill;
        p.told = true;
        p.from = from;
        p.runs.clear();
        p.events += 1;
        p.size = 0;
        p.hash = None;
        p.frame = frame;
        p.checked = 0;
    });
}

/// The video player wrote back the set `set` of `player`
/// (`tex_bink_writeback_frame_planes` 0x14532F140, at the end of
/// `tex_bink_decode_frame` after the decode was waited for): `planes` are
/// its present planes, (index in the set, pointer in window A). Each plane
/// is read whole at its window-B address, where the title created its
/// texture, and detiled into upload memory for every title texture there
/// that has a host copy (the title's own object, and the textures placed
/// views of its memory show); the copies go ahead of the next submission's
/// lists ([`take_objects`]). No event is skipped as a repeat.
pub fn video_written(windows: crate::streamed::Windows, player: usize, set: u32, planes: &[(u32, usize)]) {
    let _zone = larp_tracy::zone!("texture events: video planes written back");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    add(VIDEO_WRITEBACKS, 1);
    if cfg!(feature = "diagnostics") && with_objects(|o| o.video_set(VideoSet {
        player,
        set,
        planes: planes.iter().map(|&(_, at)| windows.bound(at) as u64).collect(),
    })) {
        add(VIDEO_SAME_SET, 1);
    }
    for &(plane, at) in planes {
        let address = windows.bound(at) as u64;
        video_plane(address, at, plane, set);
    }
    #[cfg(feature = "diagnostics")]
    add(VIDEO_US, began.elapsed().as_micros() as u64);
}

/// One plane of [`video_written`], at window-B `address` (window-A `at`).
fn video_plane(address: u64, at: usize, plane: u32, set: u32) {
    let found = crate::resource::textures_at(address);
    if found.is_empty() {
        add(VIDEO_NO_TEXTURE, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                window_b = format_args!("{address:#x}"),
                window_a = format_args!("{at:#x}"),
                plane,
                set,
                object_at_window_a = !crate::resource::textures_at(at as u64).is_empty(),
                "texture events: a video plane written back with no texture the title fills at its address"
            );
        }
        return;
    }
    if feed(address, found, Fill::Video { plane, set }, &VIDEO_COUNTS, 0) > 0 {
        add(VIDEO_PLANES, 1);
    }
}

/// Whether `resource`'s host copy gets its contents at the title's events
/// (it is fed: [`feed`]), asked at a use (`crate::texture::used`).
/// Counted, and with the check its memory is compared, once a frame, with
/// its hash at the address's last event.
#[cfg(feature = "diagnostics")]
pub(crate) fn serves(resource: crate::object::This) -> bool {
    if !ANY_FED.load(Relaxed) || !crate::resource::host_copy_made(resource).is_some_and(|h| h.fed()) {
        return false;
    }
    add(SERVED, 1);
    if check_on() {
        fed_check(resource);
    }
    true
}

/// Fed textures found changed after their event at a use, since the start:
/// video planes, other texture objects.
#[cfg(feature = "diagnostics")]
static CHANGED_ALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The check at a use of a fed texture: its memory now against its hash at
/// the address's last event, at most once a frame per address. A
/// difference is a write after the event with no event after it, as seen
/// by a list recorded now: counted once per change, the first 16 of each
/// kind named. A texture with a Map open is not looked at (counted): its
/// event, the Unmap, is still to come. Of textures other than video planes
/// at most `OBJECT_BYTES` are hashed a frame (the rest counted).
#[cfg(feature = "diagnostics")]
fn fed_check(resource: crate::object::This) {
    const OBJECT_BYTES: u64 = 64 << 20;
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static SPENT: AtomicU64 = AtomicU64::new(0);
    let Some((memory, _)) = crate::resource::texture_memory(resource) else { return };
    let address = memory as u64;
    let frame = crate::frame::current();
    if FRAME.swap(frame, Relaxed) != frame {
        SPENT.store(0, Relaxed);
    }
    let Some((size, runs, hash, events, fill)) = with_objects(|o| {
        if o.open.get(&(resource as usize)).is_some_and(|e| e.recent(frame)) {
            add(CHECK_MAPPED, 1);
            return None;
        }
        let p = o.filled.get_mut(&address)?;
        if p.checked == frame {
            return None;
        }
        let video = matches!(p.fill, Fill::Video { .. });
        if !video && SPENT.load(Relaxed) + p.size as u64 > OBJECT_BYTES {
            add(CHECK_OVER, 1);
            return None;
        }
        p.checked = frame;
        let runs = if p.runs.is_empty() { vec![(0, p.size as u64)] } else { p.runs.clone() };
        Some((p.size, runs, p.hash?, p.events, p.fill))
    }) else {
        return;
    };
    let video = matches!(fill, Fill::Video { .. });
    if !video {
        SPENT.fetch_add(size as u64, Relaxed);
    }
    let began = std::time::Instant::now();
    let (now, _) = with_runs(address, size, &runs, Reader::Check, |b| hash_runs(b, &runs));
    add(CHECK_BYTES, runs.iter().map(|r| r.1).sum());
    add(if video { VIDEO_CHECKED } else { OBJECT_CHECKED }, 1);
    if now != hash {
        // Counted once per change: the hash now stands for the event's.
        let since = with_objects(|o| {
            let p = o.filled.get_mut(&address)?;
            (p.events == events).then(|| {
                p.hash = Some(now);
                frame.saturating_sub(p.frame)
            })
        });
        if let Some(since) = since {
            add(if video { VIDEO_CHANGED } else { OBJECT_CHANGED }, 1);
            CHANGED_ALL[usize::from(!video)].fetch_add(1, Relaxed);
            static SAID: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
            if SAID[usize::from(!video)].fetch_add(1, Relaxed) < 16 {
                match fill {
                    Fill::Video { plane, set } => tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        plane,
                        set,
                        frames_since_event = since,
                        "texture events: a video plane changed after its event (its bytes at a use differ from those \
                         its last write-back uploaded, and no write-back came since)"
                    ),
                    _ => tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        event = ?fill,
                        frames_since_event = since,
                        texture = %crate::resource::describe_at(address, Some(resource)),
                        "texture events: a texture object changed after its event (its bytes at a use differ from \
                         those its last event uploaded, and no event came since: a writer with no event)"
                    ),
                }
            }
        }
    }
    add(CHECK_US, began.elapsed().as_micros() as u64);
}

// Object events already own their staged bytes. Their publication and
// drain do not need the registry upload queue or its arena lock.
static OBJECT_UPLOADS: UploadBatch<ObjectUpload> = UploadBatch::new();

struct UploadBatch<T> {
    pending: AtomicBool,
    items: Mutex<Vec<T>>,
}

impl<T> UploadBatch<T> {
    const fn new() -> Self {
        Self { pending: AtomicBool::new(false), items: Mutex::new(Vec::new()) }
    }

    fn push(&self, item: T) {
        let mut items = lock(&self.items);
        items.push(item);
        self.pending.store(true, Release);
    }

    fn take(&self) -> Vec<T> {
        if !self.pending.load(Acquire) {
            return Vec::new();
        }
        let mut items = lock(&self.items);
        // Clear under the same lock as push so a racing producer cannot
        // have its publication erased after we take the vector.
        self.pending.store(false, Release);
        std::mem::take(&mut *items)
    }
}

/// The uploads into title texture objects' host copies that wait (`Host::
/// object_send`, ahead of the submission's lists: their copy takes each
/// texture from the layouts the lists submitted so far left it in and
/// back).
///
/// `LARP_OBJECT_DEDUP` (default on, `0` turns it off; ported from VODKA
/// v0.7.1): `Host::object_send` records these copies back to back in one
/// list, with no read of any texture between them, each a whole
/// `CopyTextureRegion` of its footprint to the subresource's origin. So a
/// copy that a later one in the same run of uploads into the same host
/// texture repeats (same subresource, same format and extent: the very same
/// destination bytes) is overwritten before anything can see it, and is
/// dropped ([`drop_overwritten_copies`]); an upload left with no copy goes
/// with its upload memory, which no list names then.
pub(crate) fn take_objects() -> Vec<ObjectUpload> {
    let mut uploads = OBJECT_UPLOADS.take();
    if uploads.is_empty() {
        return uploads;
    }
    video_staging_sent(uploads.iter().map(|u| &u.buffer));
    static ON: OnceLock<bool> = OnceLock::new();
    if uploads.len() > 1 && *ON.get_or_init(|| crate::optimization("LARP_OBJECT_DEDUP")) {
        drop_overwritten_copies(&mut uploads, |a, b| Arc::ptr_eq(&a.host, &b.host), |u| &mut u.copies);
    }
    uploads
}

/// One copy of [`ObjectUpload::copies`].
type ObjectCopy = (u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT);

/// Drops from `uploads` (in recording order) each copy that a later upload
/// of the same run of adjacent uploads into one texture (`same`) writes
/// again whole ([`retain_object_copies`]), and the uploads left with none.
/// Only adjacent uploads into the one texture are looked at: nothing else
/// (another texture that may share its memory) is recorded between them.
fn drop_overwritten_copies<T>(
    uploads: &mut Vec<T>,
    same: impl Fn(&T, &T) -> bool,
    copies: impl Fn(&mut T) -> &mut Vec<ObjectCopy>,
) {
    let before = uploads.len();
    let mut dropped = 0u64;
    for run in uploads.chunk_by_mut(|a, b| same(a, b)) {
        if run.len() < 2 {
            continue;
        }
        let mut seen = BTreeSet::new();
        for upload in run.iter_mut().rev() {
            let c = copies(upload);
            let had = c.len();
            retain_object_copies(c, &mut seen);
            dropped += (had - c.len()) as u64;
        }
    }
    if dropped != 0 {
        uploads.retain_mut(|u| !copies(u).is_empty());
        tracing::trace!(dropped, uploads_dropped = before - uploads.len(), "texture events: overwritten object copies dropped");
    }
}

/// Keeps the copies of `copies` whose destination (subresource, and the
/// footprint's format and extent, which a copy to the origin with no box
/// writes whole) no later copy writes: none in `seen` (a later upload's),
/// none later in `copies`. Adds those kept to `seen`.
fn retain_object_copies(copies: &mut Vec<ObjectCopy>, seen: &mut BTreeSet<(u32, i32, u32, u32, u32)>) {
    // Last first: the last write of a destination is the one kept.
    let keep: Vec<bool> = copies
        .iter()
        .rev()
        .map(|(sub, at)| {
            let f = at.Footprint;
            seen.insert((*sub, f.Format.0, f.Width, f.Height, f.Depth))
        })
        .collect();
    let mut keep = keep.into_iter().rev();
    copies.retain(|_| keep.next().unwrap_or(true));
}

/// An upload a drain records.
pub(crate) struct Upload {
    pub(crate) hosted: Arc<Hosted>,
    /// The upload memory and the offset of its bytes, with the shape that
    /// lays them out; none: no copy.
    from: Option<(ID3D12Resource, u64, Arc<Shape>)>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Upload {}

impl Upload {
    /// The upload memory it copies from, to hold until its submission
    /// finished.
    pub(crate) fn buffer(&self) -> Option<ID3D12Resource> {
        self.from.as_ref().map(|(buffer, _, _)| buffer.clone())
    }

    /// The upload buffer, and per subresource of the host texture the
    /// footprint of its bytes in it.
    pub(crate) fn copies(&self) -> Option<(&ID3D12Resource, impl Iterator<Item = (u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> + '_)> {
        let (buffer, offset, shape) = self.from.as_ref()?;
        let f = shape.footprints.get()?.as_ref()?;
        let copies = f
            .parts
            .iter()
            .zip(&f.subresources)
            .map(move |(p, &sub)| {
                let mut footprint = p.footprint;
                footprint.Offset += offset;
                (sub, footprint)
            });
        Some((buffer, copies))
    }
}

/// First occurrence in drain order. The small case needs no hash table.
/// No slot or address is remembered across a drain or a publication.
fn distinct_handles(first: &mut Vec<u64>, second: Option<&mut Vec<u64>>) {
    let total = first.len() + second.as_ref().map_or(0, |v| v.len());
    if total <= 1 {
        return;
    }
    if second.as_ref().is_none_or(|v| v.is_empty()) && first.is_sorted() {
        first.dedup();
        return;
    }
    if total <= 8 {
        let mut seen = [0; 8];
        let mut n = 0;
        let mut unique = |h: &u64| {
            if seen[..n].contains(h) {
                return false;
            }
            seen[n] = *h;
            n += 1;
            true
        };
        first.retain(&mut unique);
        if let Some(second) = second {
            second.retain(unique);
        }
        return;
    }
    let mut seen = crate::host::FastSet::with_capacity_and_hasher(total, Default::default());
    first.retain(|&h| seen.insert(h));
    if let Some(second) = second {
        second.retain(|&h| seen.insert(h));
    }
}

/// A drain's requests to remake the *current* record of each slot: a
/// mirror of a written slot, or a level refresh (`LARP_FILLED_LEVELS`, a
/// mip handle's exchange). Keep the first request of each slot; a forced
/// level refresh takes precedence over a mirror of the same slot, and
/// first-seen order is kept within each group (VODKA v0.7.7 7b81822).
fn distinct_drain_requests(mirrors: &mut Vec<u64>, remakes: &mut Vec<u64>) {
    if remakes.is_empty() {
        distinct_handles(mirrors, None);
    } else {
        distinct_handles(remakes, Some(mirrors));
    }
}

/// Slots a submission's drain makes again, in order (`Host::texture_send`
/// remakes each, `crate::descriptor::remake`). Iterating them opens one
/// batch for all of them on the iterating thread
/// (`crate::descriptor::drain_batch`, VODKA v0.7.7 7b81822): identical
/// texture views are made once in a private CPU-only heap and copied into
/// each slot, and the judgement knows the batch's level refresh. With
/// `LARP_W4_PLACED_SRV_CACHE=0` (the SRV reuse lever,
/// `crate::descriptor::remake_batch_on`) each slot is made alone.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Remakes {
    handles: Vec<u64>,
    force_level_refresh: bool,
}

impl Remakes {
    fn new(handles: Vec<u64>, force_level_refresh: bool) -> Self {
        Self { handles, force_level_refresh }
    }

    pub(crate) fn len(&self) -> usize {
        self.handles.len()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn as_slice(&self) -> &[u64] {
        &self.handles
    }
}

/// The slots of [`Remakes`], with the drain batch open until dropped.
pub(crate) struct RemakesIter {
    handles: std::vec::IntoIter<u64>,
    _batch: Option<crate::descriptor::DrainBatch>,
}

impl Iterator for RemakesIter {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        self.handles.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.handles.size_hint()
    }
}

impl IntoIterator for Remakes {
    type Item = u64;
    type IntoIter = RemakesIter;

    fn into_iter(self) -> RemakesIter {
        let batch = (!self.handles.is_empty())
            .then(|| crate::descriptor::drain_batch(self.force_level_refresh, self.handles.len()))
            .flatten();
        RemakesIter { handles: self.handles.into_iter(), _batch: batch }
    }
}

/// What a submission puts ahead of its lists ([`take`]).
pub(crate) struct Drained {
    /// Slots showing that texture, whose memory the title released: made
    /// null, if they still show it, once the lists sent by then have
    /// finished ([`linger`]).
    pub(crate) unbind: Vec<(u64, Arc<Hosted>)>,
    pub(crate) uploads: Vec<Upload>,
    pub(crate) mirrors: Remakes,
    /// Slots made again whatever their record (`LARP_FILLED_LEVELS`).
    pub(crate) remakes: Remakes,
}

/// What waits for the submission about to start (`Host::texture_send`):
/// the uploads in event order, those that waited without bytes read and
/// detiled now. None if nothing waits.
pub(crate) fn take() -> Option<Drained> {
    let _zone = larp_tracy::zone!("texture events: take for a submission");
    #[cfg(feature = "diagnostics")]
    {
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Relaxed) != frame {
            settle(frame);
            check(frame);
            mips::frame(frame);
        }
    }
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // Every upload that waits has its bytes before it leaves the queue,
    // where a release of its memory still finds it: the drain reads those
    // the texture thread has not reached, and waits for the one it is in.
    if filled_on() {
        filled_watch();
    }
    let due = DRAIN_AT.load(Acquire);
    if due == u64::MAX || (due != 0 && arena_tick(std::time::Instant::now()) < due) {
        return None;
    }
    let mut read = None;
    let (pending, mut mirrors, unbind, mut remakes) = loop {
        let mut idle = None;
        let taken = with_queue(|q| {
            if let Some(last) = q.last_cut && q.spares.len() >= SPARES {
                idle = trim_idle(&mut q.arena, q.spares.len(), last.elapsed());
                if idle.is_some() {
                    q.last_cut = None;
                }
            }
            let unread: Vec<_> = q.after_read(&read).iter()
                // Never block unrelated uploads behind an event mutex.
                // Recheck a busy event in read_late after unlocking QUEUE.
                .filter(|p| p.late.state.try_lock().map_or(true, |state| state.pending()))
                .map(|p| p.late.clone())
                .collect();
            if !unread.is_empty() {
                let last = q.uploads.len() - 1;
                return Err((unread, (last, q.uploads[last].late.clone())));
            }
            if q.uploads.is_empty() && q.mirrors.is_empty() && q.unbind.is_empty() && q.remakes.is_empty() {
                return Ok(None);
            }
            q.clear_bytes();
            Ok(Some((
                std::mem::take(&mut q.uploads),
                std::mem::take(&mut q.mirrors),
                std::mem::take(&mut q.unbind),
                std::mem::take(&mut q.remakes),
            )))
        });
        drop(idle); // COM release outside QUEUE, even on an empty submission.
        match taken {
            Ok(taken) => break taken?,
            Err((unread, through)) => {
                for late in &unread {
                    read_late(late, true);
                }
                // Drain reads finish in Read or Dropped. Release can only
                // turn Read into Dropped, never back into pending work.
                read = Some(through);
            }
        }
    };
    add(DRAINS, 1);
    // These are requests to remake the *current* record, not snapshots.
    // Both lists are processed as By::Drain after all uploads, with no
    // publication in between. A forced level refresh takes precedence over
    // a mirror of the same slot; keep first-seen order within each group.
    // Uploads, unbinds, mip exchanges and later due flips are independent
    // events.
    static BATCH_REMAKE: OnceLock<bool> = OnceLock::new();
    if crate::perf_flags::env_bool_default_on(&BATCH_REMAKE, "LARP_BATCH_REMAKE", "batched texture slot remakes") {
        distinct_drain_requests(&mut mirrors, &mut remakes);
    } else {
        distinct_handles(&mut mirrors, Some(&mut remakes));
    }
    let mut uploads = Vec::with_capacity(pending.len());
    #[cfg(feature = "diagnostics")]
    let now = crate::frame::current();
    for p in pending {
        let late = p.late;
        late.hosted.queued.fetch_sub(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        waited(now.saturating_sub(p.frame), late.hosted.ready());
        let from = match std::mem::replace(&mut *late.state(), Bytes::Dropped) {
            Bytes::Read(Some((buffer, offset)), _) => Some((buffer, offset, late.shape.clone())),
            _ => None,
        };
        if let Some((_, _, shape)) = &from
            && let Some(Some(f)) = shape.footprints.get()
        {
            add(COPIES, f.parts.len() as u64);
        }
        uploads.push(Upload { hosted: late.hosted.clone(), from });
    }
    #[cfg(feature = "diagnostics")]
    add(DRAIN_US, began.elapsed().as_micros() as u64);
    Some(Drained { unbind, uploads, mirrors: Remakes::new(mirrors, false), remakes: Remakes::new(remakes, true) })
}

/// The host state of the registry's textures after a drain.
pub(crate) fn shader_read() -> D3D12_RESOURCE_STATES {
    SHADER_READ
}

/// Diagnostics builds check: the bytes of every entry are hashed at its
/// upload and again, round robin, at the first drain of each frame.
const fn check_on() -> bool {
    cfg!(feature = "diagnostics")
}

/// The check's part of a frame: up to `CHECK_BYTES_A_FRAME` of entries'
/// bytes hashed again, each compared with its hash at its upload. A change
/// is followed ([`follow`]): a later event at the entry's address settles
/// it (a creation view written before its bytes, which the swap-in's view
/// supersedes); one with none is a class with no event.
#[cfg(feature = "diagnostics")]
fn check(frame: u64) {
    let _zone = larp_tracy::zone!("texture events: check");
    const CHECK_BYTES_A_FRAME: usize = 64 << 20;
    if !check_on() {
        return;
    }
    let batch: Vec<(u64, Arc<Shape>, blake3::Hash, u64)> = with_registry(|r| {
        let mut batch = Vec::new();
        let mut sum = 0;
        let cursor = r.cursor;
        let mut last = None;
        for (&a, e) in r.entries.range(cursor..).chain(r.entries.range(..cursor)) {
            if sum >= CHECK_BYTES_A_FRAME {
                break;
            }
            last = Some(a);
            if let Some(hash) = e.hash {
                sum += e.shape.size;
                batch.push((a, e.shape.clone(), hash, e.serial));
            }
        }
        r.cursor = last.map_or(0, |a| a + 1);
        batch
    });
    let began = std::time::Instant::now();
    for (address, shape, hash, serial) in batch {
        let (now, _) = with_runs(address, shape.size, &shape.runs, Reader::Check, |b| hash_runs(b, &shape.runs));
        add(CHECK_BYTES, shape.runs.iter().map(|r| r.1).sum());
        if now == hash {
            continue;
        }
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&address)
                && e.serial == serial
            {
                e.hash = Some(now);
                let seen = format!("changed {} frames after its event", frame.saturating_sub(e.frame));
                follow(CHANGED, (address, serial), None, frame, seen);
            }
        });
    }
    add(CHECK_US, began.elapsed().as_micros() as u64);
}

/// What an entry is doubted for: its bytes changed after its event (the
/// check), an event named memory it holds, a write of ours landed in it,
/// the levels it shows were not all there at its read.
#[cfg(feature = "diagnostics")]
const CHANGED: usize = 0;
#[cfg(feature = "diagnostics")]
const OVERLAP: usize = 1;
#[cfg(feature = "diagnostics")]
const OWN_WRITE: usize = 2;
#[cfg(feature = "diagnostics")]
const NOT_THERE: usize = 3;
#[cfg(feature = "diagnostics")]
const DOUBTS: usize = 4;

/// Frames a doubt is followed before it is said to stand: no later event
/// came at the entry's address (or, for an overlap, at either entry's).
#[cfg(feature = "diagnostics")]
const WAIT: u64 = 120;

/// A doubt about an entry (address, the number of its event), and for an
/// overlap the other entry; the frame it was found in and what was seen.
#[cfg(feature = "diagnostics")]
struct Doubt {
    kind: usize,
    entry: (u64, u64),
    other: Option<(u64, u64)>,
    found: u64,
    seen: String,
}

#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Doubts {
    open: Vec<Doubt>,
    /// The open ones and those found standing: a doubt is followed once.
    known: std::collections::HashSet<(usize, (u64, u64), Option<(u64, u64)>)>,
}

#[cfg(feature = "diagnostics")]
static DOUBTED: Mutex<Option<Doubts>> = Mutex::new(None);

/// Since the start, per kind of doubt: found, settled by a later event at
/// the address, settled by the entry leaving (a release), standing after
/// [`WAIT`] frames, not followed (over the bound); the most frames a
/// settled one took.
#[cfg(feature = "diagnostics")]
static FOLLOWED: [[AtomicU64; 7]; DOUBTS] = [const { [const { AtomicU64::new(0) }; 7] }; DOUBTS];
#[cfg(feature = "diagnostics")]
const FOUND: usize = 0;
#[cfg(feature = "diagnostics")]
const SUPERSEDED: usize = 1;
#[cfg(feature = "diagnostics")]
const LEFT: usize = 2;
#[cfg(feature = "diagnostics")]
const STANDING: usize = 3;
#[cfg(feature = "diagnostics")]
const UNFOLLOWED: usize = 4;
#[cfg(feature = "diagnostics")]
const LONGEST: usize = 5;
/// The frames the settled ones took, summed.
#[cfg(feature = "diagnostics")]
const TOOK: usize = 6;

/// Doubts followed at once, at most.
#[cfg(feature = "diagnostics")]
const OPEN_BOUND: usize = 1 << 16;

/// Follows a doubt about `entry` (and `other`) found in `frame`. Called
/// with the registry's lock held.
#[cfg(feature = "diagnostics")]
fn follow(kind: usize, entry: (u64, u64), other: Option<(u64, u64)>, found: u64, seen: String) {
    let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
    let d = d.get_or_insert_with(Doubts::default);
    if !d.known.insert((kind, entry, other)) {
        return;
    }
    FOLLOWED[kind][FOUND].fetch_add(1, Relaxed);
    if d.open.len() >= OPEN_BOUND {
        d.known.remove(&(kind, entry, other));
        FOLLOWED[kind][UNFOLLOWED].fetch_add(1, Relaxed);
        return;
    }
    d.open.push(Doubt { kind, entry, other, found, seen });
}

/// How an entry stands against a doubt about its event `serial`: still
/// that event's (`None`), or settled: by a later event at its address
/// (true), by leaving the registry (false).
#[cfg(feature = "diagnostics")]
fn settled(r: &Registry, (address, serial): (u64, u64)) -> Option<bool> {
    match r.entries.get(&address) {
        Some(e) if e.serial == serial => None,
        Some(_) => Some(true),
        None => Some(false),
    }
}

/// An entry as a log line says it.
#[cfg(feature = "diagnostics")]
fn described(r: &Registry, address: u64, frame: u64) -> String {
    const KINDS: [&str; 4] = ["new address", "same address other levels", "same address another texture", "same texture again"];
    match r.entries.get(&address) {
        Some(e) => format!(
            "{address:#x}+{:#x} (read {:#x}) first level {} of {}, by a {} event {} frames ago (the title's return \
             chain {}), description {:x?}",
            e.shape.len,
            e.shape.size,
            e.first,
            e.shape.layout.desc.mips,
            KINDS[e.kind],
            frame.saturating_sub(e.frame),
            crate::writers::chain_text(&e.chain),
            e.key,
        ),
        None => format!("{address:#x} (no entry)"),
    }
}

/// Settles the doubts a later event or a release answered, and says the
/// first that stood for [`WAIT`] frames.
#[cfg(feature = "diagnostics")]
fn settle(frame: u64) {
    let _zone = larp_tracy::zone!("texture events: settle");
    const SAID_BOUND: u64 = 32;
    static SAID: [AtomicU64; DOUBTS] = [const { AtomicU64::new(0) }; DOUBTS];
    let open = {
        let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
        match d.as_mut() {
            Some(d) if !d.open.is_empty() => std::mem::take(&mut d.open),
            _ => return,
        }
    };
    with_registry(|r| {
        let mut kept = Vec::with_capacity(open.len());
        let mut done = Vec::new();
        for doubt in open {
            let answer = match doubt.other {
                // An overlap stands while both entries are there and their
                // ranges meet, whatever events came at their addresses (the
                // same view written again leaves it as it was).
                Some(other) if doubt.kind == OVERLAP => {
                    let range = |a: u64| r.entries.get(&a).map(|e| (a, a + e.shape.len.max(1)));
                    match (range(doubt.entry.0), range(other.0)) {
                        (Some(a), Some(b)) => (a.1 <= b.0 || b.1 <= a.0).then_some(true),
                        _ => Some(false),
                    }
                }
                _ => settled(r, doubt.entry),
            };
            let took = frame.saturating_sub(doubt.found);
            let count = &FOLLOWED[doubt.kind];
            match answer {
                Some(superseded) => {
                    count[if superseded { SUPERSEDED } else { LEFT }].fetch_add(1, Relaxed);
                    count[LONGEST].fetch_max(took, Relaxed);
                    count[TOOK].fetch_add(took, Relaxed);
                    done.push((doubt.kind, doubt.entry, doubt.other));
                }
                None if took >= WAIT => {
                    count[STANDING].fetch_add(1, Relaxed);
                    if SAID[doubt.kind].fetch_add(1, Relaxed) < SAID_BOUND {
                        let what = [
                            "an entry's bytes changed after its event and no later event came at its address (a class \
                             with no event)",
                            "an event named memory an entry of another start holds and neither has had a later event \
                             or left (a release with no event, or shown ranges that overlap)",
                            "a write of ours landed in an entry's range and it has had no later event (a level shown \
                             before its bytes, or a release with no event)",
                            "the levels an entry shows were not all there at its read and it has had no later event \
                             or release (zeros shown where the bytes were missing)",
                        ][doubt.kind];
                        tracing::warn!(
                            entry = %described(r, doubt.entry.0, frame),
                            other = %doubt.other.map_or(String::new(), |(a, _)| described(r, a, frame)),
                            seen = %doubt.seen,
                            frames_since_found = took,
                            "texture events: {what}, {WAIT} frames on"
                        );
                    }
                }
                None => kept.push(doubt),
            }
        }
        let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
        let d = d.get_or_insert_with(Doubts::default);
        for key in done {
            d.known.remove(&key);
        }
        // (Found during the settling: after the ones kept.)
        kept.append(&mut d.open);
        d.open = kept;
    });
}

// Per-frame counts (diagnostics builds).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod at {
    /// Four, by [`super::NEW`] and the others.
    pub(super) const EVENTS: usize = 0;
    pub(super) const LEFT_HOST_WRITTEN: usize = 4;
    pub(super) const LEFT_CREATED: usize = 5;
    pub(super) const NO_LAYOUT: usize = 6;
    pub(super) const REFUSED: usize = 7;
    pub(super) const BYTES_AT_EVENT: usize = 8;
    pub(super) const BYTES_AT_DRAIN: usize = 9;
    pub(super) const DEFERRED: usize = 10;
    /// Reads of an entry (at its event or the drain) with bytes of its
    /// shown levels not there, and those bytes.
    pub(super) const MISSING_READS: usize = 11;
    pub(super) const NOT_DETILED: usize = 12;
    pub(super) const DRAINS: usize = 13;
    pub(super) const COPIES: usize = 14;
    pub(super) const NO_TEXTURE_OTHER: usize = 15;
    pub(super) const NO_TEXTURE_NONE: usize = 16;
    pub(super) const CLAMPED: usize = 17;
    pub(super) const OVERLAPS: usize = 18;
    pub(super) const OWN_WRITES: usize = 19;
    pub(super) const RELEASES: usize = 20;
    pub(super) const UNMAPS: usize = 21;
    pub(super) const REMOVED: usize = 22;
    pub(super) const OVERLAP_LEFT: usize = 23;
    pub(super) const DROPPED: usize = 24;
    pub(super) const NULLED: usize = 25;
    pub(super) const CHECK_BYTES: usize = 26;
    pub(super) const EVENT_US: usize = 27;
    pub(super) const DRAIN_US: usize = 28;
    pub(super) const CHECK_US: usize = 29;
    pub(super) const NO_MEMORY: usize = 30;
    /// Records of a mip handle with no texture yet (made null); releases of
    /// mip handles.
    pub(super) const CREATION_NULL: usize = 34;
    pub(super) const HANDLE_RELEASES: usize = 35;
    pub(super) const VIDEO_WRITEBACKS: usize = 39;
    pub(super) const VIDEO_SAME_SET: usize = 40;
    pub(super) const VIDEO_PLANES: usize = 41;
    /// Two each: textures placed views show, the title's own objects.
    pub(super) const VIDEO_TEXTURES: usize = 42;
    pub(super) const VIDEO_BYTES: usize = 44;
    pub(super) const VIDEO_LEFT: usize = 46;
    pub(super) const VIDEO_NO_TEXTURE: usize = 48;
    pub(super) const VIDEO_SKIP_NO_TEXTURES: usize = 49;
    pub(super) const VIDEO_SKIP_NOT_PLAYING: usize = 50;
    pub(super) const VIDEO_SKIP_SET: usize = 51;
    /// Uses of any fed host copy.
    pub(super) const SERVED: usize = 52;
    pub(super) const VIDEO_US: usize = 53;
    pub(super) const VIDEO_CHECKED: usize = 54;
    pub(super) const VIDEO_CHANGED: usize = 55;
    /// Four each, by `crate::resource::Creation`: texture objects the title
    /// fills created, host copies made with an upload.
    pub(super) const OBJECT_CREATED: usize = 56;
    pub(super) const OBJECT_MADE: usize = 60;
    /// Two each, as the video ones.
    pub(super) const MADE_TEXTURES: usize = 64;
    pub(super) const MADE_BYTES: usize = 66;
    pub(super) const MADE_LEFT: usize = 68;
    pub(super) const MADE_HOST_WROTE: usize = 70;
    pub(super) const UNMAPS_SEEN: usize = 71;
    pub(super) const UNMAP_READ: usize = 72;
    /// Two: of title-filled textures, of textures the host writes or wrote.
    pub(super) const UNMAP_NO_MODE: usize = 73;
    pub(super) const UNMAP_NOT_LAST: usize = 75;
    pub(super) const UNMAP_HOST: usize = 76;
    pub(super) const UNMAP_NOT_EVENTED: usize = 77;
    pub(super) const UNMAPS_WRITTEN: usize = 78;
    pub(super) const UNMAP_NO_HOST: usize = 79;
    /// Two each, as the video ones.
    pub(super) const UNMAP_TEXTURES: usize = 80;
    pub(super) const UNMAP_BYTES: usize = 82;
    pub(super) const UNMAP_LEFT: usize = 84;
    pub(super) const OBJECT_CHECKED: usize = 86;
    pub(super) const OBJECT_CHANGED: usize = 87;
    pub(super) const CHECK_MAPPED: usize = 88;
    pub(super) const CHECK_OVER: usize = 89;
    pub(super) const UNMAP_KEPT_OPEN: usize = 90;
    /// Events a fed host copy missed (no upload memory, not detiled).
    pub(super) const EVENT_LOST: usize = 91;
    /// Mip handles' textures (`super::handle_shows`): exchanged while no
    /// drain had sent them, so waiting behind the handle's entry; made the
    /// entry by the drain that sent them (`super::handles_sent`); passed
    /// over, never the entry (a later one made it first); makings judged on
    /// the entry's texture while one waited.
    pub(super) const HANDLE_WAITED: usize = 92;
    pub(super) const HANDLE_SENT: usize = 93;
    pub(super) const HANDLE_PASSED: usize = 94;
    pub(super) const HANDLE_MADE_WAITING: usize = 95;
    /// Makings of a volume's view judged the same texture at another
    /// residency (`super::same_texture`, `super::same_but_place`).
    pub(super) const VOLUME_SAME: usize = 96;
    /// Two each, as the video ones (of them only the title's objects): a
    /// lock's write of a texture the host writes or wrote, uploaded into its
    /// own host copy ([`super::lock_written`]).
    pub(super) const LOCK_TEXTURES: usize = 107;
    pub(super) const LOCK_BYTES: usize = 109;
    pub(super) const LOCK_LEFT: usize = 111;
    /// Of those Unmaps: with no host copy yet (its making fills it); of a
    /// depth or multisampled texture (left out); of a texture the host
    /// wrote by a copy or resolve; of a texture a GPU writer also wrote.
    pub(super) const LOCK_NO_HOST: usize = 113;
    pub(super) const LOCK_EXCLUDED: usize = 114;
    pub(super) const LOCK_OF_HOST_WROTE: usize = 115;
    pub(super) const LOCK_GPU_WROTE: usize = 116;
    /// Six each, by what the slot showed (`super::SHOWED_SAME` and the
    /// others): host slots made from a record of the registry (once each);
    /// writes (makings, and holds begun) that came while a list that may run
    /// before the new texture's copy was unfinished; of the same, those that
    /// came with the copy not sent and nothing running on the card.
    pub(super) const SLOT_MADE: usize = 117;
    pub(super) const EXPOSED: usize = 123;
    pub(super) const IDLE: usize = 129;
    /// Holds: renewed for a later texture; flips; their submissions and
    /// frames held, summed; six ways given up (`super::GAVE_UP_NOTHING`
    /// and the others); binds that found their slot held (the old texture
    /// shown, the record naming the new); microseconds of the drain's
    /// makings of due slots.
    pub(super) const HELD_NEWER: usize = 135;
    pub(super) const FLIPS: usize = 136;
    pub(super) const HELD_SUBMISSIONS: usize = 137;
    pub(super) const HELD_FRAMES: usize = 138;
    pub(super) const GIVEN_UP: usize = 139;
    pub(super) const HELD_BINDS: usize = 145;
    pub(super) const FLIP_US: usize = 146;
    /// Slots showing a texture whose memory the title released
    /// (`super::linger`): kept on it at the drain; made from a record with
    /// a texture while they showed it, at once and (the next) held on it;
    /// left on it by a record with no texture yet.
    pub(super) const LINGER_BEGUN: usize = 155;
    pub(super) const LINGER_MADE: usize = 156;
    pub(super) const LINGER_KEPT: usize = 158;
    /// Four, by `super::Reader`: pieces of title memory [`super::with_runs`]
    /// found not all there.
    pub(super) const UNREADABLE: usize = 147;
    pub(super) const MISSING_BYTES: usize = 151;
    /// Reads of an upload's bytes thrown away: their memory was released
    /// while they were read.
    pub(super) const READ_RELEASED: usize = 152;
    /// Microseconds the texture thread, and the drains, read and detiled.
    pub(super) const LATE_US: usize = 153;
    pub(super) const DRAIN_READ_US: usize = 154;
    /// Slots the title freed (`super::slot_freed`) while they showed a
    /// texture of the registry or a released one; of slots freed, those
    /// held then.
    pub(super) const FREED_SHOWING: usize = 159;
    pub(super) const FREED_HELD: usize = 160;
    /// Freed slots held on what they showed (`super::freed_held`): holds
    /// begun; freed again while held (must be 0); ended with the slot made
    /// from its record (null) as `crate::slotfree` gave it back, and their
    /// submissions and frames from the free, summed; ended by a view
    /// written there while the pool did not have the slot (must be 0);
    /// binds that found their slot so held.
    pub(super) const FREED_BEGUN: usize = 161;
    pub(super) const FREED_RENEWED: usize = 162;
    pub(super) const FREED_ENDED: usize = 163;
    pub(super) const FREED_SUBMISSIONS: usize = 164;
    pub(super) const FREED_FRAMES: usize = 165;
    pub(super) const FREED_WRITTEN: usize = 166;
    pub(super) const FREED_BINDS: usize = 168;
    /// Of the slots made null at the end of a linger, those whose record
    /// names a mip handle the registry has a texture for (`super::nulled_naming`).
    pub(super) const NULLED_NAMING: usize = 169;
    pub(super) const COUNTS: usize = 170;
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

/// A slot showing a released texture was made null (`Host::texture_send`).
pub(crate) fn nulled() {
    add(NULLED, 1);
}

/// Diagnostics: a slot showing a released texture is made null at the end
/// of its linger, its record naming `view` (`crate::descriptor::host`
/// `HostHeap::unmake_shown`); counted if that is a view of a mip handle the
/// registry has a texture of its description for. Must be none: a making
/// notes the slot under the handle's texture as it judges it ([`hold`]), so
/// the slot lingers only after the handle's release, and a released
/// handle's index comes back under another generation (`crate::mips`).
#[cfg(feature = "diagnostics")]
pub(crate) fn nulled_naming(view: Option<&View>) {
    if let Some(view) = view
        && let View::Placed(false, _, desc) = view
        && crate::mips::is_handle(address(desc))
        && peek_ready(view).is_some()
    {
        add(NULLED_NAMING, 1);
    }
}

/// The frame lines.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    mips::report(frames);
    waits_report(frames);
    crate::texlevels::report(frames);
    let c: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let mb = |i: usize| c[i] as f64 / 1e6 / frames;
    let (entries, slots) = with_registry(|r| (r.entries.len(), r.by_handle.len()));
    let (waiting, mb_waiting) = with_queue(|q| (q.uploads.len(), q.bytes as f64 / 1e6));
    tracing::debug!(
        "  texture events per frame, placed views: new address {:.1}, same address other \
         levels {:.1}, same address another texture {:.1}, same texture again {:.1}; read and detiled {:.2} MB by the \
         texture thread in {:.2} ms, {:.2} MB by a drain in {:.2} ms ({:.1} uploads a drain reached first or over \
         the upload bound), {:.2} reads thrown away (their memory released meanwhile); {:.2} ms in events; left to \
         the texture object at their address: {:.1} of a texture the host writes, {:.1} of a resource object's memory; no \
         console layout {:.2}, host texture refused {:.2}, not detiled {:.2}; reads of pieces not all there: an entry's \
         by the texture thread {:.2}, by a drain {:.2}, a texture object's host copy's {:.2}, the check's {:.2}; entries read \
         with bytes of their shown levels not there {:.2}, {:.3} MB of them (zeros shown until a later event: \
         followed, the line \"texture events followed\"); views of no \
         memory (address 0: a mip slot's texture before its first levels), no entry, their slots null {:.2}",
        per(EVENTS + NEW),
        per(EVENTS + LEVELS),
        per(EVENTS + OTHER),
        per(EVENTS + AGAIN),
        mb(BYTES_AT_EVENT),
        c[LATE_US] as f64 / 1e3 / frames,
        mb(BYTES_AT_DRAIN),
        c[DRAIN_READ_US] as f64 / 1e3 / frames,
        per(DEFERRED),
        per(READ_RELEASED),
        c[EVENT_US] as f64 / 1e3 / frames,
        per(LEFT_HOST_WRITTEN),
        per(LEFT_CREATED),
        per(NO_LAYOUT),
        per(REFUSED),
        per(NOT_DETILED),
        per(UNREADABLE),
        per(UNREADABLE + 1),
        per(UNREADABLE + 2),
        per(UNREADABLE + 3),
        per(MISSING_READS),
        mb(MISSING_BYTES),
        per(NO_MEMORY),
    );
    tracing::debug!(
        "  texture events per frame: drains {:.2} ({:.1} subresource copies, {:.2} ms); records made with no host \
         texture: another description {:.1}, no entry {:.1} (expected 0 in a settled frame), a mip handle with no \
         texture yet (its creation view) {:.1} (null by design, not counted with them); views of another first level, clamped to the levels held \
         {:.1}; events naming memory an entry of another start holds {:.2}, writes of ours into an entry's range \
         {:.2} (each followed: the line \"texture events followed\")",
        per(DRAINS),
        per(COPIES),
        c[DRAIN_US] as f64 / 1e3 / frames,
        per(NO_TEXTURE_OTHER),
        per(NO_TEXTURE_NONE),
        per(CREATION_NULL),
        per(CLAMPED),
        per(OVERLAPS),
        per(OWN_WRITES),
    );
    let by = |at: usize, n: usize| (0..n).map(|i| format!("{:.1}", per(at + i))).collect::<Vec<_>>().join("/");
    let flips = c[FLIPS].max(1) as f64;
    let most = HELD_MOST.each_ref().map(|n| n.swap(0, Relaxed));
    tracing::debug!(
        "  texture events per frame, host slots made from a record of the registry (by what the slot showed: the \
         same texture/nothing/a texture, the record copied into the slot/another texture/the same texture in place, \
         at other levels or the same (dropped and loaded again)/at another address, at other levels or the same (a \
         fresh range's swap-in)): {}; of them and of the holds begun, written while a list that may run \
         before the new texture's copy was unfinished (the copy not sent, or sent behind a submission not finished: \
         a list could read the texture unfilled; the exposure without holds; the last two are held): {}; written \
         with the copy not sent and nothing running on the card (no list could read it early; the last two held all \
         the same): {}; holds begun again for a later texture {:.2}; \
         flips {:.1}, held for {:.1} submissions (the most {}) and {:.2} frames (the most {}) on average; binds that \
         found their slot held (the old texture shown, the record naming the new) {:.1}; given up: the slot made \
         null (its old texture released; made from its record then) {:.2}, its record copied or of another texture \
         now {:.2}, of a view not the registry's {:.2}, the texture left the registry {:.2}, its record written back \
         to the view shown {:.2}, nothing made at the drain {:.2} (expected 0); held now {}; {:.3} ms of the drain's \
         makings of due slots",
        by(SLOT_MADE, SHOWED),
        by(EXPOSED, SHOWED),
        by(IDLE, SHOWED),
        per(HELD_NEWER),
        per(FLIPS),
        c[HELD_SUBMISSIONS] as f64 / flips,
        most[0],
        c[HELD_FRAMES] as f64 / flips,
        most[1],
        per(HELD_BINDS),
        per(GIVEN_UP + GAVE_UP_NOTHING),
        per(GIVEN_UP + GAVE_UP_OTHER),
        per(GIVEN_UP + GAVE_UP_OTHER_VIEW),
        per(GIVEN_UP + GAVE_UP_NO_TEXTURE),
        per(GIVEN_UP + GAVE_UP_REVERTED),
        per(GIVEN_UP + GAVE_UP_NOT_MADE),
        with_registry(|r| r.held.len()),
        c[FLIP_US] as f64 / 1e3 / frames,
    );
    let handles_waiting = with_registry(|r| r.waiting.values().map(Vec::len).sum::<usize>());
    tracing::debug!(
        "  texture events per frame, mip handles' textures exchanged before any drain sent them (waiting behind the \
         handle's entry, which makings show until the drain that sends them) {:.2}: made the entry by that drain \
         {:.2}, passed over for a later one {:.2}; makings judged on the entry while one waited {:.2}; waiting now \
         {handles_waiting}; makings of a volume's view judged the same texture at another residency {:.2}",
        per(HANDLE_WAITED),
        per(HANDLE_SENT),
        per(HANDLE_PASSED),
        per(HANDLE_MADE_WAITING),
        per(VOLUME_SAME),
    );
    tracing::debug!(
        "  texture events per frame, slots showing a texture whose memory the title released (the console's slot \
         names it until the title writes the slot): kept on it at the drain {:.2}; made from a record with a texture \
         while they showed it: at once (another texture) {:.2}, held on it until the new copy runs first (the same \
         texture) {:.2}; left on it by a record with no texture yet {:.2}; made null once the lists sent by then \
         had finished and two frames gone by {:.2}, of them with a record naming a mip handle the registry has a \
         texture for {:.2} (expected 0); showing one now {}",
        per(LINGER_BEGUN),
        per(LINGER_MADE),
        per(LINGER_MADE + 1),
        per(LINGER_KEPT),
        per(NULLED),
        per(NULLED_NAMING),
        LINGERING.load(Relaxed),
    );
    let ended = c[FREED_ENDED].max(1) as f64;
    let freed_most = FREED_MOST.each_ref().map(|n| n.swap(0, Relaxed));
    let freed_held_now = with_registry(|r| r.freed.len());
    tracing::debug!(
        "  texture events per frame, view slots the title freed while they showed a texture of the registry or a \
         released one (shown nothing of it from there on: the next record there is another view's) {:.2}; slots \
         freed while held on their old texture for a record (among the holds given up for a view not the \
         registry's) {:.2}; freed slots kept on what they showed until the title's pool has them back: begun \
         {:.2}, freed again while held {:.2} (expected 0), ended made null as the slot went back to the pool {:.2}, \
         held for {:.1} submissions (the most {}) and {:.2} frames (the most {}) on average; ended by a view \
         written there while held {:.2} (expected 0); binds that found their slot so held (the old texture shown) \
         {:.2}; held now {freed_held_now}",
        per(FREED_SHOWING),
        per(FREED_HELD),
        per(FREED_BEGUN),
        per(FREED_RENEWED),
        per(FREED_ENDED),
        c[FREED_SUBMISSIONS] as f64 / ended,
        freed_most[0],
        c[FREED_FRAMES] as f64 / ended,
        freed_most[1],
        per(FREED_WRITTEN),
        per(FREED_BINDS),
    );
    let three = |a: &[AtomicU64; 3]| format!("{}/{}/{}", a[0].load(Relaxed), a[1].load(Relaxed), a[2].load(Relaxed));
    let kinds = |a: &[AtomicU64; 4]| a.iter().map(|n| n.load(Relaxed).to_string()).collect::<Vec<_>>().join("/");
    let by_size = ALIVE_BY
        .iter()
        .map(|by| format!("{} ({:.0} MB)", by[0].load(Relaxed), by[1].load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::debug!(
        "  texture events per frame, releases: chunk releases {:.1}, pager unmaps {:.1}, mip handles released {:.1}; \
         entries removed by all {:.2}, entries meeting a released range from before it left {:.2}, queued uploads \
         dropped {:.2}, slots made null {:.2}; now {entries} entries (mip handles' among them), {slots} slots \
         showing entries, {} host textures alive ({:.1} MB; by what each takes of its heap, up to 16/32/64/128/256 \
         KiB/1/4 MiB/more: {by_size}), {waiting} uploads waiting ({mb_waiting:.1} MB); since \
         the start host textures made by new address/other levels/another texture/a mip handle {}, retired {}; made \
         by who needed them \
         first, the texture thread/a drain/a bind or copy making a slot {}, the host had no memory for {}, made with \
         another description than their footprints' {} (expected 0)",
        per(RELEASES),
        per(UNMAPS),
        per(HANDLE_RELEASES),
        per(REMOVED),
        per(OVERLAP_LEFT),
        per(DROPPED),
        per(NULLED),
        ALIVE[0].load(Relaxed),
        ALIVE[1].load(Relaxed) as f64 / 1e6,
        kinds(&MADE),
        kinds(&RETIRED),
        three(&MADE_BY),
        NOT_MADE.load(Relaxed),
        MADE_UNLIKE.load(Relaxed),
    );
    tracing::debug!(
        "  texture events per frame, video planes (tex_bink_writeback_frame_planes): write-backs {:.2}, of them of the \
         same set as the player's last {:.2}; planes uploaded {:.2}, into the textures placed views show {:.2} \
         ({:.2} MB) and into the title's own objects {:.2} ({:.2} MB), {:.2} ms in the write-backs; planes with no \
         texture at their address {:.2} (expected 0); textures at a plane not uploaded (no host copy yet, \
         no console layout, or written by the host): placed views' {:.2}, the title's objects' {:.2}; write-backs \
         that did nothing: no plane textures of its own (player+408) {:.2}, not playing (player+452) {:.2}, set \
         index past the sets {:.2}",
        per(VIDEO_WRITEBACKS),
        per(VIDEO_SAME_SET),
        per(VIDEO_PLANES),
        per(VIDEO_TEXTURES),
        mb(VIDEO_BYTES),
        per(VIDEO_TEXTURES + 1),
        mb(VIDEO_BYTES + 1),
        c[VIDEO_US] as f64 / 1e3 / frames,
        per(VIDEO_NO_TEXTURE),
        per(VIDEO_LEFT),
        per(VIDEO_LEFT + 1),
        per(VIDEO_SKIP_NO_TEXTURES),
        per(VIDEO_SKIP_NOT_PLAYING),
        per(VIDEO_SKIP_SET),
    );
    let four = |i: usize| format!("{:.2}/{:.2}/{:.2}/{:.2}", per(i), per(i + 1), per(i + 2), per(i + 3));
    tracing::debug!(
        "  texture events per frame, texture objects the title fills (created at an address/committed/in a \
         heap/for placed views at an object's memory): created {}; host copies made, filled from memory {} \
         ({:.2} into the title's objects, {:.2} MB; {:.2} for placed views, {:.2} MB; not filled: \
         the title's {:.2}, placed views' {:.2}; written by the host {:.2}); unmaps of textures {:.2}: of read \
         locks {:.2}, with no lock mode (not through tex_unlock) of title-filled textures {:.2} (taken as writes) \
         and of textures the host writes or wrote {:.2} (expected 0), not the last open map {:.2}; the last after \
         a lock that may write {:.2} (of them with older maps kept open {:.2}): of a texture the host writes or \
         wrote {:.2} (uploaded into its own host copy at the lock {:.2}, {:.2} MB; no host copy yet, its making \
         fills it {:.2}; not uploaded: no console layout or upload memory {:.2}, depth or multisampled {:.2}, no \
         lock mode stated: the count above; of them of a texture the host wrote by a copy {:.2}, of a texture a \
         list recorded in a write state since its last such upload {:.2}: a GPU writer's bytes the lock did not \
         write again are replaced), of one not \
         following events {:.2}, uploaded {:.2} into the title's objects ({:.2} MB) and {:.2} into the \
         textures placed views show ({:.2} MB), with no host copy (its making fills it) {:.2}; textures at its \
         memory not uploaded (no host copy yet: its making fills it; no console layout, written by the host, or \
         a texture for placed views that does not follow the object's events): the title's {:.2}, placed views' \
         {:.2}; uses of a texture served by its \
         events, video planes included {:.1}; events a fed texture missed \
         (no upload memory, not detiled) {:.2} (expected 0)",
        four(OBJECT_CREATED),
        four(OBJECT_MADE),
        per(MADE_TEXTURES + 1),
        mb(MADE_BYTES + 1),
        per(MADE_TEXTURES),
        mb(MADE_BYTES),
        per(MADE_LEFT + 1),
        per(MADE_LEFT),
        per(MADE_HOST_WROTE),
        per(UNMAPS_SEEN),
        per(UNMAP_READ),
        per(UNMAP_NO_MODE),
        per(UNMAP_NO_MODE + 1),
        per(UNMAP_NOT_LAST),
        per(UNMAPS_WRITTEN) + per(UNMAP_HOST) + per(UNMAP_NOT_EVENTED),
        per(UNMAP_KEPT_OPEN),
        per(UNMAP_HOST),
        per(LOCK_TEXTURES + 1),
        mb(LOCK_BYTES + 1),
        per(LOCK_NO_HOST),
        per(LOCK_LEFT + 1),
        per(LOCK_EXCLUDED),
        per(LOCK_OF_HOST_WROTE),
        per(LOCK_GPU_WROTE),
        per(UNMAP_NOT_EVENTED),
        per(UNMAP_TEXTURES + 1),
        mb(UNMAP_BYTES + 1),
        per(UNMAP_TEXTURES),
        mb(UNMAP_BYTES),
        per(UNMAP_NO_HOST),
        per(UNMAP_LEFT + 1),
        per(UNMAP_LEFT),
        per(SERVED),
        per(EVENT_LOST),
    );
    if check_on() {
        tracing::debug!(
            "  texture events checked per frame: {:.1} MB hashed again in {:.2} ms on the \
             submitting thread and at uses of fed textures (the check's own cost); video planes checked at a use \
             {:.2}, changed after their event {:.2} (expected 0; {} since the start, the first 16 named); other \
             texture objects checked at a use {:.2}, changed after their event {:.2} (expected 0: a writer with no \
             event; {} since the start, the first 16 named), not looked at with a map open {:.2}, over the bytes a \
             frame {:.2}",
            mb(CHECK_BYTES),
            c[CHECK_US] as f64 / 1e3 / frames,
            per(VIDEO_CHECKED),
            per(VIDEO_CHANGED),
            CHANGED_ALL[0].load(Relaxed),
            per(OBJECT_CHECKED),
            per(OBJECT_CHANGED),
            CHANGED_ALL[1].load(Relaxed),
            per(CHECK_MAPPED),
            per(CHECK_OVER),
        );
    }
    let f = |k: usize| {
        let n = |i: usize| FOLLOWED[k][i].load(Relaxed);
        let settled = n(SUPERSEDED) + n(LEFT);
        format!(
            "found {}, settled by a later event at the address {} or by a release {} (the longest after {} frames, \
             {:.1} on average), standing {} (expected 0), not followed {}",
            n(FOUND),
            n(SUPERSEDED),
            n(LEFT),
            n(LONGEST),
            if settled > 0 { n(TOOK) as f64 / settled as f64 } else { 0.0 },
            n(STANDING),
            n(UNFOLLOWED)
        )
    };
    let open = DOUBTED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |d| d.open.len());
    tracing::debug!(
        "  texture events followed since the start (an entry doubted is settled by a later event at its address or \
         by its release, or stands after {WAIT} frames; the first 32 standing of each kind are logged): bytes changed \
         after the event (the check) {}; events naming memory another entry holds (settled when the two ranges no \
         longer meet, or one entry left) {}; writes of ours into an entry \
         {}; shown levels not there at the entry's read (zeros shown until it is settled) {}; {open} followed now",
        f(CHANGED),
        f(OVERLAP),
        f(OWN_WRITE),
        f(NOT_THERE),
    );
}

/// Diagnostics: mip streaming followed per mip slot, and the title's
/// stream-memory state, from the detours in `apps/larp` `hooks.rs`
/// (`mip_counts`). A mip slot is named by the title's index (the u16 at
/// texinfo+6, an index into `g_tex_mip_slots`). Read in the title's code.
/// A level here is a
/// level count, as the title keeps them (more is finer; 0 none).
#[cfg(feature = "diagnostics")]
pub mod mips {
    use std::collections::{BTreeMap, HashMap, VecDeque};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// A load then a drop of a slot, or the reverse, this many frames apart
    /// or fewer, is a reversal.
    const REVERSAL: u64 = 120;
    /// Events of a slot kept for its history.
    const HISTORY: usize = 12;

    /// The title's addresses (absolute) the counts read.
    #[derive(Clone, Copy, Debug)]
    pub struct Globals {
        /// `g_tex_mip_slots`: a pointer to the 16-byte slots.
        pub slots: usize,
        /// `g_tex_mip_class_table`: 56-byte classes.
        pub classes: usize,
        /// The three job limits (u32, 4 apart).
        pub limits: usize,
        /// `g_mem_stream_starved` (u8), `g_mem_stream_pressure` (u8),
        /// `g_mem_stream_pressure_reserve` (u64 bytes),
        /// `g_mem_stream_pool_used` (u64 bytes), `g_mem_stream_pool_budget`
        /// (u64 bytes), `g_frame_step_ms_q` (u32).
        pub starved: usize,
        pub pressure: usize,
        pub reserve: usize,
        pub used: usize,
        pub budget: usize,
        pub step: usize,
        /// The streaming tick's viewport (f32 field of view, f32 aspect,
        /// u32 width); four f32 (the projected scale at 3840x2160, the
        /// current viewport's, exp2(-mip bias) and its square); the
        /// samplers' global mip bias (f32).
        pub view: usize,
        pub scales: usize,
        pub mip_bias: usize,
        /// The streaming motion state (`tex_stream_motion_state_update_q`):
        /// +0x10 the speed (f32), +0x1D the byte that lets a rising band
        /// be lowered at speed, +0x30 the speed it is lowered from (f32).
        pub motion: usize,
    }

    static AT: std::sync::OnceLock<Globals> = std::sync::OnceLock::new();

    /// The detours are placed; `at` the title's addresses.
    pub fn hooked(at: Globals) {
        let _ = AT.set(at);
    }

    /// # Safety
    /// `at` is a title address of a live `T`.
    unsafe fn read<T: Copy>(at: usize) -> T {
        // SAFETY: as the caller says.
        unsafe { std::ptr::read_volatile(at as *const T) }
    }

    /// A slot's (texture, requested +12, last queued +13, resident +14).
    fn slot(at: &Globals, index: u16) -> Option<(usize, u8, u8, u8)> {
        // SAFETY: the title's slot array pointer and, when set, its slots
        // (the index is the title's own).
        unsafe {
            let base = read::<usize>(at.slots);
            if base == 0 {
                return None;
            }
            let s = base + 16 * usize::from(index);
            Some((read::<usize>(s), read::<u8>(s + 12), read::<u8>(s + 13), read::<u8>(s + 14)))
        }
    }

    #[derive(Default)]
    struct Slot {
        /// (frame, event): `+n` / `-n` a swap-in to n levels (a load, a
        /// drop), `=n` one with no change, `?n` asked for n.
        history: VecDeque<(u64, char, u8)>,
        /// The last swap-in's level, its direction (1 load, -1 drop) and
        /// frame.
        level: Option<u8>,
        direction: i8,
        changed: u64,
        /// Since the last line: swap-ins, reversals; since the start:
        /// reversals.
        swaps: u32,
        reversals: u32,
        reversals_all: u64,
        /// The texture's width, height, format (the title's code) and
        /// levels, from its `rage_tex_desc` at the last swap-in.
        shape: (u16, u16, u8, u8),
    }

    impl Slot {
        fn note(&mut self, frame: u64, what: char, level: u8) {
            if self.history.len() == HISTORY {
                self.history.pop_front();
            }
            self.history.push_back((frame, what, level));
        }
    }

    #[derive(Default)]
    struct Stats {
        slots: HashMap<u16, Slot>,
        jobs: JobWindow,
    }

    fn stats() -> std::sync::MutexGuard<'static, Stats> {
        static STATS: std::sync::LazyLock<Mutex<Stats>> = std::sync::LazyLock::new(Default::default);
        STATS.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn with_slot<R>(index: u16, f: impl FnOnce(&mut Slot) -> R) -> R {
        f(stats().slots.entry(index).or_default())
    }

    /// Counts since the last line.
    #[derive(Clone, Copy)]
    #[repr(usize)]
    enum N {
        /// `tex_mip_job_add_entry_q`: asked; added, refused for the job's
        /// pages, refused for its ring; asks for more levels than the
        /// slot's last queued, for fewer.
        Asked,
        Added,
        AskPages,
        AskRing,
        AskMore,
        AskFewer,
        /// Add-entry outcomes where the target exceeded both pre-call counts.
        AddedFiner,
        AskPagesFiner,
        AskRingFiner,
        /// `tex_mip_request_eligible_q`: calls; refusals unforced by the
        /// fresh-load limit, the entry limit, the page limit, one job per
        /// texture; refusals with force (one job per texture).
        Eligible,
        RefusedFresh,
        RefusedEntries,
        RefusedPages,
        RefusedOneJob,
        RefusedForced,
        /// Subset of the three job-limit refusals asking for more than
        /// both queued and resident, split by the layer's pressure level.
        FinerLimitLevelZero,
        FinerLimitLevelRaised,
        /// Swap-ins: loads, drops, no change.
        Loads,
        Drops,
        Same,
        /// Reversals of a slot.
        Reversals,
        /// `tex_stream_budget_lower_caps`: calls with a shortfall, the
        /// shortfall's bytes, the bytes the lowered caps save.
        LowerCalls,
        LowerShortfall,
        LowerSaved,
        /// `tex_stream_handle_release` of a live handle inside
        /// `tex_stream_records_expire_q` (a record timed out); elsewhere;
        /// `tex_stream_record_init_q` calls (records made).
        Expired,
        ReleasedElsewhere,
        RecordsMade,
        /// `tex_stream_owner_set_band` changes: to a finer band, to a
        /// coarser one (band 4, none, the coarsest).
        BandFiner,
        BandCoarser,
        /// Frames sampled; of them with the starved byte set, with
        /// pressure.
        Frames,
        StarvedFrames,
        PressureFrames,
        Count,
    }

    static C: [AtomicU64; N::Count as usize] = [const { AtomicU64::new(0) }; N::Count as usize];
    /// The frame step's least and most over the frames sampled.
    static STEP: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];
    /// Frames sampled in which the title's speed was at or over the one
    /// it lowers rising bands from, with the byte that lets it set; and
    /// the greatest speed sampled, in thousandths.
    static AT_SPEED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    fn add(n: N, v: u64) {
        C[n as usize].fetch_add(v, Relaxed);
    }

    /// One title frame. The first drain can fall before or after the job
    /// decisions. A frame without a drain has no stream-memory sample.
    #[derive(Default)]
    struct JobFrame {
        fresh: bool,
        entries: bool,
        pages: bool,
        ask_pages: bool,
        ring: bool,
        finer_refused: bool,
        accepted_change: bool,
        sampled: bool,
        starved: bool,
        pressure: bool,
    }

    #[derive(Default, Debug, PartialEq)]
    struct JobFrames {
        observed: u64,
        sampled: u64,
        starved: u64,
        pressure: u64,
        fresh: u64,
        entries: u64,
        pages: u64,
        ask_pages: u64,
        ring: u64,
        affected: u64,
        finer_refused: u64,
        accepted_change: u64,
        affected_with_change: u64,
        affected_sampled: u64,
        affected_starved: u64,
        affected_pressure: u64,
        longest_run: u64,
    }

    /// Decisions and drains can acquire the lock out of frame order. Keep
    /// their flags by sampled frame until the report closes that frame.
    #[derive(Default)]
    struct JobWindow {
        pending: BTreeMap<u64, JobFrame>,
        first_unreported: u64,
    }

    impl JobWindow {
        fn at(&mut self, frame: u64) -> Option<&mut JobFrame> {
            if frame < self.first_unreported {
                return None;
            }
            Some(self.pending.entry(frame).or_default())
        }

        fn ask(
            &mut self,
            frame: u64,
            target: u8,
            before: Option<(u8, u8)>,
            outcome: u32,
        ) -> Option<(N, Option<N>)> {
            // A late attempt still counts, but cannot reopen a reported frame.
            self.at(frame).unwrap_or(&mut JobFrame::default()).ask(target, before, outcome)
        }

        fn sample(&mut self, drain: u64, sampled_at: u64, starved: bool, pressure: bool) {
            // A drain delayed before reading the globals no longer knows
            // its frame's values. Waiting for the lock after reading is fine.
            if drain != sampled_at {
                return;
            }
            if let Some(f) = self.at(drain) {
                f.sampled = true;
                f.starved = starved;
                f.pressure = pressure;
            }
        }

        fn report(&mut self, now: u64) -> JobFrames {
            self.first_unreported = self.first_unreported.max(now);
            let open = self.pending.split_off(&now);
            let completed = std::mem::replace(&mut self.pending, open);
            let mut counts = JobFrames::default();
            let mut run = 0;
            let mut previous = None;
            for (id, f) in completed {
                if previous != id.checked_sub(1) {
                    run = 0;
                }
                run = if counts.include(f) { run + 1 } else { 0 };
                counts.longest_run = counts.longest_run.max(run);
                previous = Some(id);
            }
            counts
        }
    }

    impl JobFrames {
        /// Count a completed frame and return whether it extends an affected run.
        fn include(&mut self, f: JobFrame) -> bool {
            let affected = f.fresh || f.entries || f.pages || f.ask_pages || f.ring;
            let c = self;
            c.observed += 1;
            c.sampled += u64::from(f.sampled);
            c.starved += u64::from(f.starved);
            c.pressure += u64::from(f.pressure);
            c.fresh += u64::from(f.fresh);
            c.entries += u64::from(f.entries);
            c.pages += u64::from(f.pages);
            c.ask_pages += u64::from(f.ask_pages);
            c.ring += u64::from(f.ring);
            c.affected += u64::from(affected);
            c.finer_refused += u64::from(f.finer_refused);
            c.accepted_change += u64::from(f.accepted_change);
            c.affected_with_change += u64::from(affected && f.accepted_change);
            c.affected_sampled += u64::from(affected && f.sampled);
            c.affected_starved += u64::from(affected && f.starved);
            c.affected_pressure += u64::from(affected && f.pressure);
            affected
        }
    }

    fn finer_than_both(target: u8, before: Option<(u8, u8)>) -> bool {
        before.is_some_and(|(queued, resident)| target > queued && target > resident)
    }

    impl JobFrame {
        fn refused(&mut self, why: N, finer: bool) {
            match why {
                N::RefusedEntries => self.entries = true,
                N::RefusedPages => self.pages = true,
                N::RefusedFresh => self.fresh = true,
                _ => return,
            }
            self.finer_refused |= finer;
        }

        /// A successful add is a queued change only when the old count is
        /// known and different. It says nothing about a later swap-in.
        fn ask(&mut self, target: u8, before: Option<(u8, u8)>, outcome: u32) -> Option<(N, Option<N>)> {
            let finer = finer_than_both(target, before);
            let (result, subset) = match outcome {
                0 => {
                    self.accepted_change |= before.is_some_and(|(queued, _)| target != queued);
                    (N::Added, N::AddedFiner)
                }
                1 => {
                    self.ask_pages = true;
                    self.finer_refused |= finer;
                    (N::AskPages, N::AskPagesFiner)
                }
                2 => {
                    self.ring = true;
                    self.finer_refused |= finer;
                    (N::AskRing, N::AskRingFiner)
                }
                _ => return None,
            };
            Some((result, finer.then_some(subset)))
        }
    }

    /// `tex_mip_job_add_entry_q(job, texinfo, target, prio)` returned
    /// `outcome`; `before` holds the queued and resident counts before the call.
    pub fn asked(texinfo: usize, target: u8, before: Option<(u8, u8)>, outcome: u32) {
        let frame = crate::frame::current();
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        let mut stats = stats();
        stats.slots.entry(index).or_default().note(frame, '?', target);
        add(N::Asked, 1);
        if let Some((result, finer)) = stats.jobs.ask(frame, target, before, outcome) {
            add(result, 1);
            if let Some(subset) = finer {
                add(subset, 1);
            }
        }
        let Some((queued, _)) = before else { return };
        if target > queued {
            add(N::AskMore, 1);
        } else if target < queued {
            add(N::AskFewer, 1);
        }
    }

    /// The slot's +13 and +14 bytes (last queued and resident) before
    /// `tex_mip_job_add_entry_q`. An unavailable slot has no known direction.
    pub fn queued(texinfo: usize) -> Option<(u8, u8)> {
        let at = AT.get()?;
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        slot(at, index).map(|(_, _, queued, resident)| (queued, resident))
    }

    /// `tex_mip_request_eligible_q(class, slot, job, target, force)`
    /// returned `passed`.
    pub fn eligible(class: u32, index: u16, job: usize, target: u8, force: bool, passed: bool) {
        if passed {
            add(N::Eligible, 1);
            return;
        }
        let frame = crate::frame::current();
        let (why, finer) = if force {
            (N::RefusedForced, false)
        } else if let Some(at) = AT.get() {
            // SAFETY: the title's job, classes and limits, as the function
            // read them (`MipCounts::eligible`).
            let (counts, limits, n) = unsafe {
                let job = |o: usize| read::<u32>(job + o);
                let limits = [read::<u32>(at.limits), read::<u32>(at.limits + 4), read::<u32>(at.limits + 8)];
                let n = (read::<u32>(at.classes + 56 * (class as usize & 0xFFF) + 4) >> 24) & 7;
                ([job(0x90), job(0x70), job(0x74)], limits, n)
            };
            unforced_refusal(target, n, slot(at, index), counts, limits)
        } else {
            add(N::Eligible, 1);
            return;
        };
        // Sample at rejection, before waiting for the slot statistics.
        let raised = finer && crate::cardmem::pressure_level() != 0;
        // The report swaps these counters under the same lock. Keep each
        // rejected check with its reason even if its frame has closed.
        let mut stats = stats();
        add(N::Eligible, 1);
        add(why, 1);
        if matches!(why, N::RefusedOneJob | N::RefusedForced) {
            return;
        }
        if let Some(f) = stats.jobs.at(frame) {
            f.refused(why, finer);
        }
        if finer {
            add(if raised { N::FinerLimitLevelRaised } else { N::FinerLimitLevelZero }, 1);
        }
    }

    /// Preserve the title's check order (MipCounts::eligible). Count attempts,
    /// including retries, not unique textures or time until a visible swap.
    fn unforced_refusal(
        target: u8,
        n: u32,
        slot: Option<(usize, u8, u8, u8)>,
        [fresh_n, entries, pages]: [u32; 3],
        limits: [u32; 3],
    ) -> (N, bool) {
        let requested = slot.map_or(0, |s| s.1);
        let why = if (requested == 0 || n >= u32::from(target)) && fresh_n >= limits[0] {
            N::RefusedFresh
        } else if entries >= limits[1] {
            N::RefusedEntries
        } else if pages > limits[2] {
            N::RefusedPages
        } else {
            return (N::RefusedOneJob, false);
        };
        let finer = finer_than_both(target, slot.map(|(_, _, queued, resident)| (queued, resident)));
        (why, finer)
    }

    /// `tex_mip_swap_in_levels(texinfo, entry)` returned: the slot's
    /// texture took `wanted` levels.
    pub fn swapped(texinfo: usize, wanted: u8) {
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        let Some((texture, _, _, _)) = slot(at, index) else { return };
        // SAFETY: the slot's texture object (checked non-null), whose
        // `rage_tex_desc` is at +0x38.
        let shape = (texture != 0).then(|| unsafe {
            let d = texture + 0x38;
            (read::<u16>(d), read::<u16>(d + 2), read::<u8>(d + 7), read::<u8>(d + 10))
        });
        let frame = crate::frame::current();
        let reversed = with_slot(index, |s| {
            if let Some(shape) = shape {
                s.shape = shape;
            }
            s.swaps += 1;
            let direction: i8 = match s.level {
                Some(was) if wanted > was => 1,
                Some(was) if wanted < was => -1,
                _ => 0,
            };
            s.note(frame, ['-', '=', '+'][(direction + 1) as usize], wanted);
            s.level = Some(wanted);
            if direction == 0 {
                add(N::Same, 1);
                return false;
            }
            add(if direction > 0 { N::Loads } else { N::Drops }, 1);
            let reversed = s.direction == -direction && frame.saturating_sub(s.changed) <= REVERSAL;
            if reversed {
                s.reversals += 1;
                s.reversals_all += 1;
            }
            (s.direction, s.changed) = (direction, frame);
            reversed
        });
        if reversed {
            add(N::Reversals, 1);
        }
    }

    /// `tex_stream_budget_lower_caps(&saved, shortfall, lo, hi)`: `saved`
    /// moved by `delta` bytes.
    pub fn lowered(shortfall: i64, delta: i64) {
        if shortfall == 0 {
            return;
        }
        add(N::LowerCalls, 1);
        add(N::LowerShortfall, shortfall.unsigned_abs());
        add(N::LowerSaved, delta.unsigned_abs());
    }

    thread_local! {
        static EXPIRING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// The calling thread enters (true) or leaves `tex_stream_records_expire_q`.
    pub fn expiring(entering: bool) {
        EXPIRING.set(if entering { EXPIRING.get() + 1 } else { EXPIRING.get().saturating_sub(1) });
    }

    /// `tex_stream_handle_release(handle)` of a live handle.
    pub fn released() {
        add(if EXPIRING.get() > 0 { N::Expired } else { N::ReleasedElsewhere }, 1);
    }

    /// `tex_stream_record_init_q` was called.
    pub fn record_made() {
        add(N::RecordsMade, 1);
    }

    /// `tex_stream_owner_set_band(owner, band)` from band `old` (bands
    /// 0..3, 3 the finest; 4 none).
    pub fn band_set(old: u8, new: u8) {
        let rank = |b: u8| if b >= 4 { -1 } else { i32::from(b) };
        match rank(new).cmp(&rank(old)) {
            std::cmp::Ordering::Greater => add(N::BandFiner, 1),
            std::cmp::Ordering::Less => add(N::BandCoarser, 1),
            std::cmp::Ordering::Equal => {}
        }
    }

    /// Once a frame (the frame's first drain of the texture events): the
    /// starved and pressure bytes and the frame step, sampled.
    pub(crate) fn frame(frame: u64) {
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's globals.
        let (starved, pressure, step) = unsafe { (read::<u8>(at.starved), read::<u8>(at.pressure), read::<u32>(at.step)) };
        let sampled_at = crate::frame::current();
        stats().jobs.sample(frame, sampled_at, starved != 0, pressure != 0);
        add(N::Frames, 1);
        add(N::StarvedFrames, u64::from(starved != 0));
        add(N::PressureFrames, u64::from(pressure != 0));
        STEP[0].fetch_min(u64::from(step), Relaxed);
        STEP[1].fetch_max(u64::from(step), Relaxed);
        // SAFETY: the title's globals.
        let (speed, lets, from) =
            unsafe { (read::<f32>(at.motion + 0x10), read::<u8>(at.motion + 0x1D), read::<f32>(at.motion + 0x30)) };
        AT_SPEED[0].fetch_add(u64::from(lets == 1 && speed >= from), Relaxed);
        AT_SPEED[1].fetch_max((speed.max(0.0) * 1000.0) as u64, Relaxed);
    }

    /// The lines, at each report.
    pub(crate) fn report(frames: f64) {
        let Some(at) = AT.get() else { return };
        let (frame, jobs, c) = {
            let mut stats = stats();
            let frame = crate::frame::current();
            let c: [u64; N::Count as usize] = std::array::from_fn(|i| C[i].swap(0, Relaxed));
            (frame, stats.jobs.report(frame), c)
        };
        let per = |n: N| c[n as usize] as f64 / frames;
        let step = [STEP[0].swap(u64::MAX, Relaxed), STEP[1].swap(0, Relaxed)];
        // SAFETY: the title's globals.
        let (starved, pressure, reserve, used, budget, step_now) = unsafe {
            (
                read::<u8>(at.starved),
                read::<u8>(at.pressure),
                read::<u64>(at.reserve),
                read::<u64>(at.used),
                read::<u64>(at.budget),
                read::<u32>(at.step),
            )
        };
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        let (changed, reversing, reversals, mut top) = {
            let mut stats = stats();
            let slots = &mut stats.slots;
            let changed = slots.values().filter(|s| s.swaps > 0).count();
            let reversing = slots.values().filter(|s| s.reversals > 0).count();
            let reversals: u64 = slots.values().map(|s| u64::from(s.reversals)).sum();
            let mut top: Vec<(u16, u32, u64, (u16, u16, u8, u8), String)> = slots
                .iter()
                .filter(|(_, s)| s.reversals > 0)
                .map(|(&i, s)| {
                    let history: Vec<String> = s.history.iter().map(|&(f, w, l)| format!("{w}{l}@{f}")).collect();
                    (i, s.reversals, s.reversals_all, s.shape, history.join(" "))
                })
                .collect();
            for s in slots.values_mut() {
                s.swaps = 0;
                s.reversals = 0;
            }
            (changed, reversing, reversals, std::mem::take(&mut top))
        };
        top.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)).then(a.0.cmp(&b.0)));
        tracing::debug!(
            "  mip slots: changed {changed} (swap-ins per frame: loads {:.1}, drops {:.1}, no change {:.1}); reversed \
             within {REVERSAL} frames {reversing} slots, {reversals} times; asks per frame {:.1} (added {:.1}, refused \
             for the job's pages {:.2}, its ring {:.2}; for more levels than last queued {:.1}, fewer {:.1}); \
             eligibility per frame {:.1}, refused unforced by the fresh-load limit {:.2}, the entry limit {:.2}, the \
             page limit {:.2}, one job per texture {:.2}, forced {:.2}",
            per(N::Loads),
            per(N::Drops),
            per(N::Same),
            per(N::Asked),
            per(N::Added),
            per(N::AskPages),
            per(N::AskRing),
            per(N::AskMore),
            per(N::AskFewer),
            per(N::Eligible),
            per(N::RefusedFresh),
            per(N::RefusedEntries),
            per(N::RefusedPages),
            per(N::RefusedOneJob),
            per(N::RefusedForced),
        );
        tracing::debug!(
            frame,
            presents = frames as u64,
            eligibility_checks = c[N::Eligible as usize],
            fresh = c[N::RefusedFresh as usize],
            entries = c[N::RefusedEntries as usize],
            pages = c[N::RefusedPages as usize],
            finer_level_zero = c[N::FinerLimitLevelZero as usize],
            finer_level_raised = c[N::FinerLimitLevelRaised as usize],
            asked = c[N::Asked as usize],
            added = c[N::Added as usize],
            ask_pages = c[N::AskPages as usize],
            ask_ring = c[N::AskRing as usize],
            added_finer = c[N::AddedFiner as usize],
            ask_pages_finer = c[N::AskPagesFiner as usize],
            ask_ring_finer = c[N::AskRingFiner as usize],
            "  mip job limits: eligibility refusals and add-entry outcomes since last report, \
             finer than both queued and resident, eligibility subset by layer pressure level"
        );
        tracing::debug!(
            before_frame = frame,
            observed = jobs.observed,
            sampled = jobs.sampled,
            starved = jobs.starved,
            pressure = jobs.pressure,
            fresh = jobs.fresh,
            entries = jobs.entries,
            pages = jobs.pages,
            ask_pages = jobs.ask_pages,
            ask_ring = jobs.ring,
            affected = jobs.affected,
            longest_run = jobs.longest_run,
            finer_refused = jobs.finer_refused,
            accepted_change = jobs.accepted_change,
            affected_with_change = jobs.affected_with_change,
            affected_sampled = jobs.affected_sampled,
            affected_starved = jobs.affected_starved,
            affected_pressure = jobs.affected_pressure,
            "  mip job frames: completed since last report, affected by any job limit or add-entry refusal"
        );
        // SAFETY: the title's globals.
        let (view, scales, bias) = unsafe {
            (read::<[f32; 2]>(at.view), read::<[f32; 4]>(at.scales), read::<f32>(at.mip_bias))
        };
        // SAFETY: the same.
        let width = unsafe { read::<u32>(at.view + 8) };
        tracing::debug!(
            "  mip stream scales, as the title holds them now: viewport {width} wide, aspect {:.3}, field of view \
             {:.2}; projected scale {:.4} against {:.4} at 3840x2160 (the scan's distance scale {:.3}); the \
             samplers' global mip bias {bias:.3}, so the bands' scale {:.3}; the title's speed at or over the \
             one it lowers rising bands from ({:.2}) in {} of {} frames, the greatest {:.2}",
            view[1],
            view[0],
            scales[1],
            scales[0],
            if scales[0] != 0.0 { scales[1] / scales[0] } else { 0.0 },
            scales[3],
            // SAFETY: the title's global.
            unsafe { read::<f32>(at.motion + 0x30) },
            AT_SPEED[0].swap(0, Relaxed),
            c[N::Frames as usize],
            AT_SPEED[1].swap(0, Relaxed) as f64 / 1000.0,
        );
        tracing::debug!(
            "  mip stream memory: starved now {starved}, in {} of {} frames; pressure now {pressure}, in {} frames; \
             reserve {:.1} MB; pool used {:.1} MB of a budget of {:.1} MB; frame step {step_now} ms (least {}, most \
             {}); budget lowering per frame {:.2} calls, shortfall {:.2} MB, saved {:.2} MB; records timed out per \
             frame {:.1}, other handle releases {:.1}, records made {:.1}; owner band changes per frame finer {:.1}, \
             coarser {:.1}",
            c[N::StarvedFrames as usize],
            c[N::Frames as usize],
            c[N::PressureFrames as usize],
            mb(reserve),
            mb(used),
            mb(budget),
            if step[0] == u64::MAX { 0 } else { step[0] },
            step[1],
            per(N::LowerCalls),
            mb(c[N::LowerShortfall as usize]) / frames,
            mb(c[N::LowerSaved as usize]) / frames,
            per(N::Expired),
            per(N::ReleasedElsewhere),
            per(N::RecordsMade),
            per(N::BandFiner),
            per(N::BandCoarser),
        );
        for (index, reversals, all, (w, h, format, levels), history) in top.iter().take(16) {
            tracing::debug!(
                "  mip slot {index} reversed {reversals} times ({all} since the start): {w}x{h} format {format} {levels} \
                 levels; last events (+n load to n levels, -n drop, =n no change, ?n asked, @frame) {history}"
            );
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{JobFrame, JobFrames, JobWindow, N, unforced_refusal};

        #[test]
        fn job_frames_count_retries_once_and_correlate_only_within_the_frame() {
            let mut jobs = JobWindow::default();
            let first = jobs.at(10).unwrap();
            first.refused(N::RefusedEntries, true);
            first.refused(N::RefusedEntries, true);
            first.refused(N::RefusedPages, false);
            assert!(matches!(first.ask(4, Some((2, 3)), 1), Some((N::AskPages, Some(N::AskPagesFiner)))));
            assert!(matches!(first.ask(3, Some((4, 4)), 0), Some((N::Added, None))));
            first.sampled = true;
            first.starved = true;
            let next = jobs.at(11).unwrap();
            next.refused(N::RefusedFresh, false);
            assert!(matches!(next.ask(4, Some((3, 2)), 2), Some((N::AskRing, Some(N::AskRingFiner)))));
            next.sampled = true;
            next.pressure = true;
            let clear = jobs.at(12).unwrap();
            clear.refused(N::RefusedOneJob, false);
            clear.sampled = true;
            clear.starved = true;
            assert!(matches!(clear.ask(4, Some((1, 2)), 0), Some((N::Added, Some(N::AddedFiner)))));
            jobs.at(13).unwrap().refused(N::RefusedEntries, false);
            let counts = jobs.report(14);
            assert_eq!(counts, JobFrames {
                observed: 4, sampled: 3, starved: 2, pressure: 1,
                fresh: 1, entries: 2, pages: 1, ask_pages: 1, ring: 1,
                affected: 3, finer_refused: 2, accepted_change: 2,
                affected_with_change: 1, affected_sampled: 2, affected_starved: 1, affected_pressure: 1, longest_run: 2,
            });
        }

        #[test]
        fn job_frames_keep_the_open_frame_across_reports_and_break_runs_on_gaps() {
            let mut jobs = JobWindow::default();
            assert_eq!(jobs.report(0), JobFrames::default());
            jobs.at(0).unwrap().refused(N::RefusedEntries, false);
            jobs.at(1).unwrap().refused(N::RefusedPages, false);
            assert_eq!(jobs.report(1), JobFrames {
                observed: 1, entries: 1, affected: 1, longest_run: 1, ..Default::default()
            });
            assert_eq!(jobs.report(1), JobFrames::default());
            assert!(matches!(jobs.ask(1, 3, None, 2), Some((N::AskRing, None))));
            jobs.at(3).unwrap().refused(N::RefusedFresh, false);
            assert_eq!(jobs.report(4), JobFrames {
                observed: 2, pages: 1, ring: 1, fresh: 1, affected: 2, longest_run: 1, ..Default::default()
            });
            assert_eq!(jobs.report(5), JobFrames::default());
        }

        #[test]
        fn job_frames_correlate_out_of_order_decisions_and_drains_by_sampled_frame() {
            let mut jobs = JobWindow::default();
            jobs.sample(10, 10, true, false);
            assert!(matches!(jobs.ask(11, 4, Some((2, 3)), 0), Some((N::Added, Some(N::AddedFiner)))));
            // Frame 10's refusal waited behind frame 11's successful add.
            jobs.at(10).unwrap().refused(N::RefusedEntries, true);
            jobs.at(12).unwrap().refused(N::RefusedPages, false);
            // A valid sample can wait for the lock too.
            jobs.sample(11, 11, false, true);
            // This drain reached the globals only after its frame ended.
            jobs.sample(12, 13, true, true);
            assert_eq!(jobs.report(13), JobFrames {
                observed: 3, sampled: 2, starved: 1, pressure: 1,
                entries: 1, pages: 1, affected: 2, finer_refused: 1,
                accepted_change: 1, affected_sampled: 1, affected_starved: 1,
                longest_run: 1, ..Default::default()
            });
        }

        #[test]
        fn job_frames_never_reopen_reported_frames_or_move_late_events_forward() {
            let mut jobs = JobWindow::default();
            jobs.at(8).unwrap().refused(N::RefusedPages, false);
            assert_eq!(jobs.report(9).affected, 1);
            assert!(jobs.at(8).is_none());
            jobs.sample(8, 8, true, true);
            assert!(matches!(jobs.ask(9, 4, Some((2, 3)), 0), Some((N::Added, Some(N::AddedFiner)))));
            // Classify the late attempt for the counters without attributing
            // its refusal to the accepted change in frame 9.
            assert!(matches!(jobs.ask(8, 4, Some((2, 3)), 2), Some((N::AskRing, Some(N::AskRingFiner)))));
            assert_eq!(jobs.report(10), JobFrames {
                observed: 1, accepted_change: 1, ..Default::default()
            });
        }

        #[test]
        fn job_frames_do_not_infer_direction_from_missing_or_unchanged_levels() {
            let mut f = JobFrame::default();
            for before in [None, Some((4, 3)), Some((3, 4)), Some((5, 1))] {
                assert!(matches!(f.ask(4, before, 1), Some((N::AskPages, None))));
            }
            assert!(matches!(f.ask(4, None, 0), Some((N::Added, None))));
            assert!(matches!(f.ask(4, Some((4, 2)), 0), Some((N::Added, None))));
            assert!(f.ask(4, Some((1, 1)), 3).is_none());
            assert!(!f.finer_refused && !f.accepted_change && !f.ring);
        }

        #[test]
        fn finer_refusals_follow_job_limit_order_and_strict_page_boundary() {
            let refusal = |requested, n, counts| {
                unforced_refusal(4, n, Some((0, requested, 2, 3)), counts, [2, 8, 16])
            };
            assert!(matches!(refusal(0, 1, [2, 8, 17]), (N::RefusedFresh, true)));
            assert!(matches!(refusal(3, 4, [2, 8, 17]), (N::RefusedFresh, true)));
            assert!(matches!(refusal(3, 1, [2, 8, 17]), (N::RefusedEntries, true)));
            assert!(matches!(refusal(3, 1, [2, 7, 17]), (N::RefusedPages, true)));
            assert!(matches!(refusal(3, 1, [2, 7, 16]), (N::RefusedOneJob, false)));
        }

        #[test]
        fn finer_refusals_require_a_known_slot_below_target_on_both_counts() {
            let refusal = |slot| unforced_refusal(4, 1, slot, [0, 8, 0], [2, 8, 16]);
            assert!(matches!(refusal(Some((0, 4, 0, 0))), (N::RefusedEntries, true)));
            for slot in [None, Some((0, 4, 4, 3)), Some((0, 4, 3, 4)), Some((0, 4, 5, 5))] {
                assert!(matches!(refusal(slot), (N::RefusedEntries, false)));
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod registry_tests {
    use super::*;

    #[test]
    fn cancelled_detiles_refund_once_and_keep_their_fifo_turn() {
        let mut retired = Vec::new();
        let mut state = Bytes::Reading;
        assert_eq!(state.cancel(&mut retired), Some(0));
        assert!(state.pending());
        assert!(state.cancel(&mut retired).is_none());

        let mut early = Bytes::Waiting;
        assert_eq!(early.cancel(&mut retired), Some(0));
        assert!(!early.pending());
        assert!(early.cancel(&mut retired).is_none());

        let mut ready = Bytes::Read(None, 456);
        assert_eq!(ready.cancel(&mut retired), Some(456));
        assert!(!ready.pending());
        assert!(ready.cancel(&mut retired).is_none());
        assert!(retired.is_empty());
    }

    fn queued_texture(hosted: &Arc<Hosted>, address: u64, level: u32, read_by: ReadBy) -> Arc<Late> {
        let key = [3, 0, 0, 0, 64, 0, 64, 0x70001, 28, 1, 0, 1, 0, 0];
        let shape = Arc::new(make_shape(&key, level, true).unwrap());
        Late::new(hosted.clone(), shape, address, read_by)
    }

    fn budget_event(address: u64) -> Arc<Late> {
        let late = queued_texture(&Hosted::for_compaction_test(0), address, 0, ReadBy::Either);
        with_queue(|q| q.enqueue(late.clone(), 0, &[]));
        late
    }

    /// Runs `test` alone in a child process (returning `true` in the parent)
    /// so global `QUEUE` / `REGISTRY` state cannot race sibling tests.
    pub(crate) fn run_isolated(test: &str) -> bool {
        const CHILD: &str = "LARP_TEXEVENTS_ISOLATED_TEST";
        if std::env::var_os(CHILD).is_some() {
            return false;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed;"),
            "{test} failed:\n{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
        true
    }

    #[test]
    fn cancelled_worker_refunds_once_before_or_during_publication() {
        if run_isolated(
            "texevents::registry_tests::cancelled_worker_refunds_once_before_or_during_publication",
        ) {
            return;
        }
        let bound = upload_bound();
        // A published read remains charged until its own release. Its bytes
        // also make a second refund of a cancelled read observable.
        let kept = budget_event(1);
        kept.read_with(false, |charge| {
            *charge = Some(with_queue(|q| q.charge(128)));
            Bytes::Read(None, 0)
        });
        assert!(matches!(*kept.state(), Bytes::Read(None, 128)));
        for (address, result) in [(2, Bytes::Dropped), (3, Bytes::Read(None, 0))] {
            let late = budget_event(address);
            late.read_with(false, |charge| {
                *charge = Some(with_queue(|q| {
                    assert!(q.may_upload(&late, false, bound - 128, bound));
                    assert!(!q.may_upload(&late, false, bound - 127, bound));
                    q.charge(64)
                }));
                release(address, 1, RELEASES);
                assert!(matches!(*late.state(), Bytes::Cancelled));
                with_queue(|q| {
                    assert_eq!(q.bytes, 192);
                    assert!(!q.may_upload(&late, false, 1, bound));
                    assert!(!q.may_upload(&late, true, 1, bound));
                });
                result
            });
            assert!(matches!(*late.state(), Bytes::Dropped));
            release(address, 1, RELEASES);
            assert_eq!(with_queue(|q| q.bytes), 128);
        }
        release(1, 1, RELEASES);
        assert_eq!(with_queue(|q| q.bytes), 0);
    }

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "upload refund exceeds the queued bytes"))]
    fn excessive_refund_asserts_in_debug_and_saturates_in_release() {
        let mut queue = Queue::default();
        let charge = queue.charge(64);
        queue.bytes = 32;
        queue.refund(charge);
        assert_eq!(queue.bytes, 0);
    }

    #[test]
    fn worker_refund_cannot_debit_the_next_drain_generation() {
        if run_isolated(
            "texevents::registry_tests::worker_refund_cannot_debit_the_next_drain_generation",
        ) {
            return;
        }
        let late = budget_event(1);
        late.read_with(false, |charge| {
            *charge = Some(with_queue(|q| q.charge(64)));
            release(1, 1, RELEASES);
            // take normally waits for Cancelled. Force the budget rollover
            // here to exercise the epoch guard even if that ordering changes.
            with_queue(|q| q.clear_bytes());
            budget_event(2).read_with(false, |next| {
                *next = Some(with_queue(|q| q.charge(128)));
                Bytes::Read(None, 0)
            });
            Bytes::Dropped
        });
        assert_eq!(with_queue(|q| q.bytes), 128);
        let epoch = with_queue(|q| q.bytes_epoch);
        assert_eq!(take().unwrap().uploads.len(), 2);
        assert_eq!(with_queue(|q| (q.bytes, q.bytes_epoch)), (0, epoch + 1));
    }

    #[test]
    fn panicking_deferred_worker_refunds_before_retry_or_cancellation() {
        if run_isolated(
            "texevents::registry_tests::panicking_deferred_worker_refunds_before_retry_or_cancellation",
        ) {
            return;
        }
        let shard = Arc::new(Shard::default());
        let bound = upload_bound();
        for cancel in [false, true] {
            let late = budget_event(1);
            let done = late.read_turn(ReadTurn::Defer(&shard), |charge| {
                *charge = Some(with_queue(|q| q.charge(bound)));
                if cancel {
                    release(1, 1, RELEASES);
                }
                panic!("failure after cutting the upload");
            });
            assert_eq!(done, cancel);
            assert_eq!(with_queue(|q| q.bytes), 0);
            if cancel {
                assert!(matches!(*late.state(), Bytes::Dropped));
            } else {
                assert!(matches!(*late.state(), Bytes::Waiting));
                late.read_with(true, |_| Bytes::Read(None, 0));
                assert!(matches!(*late.state(), Bytes::Read(None, 0)));
            }
        }
    }

    #[test]
    fn drain_timeout_reports_once_off_lock_and_still_requires_reader_completion() {
        use std::sync::mpsc;
        use std::time::Duration;

        const LIMIT: Duration = Duration::from_secs(5);
        for cancelled in [false, true] {
            let late = queued_texture(&Hosted::for_compaction_test(0), 1, 0, ReadBy::Either);
            *late.state() = if cancelled { Bytes::Cancelled } else { Bytes::Reading };
            let worker = late.clone();
            let (tx, rx) = mpsc::channel();
            let (done, finished) = mpsc::channel();
            let waiter = std::thread::spawn(move || {
                let state = worker.wait_for_worker(worker.state(), Duration::ZERO, |flag| {
                    assert!(worker.state.try_lock().is_ok());
                    tx.send(flag).unwrap();
                });
                done.send(matches!(*state, Bytes::Dropped)).unwrap();
            });
            assert_eq!(rx.recv_timeout(LIMIT).unwrap(), cancelled);
            assert!(finished.try_recv().is_err());
            let mut state = late.state();
            assert!(matches!(*state, Bytes::Reading | Bytes::Cancelled));
            *state = Bytes::Dropped;
            drop(state);
            late.settled.notify_all();
            assert!(finished.recv_timeout(LIMIT).unwrap());
            waiter.join().unwrap();
            assert!(rx.try_recv().is_err());
            let state = late.wait_for_worker(late.state(), Duration::ZERO, |_| unreachable!());
            assert!(matches!(*state, Bytes::Dropped));
        }
    }

    #[test]
    fn drain_observes_completion_during_wait_reporting_without_another_wake() {
        let late = queued_texture(&Hosted::for_compaction_test(0), 1, 0, ReadBy::Either);
        *late.state() = Bytes::Reading;
        let state = late.wait_for_worker(late.state(), std::time::Duration::ZERO, |_| {
            *late.state() = Bytes::Read(None, 0);
            late.settled.notify_all();
        });
        assert!(matches!(*state, Bytes::Read(..)));
    }

    #[test]
    fn deferred_reads_keep_address_order_and_drain_in_submission_order() {
        use std::sync::mpsc;
        use std::time::Duration;

        if run_isolated(
            "texevents::registry_tests::deferred_reads_keep_address_order_and_drain_in_submission_order",
        ) {
            return;
        }
        const LIMIT: Duration = Duration::from_secs(5);
        let shard = Arc::new(Shard::default());
        let [a, b, c] = [0, 1, 2].map(Hosted::for_compaction_test);
        let events = [
            queued_texture(&a, 0x1000, 2, ReadBy::DrainOnly),
            queued_texture(&a, 0x1000, 1, ReadBy::Either),
            queued_texture(&a, 0x1000, 0, ReadBy::Either),
            queued_texture(&b, 0x2000, 2, ReadBy::Either),
            queued_texture(&b, 0x2000, 1, ReadBy::Either),
            queued_texture(&c, 0x3000, 0, ReadBy::Either),
        ];
        with_queue(|q| {
            for event in &events {
                q.enqueue(event.clone(), 0, std::slice::from_ref(&shard));
            }
        });
        let (tx, rx) = mpsc::channel();
        let (go, resume) = mpsc::channel();
        let reader = shard.clone();
        let worker = std::thread::spawn(move || {
            reader.run_deferred(|late, _| {
                if (late.address, late.shape.base) == (0x2000, 2) {
                    return Bytes::Waiting; // Over upload_bound, must wait for the drain.
                }
                let prev = late.hosted.read_for_copy(late.address, &late.shape, 0);
                tx.send((late.address, late.shape.base, prev)).unwrap();
                if (late.address, late.shape.base) == (0x1000, 1) {
                    resume.recv_timeout(LIMIT).unwrap();
                }
                Bytes::Read(None, 0)
            });
        });
        // The sentinel proves both blocked heads and their followers were
        // encountered, with no timing assumption about worker scheduling.
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), (0x3000, 0, NEVER_READ));
        for event in &events[..5] {
            assert!(matches!(*event.state(), Bytes::Waiting));
        }
        events[0].read_with(true, |_| {
            assert_eq!(a.read_for_copy(0x1000, &events[0].shape, 0), NEVER_READ);
            Bytes::Read(None, 0)
        });
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), (0x1000, 1, 2));
        // A second external wake while the first address is resuming
        // must survive even if no further reads arrive.
        events[3].read_with(true, |_| {
            assert_eq!(b.read_for_copy(0x2000, &events[3].shape, 0), NEVER_READ);
            Bytes::Read(None, 0)
        });
        go.send(()).unwrap();
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), (0x1000, 0, 1));
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), (0x2000, 1, 2));
        lock(&shard.waiting).push_back(ShardWork::Stop);
        shard.ready.notify_one();
        worker.join().unwrap();
        assert!(events.iter().all(|event| matches!(*event.state(), Bytes::Read(..))));
        assert_eq!(a.queued.load(Relaxed), 3);
        let drained = take().unwrap();
        assert_eq!(drained.uploads.len(), events.len());
        for (upload, event) in drained.uploads.iter().zip(&events) {
            assert!(Arc::ptr_eq(&upload.hosted, &event.hosted));
            assert_eq!(upload.hosted.queued.load(Relaxed), 0);
            assert_eq!(upload.hosted.sent.load(Relaxed), 0);
            assert!(!upload.hosted.ready());
            assert!(matches!(*event.state(), Bytes::Dropped));
        }
        assert!(take().is_none());
        assert!(lock(&shard.waiting).is_empty());
    }

    #[test]
    fn only_external_settlement_wakes_a_blocked_head_once() {
        let shard = Arc::new(Shard::default());
        let hosted = Hosted::for_compaction_test(0);
        let event = |address| queued_texture(&hosted, address, 0, ReadBy::Either);
        let mut retired = Vec::new();
        let head = event(1);
        assert!(!head.read_turn(ReadTurn::Defer(&shard), |_| Bytes::Waiting));
        for address in 2..=257 {
            let other = event(address);
            assert!(other.read_turn(ReadTurn::Defer(&shard), |_| Bytes::Read(None, 0)));
            assert!(other.deferred.get().is_none());
            assert_eq!(other.discard(&mut retired), Some(0));
        }
        assert!(lock(&shard.waiting).is_empty());
        head.read_with(true, |_| Bytes::Read(None, 0));
        assert_eq!(head.discard(&mut retired), Some(0));
        assert_eq!(head.discard(&mut retired), None);
        assert!(matches!(lock(&shard.waiting).pop_front(), Some(ShardWork::Resume(1))));
        assert!(lock(&shard.waiting).is_empty());

        let cancelled = event(2);
        cancelled.read_with(true, |_| {
            assert!(!cancelled.read_turn(ReadTurn::Defer(&shard), |_| unreachable!()));
            assert_eq!(cancelled.discard(&mut retired), Some(0));
            assert!(matches!(*cancelled.state(), Bytes::Cancelled));
            assert!(lock(&shard.waiting).is_empty());
            Bytes::Read(None, 0)
        });
        assert!(matches!(*cancelled.state(), Bytes::Dropped));
        assert!(matches!(lock(&shard.waiting).pop_front(), Some(ShardWork::Resume(2))));
        assert!(lock(&shard.waiting).is_empty());
        assert!(retired.is_empty());
    }

    #[test]
    fn release_resumes_followers_only_until_the_next_blocker() {
        let shard = Arc::new(Shard::default());
        let hosted = Hosted::for_compaction_test(0);
        let head = queued_texture(&hosted, 1, 2, ReadBy::DrainOnly);
        let next = queued_texture(&hosted, 1, 1, ReadBy::DrainOnly);
        let follower = queued_texture(&hosted, 1, 0, ReadBy::Either);
        for item in [&head, &next, &follower] {
            shard.push(item.clone());
        }
        for address in [2, 3] {
            shard.push(queued_texture(&hosted, address, 0, ReadBy::Either));
        }
        lock(&shard.waiting).push_back(ShardWork::Stop);
        let mut reads = Vec::new();
        let mut retired = Vec::new();
        shard.run_deferred(|late, _| {
            reads.push(late.address);
            match late.address {
                2 => {
                    head.discard(&mut retired).unwrap();
                }
                3 => {
                    next.discard(&mut retired).unwrap();
                }
                _ => {}
            }
            Bytes::Read(None, 0)
        });
        assert_eq!(reads, [2, 3, 1]);
        assert!(matches!(*head.state(), Bytes::Dropped));
        assert!(matches!(*next.state(), Bytes::Dropped));
        assert!(matches!(*follower.state(), Bytes::Read(..)));
        assert!(lock(&shard.waiting).is_empty());
        assert!(retired.is_empty());
    }

    #[test]
    fn deferred_shutdown_releases_followers_and_leaves_the_drain_in_charge() {
        let shard = Arc::new(Shard::default());
        let weak = Arc::downgrade(&shard);
        let hosted = Hosted::for_compaction_test(0);
        let head = queued_texture(&hosted, 1, 1, ReadBy::DrainOnly);
        let follower = queued_texture(&hosted, 1, 0, ReadBy::Either);
        shard.push(head.clone());
        shard.push(follower.clone());
        lock(&shard.waiting).push_back(ShardWork::Stop);
        shard.run_deferred(|_, _| unreachable!());
        assert!(head.deferred.get().is_some());
        assert_eq!(Arc::strong_count(&follower), 1);
        drop(shard);
        assert!(weak.upgrade().is_none());
        let mut retired = Vec::new();
        assert_eq!(head.discard(&mut retired), Some(0));
        follower.read_with(true, |_| Bytes::Read(None, 0));
        assert!(matches!(*follower.state(), Bytes::Read(..)));
    }

    #[test]
    fn texture_reader_sizing_and_routing() {
        assert_eq!(texture_threads(12, None), 2);
        // <=16 logical threads keep two readers (`mips::pool_workers`).
        assert_eq!(texture_threads(16, None), 2);
        assert_eq!(texture_threads(18, None), 3);
        assert_eq!(texture_threads(12, Some(" 1 ")), 1);
        assert_eq!(texture_threads(12, Some("8")), 8);
        for invalid in ["0", "9", "bogus"] {
            assert_eq!(texture_threads(12, Some(invalid)), 2);
        }
        assert_eq!(shard_index(0x1000, 2), 1);
        assert_eq!(shard_index(0x100_0000, 2), 1);
        assert_eq!(shard_index(0x100_1000, 2), 0);
    }

    #[test]
    fn texture_shards_read_in_address_order_even_with_collisions() {
        let key = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
        let shape = Arc::new(make_shape(&key, 0, true).unwrap());
        let hosted = Hosted::for_compaction_test(0);
        let shards = [Shard::default(), Shard::default()];
        let events = [0x1000, 0x2000, 0x3000, 0x1000, 0x2000, 0x1000]
            .map(|address| Late::new(hosted.clone(), shape.clone(), address, ReadBy::Either));
        for late in &events {
            shards[shard_index(late.address, shards.len())].push(late.clone());
        }
        // Drain the second shard first. Same-address events and collisions
        // both retain their original order, independently of the first.
        for (index, expected) in [(1, &[0, 2, 3, 5][..]), (0, &[1, 4][..])] {
            assert_eq!(lock(&shards[index].waiting).len(), expected.len());
            for &i in expected {
                assert!(Arc::ptr_eq(&shards[index].pop(), &events[i]));
            }
        }
    }

    #[test]
    fn drain_skips_only_the_completed_prefix_of_the_same_queue() {
        let key = [3, 0, 0, 0, 64, 0, 64, 0x70001, 28, 1, 0, 1, 0, 0];
        let shape = Arc::new(make_shape(&key, 1, true).unwrap());
        let event = || Late::new(Hosted::for_compaction_test(0), shape.clone(), 0x1000, ReadBy::Either);
        let mut q = Queue::default();
        let first = event();
        q.uploads.push(Pending { late: first.clone(), frame: 0 });
        let read = Some((0, first));
        assert!(q.after_read(&read).is_empty());
        q.uploads.push(Pending { late: event(), frame: 0 });
        assert_eq!(q.after_read(&read).len(), 1);
        q.uploads.remove(0);
        assert_eq!(q.after_read(&read).len(), 1);
    }

    #[test]
    fn ours_blocks_same_address_placed_until_the_drain_publishes() {
        use std::sync::mpsc::{self, RecvTimeoutError};
        use std::time::Duration;

        const LIMIT: Duration = Duration::from_secs(5);
        let key = [3, 0, 0, 0, 64, 0, 64, 0x70001, 28, 1, 0, 1, 0, 0];
        let hosted = Hosted::for_compaction_test(0);
        let event = |level, read_by| {
            Late::new(hosted.clone(), Arc::new(make_shape(&key, level, true).unwrap()), 0x1000, read_by)
        };
        let mut queue = Queue::default();
        let shards = [Arc::new(Shard::default())];
        queue.enqueue(event(2, ReadBy::DrainOnly), 0, &shards); // ours
        queue.enqueue(event(1, ReadBy::Either), 0, &shards); // placed
        let ours = &queue.uploads[0].late;
        let placed = &queue.uploads[1].late;
        assert_eq!(lock(&shards[0].waiting).len(), 2);

        let (arrived, started) = mpsc::sync_channel(0);
        let (published, result) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            for i in 0..2 {
                let late = shards[0].pop();
                if i == 0 {
                    arrived.send(()).unwrap();
                }
                late.read_with(false, |_| {
                    published.send(late.hosted.read_for_copy(late.address, &late.shape, 0)).unwrap();
                    Bytes::Read(None, 0)
                });
            }
        });
        started.recv_timeout(LIMIT).unwrap();
        assert_eq!(result.recv_timeout(Duration::from_millis(50)), Err(RecvTimeoutError::Timeout));
        assert!(matches!(*ours.state(), Bytes::Waiting));
        ours.read_with(true, |_| {
            assert!(matches!(*placed.state(), Bytes::Waiting));
            assert_eq!(hosted.read_for_copy(ours.address, &ours.shape, 0), NEVER_READ);
            Bytes::Read(None, 0)
        });
        assert_eq!(result.recv_timeout(LIMIT).unwrap(), 2);
        worker.join().unwrap();
        assert_eq!(hosted.present.load(Relaxed), 1);
    }

    #[test]
    fn drain_and_shard_publish_same_address_reads_in_fifo_order() {
        use std::sync::mpsc::{self, RecvTimeoutError};
        use std::time::Duration;

        const LIMIT: Duration = Duration::from_secs(5);
        let key = [3, 0, 0, 0, 64, 0, 64, 0x70001, 28, 1, 0, 1, 0, 0];
        for deferred in [false, true] {
            let hosted = Hosted::for_compaction_test(0);
            let event = |level| {
                Late::new(hosted.clone(), Arc::new(make_shape(&key, level, true).unwrap()), 0x1000, ReadBy::Either)
            };
            let (first, second) = (event(2), event(1));
            let shard = Shard::default();
            shard.push(first.clone());
            shard.push(second.clone());
            let (go, ready) = mpsc::channel();
            let (arrived, started) = mpsc::sync_channel(0);
            let (published, result) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                let older = shard.pop();
                if deferred {
                    older.read_with(false, |_| {
                        arrived.send(()).unwrap();
                        Bytes::Waiting
                    });
                } else {
                    ready.recv_timeout(LIMIT).unwrap();
                    arrived.send(()).unwrap();
                    read_late(&older, false);
                }
                let newer = shard.pop();
                let mut before = None;
                newer.read_with(false, |_| {
                    before = Some(newer.hosted.read_for_copy(newer.address, &newer.shape, 0));
                    Bytes::Read(None, 0)
                });
                published.send(before).unwrap();
            });
            // Either the drain claimed the read first, or the worker had
            // to hand it back because the upload bound was reached.
            if deferred {
                started.recv_timeout(LIMIT).unwrap();
            }
            first.read_with(true, |_| {
                if !deferred {
                    go.send(()).unwrap();
                    started.recv_timeout(LIMIT).unwrap();
                }
                assert_eq!(result.recv_timeout(Duration::from_millis(50)), Err(RecvTimeoutError::Timeout));
                assert!(matches!(*first.state(), Bytes::Reading));
                assert_eq!(hosted.read_for_copy(first.address, &first.shape, 0), NEVER_READ);
                Bytes::Read(None, 0)
            });
            assert_eq!(result.recv_timeout(LIMIT).unwrap(), Some(2));
            assert!(matches!(*first.state(), Bytes::Read(..)));
            assert!(matches!(*second.state(), Bytes::Read(..)));
            assert_eq!(hosted.present.load(Relaxed), 1);
            worker.join().unwrap();
        }
    }

    #[test]
    fn sent_advances_only_through_a_matching_texture_and_releases_each_predecessor() {
        let mut registry = Registry::default();
        let handle = crate::mips::HANDLE | (1 << 24) | 17;
        // One linear RGBA8 level, no host resource or device required.
        let key = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
        let shape = Arc::new(make_shape(&key, 0, true).unwrap());
        let make = || Arc::new(Hosted::described(Default::default(), key, MIP_HANDLE));
        let entry = |hosted: &Arc<Hosted>, serial| {
            hosted.enter();
            Entry {
                key, first: 0, serial, kind: LEVELS, shape: shape.clone(), hosted: hosted.clone(),
                hash: None, frame: 0,
                #[cfg(feature = "diagnostics")]
                chain: Default::default(),
            }
        };
        let (old, passed, shown, later) = (make(), make(), make(), make());
        registry.entries.insert(handle, entry(&old, 1));
        registry.waiting.insert(handle, vec![entry(&passed, 2), entry(&shown, 3), entry(&later, 4)]);
        assert!(!handle_sent_in(&mut registry, handle, &make()));
        assert_eq!(registry.entries[&handle].serial, 1);
        assert_eq!(registry.waiting[&handle].len(), 3);
        assert!(handle_sent_in(&mut registry, handle, &shown));
        assert_eq!(registry.entries[&handle].serial, 3);
        assert_eq!(registry.waiting[&handle].len(), 1);
        assert!(old.left.load(Relaxed) && passed.left.load(Relaxed));
        assert!(!shown.left.load(Relaxed) && !later.left.load(Relaxed));
        assert!(!handle_sent_in(&mut registry, handle, &passed));
        assert!(handle_sent_in(&mut registry, handle, &later));
        assert_eq!(registry.entries[&handle].serial, 4);
        assert!(registry.waiting.is_empty());
        assert!(shown.left.load(Relaxed));
        assert!(!later.left.load(Relaxed));
        registry.remove_entry(handle);
        assert!(later.left.load(Relaxed));
    }

    #[test]
    fn unchanged_view_stays_coarse_until_the_matching_fine_texture_drains() {
        let mut registry = Registry::default();
        let handle = crate::mips::HANDLE | (1 << 24) | 18;
        // Seven linear RGBA8 levels. The same 2D view requests levels 1..7 throughout.
        let key = [3, 0, 0, 0, 64, 0, 64, 0x70001, 28, 1, 0, 1, 0, 0];
        let mut desc = [0; 16];
        desc[0] = 28;
        desc[1] = 4;
        desc[4] = 1;
        desc[5] = 6;
        desc[10] = handle as u32;
        desc[11] = (handle >> 32) as u32;
        let view = View::Placed(false, key, desc);
        let entry = |first, serial| {
            let shape = Arc::new(make_shape(&key, first, true).unwrap());
            let hosted = Arc::new(Hosted::described(Default::default(), shape.desc, MIP_HANDLE));
            hosted.enter();
            Entry {
                key, first, serial, kind: LEVELS, shape, hosted, hash: None, frame: 0,
                #[cfg(feature = "diagnostics")]
                chain: Default::default(),
            }
        };
        let visible = |r: &Registry, expected: &Arc<Hosted>, first: u32, count: u32| {
            let found = find(r, &view);
            let (texture, words) = found.texture.unwrap();
            assert!(Arc::ptr_eq(&texture, expected));
            // Both host textures start at mip zero, but at different title levels.
            let base = r.entries[&handle].shape.base;
            assert_eq!((base + crate::resource::first_mip(&words), words[5]), (first, count));
            assert_eq!(found.clamped, first != desc[4]);
        };

        let old = entry(3, 1);
        let coarse = old.hosted.clone();
        coarse.set_sent(1);
        registry.entries.insert(handle, old);
        visible(&registry, &coarse, 3, 4);

        // Seed handle_shows' waiting state without touching the shared registry or watchers.
        let pending = entry(1, 2);
        let fine = pending.hosted.clone();
        registry.waiting.insert(handle, vec![pending]);
        visible(&registry, &coarse, 3, 4);

        let unrelated = Arc::new(Hosted::described(Default::default(), fine.title, MIP_HANDLE));
        unrelated.set_sent(2);
        assert!(!handle_sent_in(&mut registry, handle, &unrelated));
        visible(&registry, &coarse, 3, 4);

        fine.set_sent(3);
        visible(&registry, &coarse, 3, 4);
        assert!(handle_sent_in(&mut registry, handle, &fine));
        visible(&registry, &fine, 1, 6);
        registry.remove_entry(handle);
    }

    /// One sent texture and one pending texture with the same description.
    fn slot_texture(address: u64, sent: bool) -> View {
        let key = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
        let shape = Arc::new(make_shape(&key, 0, true).unwrap());
        let hosted = Arc::new(Hosted::described(Default::default(), shape.desc, MIP_HANDLE));
        hosted.enter();
        if sent {
            hosted.set_sent(1);
        }
        with_registry(|r| {
            assert!(r.entries.insert(address, Entry {
                key, first: 0, serial: 1, kind: LEVELS, shape, hosted, hash: None, frame: 0,
                #[cfg(feature = "diagnostics")]
                chain: Default::default(),
            }).is_none());
        });
        let mut desc = [0; 16];
        desc[..6].copy_from_slice(&[28, 4, 5768, 0, 0, 1]);
        desc[10] = address as u32;
        desc[11] = (address >> 32) as u32;
        View::Placed(false, key, desc)
    }

    #[test]
    fn six_workers_reject_colliding_misses_while_registry_is_locked() {
        use std::sync::mpsc;
        use std::time::Duration;

        let address = crate::mips::HANDLE | 0x200_0a01;
        let ready = slot_texture(address, true);
        let pending = slot_texture(address + 1, false);
        let [shown, held, freed, misses @ ..] = slots::collisions::<9>(0x1000_0000_0000_0000);
        assert!(matches!(hold(shown, 1, &ready, false), Hold::Make(..)));
        assert!(matches!(hold(held, 2, &pending, false), Hold::Keep));
        assert!(matches!(hold(freed, 1, &ready, false), Hold::Make(..)));
        slot_freed(freed);

        std::thread::scope(|scope| {
            let (tx, rx) = mpsc::channel();
            // Drop the lock before joining on failure, too.
            let complete = with_registry(|_| {
                for handle in misses {
                    let tx = tx.clone();
                    scope.spawn(move || {
                        for _ in 0..2500 {
                            not_held(handle);
                            not_shown(handle);
                            unshown(handle);
                            record_as_made(handle);
                            assert!(!freed_held(handle, None, false));
                            assert!(freed_held(freed, None, true));
                        }
                        tx.send(()).unwrap();
                    });
                }
                drop(tx);
                misses.iter().all(|_| rx.recv_timeout(Duration::from_secs(10)).is_ok())
            });
            assert!(complete, "a buffer worker waited on the locked registry");
        });
        assert_eq!(slots::get(shown), slots::SHOWN);
        assert_eq!(slots::get(held), slots::HELD);
        assert_eq!(slots::get(freed), slots::FREED);
        not_shown(shown);
        not_held(held);
        slot_returning(freed);
        assert!(!freed_held(freed, None, false));
        with_queue(|q| q.unbind.retain(|(h, _)| *h != freed));
        with_registry(|r| {
            r.remove_entry(address);
            r.remove_entry(address + 1);
        });
    }

    #[test]
    fn a_slot_on_a_released_texture_is_told_of_the_one_placed_there_since() {
        let address = crate::mips::HANDLE | 0x200_0c01;
        let view = slot_texture(address, true);
        let [slot, other] = slots::collisions::<2>(0x3000_0000_0000_0000);
        assert!(matches!(hold(slot, 1, &view, false), Hold::Make(..)));
        assert_eq!(slots::get(slot), slots::SHOWN);
        // It shows the texture there is.
        assert!(!placed_again(slot));
        assert_eq!(release(address, 1, at::HANDLE_RELEASES), 1);
        assert_eq!(slots::get(slot), slots::SHOWN | slots::LINGERS);
        // Nothing is there: the slot keeps the released one, and its record
        // names no texture.
        assert!(!placed_again(slot));
        assert!(peek_ready(&view).is_none());
        // The same view placed there again: the record's words are the same.
        let view = slot_texture(address, true);
        assert!(placed_again(slot) && !placed_again(other));
        assert_eq!(peek_ready(&view), Some(true));
        // Made of it, the slot lingers no more.
        assert!(matches!(hold(slot, 1, &view, false), Hold::Make(..)));
        assert_eq!(slots::get(slot), slots::SHOWN);
        assert!(!placed_again(slot));
        with_queue(|q| q.unbind.retain(|(h, _)| *h != slot));
        not_shown(slot);
        assert_eq!(slots::get(slot), 0);
        with_registry(|r| r.remove_entry(address));
    }

    #[test]
    fn concurrent_holds_teardown_and_freed_slot_reuse() {
        // (Another test's host may drain the queue meanwhile and keep a part of the textures for lists it never ends.)
        if run_isolated("texevents::registry_tests::concurrent_holds_teardown_and_freed_slot_reuse") {
            return;
        }
        let address = crate::mips::HANDLE | 0x200_0b01;
        let ready = slot_texture(address, true);
        let pending = slot_texture(address + 1, false);
        let [shared, workers @ ..] = slots::collisions::<7>(0x2000_0000_0000_0000);
        let start = std::sync::Barrier::new(workers.len());
        std::thread::scope(|scope| {
            for slot in workers {
                let (start, ready, pending) = (&start, &ready, &pending);
                scope.spawn(move || {
                    start.wait();
                    for i in 0..256 {
                        // Race on one handle while independently checking
                        // every state on another handle in the same bucket.
                        assert!(matches!(hold(shared, 2, pending, true), Hold::Keep));
                        if i % 2 == 0 {
                            not_held(shared);
                        } else {
                            not_shown(shared);
                        }
                        assert!(matches!(hold(slot, 2, pending, false), Hold::Keep));
                        assert!(!linger_over(slot));
                        record_as_made(slot);
                        assert_eq!(slots::get(slot), 0);
                        assert!(matches!(hold(slot, 1, ready, false), Hold::Make(..)));
                        slot_writing(slot, 2);
                        assert!(matches!(hold(slot, 2, pending, true), Hold::Keep));
                        assert_eq!(slots::get(slot), slots::SHOWN | slots::HELD | slots::WRITTEN);
                        if i % 2 == 0 {
                            not_held(slot);
                            assert_eq!(slots::get(slot), slots::SHOWN | slots::WRITTEN);
                        }
                        slot_freed(slot);
                        assert_eq!(slots::get(slot), slots::FREED);
                        // Simulate a stale mirror that read its record
                        // before the free and only now enters hold.
                        assert!(matches!(hold(slot, 1, ready, false), Hold::Keep));
                        not_shown(slot);
                        assert!(freed_held(slot, None, false));
                        assert!(!linger_over(slot));
                        assert!(!freed_held(slot, Some(ready), false));
                        assert!(linger_over(slot));
                        assert_eq!(slots::get(slot), 0);
                    }
                });
            }
        });
        assert_eq!(slots::get(shared), 0);
        with_queue(|q| q.unbind.retain(|(h, _)| !workers.contains(h)));
        with_registry(|r| {
            assert!(!r.by_address.contains_key(&address));
            assert!(!r.held.contains_key(&shared));
            assert_eq!(Arc::strong_count(&r.entries[&address].hosted), 1);
            assert_eq!(Arc::strong_count(&r.entries[&(address + 1)].hosted), 1);
            r.remove_entry(address);
            r.remove_entry(address + 1);
        });
    }

    #[test]
    fn showed_same_with_matching_key_returns_unchanged_without_rotating_or_remaking() {
        // Ported from VODKA v0.7.7 7b81822 (GPL-3.0-or-later).
        let address = crate::mips::HANDLE | (1 << 24) | 0x4b4;
        let slots = [0u64; 8];
        let slot = slots.as_ptr() as u64;
        let other = slot + 32;
        let key = [3, 0, 0, 0, 64, 0, 64, 0x70001, 28, 1, 0, 1, 0, 0];
        let mut desc = [0; 16];
        desc[..6].copy_from_slice(&[28, 4, 5768, 0, 0, 7]);
        desc[10] = address as u32;
        desc[11] = (address >> 32) as u32;
        let view = View::Placed(false, key, desc);
        let insert = |r: &mut Registry| {
            let shape = Arc::new(make_shape(&key, 0, true).unwrap());
            let hosted = Arc::new(Hosted::described(Default::default(), shape.desc, MIP_HANDLE));
            hosted.enter();
            hosted.set_sent(1);
            assert!(r.entries.insert(address, Entry {
                key, first: 0, serial: 1, kind: LEVELS, shape, hosted, hash: None, frame: 0,
                #[cfg(feature = "diagnostics")]
                chain: Default::default(),
            }).is_none());
        };
        let record = 1 << 32 | 42;
        let drain = |same_key, force_level_refresh| {
            hold_for(slot, record, &view, HoldFor::Drain { same_key, force_level_refresh })
        };
        let unchanged = |j: Judged| matches!(j, Judged::Unchanged);
        let make = |j: Judged| matches!(j, Judged::Hold(Hold::Make(..)));
        with_registry(|r| {
            insert(r);
            let found = find(r, &view);
            r.show(slot, &view, &found, None);
            r.show(other, &view, &found, None);
            r.publish_slot(slot);
            r.publish_slot(other);
        });
        let order = || with_registry(|r| collect_slots_showing(&[address], &r.by_address));
        assert!(unchanged(drain(true, false)));
        assert_eq!(order(), [slot, other]);
        assert!(make(drain(true, true)));
        assert_eq!(order(), [other, slot]);
        assert!(make(drain(false, false)));
        // A write or a draw never skips.
        assert!(make(hold_for(slot, record, &view, HoldFor::Write)));
        assert!(matches!(hold(slot, record, &view, false), Hold::Make(..)));

        // The same record and resource can resolve to different mip words.
        with_registry(|r| r.by_handle.get_mut(&slot).unwrap().resolved[4] = 2);
        assert!(make(drain(true, false)));
        let hosted = with_registry(|r| r.entries[&address].hosted.clone());
        hosted.ready.store(false, Relaxed);
        assert!(make(drain(true, false)));
        hosted.set_sent(1);
        with_slot(slot, |r| r.held.insert(slot, Held {
            key: record, hosted, started: 0, frame: 0, due: false, nothing: false,
        }));
        assert!(matches!(drain(true, false), Judged::Hold(Hold::Keep)));
        assert!(due().contains(&slot));
        assert!(make(drain(true, false)));
        assert!(!with_registry(|r| r.held.contains_key(&slot)));

        with_registry(|r| {
            let shown = r.by_handle.remove(&slot).unwrap();
            let (_, old) = r.by_address.get_mut(&address).unwrap().pop().unwrap();
            r.lingering.insert(slot, (shown, old));
        });
        assert!(make(drain(true, false)));
        with_registry(|r| {
            r.remove_entry(address);
            insert(r);
        });
        assert!(make(drain(true, false)));
        with_registry(|r| {
            r.forget_slot(slot);
            r.forget_slot(other);
            r.publish_slot(slot);
            r.publish_slot(other);
            r.remove_entry(address);
        });
    }

    #[test]
    fn rebind_updates_the_resource_and_view_without_losing_other_slots() {
        let mut registry = Registry::default();
        let make = || Arc::new(Hosted::described(Default::default(), [0; 14], MIP_HANDLE));
        let (first, second) = (make(), make());
        let show = |r: &mut Registry, slot, address, level, hosted: &Arc<Hosted>| {
            let mut desc = [0; 16];
            desc[10] = address;
            desc[4] = level;
            let view = View::Placed(false, [0; 14], desc);
            let found = Found { texture: Ok((hosted.clone(), [0; 10])), miss: None, clamped: false };
            let position = r.by_address.get(&u64::from(address)).and_then(|v| v.iter().position(|(h, _)| *h == slot));
            r.show(slot, &view, &found, position);
        };
        show(&mut registry, 1, 4096, 0, &first);
        show(&mut registry, 1, 4096, 1, &second);
        assert_eq!(registry.by_handle[&1].view[4], 1);
        assert_eq!(registry.by_address[&4096].len(), 1);
        assert!(Arc::ptr_eq(&registry.by_address[&4096][0].1, &second));
        assert_eq!(Arc::strong_count(&first), 1);
        show(&mut registry, 2, 4096, 0, &first);
        show(&mut registry, 1, 4096, 2, &first);
        assert_eq!(registry.by_handle[&1].view[4], 2);
        assert_eq!(collect_slots_showing(&[4096], &registry.by_address), [2, 1]);
        assert!(Arc::ptr_eq(&registry.by_address[&4096][1].1, &first));
        assert_eq!(Arc::strong_count(&second), 1);
        show(&mut registry, 1, 8192, 0, &first);
        assert_eq!(registry.by_address[&4096][0].0, 2);
        assert_eq!(registry.by_address[&8192][0].0, 1);
        registry.forget_slot(1);
        assert!(!registry.by_address.contains_key(&8192));
        assert_eq!(registry.by_handle.len(), 1);
    }
}

#[cfg(test)]
mod slots_showing_batch_tests {
    use std::collections::BTreeMap;

    use super::{Remakes, collect_slots_showing, distinct_drain_requests, distinct_handles};

    #[test]
    fn drain_requests_are_distinct_in_first_seen_order_only_within_one_drain() {
        // A forced level refresh takes precedence over a mirror of the same
        // slot (VODKA v0.7.7 7b81822).
        let mut mirrors = vec![5, 2, 5, 3];
        let mut remakes = vec![2, 7, 3, 7];
        distinct_drain_requests(&mut mirrors, &mut remakes);
        assert_eq!(mirrors, [5]);
        assert_eq!(remakes, [2, 7, 3]);

        let mut mirrors = vec![5, 2, 5, 3];
        let mut none = Vec::new();
        distinct_drain_requests(&mut mirrors, &mut none);
        assert_eq!(mirrors, [5, 2, 3]);
        assert!(none.is_empty());

        let mut mirrors = vec![5, 2, 5, 3];
        let mut remakes = vec![2, 7, 3, 7];
        distinct_handles(&mut mirrors, Some(&mut remakes));
        assert_eq!(mirrors, [5, 2, 3]);
        assert_eq!(remakes, [7]);

        let mut ordered = vec![0, 0, 4, 6, 6, 8];
        distinct_handles(&mut ordered, None);
        assert_eq!(ordered, [0, 4, 6, 8]);

        let mut next = vec![7, 5, 7];
        distinct_handles(&mut next, None);
        assert_eq!(next, [7, 5]);

        let mut burst = (0..6904).map(|i| i % 2048).collect::<Vec<u64>>();
        let mut more = vec![2047, 3072, 0, 4096, 3072];
        distinct_handles(&mut burst, Some(&mut more));
        assert!(burst.into_iter().eq(0..2048));
        assert_eq!(more, [3072, 4096]);
    }

    #[test]
    fn collects_distinct_slots_across_addresses_and_skips_duplicates() {
        let mut by_address: BTreeMap<u64, Vec<(u64, ())>> = BTreeMap::new();
        by_address.insert(0x1000, vec![(11, ()), (12, ())]);
        by_address.insert(0x2000, vec![(12, ()), (13, ())]);
        by_address.insert(0x3000, vec![(14, ())]);

        // Duplicate address 0x1000 and shared slot 12 are each emitted once,
        // preserving first-seen order; missing address 0x9999 is ignored.
        // (larpcity/larp#5399)
        let slots = collect_slots_showing(&[0x1000, 0x9999, 0x2000, 0x1000], &by_address);
        assert_eq!(slots, vec![11, 12, 13]);
        assert!(collect_slots_showing(&[], &by_address).is_empty());
    }

    #[test]
    fn remakes_iterate_in_order_and_open_a_batch_only_while_iterated() {
        let _guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let was = crate::w4::set_placed_srv_cache(true);
        let remakes = Remakes::new(vec![9, 4, 7], true);
        assert_eq!((remakes.len(), remakes.is_empty(), remakes.as_slice()), (3, false, &[9, 4, 7][..]));
        assert_eq!(crate::descriptor::drain_batch_open(), None);
        let mut iter = remakes.into_iter();
        assert_eq!(crate::descriptor::drain_batch_open(), Some((true, 3)));
        assert_eq!(iter.size_hint(), (3, Some(3)));
        assert_eq!(iter.by_ref().collect::<Vec<_>>(), [9, 4, 7]);
        drop(iter);
        assert_eq!(crate::descriptor::drain_batch_open(), None);
        let empty = Remakes::new(Vec::new(), false);
        assert!(empty.is_empty());
        assert_eq!(empty.into_iter().next(), None);
        assert_eq!(crate::descriptor::drain_batch_open(), None);
        // The lever off: iterated without a batch.
        crate::w4::set_placed_srv_cache(false);
        let iter = Remakes::new(vec![1, 2], false).into_iter();
        assert_eq!(crate::descriptor::drain_batch_open(), None);
        assert_eq!(iter.collect::<Vec<_>>(), [1, 2]);
        crate::w4::set_placed_srv_cache(was);
    }
}

#[cfg(test)]
mod filled_tests {
    use super::shown_from_levels;
    use super::{NEVER_READ, NONE_THERE};

    #[test]
    fn views_start_at_the_first_level_with_bytes() {
        // All there, or not read yet: the levels the view holds.
        assert_eq!(shown_from_levels(0, 0, 12), 0);
        assert_eq!(shown_from_levels(2, NEVER_READ, 12), 2);
        // Not even the smallest level: as before (nothing coarser to show).
        assert_eq!(shown_from_levels(2, NONE_THERE, 12), 2);
        // Finer levels lacking: from the first one with bytes.
        assert_eq!(shown_from_levels(0, 3, 12), 3);
        assert_eq!(shown_from_levels(2, 11, 12), 11);
        // Past the host texture's levels: as before.
        assert_eq!(shown_from_levels(2, 12, 12), 2);
    }
}

#[cfg(test)]
mod retention_tests {
    use super::*;

    #[test]
    fn workers_keep_only_small_scratch_after_a_large_read() {
        let workers: Vec<_> = (0..4).map(|_| std::thread::spawn(|| {
            let data = [0x5au8; 64];
            let runs = [(0, data.len() as u64)];
            for size in [WARM_READ * 8, data.len()] {
                let (bytes, missing) = with_runs(data.as_ptr() as u64, size, &runs, Reader::Thread, |read| {
                    assert_eq!(read.len(), size);
                    read[..data.len()].to_vec()
                });
                assert_eq!(bytes, data);
                assert_eq!(missing, 0);
                READ.with(|read| assert!(read.borrow().capacity() <= WARM_READ));
            }
        })).collect();
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    fn empty_object_drain_skips_lock_and_preserves_order_after_refill() {
        let batch = UploadBatch::new();
        let held = lock(&batch.items);
        assert!(batch.take().is_empty());
        drop(held);
        batch.push(10);
        batch.push(20);
        assert_eq!(batch.take(), [10, 20]);
        assert!(batch.take().is_empty());
        batch.push(30);
        assert_eq!(batch.take(), [30]);
    }

    #[test]
    fn concurrent_object_drains_lose_no_publications() {
        let batch = UploadBatch::new();
        let mut seen = Vec::new();
        std::thread::scope(|scope| {
            let producer = scope.spawn(|| {
                for i in 0..4096 {
                    batch.push(i);
                }
            });
            while !producer.is_finished() {
                seen.extend(batch.take());
                std::thread::yield_now();
            }
        });
        seen.extend(batch.take());
        assert!(seen.into_iter().eq(0..4096));
    }

    #[test]
    fn descriptor_only_events_require_a_drain() {
        let mut q = Queue::default();
        assert_eq!(q.drain_at(), u64::MAX);
        q.mirrors.push(7);
        assert_eq!(q.drain_at(), 0);
        q.mirrors.clear();
        q.remakes.push(9);
        assert_eq!(q.drain_at(), 0);
        q.remakes.clear();
        arena_tick(std::time::Instant::now());
        let now = std::time::Instant::now();
        q.last_cut = Some(now);
        assert_eq!(q.drain_at(), u64::MAX);
        assert_eq!(trim_at(None, SPARES), u64::MAX);
        assert_eq!(trim_at(Some(now), SPARES - 1), u64::MAX);
        let due = trim_at(Some(now), SPARES);
        assert!(arena_tick(now) < due);
        assert_eq!(arena_tick(now + ARENA_IDLE), due);
    }

    #[test]
    fn idle_arena_trimming_leaves_two_warm_buffers_and_live_cuts() {
        let cut = Arc::new(42);
        let mut arena = Some(cut.clone());
        assert!(trim_idle(&mut arena, SPARES - 1, ARENA_IDLE).is_none());
        assert!(trim_idle(&mut arena, SPARES, ARENA_IDLE - std::time::Duration::from_millis(1)).is_none());
        let retired = trim_idle(&mut arena, SPARES, ARENA_IDLE).unwrap();
        assert!(arena.is_none());
        assert!(Arc::ptr_eq(&retired, &cut));
        drop(retired);
        assert_eq!(Arc::strong_count(&cut), 1);
    }

    #[test]
    fn release_keeps_other_owners_and_clears_only_the_released_plane_range() {
        let mut objects = Objects::default();
        for address in [9, 10, 12, 20] {
            objects.filled.insert(address, Filled { owner: address as usize, told: true, ..Default::default() });
        }
        let video = |player, at| VideoSet { player, set: 2, planes: smallvec::smallvec![at] };
        assert!(!objects.video_set(video(1, 10)));
        assert!(objects.video_set(video(1, 10)));
        objects.video_set(video(2, 12));
        objects.video_set(video(3, 20));
        objects.open.insert(99, Open::default());
        objects.release_object(99, Some(10));
        assert!(objects.open.is_empty());
        assert!(objects.filled[&10].told);
        assert_eq!(objects.last_set.len(), 3);
        objects.release_object(10, Some(10));
        assert!(!objects.filled.contains_key(&10));
        assert_eq!(objects.last_set.len(), 2);
        objects.release_range(10, 20);
        assert_eq!(objects.filled.keys().copied().collect::<Vec<_>>(), [9, 20]);
        assert_eq!(objects.last_set.len(), 1);
        assert_eq!(objects.last_set[0].player, 3);
        for player in 4..1000 {
            objects.video_set(video(player, 0));
        }
        assert_eq!(objects.last_set.len(), 64);
    }
}

#[cfg(test)]
mod arena_tests {
    use super::{ARENA, SPARES, Short, ahead, short};

    #[test]
    fn failed_arena_creation_rechecks_space_and_permission_once() {
        use super::{Made, PLACEMENT, Want, make_upload, upload_then_with, with_queue};

        if super::registry_tests::run_isolated(
            "texevents::arena_tests::failed_arena_creation_rechecks_space_and_permission_once",
        ) {
            return;
        }
        let len = PLACEMENT + 1;
        for (shared, spare, allowed) in [
            (true, true, true),
            (true, false, true),
            (false, false, true),
            (true, true, false),
        ] {
            let mut other = make_upload(Want::Arena);
            let mut calls = 0;
            let result = upload_then_with(
                len,
                shared,
                |q| allowed || q.spares.is_empty(),
                |_, (_, at, _)| at,
                |want| {
                    assert!(matches!(want, Want::Arena));
                    calls += 1;
                    // Another maker finishes while this one is outside the lock.
                    let Some(Made::Arena(mut arena)) = other.take() else { panic!("missing arena") };
                    with_queue(|q| {
                        if spare {
                            assert!(q.keep_spare(arena).is_none());
                        } else {
                            arena.used = ARENA - 2 * PLACEMENT;
                            q.arena = Some(arena);
                        }
                    });
                    None
                },
            );
            assert_eq!(calls, 1);
            let start = if spare { 0 } else { ARENA - 2 * PLACEMENT };
            assert_eq!(result, allowed.then_some(start));
            let q = with_queue(std::mem::take);
            assert!(!q.making);
            assert_eq!(q.spares.len(), usize::from(!allowed));
            assert_eq!(q.arena.map(|a| a.used), allowed.then_some(start + 2 * PLACEMENT));
        }

        let mut calls = 0;
        let miss = upload_then_with(len, true, |_| true, |_, _| (), |_| {
            calls += 1;
            assert_eq!(calls, 1, "do not retry allocation");
            None
        });
        assert_eq!(miss, None);
        assert_eq!(calls, 1);
        assert!(!with_queue(|q| q.making));
    }

    #[test]
    fn dedicated_uploads_bypass_an_in_progress_arena() {
        use super::{OWN_UPLOAD, Queue, Want};
        let mut q = Queue { making: true, ..Queue::default() };
        assert!(matches!(q.cut(OWN_UPLOAD, None), Err(Want::Arena)));
        let len = OWN_UPLOAD + 1;
        assert!(matches!(q.cut(len, None), Err(Want::Own(n)) if n == len));
        assert!(q.making);
    }

    #[test]
    fn a_cut_short_of_room_takes_a_spare_then_waits_then_makes() {
        // A spare first, whoever is making.
        assert_eq!(short(1, false, false), Short::Spare);
        assert_eq!(short(2, true, true), Short::Spare);
        // No spare and another making one: wait for it.
        assert_eq!(short(0, true, false), Short::Wait);
        // Nobody making, or waited out: make it.
        assert_eq!(short(0, false, false), Short::Make);
        assert_eq!(short(0, true, true), Short::Make);
    }

    #[test]
    fn early_ahead_asks_at_a_quarter_and_tops_the_spares_up() {
        assert!(!ahead(None, 0, false), "the first arena is the first cut's");
        assert!(!ahead(Some(0), 0, false));
        assert!(!ahead(Some(ARENA / 4), 0, false));
        assert!(ahead(Some(ARENA / 4 + 512), 0, false), "past a quarter");
        // A spare short of the target is made again at once, however little
        // of the current arena is cut (a spare was just installed).
        assert!(ahead(Some(0), SPARES - 1, false));
        assert!(!ahead(Some(ARENA), SPARES, false), "spares full");
        assert!(!ahead(Some(ARENA), 0, true), "one is being made");
        assert!(!ahead(Some(0), SPARES - 1, true), "one is being made");
    }
}

#[cfg(test)]
mod object_dedup_tests {
    use super::*;

    /// A copy into subresource `sub`, a square of `width` texels, from
    /// upload offset `offset`.
    fn copy(sub: u32, width: u32, offset: u64) -> ObjectCopy {
        let mut at = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: offset, ..Default::default() };
        at.Footprint.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
        (at.Footprint.Width, at.Footprint.Height, at.Footprint.Depth) = (width, width, 1);
        at.Footprint.RowPitch = width * 4;
        (sub, at)
    }

    /// (texture, copies), in recording order.
    fn run(uploads: &mut Vec<(u32, Vec<ObjectCopy>)>) {
        drop_overwritten_copies(uploads, |a, b| a.0 == b.0, |u| &mut u.1);
    }

    fn offsets(uploads: &[(u32, Vec<ObjectCopy>)]) -> Vec<(u32, Vec<(u32, u64)>)> {
        uploads.iter().map(|(t, c)| (*t, c.iter().map(|(s, at)| (*s, at.Offset)).collect())).collect()
    }

    #[test]
    fn a_whole_rewrite_of_the_same_destination_drops_only_the_earlier_copy() {
        let mut uploads = vec![
            (1, vec![copy(0, 64, 0), copy(1, 32, 100)]),
            (1, vec![copy(0, 64, 200)]),
        ];
        run(&mut uploads);
        assert_eq!(offsets(&uploads), [(1, vec![(1, 100)]), (1, vec![(0, 200)])]);
    }

    #[test]
    fn an_upload_left_with_no_copy_goes() {
        let mut uploads = vec![(1, vec![copy(0, 64, 0)]), (1, vec![copy(0, 64, 10)]), (1, vec![copy(0, 64, 20)])];
        run(&mut uploads);
        assert_eq!(offsets(&uploads), [(1, vec![(0, 20)])]);
    }

    #[test]
    fn other_textures_between_or_other_extents_keep_every_copy() {
        // Texture 2 (which may share texture 1's memory) between them.
        let mut between = vec![(1, vec![copy(0, 64, 0)]), (2, vec![copy(0, 64, 10)]), (1, vec![copy(0, 64, 20)])];
        let expected = offsets(&between);
        run(&mut between);
        assert_eq!(offsets(&between), expected);
        // Another subresource, or a footprint of another extent, is not the
        // same destination.
        let mut other = vec![(1, vec![copy(0, 64, 0)]), (1, vec![copy(1, 64, 10), copy(0, 32, 20)])];
        let expected = offsets(&other);
        run(&mut other);
        assert_eq!(offsets(&other), expected);
    }

    #[test]
    fn within_one_upload_the_last_write_wins() {
        let mut seen = BTreeSet::new();
        let mut copies = vec![copy(0, 64, 0), copy(1, 64, 10), copy(0, 64, 20)];
        retain_object_copies(&mut copies, &mut seen);
        assert_eq!(copies.iter().map(|c| c.1.Offset).collect::<Vec<_>>(), [10, 20]);
    }

    #[test]
    fn object_copies_keep_distinct_subresources() {
        let mut seen = BTreeSet::new();
        let row = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut earlier = vec![(0, row), (1, row)];
        retain_object_copies(&mut vec![(1, row)], &mut seen);
        retain_object_copies(&mut earlier, &mut seen);
        assert_eq!(earlier.len(), 1);
        assert_eq!(earlier[0].0, 0);
    }
}

#[cfg(test)]
mod w5a_tests {
    use super::*;

    fn lingering(number: u64, since: u64) -> Lingering {
        Lingering {
            number,
            since,
            stamp: 0,
            handle: 0x1000,
            hosted: Arc::new(Hosted::described(Default::default(), [0; 14], MIP_HANDLE)),
        }
    }

    #[test]
    fn linger_waits_for_the_swap_chain_buffers() {
        assert_eq!(linger_frames_for(2), 3);
        assert_eq!(linger_frames_for(3), 3, "triple buffering lingers three frames");
        assert_eq!(linger_frames_for(4), 4);
    }

    /// W5A: the linger stamps only once its frames are by and nothing is
    /// queued ahead, with the submission after the last started, and is
    /// over only once that one has finished: never in the call that stamps.
    #[test]
    fn linger_is_two_phase_and_waits_for_queued_submissions() {
        let wait = linger_frames_for(3);
        let mut one = lingering(5, 10);
        // Frames not by yet, on a quick card: not stamped, not over.
        for frame in 10..10 + wait {
            assert!(!one.step(frame, 50, 50, wait, true));
            assert_eq!(one.stamp, 0);
        }
        // Submit-ahead busy (submissions queued, not counted): no stamp,
        // however long, however far `number` has finished.
        for frame in 10 + wait..30 {
            assert!(!one.step(frame, 50, 50, wait, false));
            assert_eq!(one.stamp, 0);
        }
        // The stamp is past everything started: not over in its own call.
        assert!(!one.step(30, 50, 50, wait, true));
        assert_eq!(one.stamp, 51);
        // A later stamp never replaces it.
        assert!(!one.step(31, 60, 50, wait, true));
        assert_eq!(one.stamp, 51);
        assert!(one.step(31, 60, 51, wait, false), "over once 51 has finished, stamping allowed or not");
    }

    #[test]
    fn linger_stamp_never_precedes_its_submission() {
        // Heard of at the drain ahead of submission 9, while `started` still
        // reads 7: the stamp is 9 at least.
        let mut one = lingering(9, 0);
        assert!(!one.step(10, 7, 8, 3, true));
        assert_eq!(one.stamp, 9);
        assert!(one.step(10, 9, 9, 3, true));
    }

    /// A1 (larp-more-better v0.6.1): passes begin past where the last one
    /// stopped and wrap, so entries at high addresses are looked at although
    /// more low ones than a pass takes never complete.
    #[test]
    fn lacking_watch_rotates_past_low_addresses_that_never_complete() {
        let mut watch = LackingWatch::new();
        for address in 0..10u64 {
            assert_eq!(watch.insert(address * 0x1000, 1), address as usize + 1);
        }
        // Inserting again keeps the first frame.
        watch.insert(0, 99);
        assert_eq!(watch.entries[&0], 1);
        let first = watch.take_batch(4);
        assert_eq!(first, [(0, false), (0x1000, false), (0x2000, false), (0x3000, false)]);
        assert_eq!(watch.commit_scan(Some(0x3000), &[]), 10);
        let second = watch.take_batch(4);
        assert_eq!(second.iter().map(|b| b.0).collect::<Vec<_>>(), [0x4000, 0x5000, 0x6000, 0x7000]);
        watch.commit_scan(Some(0x7000), &[0x5000]);
        // Wraps to the lowest after the highest.
        let third = watch.take_batch(4);
        assert_eq!(third, [(0x8000, false), (0x9000, false), (0, true), (0x1000, true)]);
        // A pass cut short resumes after the last looked at.
        watch.commit_scan(Some(0x8000), &[]);
        assert_eq!(watch.take_batch(1), [(0x9000, false)]);
        // Every entry is looked at within ceil(n / batch) passes, from anywhere.
        let mut seen = BTreeSet::new();
        for _ in 0..3 {
            let batch = watch.take_batch(4);
            let last = batch.last().map(|b| b.0);
            seen.extend(batch.into_iter().map(|b| b.0));
            watch.commit_scan(last, &[]);
        }
        assert_eq!(seen.len(), 9);
        // Complete: out, with the frames it waited.
        assert_eq!(watch.complete(0x9000, 11), Some((10, 8)));
        assert_eq!(watch.complete(0x9000, 11), None);
        let all: Vec<u64> = watch.entries.keys().copied().collect();
        assert_eq!(watch.commit_scan(None, &all), 0);
        assert!(watch.cursor.is_none());
        assert!(watch.take_batch(4).is_empty());
    }

    #[test]
    fn watch_batch_grows_with_the_backlog_within_bounds() {
        assert_eq!(watch_batch(0), 0);
        assert_eq!(watch_batch(100), 100);
        assert_eq!(watch_batch(512), WATCH_MOST_MIN);
        assert_eq!(watch_batch(1000), 500);
        assert_eq!(watch_batch(100_000), WATCH_MOST_MAX);
    }
}

#[cfg(test)]
mod wave6j_tests {
    use super::{StagingPool, default_bound_mb, parse_bink_pool, parse_upload_bound_mb, video_pool_bucket};

    const GIB: u64 = 1 << 30;

    #[test]
    fn upload_bound_drops_to_128_mib_on_cards_under_10_gib_or_16_gib_of_ram() {
        assert_eq!(default_bound_mb(Some(16 * GIB), Some(64 * GIB)), 256, "RTX 4080, 64 GB");
        assert_eq!(default_bound_mb(Some(8 * GIB), Some(64 * GIB)), 128);
        assert_eq!(default_bound_mb(Some(16 * GIB), Some(16 * GIB)), 128);
        assert_eq!(default_bound_mb(None, None), 256);
        assert_eq!(default_bound_mb(Some(0), Some(0)), 256, "unknown is not small");
        assert_eq!(parse_upload_bound_mb(None, 256), 256);
        assert_eq!(parse_upload_bound_mb(Some(" 512 "), 256), 512);
        assert_eq!(parse_upload_bound_mb(Some("16"), 256), 64);
        assert_eq!(parse_upload_bound_mb(Some("9999"), 256), 1024);
        assert_eq!(parse_upload_bound_mb(Some("junk"), 128), 128);
    }

    #[test]
    fn bink_pool_switch_and_buckets() {
        assert!(parse_bink_pool(None));
        assert!(parse_bink_pool(Some("1")));
        assert!(!parse_bink_pool(Some("0")));
        assert!(!parse_bink_pool(Some(" off ")));
        assert_eq!(video_pool_bucket(0), None);
        assert_eq!(video_pool_bucket(1), Some(64 << 10));
        assert_eq!(video_pool_bucket(512 * 512), Some(256 << 10));
        assert_eq!(video_pool_bucket((1920 * 1080 * 3) / 2), Some(4 << 20));
        assert_eq!(video_pool_bucket((4 << 20) + 1), None);
    }

    #[test]
    fn a_pooled_staging_buffer_is_reused_only_after_its_submission_finished() {
        let mut pool: StagingPool<u32> = StagingPool::new(3, 3 << 20);
        assert!(pool.insert(1 << 20, 1, 0));
        // Busy while its upload waits for a submission, whatever has finished.
        assert!(pool.try_acquire(1 << 20, u64::MAX).is_none());
        // Handed to the submission being made: busy until number 7 finished.
        pool.sent(|&b| b == 1, 7);
        assert!(pool.try_acquire(1 << 20, 6).is_none());
        assert!(pool.try_acquire(2 << 20, 7).is_none(), "another bucket");
        assert_eq!(pool.try_acquire(1 << 20, 7).copied(), Some(1));
        // Taken again: busy until sent again.
        assert!(pool.try_acquire(1 << 20, 100).is_none());
        // A plane not uploaded after all is idle at once.
        pool.sent(|&b| b == 1, 0);
        assert_eq!(pool.try_acquire(1 << 20, 0).copied(), Some(1));
    }

    #[test]
    fn the_pool_stays_in_its_bounds_and_evicts_only_idle_buffers() {
        let mut pool: StagingPool<u32> = StagingPool::new(2, 4 << 20);
        assert!(pool.insert(2 << 20, 1, 0));
        assert!(pool.insert(2 << 20, 2, 0));
        // Both busy: a third is not pooled (used once), nothing evicted.
        assert!(!pool.insert(1 << 20, 3, 0));
        assert_eq!(pool.entries.len(), 2);
        pool.sent(|&b| b == 1, 5);
        assert!(!pool.insert(1 << 20, 3, 4), "still in flight at 4");
        assert!(pool.insert(1 << 20, 3, 5), "idle at 5: evicted for the new one");
        assert_eq!(pool.entries.len(), 2);
        assert_eq!(pool.total_bytes, 3 << 20);
        assert!(pool.entries.iter().all(|e| e.buf != 1));
    }
}

#[cfg(test)]
mod overlap_scan_tests {
    use super::*;

    // One linear RGBA8 64x64 level, no host resource or device required.
    const KEY: [u32; 14] = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];

    fn shape_len() -> u64 {
        make_shape(&KEY, 0, true).unwrap().len
    }

    #[test]
    fn mip_footprints_cache_only_successful_queries_per_shape_and_subresource() {
        let mut key = KEY;
        key[7] = 0x20001; // two levels
        let shape = make_shape(&key, 0, true).unwrap();
        let part = |n| Some((Default::default(), 4, 12, n));
        assert!(shape.mip_footprint(0, || None).is_none());
        assert_eq!(shape.mip_footprint(0, || part(780)).unwrap().3, 780);
        assert_eq!(shape.mip_footprint(1, || part(518)).unwrap().3, 518);
        for (sub, bytes) in [(0, 780), (1, 518)] {
            let (f, rows, row_bytes, total) = shape.mip_footprint(sub, || panic!("already queried")).unwrap();
            assert_eq!((f.Offset, rows, row_bytes, total), (0, 4, 12, bytes));
        }
        let other = make_shape(&KEY, 0, true).unwrap();
        assert_eq!(other.mip_footprint(0, || part(1024)).unwrap().3, 1024);
    }

    fn registry_at(addresses: &[u64]) -> Registry {
        let shape = Arc::new(make_shape(&KEY, 0, true).unwrap());
        let mut r = Registry::default();
        for (serial, &at) in addresses.iter().enumerate() {
            let hosted = Arc::new(Hosted::described(Default::default(), KEY, MIP_HANDLE));
            hosted.enter();
            r.entries.insert(at, Entry {
                key: KEY, first: 0, serial: serial as u64 + 1, kind: NEW, shape: shape.clone(), hosted,
                hash: None, frame: 0,
                #[cfg(feature = "diagnostics")]
                chain: Default::default(),
            });
        }
        r
    }

    #[test]
    fn each_meeting_visits_what_meeting_lists_in_order() {
        let (base, len) = (0x10_0000, shape_len());
        let r = registry_at(&[base - len / 2, base + len / 4, base + 3 * len, base + 9 * len]);
        for (start, end) in [(base, base + len), (base, base + 1), (base + 2 * len, base + 4 * len), (0, u64::MAX)] {
            let mut seen = Vec::new();
            r.each_meeting(start, end, |a, e| {
                assert_eq!(e.key, KEY);
                seen.push(a);
            });
            assert_eq!(seen, r.meeting(start, end));
        }
        assert_eq!(r.meeting(base, base + len), [base - len / 2, base + len / 4]);
        assert!(r.meeting(base + 5 * len, base + 6 * len).is_empty());
    }

    #[test]
    fn a_placement_meeting_only_its_own_entry_has_no_overlap() {
        let (base, len) = (0x20_0000, shape_len());
        let r = registry_at(&[base, base + len / 2, base + 4 * len]);
        // Its own entry and one other.
        let both = overlapping(&r, base, len);
        assert!(both.any());
        #[cfg(feature = "diagnostics")]
        assert_eq!(both.list, [(base + len / 2, 2)]);
        // Only its own entry (the common refill): nothing, nothing allocated.
        let own = overlapping(&r, base + 4 * len, len);
        assert!(!own.any());
        #[cfg(feature = "diagnostics")]
        assert_eq!(own.list.capacity(), 0);
        // A new address whose range reaches an entry after it.
        assert!(overlapping(&r, base - len / 2, len).any());
        // Clear of every entry.
        assert!(!overlapping(&r, base + 8 * len, len).any());
        // A zero length still meets what starts at its address.
        assert!(!overlapping(&r, base, 0).any());
    }

    #[test]
    fn shape_churn_bounds_negative_entries_and_releases_only_cache_ownership() {
        let cache = Mutex::new(ShapeCache::default());
        let key = [3, 0, 0, 0, 48, 0, 48, 0x10001, 28, 1, 0, 1, 0, 0];
        let id = (key, 0, true);
        let live = cache_shape(&cache, id, make_shape(&key, 0, true).map(Arc::new)).unwrap();
        assert!(Arc::ptr_eq(&live, &cache_shape(&cache, id, None).unwrap()));
        for first in 1..=MAX_SHAPES as u32 {
            assert!(cache_shape(&cache, (key, first, true), None).is_none());
        }
        let cache = cache.lock().unwrap();
        assert_eq!(cache.entries.len(), MAX_SHAPES);
        assert_eq!(cache.order.len(), MAX_SHAPES);
        assert!(!cache.entries.contains_key(&id));
        assert_eq!(Arc::strong_count(&live), 1);
        assert_eq!(live.base, 0);
    }

    #[test]
    fn concurrent_shape_misses_share_one_cached_arc() {
        // A description no other test caches: 48x48.
        let key = [3, 0, 0, 0, 48, 0, 48, 0x10001, 28, 1, 0, 1, 0, 0];
        let start = Arc::new(std::sync::Barrier::new(8));
        let made: Vec<Arc<Shape>> = (0..8)
            .map(|_| {
                let start = start.clone();
                std::thread::spawn(move || {
                    start.wait();
                    shape(&key, 0, true).unwrap()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect();
        let cached = shape(&key, 0, true).unwrap();
        assert!(made.iter().all(|s| Arc::ptr_eq(s, &cached)));
    }
}
