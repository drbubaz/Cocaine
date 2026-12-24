// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
//! Small device-local overwrite-before-read buffers placed together in 4 MiB
//! heaps (`LARP_CARD_POOL`, on by default; `0` disables).
//!
//! Every committed resource in device-local memory costs 256 KiB of VRAM on
//! AMD (and a kernel paging call on all GPUs) even for a 256-byte indirect
//! budget or a few-dozen-byte piece-hash buffer. Packing buffers <= 256 KiB
//! that are always written before read into 4 MiB heaps (64 KiB slots) with
//! refcount-gated reclamation avoids both VRAM bloat and kernel alloc churn.
//!
//! Buffers that rely on OS zero-initialization (title buffer copies that may
//! be read unwritten) do NOT use this pool.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// Bytes of one heap.
const BLOCK: u64 = 4 << 20;
/// Bytes of one slot: a buffer's placement alignment.
const SLOT: u64 = 64 << 10;
/// Slots in a block: one bit each in [`Block::used`].
const SLOTS: u32 = (BLOCK / SLOT) as u32;
/// Largest buffer placed here (four slots = 256 KiB).
pub(crate) const MOST: u64 = 256 << 10;
const _: () = assert!(SLOTS == u64::BITS && MOST == 4 * SLOT);
/// Free slots are reclaimed at most this often unless room is needed.
const RECLAIM_EVERY: std::time::Duration = std::time::Duration::from_secs(1);

struct Reservation {
    heap: ID3D12Heap,
    first: u32,
    block: usize,
}

struct Block {
    heap: ID3D12Heap,
    used: u64,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Block {}

#[derive(Default)]
struct Pool {
    blocks: Vec<Block>,
    /// Pool reference, block and occupied bits. Reclamation scans every
    /// entry and never looks up a resource by pointer.
    live: Vec<(ID3D12Resource, usize, u64)>,
    reclaimed: Option<std::time::Instant>,
}
// SAFETY: D3D12 resources and heaps are free-threaded.
unsafe impl Send for Pool {}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// Whether small overwrite-before-read device-local buffers use the pool
/// (`LARP_CARD_POOL=0` disables).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_CARD_POOL")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// The bits of `n` slots from `first`.
fn mask(first: u32, n: u32) -> u64 {
    (if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }) << first
}

/// One bit per legal start. Prefer an exact hole over splitting a longer
/// run. Otherwise take the low edge so the remainder stays contiguous.
fn placement(used: u64, n: u32) -> Option<u32> {
    debug_assert!((1..=4).contains(&n));
    let free = !used;
    let pairs = free & (free >> 1);
    let starts = match n {
        1 => free,
        2 => pairs,
        3 => pairs & (free >> 2),
        _ => pairs & (pairs >> 2),
    };
    if starts == 0 {
        return None;
    }
    let exact = starts & !(free << 1) & !(free >> n);
    Some(if exact != 0 { exact } else { starts }.trailing_zeros())
}

// Search backwards to preserve the last-block tie break. A fit with
// exactly n free slots is unbeatable, even if earlier blocks also fit.
fn fullest_fit(used: impl DoubleEndedIterator<Item = u64> + ExactSizeIterator, n: u32) -> Option<(usize, u32)> {
    let mut best = None;
    for (index, bits) in used.enumerate().rev() {
        if bits == u64::MAX {
            continue;
        }
        let occupied = bits.count_ones();
        if best.is_some_and(|(score, _, _)| score >= occupied) {
            continue;
        }
        if let Some(first) = placement(bits, n) {
            if occupied == SLOTS - n {
                return Some((index, first));
            }
            best = Some((occupied, index, first));
        }
    }
    best.map(|(_, index, first)| (index, first))
}

impl Pool {
    /// Reclaims slots whose buffer only the pool still references.
    fn reclaim(&mut self) {
        self.reclaimed = Some(std::time::Instant::now());
        let blocks = &mut self.blocks;
        self.live.retain(|(buffer, block, bits)| {
            if crate::host::references(buffer) <= 1 {
                blocks[*block].used &= !bits;
                false
            } else {
                true
            }
        });
    }

    /// Fullest fitting block so sparse blocks drain and can be freed.
    fn room(&self, n: u32) -> Option<(usize, u32)> {
        fullest_fit(self.blocks.iter().map(|b| b.used), n)
    }

    /// Drops empty blocks beyond `keep_empty` and remaps `live` block indices.
    fn trim_empty(&mut self, keep_empty: usize) -> Vec<ID3D12Heap> {
        self.reclaim();
        if self.blocks.iter().filter(|b| b.used == 0).nth(keep_empty).is_none() {
            return Vec::new();
        }
        let mut kept_empty = 0usize;
        let mut remap = vec![usize::MAX; self.blocks.len()];
        let mut new_blocks = Vec::with_capacity(self.blocks.len());
        let mut dropped = Vec::new();
        for (old_idx, block) in self.blocks.drain(..).enumerate() {
            if block.used == 0 {
                if kept_empty < keep_empty {
                    kept_empty += 1;
                    remap[old_idx] = new_blocks.len();
                    new_blocks.push(block);
                } else {
                    dropped.push(block.heap);
                }
            } else {
                remap[old_idx] = new_blocks.len();
                new_blocks.push(block);
            }
        }
        self.blocks = new_blocks;
        if !dropped.is_empty() {
            for (_, block_idx, _) in &mut self.live {
                *block_idx = remap[*block_idx];
            }
        }
        dropped
    }

    /// Reserves `n` contiguous slots in an existing block, returning the
    /// cloned owning heap and the starting slot index so `CreatePlacedResource`
    /// can run outside `POOL` (#100). Reserved bits keep both concurrent callers
    /// and `trim_empty` away from the block until committed or rolled back.
    fn reserve_existing(&mut self, n: u32) -> Option<Reservation> {
        let due = self.reclaimed.is_none_or(|t| t.elapsed() >= RECLAIM_EVERY);
        if due {
            self.reclaim();
        }
        if let Some(slot) = self.try_reserve(n) {
            return Some(slot);
        }
        if due || self.live.is_empty() {
            return None;
        }
        self.reclaim();
        self.try_reserve(n)
    }

    fn try_reserve(&mut self, n: u32) -> Option<Reservation> {
        let (block, first) = self.room(n)?;
        self.blocks[block].used |= mask(first, n);
        Some(Reservation { heap: self.blocks[block].heap.clone(), first, block })
    }

    fn adopt_heap_and_reserve(&mut self, heap: ID3D12Heap, n: u32) -> (Reservation, Option<ID3D12Heap>) {
        // Already reclaimed on the miss. Check for a racing allocation
        // that added room while CreateHeap ran outside the lock.
        if let Some(existing) = self.try_reserve(n) {
            return (existing, Some(heap));
        }
        crate::hostmem::heap_of_pieces(crate::hostmem::Place::Card, BLOCK);
        let reserved_heap = heap.clone();
        self.blocks.push(Block { heap, used: mask(0, n) });
        if self.blocks.len() % 16 == 1 {
            let used: u64 = self.blocks.iter().map(|b| u64::from(b.used.count_ones()) * SLOT).sum();
            tracing::debug!(
                blocks = self.blocks.len(),
                mb = (self.blocks.len() as u64 * BLOCK) >> 20,
                used_mb = used >> 20,
                buffers = self.live.len(),
                "small device-local buffers: added pool heap (LARP_CARD_POOL)"
            );
        }
        (Reservation { heap: reserved_heap, first: 0, block: self.blocks.len() - 1 }, None)
    }

    fn find_block_by_raw(&self, heap_raw: usize, hint: usize) -> Option<usize> {
        // The reservation pins the heap, but trimming can shift its index.
        if self.blocks.get(hint).is_some_and(|b| b.heap.as_raw() as usize == heap_raw) {
            return Some(hint);
        }
        self.blocks.iter().position(|b| b.heap.as_raw() as usize == heap_raw)
    }

    fn commit_reservation(&mut self, slot: &Reservation, n: u32, buffer: ID3D12Resource) -> ID3D12Resource {
        if let Some(block) = self.find_block_by_raw(slot.heap.as_raw() as usize, slot.block) {
            self.live.push((buffer.clone(), block, mask(slot.first, n)));
        }
        buffer
    }

    fn release_reservation(&mut self, slot: &Reservation, n: u32) {
        if let Some(block) = self.find_block_by_raw(slot.heap.as_raw() as usize, slot.block) {
            self.blocks[block].used &= !mask(slot.first, n);
        }
    }
}

fn create_pool_heap(device: &ID3D12Device) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: BLOCK,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    let _driver = larp_tracy::zone!("driver: a heap made (small card buffers)");
    // SAFETY: plain creation of a device-local heap outside `POOL`.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        tracing::warn!(error = %e, "card_pool: no heap for small buffers; falling back to committed");
        return None;
    }
    let heap = heap?;
    crate::host::name(&heap, || "small device-local buffer pool".into());
    crate::residency::set_heap(device, &heap, crate::residency::Priority::Elevated);
    Some(heap)
}

/// Reclaims dropped buffers and retires empty 4 MiB heaps beyond `keep_empty`.
pub(crate) fn trim(keep_empty: usize) {
    let (dropped, remaining) = {
        let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return;
        };
        let dropped = pool.trim_empty(keep_empty);
        (dropped, pool.blocks.len())
    };
    if !dropped.is_empty() {
        let freed_mb = (dropped.len() as u64 * BLOCK) >> 20;
        tracing::debug!(
            freed_blocks = dropped.len(),
            freed_mb,
            remaining_blocks = remaining,
            remaining_mb = (remaining as u64 * BLOCK) >> 20,
            "small device-local buffers: empty heaps returned (LARP_CARD_POOL)"
        );
        for heap in dropped {
            crate::hostmem::heap_of_pieces_gone(crate::hostmem::Place::Card, BLOCK);
            crate::host::retire(heap);
        }
    }
}

/// A device-local UAV buffer of `size` bytes placed in a shared 4 MiB heap,
/// starting in `D3D12_RESOURCE_STATE_COMMON` (contents undefined/recycled);
/// returns `None` if disabled, > `MOST`, or creation fails.
pub(crate) fn buffer(device: &ID3D12Device, size: u64) -> Option<ID3D12Resource> {
    if !on() || size == 0 || size > MOST {
        return None;
    }
    let n = size.div_ceil(SLOT) as u32;
    let reserved = {
        let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
        guard.get_or_insert_with(Pool::default).reserve_existing(n)
    };
    let reservation = match reserved {
        Some(slot) => slot,
        None => {
            // Create the new 4 MiB heap without holding `POOL` (#100).
            let new_heap = create_pool_heap(device)?;
            let (slot, redundant) = {
                let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .get_or_insert_with(Pool::default)
                    .adopt_heap_and_reserve(new_heap, n)
            };
            // Drop any redundant heap outside `POOL`; nothing ever bound it.
            drop(redundant);
            slot
        }
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a buffer at a 64 KiB multiple of a buffer heap, inside it, over
    // slots exclusively reserved above while `POOL` is not held (#100).
    let made = unsafe {
        device.CreatePlacedResource(
            &reservation.heap,
            u64::from(reservation.first) * SLOT,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )
    };
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let pool = guard.get_or_insert_with(Pool::default);
    match made.as_ref().ok().and(buffer) {
        Some(buffer) => Some(pool.commit_reservation(&reservation, n, buffer)),
        None => {
            if let Err(e) = made {
                tracing::warn!(error = %e, size, "card_pool: CreatePlacedResource failed; falling back to committed");
            }
            pool.release_reservation(&reservation, n);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_cover_the_slots_asked() {
        assert_eq!(mask(0, 1), 1);
        assert_eq!(mask(3, 2), 0b11000);
        assert_eq!(mask(0, 64), u64::MAX);
        assert_eq!(mask(60, 4), 0xf << 60);
    }

    #[test]
    fn exact_holes_preserve_room_for_larger_bursts() {
        let mut used = !(mask(0, 4) | mask(12, 2) | mask(63, 1));
        for (n, expected) in [(1, 63), (2, 12), (4, 0)] {
            let first = placement(used, n).unwrap();
            assert_eq!(first, expected);
            used |= mask(first, n);
        }
        assert_eq!(used, u64::MAX);
        assert_eq!(placement(used, 1), None);
    }

    #[test]
    fn placement_matches_run_search_at_both_heap_edges() {
        for bits in 0..=255u64 {
            for used in [!bits, !(bits << 56), bits * 0x0101_0101_0101_0101] {
                for n in 1..=4 {
                    let mut fits = (0..=SLOTS - n).filter(|&i| used & mask(i, n) == 0);
                    let exact = fits.clone().find(|&i| {
                        (i == 0 || used & mask(i - 1, 1) != 0)
                            && (i + n == SLOTS || used & mask(i + n, 1) != 0)
                    });
                    assert_eq!(placement(used, n), exact.or_else(|| fits.next()));
                }
            }
        }
    }

    #[test]
    fn fullest_fit_preserves_last_tie_and_skips_fragmented_blocks() {
        let masks = [0, !0b1111, !0b111100, !0b101, u64::MAX];
        assert_eq!(fullest_fit(masks.into_iter(), 2), Some((2, 2)));
        assert_eq!(fullest_fit(masks.into_iter(), 1), Some((3, 0)));
        assert_eq!(fullest_fit(masks.into_iter(), 4), Some((2, 2)));
        assert_eq!(fullest_fit([u64::MAX].into_iter(), 1), None);
    }

    #[test]
    fn room_finds_runs_of_free_slots() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let mut pool = Pool::default();
        assert_eq!(pool.room(1), None, "no blocks");
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        unsafe { host.device.CreateHeap(&desc, &mut heap) }.unwrap();
        pool.blocks.push(Block {
            heap: heap.unwrap(),
            used: 0b1011,
        });
        assert_eq!(pool.room(1), Some((0, 2)));
        assert_eq!(pool.room(2), Some((0, 4)));
        pool.blocks[0].used = u64::MAX >> 1;
        assert_eq!(pool.room(1), Some((0, 63)));
        assert_eq!(pool.room(2), None);
    }

    #[test]
    fn a_slot_is_taken_again_only_when_nothing_holds_its_buffer() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !on() {
            assert!(buffer(&host.device, 256).is_none());
            return;
        }
        let at = |r: &ID3D12Resource| unsafe { r.GetGPUVirtualAddress() };
        let held = buffer(&host.device, 64 << 10).expect("placed");
        let place = at(&held);
        let others: Vec<_> = (0..200).map(|_| buffer(&host.device, 256).expect("placed")).collect();
        assert!(others.iter().all(|o| at(o) != place));
        drop(others);
        drop(held);
        let mut guard = POOL.lock().unwrap();
        guard.as_mut().unwrap().reclaim();
        let used_bytes: u64 = guard
            .as_ref()
            .unwrap()
            .blocks
            .iter()
            .map(|b| u64::from(b.used.count_ones()) * SLOT)
            .sum();
        drop(guard);
        assert!(used_bytes < 200 * SLOT);
    }

    #[test]
    fn reserved_slot_survives_trim_empty_and_can_be_rolled_back() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let mut pool = Pool::default();
        let h0 = create_pool_heap(&host.device).expect("heap 0");
        let h1 = create_pool_heap(&host.device).expect("heap 1");
        pool.blocks.push(Block { heap: h0, used: 0 });
        let h1_raw = h1.as_raw() as usize;
        pool.blocks.push(Block { heap: h1, used: 0 });
        // Reserve in block 1 while block 0 is empty, then trim block 0.
        pool.blocks[1].used |= mask(4, 2);
        assert_eq!(pool.find_block_by_raw(h1_raw, 1), Some(1));
        assert_eq!(pool.find_block_by_raw(h1_raw, 0), Some(1));
        let dropped = pool.trim_empty(0);
        assert_eq!(dropped.len(), 1);
        assert_eq!(pool.blocks.len(), 1);
        assert_eq!(pool.find_block_by_raw(h1_raw, 1), Some(0));
        assert_eq!(pool.blocks[0].used, mask(4, 2));
        // Rollback clears the reserved bits even after block index shifted 1 -> 0.
        let reservation = Reservation { heap: pool.blocks[0].heap.clone(), first: 4, block: 1 };
        pool.release_reservation(&reservation, 2);
        assert_eq!(pool.blocks[0].used, 0);
    }
}
