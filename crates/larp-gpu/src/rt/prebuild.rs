//! The host device's `GetRaytracingAccelerationStructurePrebuildInfo` answers,
//! kept by input shape (`LARP_RT_BATCH_OPT` and `LARP_OPT_RT_PREBUILD_MEMO`,
//! both on by default): the title's prebuild of a structure, the build of it,
//! and every rebuild of the same shape after ask the driver once.
//!
//! Bounded to [`PREBUILD_KEPT_MOST`] shapes (a CLOCK keeps the ones in use) and
//! kept for one device: another device, a removed device or a zero answer is
//! asked directly and never kept. Diagnostics builds ask the driver again on
//! one hit in [`VALIDATE_EVERY`] and stop keeping answers if it disagrees.
//!
//! Adapted from VODKA v0.8.0 (`rt/prebuild.rs`) / larp-more-better v0.6.3
//! (`rt/opt.rs`), GPL-3.0-or-later.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

type Inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS;
type Info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO;

/// Shapes kept at most (VODKA v0.8.0's bound): a frame's working set of
/// bottom-level shapes, without the memo growing over a long drive.
pub(super) const PREBUILD_KEPT_MOST: usize = 4096;

/// Diagnostics builds check one hit in this many against the driver.
#[cfg(feature = "diagnostics")]
const VALIDATE_EVERY: u64 = 1024;

// Use Tequila's complete u32 shape key (including procedural AABBs).
// Preserve concurrent hits under the shared lock. Only the CLOCK hand
// under the exclusive lock clears reference bits or evicts an entry.
#[derive(Default)]
pub(super) struct PrebuildKept {
    sizes: HashMap<Arc<[u32]>, ([u64; 3], AtomicBool)>,
    order: VecDeque<Arc<[u32]>>,
}

impl PrebuildKept {
    pub(super) fn get(&self, key: &[u32]) -> Option<[u64; 3]> {
        let (value, used) = self.sizes.get(key)?;
        used.store(true, Ordering::Relaxed);
        Some(*value)
    }

    pub(super) fn insert(&mut self, key: &[u32], sizes: [u64; 3]) {
        self.put(key, sizes, PREBUILD_KEPT_MOST);
    }

    fn put(&mut self, key: &[u32], sizes: [u64; 3], cap: usize) {
        if self.sizes.contains_key(key) {
            return;
        }
        while self.order.len() >= cap {
            let oldest = self.order.pop_front().unwrap();
            if self.sizes[&oldest].1.swap(false, Ordering::Relaxed) {
                self.order.push_back(oldest);
            } else {
                self.sizes.remove(&oldest);
            }
        }
        let key = Arc::<[u32]>::from(key);
        self.order.push_back(key.clone());
        self.sizes.insert(key, (sizes, AtomicBool::new(false)));
    }
}

/// Read-mostly: every recorder takes the read lock for a hit, and the write
/// lock only to insert a miss's answer (after asking the driver unlocked).
static PREBUILD_KEPT: LazyLock<RwLock<PrebuildKept>> = LazyLock::new(RwLock::default);
/// The device whose answers [`PREBUILD_KEPT`] holds (its interface pointer; 0: none yet).
static PREBUILD_DEVICE: AtomicUsize = AtomicUsize::new(0);
/// Set once the driver disagreed with a kept answer: nothing is kept after.
static PREBUILD_OFF: AtomicBool = AtomicBool::new(false);
/// Prebuilds answered from [`PREBUILD_KEPT`], and those asked of the driver.
static PREBUILD_HITS: AtomicU64 = AtomicU64::new(0);
static PREBUILD_ASKED: AtomicU64 = AtomicU64::new(0);

/// Into `key`, everything of `inputs` a driver's prebuild may read (D3D12: the CPU fields of
/// the inputs and of each geometry description, and whether each GPU address is null, never
/// what an address points at nor its value): the type, flags, layout and count, and per
/// geometry its type, flags, formats, counts, stride and which addresses are present. False
/// (nothing kept) for an array-of-pointers layout or an unknown geometry type.
///
/// # Safety
/// For a bottom level with `NumDescs > 0`, `pGeometryDescs` points to that many descriptions.
pub(super) unsafe fn prebuild_key(inputs: &Inputs, key: &mut Vec<u32>) -> bool {
    key.clear();
    if inputs.DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY {
        return false;
    }
    let top = inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    key.extend_from_slice(&[inputs.Type.0 as u32, inputs.Flags.0 as u32, inputs.NumDescs]);
    if top {
        // SAFETY: a top level's union member.
        key.push(u32::from(unsafe { inputs.Anonymous.InstanceDescs } != 0));
        return true;
    }
    if inputs.NumDescs == 0 {
        return true;
    }
    // SAFETY: the caller's.
    let geometries = unsafe { std::slice::from_raw_parts(inputs.Anonymous.pGeometryDescs, inputs.NumDescs as usize) };
    key.reserve(geometries.len() * 10);
    for d in geometries {
        key.extend_from_slice(&[d.Type.0 as u32, d.Flags.0 as u32]);
        if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            // SAFETY: `d.Type` says triangles.
            let t = unsafe { d.Anonymous.Triangles };
            let stride = t.VertexBuffer.StrideInBytes;
            let present = u32::from(t.Transform3x4 != 0)
                | u32::from(t.IndexBuffer != 0) << 1
                | u32::from(t.VertexBuffer.StartAddress != 0) << 2;
            key.extend_from_slice(&[
                t.IndexFormat.0 as u32,
                t.VertexFormat.0 as u32,
                t.IndexCount,
                t.VertexCount,
                stride as u32,
                (stride >> 32) as u32,
                present,
            ]);
        } else if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS {
            // SAFETY: `d.Type` says boxes.
            let a = unsafe { d.Anonymous.AABBs };
            let stride = a.AABBs.StrideInBytes;
            key.extend_from_slice(&[
                a.AABBCount as u32,
                (a.AABBCount >> 32) as u32,
                stride as u32,
                (stride >> 32) as u32,
                u32::from(a.AABBs.StartAddress != 0),
            ]);
        } else {
            key.clear();
            return false;
        }
    }
    true
}

thread_local! {
    /// The key [`prebuild_info`] looks up with, kept for the thread's next.
    static PREBUILD_KEY: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether the memo is for `device`: the first device to ask owns it, any other is asked
/// directly (D3D12 sizes are the device's own).
fn owned_by(owner: &AtomicUsize, device: usize) -> bool {
    match owner.compare_exchange(0, device, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => true,
        Err(current) => current == device,
    }
}

/// Whether a fresh driver answer may be kept: a live device and a structure with a size
/// (a removed device answers zeros, and a refused description answers zero).
fn keepable(info: &Info, healthy: bool) -> bool {
    healthy && info.ResultDataMaxSizeInBytes != 0
}

fn sizes(info: &Info) -> [u64; 3] {
    [info.ResultDataMaxSizeInBytes, info.ScratchDataSizeInBytes, info.UpdateScratchDataSizeInBytes]
}

/// The host device's prebuild of `inputs` (`batch_opt` and `opt::memo`: kept by
/// [`prebuild_key`]).
///
/// # Safety
/// As `GetRaytracingAccelerationStructurePrebuildInfo`: descriptions that live through the
/// call, as `inputs` names them.
pub(super) unsafe fn prebuild_info(device: &ID3D12Device5, inputs: &Inputs) -> Info {
    let ask = || {
        let mut info = Info::default();
        // SAFETY: the caller's.
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut info) };
        info
    };
    if !super::batch_opt()
        || !super::opt::memo()
        || PREBUILD_OFF.load(Ordering::Relaxed)
        || !owned_by(&PREBUILD_DEVICE, device.as_raw() as usize)
    {
        return ask();
    }
    PREBUILD_KEY.with_borrow_mut(|key| {
        // SAFETY: the caller's.
        if !unsafe { prebuild_key(inputs, key) } {
            return ask();
        }
        let kept = PREBUILD_KEPT.read().unwrap_or_else(|e| e.into_inner()).get(key);
        if let Some([result, scratch, update]) = kept {
            #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
            let hits = PREBUILD_HITS.fetch_add(1, Ordering::Relaxed);
            let info = Info {
                ResultDataMaxSizeInBytes: result,
                ScratchDataSizeInBytes: scratch,
                UpdateScratchDataSizeInBytes: update,
            };
            #[cfg(feature = "diagnostics")]
            if hits % VALIDATE_EVERY == VALIDATE_EVERY - 1 {
                let fresh = ask();
                if sizes(&fresh) != sizes(&info) {
                    PREBUILD_OFF.store(true, Ordering::Relaxed);
                    tracing::error!(
                        kept = ?sizes(&info),
                        driver = ?sizes(&fresh),
                        "host ray tracing: a kept prebuild size disagrees with the driver; prebuild sizes are \
                         no longer kept"
                    );
                    return fresh;
                }
            }
            return info;
        }
        // (asked with no lock held: the driver's call may take a while)
        let info = ask();
        PREBUILD_ASKED.fetch_add(1, Ordering::Relaxed);
        // SAFETY: a plain query on a live device.
        let healthy = unsafe { device.GetDeviceRemovedReason() }.is_ok();
        if keepable(&info, healthy) {
            PREBUILD_KEPT.write().unwrap_or_else(|e| e.into_inner()).insert(key, sizes(&info));
        }
        info
    })
}

/// Prebuilds answered from those kept, and those asked of the driver ([`prebuild_info`]),
/// since the last call (the diagnostics report's).
#[cfg(feature = "diagnostics")]
pub(super) fn prebuild_counts() -> (u64, u64) {
    (PREBUILD_HITS.swap(0, Ordering::Relaxed), PREBUILD_ASKED.swap(0, Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_retains_recent_shapes_and_bounds_misses() {
        let mut cache = PrebuildKept::default();
        for i in 1..=3 {
            cache.put(&[i], [i as u64; 3], 3);
        }
        assert_eq!(cache.get(&[1]), Some([1; 3]));
        cache.put(&[4], [4; 3], 3);
        assert!(cache.get(&[2]).is_none());
        assert_eq!(cache.get(&[1]), Some([1; 3]));
        assert_eq!(cache.order.len(), 3);
    }

    #[test]
    fn prebuild_cache_hits_under_concurrent_read_locks() {
        let cache = RwLock::new(PrebuildKept::default());
        cache.write().unwrap().insert(&[7, 8], [1, 2, 3]);
        // Two readers at once: a hit never waits for another hit.
        let a = cache.read().unwrap();
        let b = cache
            .try_read()
            .expect("a second reader while the first holds its lock");
        assert_eq!(a.get(&[7, 8]), Some([1, 2, 3]));
        assert_eq!(b.get(&[7, 8]), Some([1, 2, 3]));
        assert!(cache.try_write().is_err());
        drop((a, b));
        cache.write().unwrap().insert(&[9], [4, 5, 6]);
        assert_eq!(cache.read().unwrap().sizes.len(), 2);
    }

    #[test]
    fn prebuild_cache_deduplicates_concurrent_misses_and_evicts_one_answer() {
        let mut cache = PrebuildKept::default();
        let cap = PREBUILD_KEPT_MOST as u32;
        assert_eq!(cap, 4096, "VODKA v0.8.0's bound");
        for n in 0..=cap {
            cache.insert(&[n], [n as u64, 2, 3]);
            cache.insert(&[n], [n as u64, 2, 3]);
        }
        assert_eq!(cache.order.len(), cap as usize);
        assert_eq!(cache.sizes.len(), cap as usize);
        assert!(!cache.sizes.contains_key(&[0][..]));
        assert_eq!(cache.sizes[&[1][..]].0, [1, 2, 3]);
        assert_eq!(cache.sizes[&[cap][..]].0, [cap as u64, 2, 3]);
    }

    #[test]
    fn the_memo_is_kept_for_the_first_device_only() {
        let owner = AtomicUsize::new(0);
        assert!(owned_by(&owner, 0x1000));
        assert!(owned_by(&owner, 0x1000));
        assert!(!owned_by(&owner, 0x2000), "another device asks the driver directly");
    }

    #[test]
    fn removed_devices_and_zero_answers_are_never_kept() {
        let sized = Info { ResultDataMaxSizeInBytes: 4096, ScratchDataSizeInBytes: 512, UpdateScratchDataSizeInBytes: 0 };
        assert!(keepable(&sized, true));
        assert!(!keepable(&sized, false));
        assert!(!keepable(&Info::default(), true));
        assert_eq!(sizes(&sized), [4096, 512, 0]);
    }
}
