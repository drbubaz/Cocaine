// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
//! Per-thread scratch vector reuse for `rt::record_jobs` (`LARP_RT_RECORD_SCRATCH`,
//! on by default; `0` disables).
//!
//! Lifetimes: every vector is cleared (in reverse declaration order, matching local
//! drop order) before being returned to TLS so no `ID3D12Resource`, `Arc<Holds>`,
//! `Arc<Range>`, or `Arc<Span>` lives past the call. The TLS slot is only borrowed
//! during `take()` and guard drop, so re-entrant calls on the same thread cleanly
//! allocate fresh lists without panicking.

use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use super::{BuildMemory, InstanceTable, Range, SizeSlot};

/// Whether `LARP_RT_RECORD_SCRATCH` is enabled (on by default; `0`/`off`/`false`/`no` disables).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_RT_RECORD_SCRATCH")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

type Desc = (
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    usize,
    Option<SizeSlot>,
);

#[derive(Default)]
pub(super) struct Lists {
    pub(super) written: Vec<ID3D12Resource>,
    pub(super) tables: Vec<(usize, InstanceTable)>,
    pub(super) descs: Vec<Desc>,
    pub(super) build_resources: Vec<ID3D12Resource>,
    pub(super) build_memory: Vec<BuildMemory>,
    pub(super) writes: Vec<(usize, Arc<Range>)>,
    pub(super) before: Vec<D3D12_RESOURCE_BARRIER>,
}

thread_local! {
    static KEPT: RefCell<Lists> = RefCell::new(Lists::default());
}

/// Return empty storage on every exit, including rejected batches, OOM, and unwind.
pub(super) struct Recording(pub(super) Lists);

pub(super) fn take() -> Recording {
    let lists = if on() {
        KEPT.try_with(RefCell::take).unwrap_or_default()
    } else {
        Lists::default()
    };
    Recording(lists)
}

impl Drop for Recording {
    fn drop(&mut self) {
        let lists = &mut self.0;
        // D3D12 barriers borrow their resources. Drop them first, followed by
        // all owners in the reverse of their original declaration order.
        lists.before.clear();
        lists.writes.clear();
        lists.build_memory.clear();
        lists.build_resources.clear();
        lists.descs.clear();
        lists.tables.clear();
        lists.written.clear();
        if on() {
            let _ = KEPT.try_with(|slot| slot.replace(std::mem::take(lists)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_recordings_return_only_empty_storage() {
        let mut outer = take();
        outer.0.before.push(super::super::uav_barrier());
        let ptr = outer.0.before.as_ptr();
        {
            let mut inner = take();
            assert!(inner.0.before.is_empty());
            inner.0.before.push(super::super::uav_barrier());
            assert_ne!(ptr, inner.0.before.as_ptr());
        }
        assert_eq!(outer.0.before.len(), 1);
        drop(outer);
        let next = take();
        assert!(next.0.before.is_empty());
        if on() {
            assert_eq!(ptr, next.0.before.as_ptr());
        }
    }
}
