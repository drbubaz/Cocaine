// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
//! Optional NGX feature 15 provider. Tequila supplies four camera matrices
//! for the gather path and reuses this implementation for mirrored margins.
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::{NGX_FAILED, View, init_backend, latewarp_dll};

/// NVIDIA NGX Feature ID 15 (`NVSDK_NGX_Feature_Reserved15` = Reflex 2 Latewarp).
const NGX_FEATURE_LATEWARP: i32 = 15;

#[inline]
pub(super) fn to_f32_16(m: &[[f64; 4]; 4]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            out[r * 4 + c] = m[r][c] as f32;
        }
    }
    out
}

/// NGX takes a resource pointer without an offset. Give each outstanding
/// list its own base-address CBV and recycle it only after WarpWork retires.
#[derive(Default)]
pub(super) struct MatrixPool(Vec<Arc<ID3D12Resource>>);

impl MatrixPool {
    pub(super) fn lease(
        &mut self,
        device: &ID3D12Device,
        matrices: &super::pose::Matrices,
    ) -> Option<Arc<ID3D12Resource>> {
        let free = self.0.iter().position(|slot| Arc::strong_count(slot) == 1);
        let slot = if let Some(i) = free {
            &self.0[i]
        } else {
            if self.0.len() == 8 {
                return None;
            }
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..crate::poolheap::buffer_desc(256)
            };
            let mut resource: Option<ID3D12Resource> = None;
            // SAFETY: one upload resource with no UAV flag and a 256-byte CBV allocation.
            unsafe {
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut resource,
                )
            }
            .ok()?;
            let resource = resource?;
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &resource);
            self.0.push(Arc::new(resource));
            self.0.last()?
        };
        // SAFETY: this slot has no in-flight owner. The row-major matrix
        // array fits in the upload buffer and we never read from it here.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            slot.Map(0, Some(&D3D12_RANGE::default()), Some(&mut ptr))
                .ok()?;
            ptr.cast::<super::pose::Matrices>().write(*matrices);
            slot.Unmap(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: size_of_val(matrices),
                }),
            );
        }
        Some(slot.clone())
    }
}

pub(super) struct NgxLatewarpState {
    params: *mut crate::dlss::Params,
    handle: *mut c_void,
    width: u32,
    height: u32,
    frame_id: u32,
    /// Stable storage for the 4 camera matrices passed by pointer to NGX Evaluate.
    mats: [[f32; 16]; 4],
    failed: bool,
}

// SAFETY: Accessed strictly under `ENGINE` mutex and `dlss::lock()`.
unsafe impl Send for NgxLatewarpState {}

impl NgxLatewarpState {
    pub(super) fn new() -> Option<Self> {
        init_backend(latewarp_dll(), &NGX_FAILED, Self::allocate)
    }

    fn allocate(dll: &Path) -> Option<Self> {
        let ngx = crate::dlss::ngx()?;
        let _guard = crate::dlss::lock();
        let mut params = std::ptr::null_mut();
        // SAFETY: NGX core export, writes valid parameter block pointer.
        let r = unsafe { (ngx.allocate)(&mut params) };
        if !crate::dlss::succeeded(r) || params.is_null() {
            tracing::warn!(
                result = format_args!("{r:#x}"),
                "frame warp (Reflex 2): AllocateParameters failed"
            );
            return None;
        }
        tracing::info!(
            dll = %dll.display(),
            "frame warp: NVIDIA Reflex 2 NGX backend initialized (feature 15)"
        );
        Some(Self {
            params,
            handle: std::ptr::null_mut(),
            width: 0,
            height: 0,
            frame_id: 0,
            mats: [[0.0; 16]; 4],
            failed: false,
        })
    }

    pub(super) fn release_feature(&mut self) {
        if !self.handle.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            // SAFETY: handle created by `ngx.create`.
            unsafe { (ngx.release)(self.handle) };
        }
        self.handle = std::ptr::null_mut();
        self.width = 0;
        self.height = 0;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        hudless: &ID3D12Resource,
        depth: &ID3D12Resource,
        output: &ID3D12Resource,
        out_size: [u32; 2],
        depth_size: [u32; 2],
        depth_inverted: bool,
        target: &View,
        rendered: &View,
        buffer: Option<&ID3D12Resource>,
    ) -> bool {
        if self.failed {
            return false;
        }
        let Some(ngx) = crate::dlss::ngx() else {
            self.failed = true;
            return false;
        };
        let _guard = crate::dlss::lock();
        let map = crate::dlss::Map {
            params: self.params,
            layout: ngx.layout,
        };

        if self.handle.is_null() || self.width != out_size[0] || self.height != out_size[1] {
            if !self.handle.is_null() {
                // SAFETY: caller ensures GPU idle on resize.
                unsafe { (ngx.release)(self.handle) };
                self.handle = std::ptr::null_mut();
            }
            map.set_u32(c"Latewarp.Output.Width", out_size[0]);
            map.set_u32(c"Latewarp.Output.Height", out_size[1]);
            let mut handle = std::ptr::null_mut();
            // SAFETY: valid command list, feature ID 15, live params.
            let r = unsafe {
                (ngx.create)(
                    list.as_raw(),
                    NGX_FEATURE_LATEWARP,
                    self.params,
                    &mut handle,
                )
            };
            if !crate::dlss::succeeded(r) || handle.is_null() {
                tracing::warn!(
                    result = format_args!("{r:#x}"),
                    width = out_size[0],
                    height = out_size[1],
                    "frame warp (Reflex 2): CreateFeature(15) failed"
                );
                self.failed = true;
                return false;
            }
            self.handle = handle;
            self.width = out_size[0];
            self.height = out_size[1];
            tracing::info!(
                width = out_size[0],
                height = out_size[1],
                "frame warp (Reflex 2): NGX feature 15 created"
            );
        }

        map.set_resource(c"Latewarp.HudlessColor", hudless.as_raw());
        map.set_resource(c"Depth", depth.as_raw());
        map.set_resource(c"Output", output.as_raw());
        map.set_resource(c"Latewarp.Backbuffer", std::ptr::null_mut());
        map.set_resource(c"Latewarp.UIColorAlpha", std::ptr::null_mut());
        map.set_resource(c"MotionVectors", std::ptr::null_mut());
        map.set_resource(c"Latewarp.NoWarpMask", std::ptr::null_mut());
        // Unpadded rotation supports the v0.6.3 clip-to-clip buffer.
        // Keep the original four-matrix gather for mirrored margins, orbit
        // and pool exhaustion. Clear stale bindings on a change of path.
        map.set_resource(
            c"Latewarp.MatrixBuffer",
            buffer.map_or(std::ptr::null_mut(), |r| r.as_raw()),
        );
        self.mats = [
            to_f32_16(&target.from_world),
            to_f32_16(&target.to_clip),
            to_f32_16(&rendered.from_world),
            to_f32_16(&rendered.to_clip),
        ];
        for (key, matrix) in [
            c"Latewarp.WorldToViewMatrix",
            c"Latewarp.ViewToClipMatrix",
            c"Latewarp.PrevRenderedWorldToViewMatrix",
            c"Latewarp.PrevRenderedViewToClipMatrix",
        ]
        .into_iter()
        .zip(&self.mats)
        {
            map.set_pointer(
                key,
                if buffer.is_some() {
                    std::ptr::null()
                } else {
                    matrix.as_ptr().cast()
                },
            );
        }

        let set_rect = |bx: &std::ffi::CStr,
                        by: &std::ffi::CStr,
                        bw: &std::ffi::CStr,
                        bh: &std::ffi::CStr,
                        w: u32,
                        h: u32| {
            map.set_u32(bx, 0);
            map.set_u32(by, 0);
            map.set_u32(bw, w);
            map.set_u32(bh, h);
        };
        set_rect(
            c"Latewarp.HudlessColor.Subrect.Base.X",
            c"Latewarp.HudlessColor.Subrect.Base.Y",
            c"Latewarp.HudlessColor.Subrect.Width",
            c"Latewarp.HudlessColor.Subrect.Height",
            out_size[0],
            out_size[1],
        );
        set_rect(
            c"Latewarp.Output.Subrect.Base.X",
            c"Latewarp.Output.Subrect.Base.Y",
            c"Latewarp.Output.Subrect.Width",
            c"Latewarp.Output.Subrect.Height",
            out_size[0],
            out_size[1],
        );
        set_rect(
            c"Latewarp.Depth.Subrect.Base.X",
            c"Latewarp.Depth.Subrect.Base.Y",
            c"Latewarp.Depth.Subrect.Width",
            c"Latewarp.Depth.Subrect.Height",
            depth_size[0],
            depth_size[1],
        );

        map.set_i32(c"Latewarp.DepthInverted", i32::from(depth_inverted));
        map.set_i32(c"Latewarp.IsRenderedFrame", 0);
        map.set_u32(c"Latewarp.EvalFlags", 0);
        map.set_u32(c"Latewarp.UsePremultiplyUIAlpha", 0);
        self.frame_id = self.frame_id.wrapping_add(1);
        map.set_u32(c"Latewarp.FrameID", self.frame_id);

        // SAFETY: inputs in NON_PIXEL_SHADER_RESOURCE, output in UNORDERED_ACCESS,
        // `self.mats` lives throughout the evaluate call.
        let r =
            unsafe { (ngx.evaluate)(list.as_raw(), self.handle, self.params, std::ptr::null()) };
        if !crate::dlss::succeeded(r) {
            tracing::warn!(
                result = format_args!("{r:#x}"),
                "frame warp (Reflex 2): EvaluateFeature failed"
            );
            self.failed = true;
            return false;
        }
        true
    }
}

impl Drop for NgxLatewarpState {
    fn drop(&mut self) {
        self.release_feature();
        if !self.params.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            // SAFETY: params allocated by `ngx.allocate`.
            unsafe { (ngx.destroy)(self.params) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{backend_blocker, select_ngx};
    use super::*;

    #[test]
    fn native_is_the_default_and_provider_failure_falls_back() {
        assert!(!select_ngx(None, None));
        assert!(!select_ngx(Some("native"), None));
        assert!(select_ngx(Some(" NGX "), None));
        assert!(!select_ngx(Some("ngx"), backend_blocker(false, false)));
        assert!(!select_ngx(Some("ngx"), backend_blocker(true, true)));
    }

    #[test]
    fn matrix_upload_cannot_reuse_in_flight_slots() {
        let device = super::super::test_device();
        let mut pool = MatrixPool::default();
        let matrices = [[[0.0; 4]; 4]; 3];
        let mut holds: Vec<_> = (0..8)
            .map(|_| pool.lease(&device, &matrices).unwrap())
            .collect();
        assert!(pool.lease(&device, &matrices).is_none());
        let released = Arc::as_ptr(&holds[4]);
        drop(holds.remove(4));
        let next = pool.lease(&device, &matrices).unwrap();
        assert_eq!(Arc::as_ptr(&next), released);
    }

    #[test]
    fn camera_matrices_keep_row_major_translation() {
        let view = super::super::tests::test_view([12.0, 34.0, 56.0], 0.0, 0.0);
        assert_eq!(
            &to_f32_16(&view.from_world)[12..],
            &[-12.0, -56.0, 34.0, 1.0]
        );
        assert_eq!(NGX_FEATURE_LATEWARP, 15);
    }
}
