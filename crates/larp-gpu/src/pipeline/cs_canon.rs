//! Ported from larp-more-better v0.6.3 (cs_canon.rs, GPL-3.0-or-later).
//!
//! Canonical compute roots and common graphics layout helpers. Keep the
//! host root cache, sampler places, root flags and full PSO key including
//! DXIL. Only the binding layout is shared. This translator uses stage-local
//! samplers and b128+ in ROOT_CBV_SPACE instead of LMB flat tables.

use larp_shader::HwStage;
use larp_shader::emit::{
    HostShader, PROMOTED_CBV_BASE, PROMOTED_SRV_BASE, PROMOTED_TABLE_SRV_SPACE, ROOT_CBV_SPACE, ROOT_SIGNATURE_DWORDS, SAMPLER_SPACE,
    SLOT_FAULTS, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, StaticSampler,
    USER_DATA_SPACE, sites,
};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use windows::Win32::Graphics::Direct3D12::*;

use super::host::{Stage, root_param_dwords};

pub(crate) const CS_CANON_ROOT_ENV: &str = "LARP_CS_CANON_ROOT";
/// LMB's single compute root. This translator keeps its two canonical
/// compute layouts ([`CsCanonKind`]); the switch turns them on like
/// [`CS_CANON_ROOT_ENV`].
pub(crate) const CS_SINGLE_ROOT_ENV: &str = "LARP_CS_SINGLE_ROOT";
/// LMB's single constant bank (S23) needs its translator's bank-0 lowering,
/// which this one does not have: it is read and reported, never applied.
pub(crate) const CS_S23_SINGLE_BANK_ENV: &str = "LARP_CS_S23_SINGLE_BANK";
const SAMPLER_CAP: usize = 2032;

fn parse_bool_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

/// Opt-in (off by default, as in LMB v0.6.3): a compute pipeline whose
/// bindings fit takes a shared canonical root signature instead of its own.
pub(crate) fn cs_canon_root_env_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_bool_env(std::env::var(CS_CANON_ROOT_ENV).ok().as_deref()))
}

/// Whether compute pipelines try the canonical roots: [`CS_CANON_ROOT_ENV`]
/// or [`CS_SINGLE_ROOT_ENV`]. Read and logged once.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let flag = |name: &str| parse_bool_env(std::env::var(name).ok().as_deref());
        let (canon, single, s23) = (cs_canon_root_env_enabled(), flag(CS_SINGLE_ROOT_ENV), flag(CS_S23_SINGLE_BANK_ENV));
        if s23 {
            tracing::warn!(
                "{CS_S23_SINGLE_BANK_ENV}: this translator has no single-bank (S23) compute lowering; ignored"
            );
        }
        let on = canon || single;
        if on {
            tracing::info!(
                canon,
                single,
                "canonical compute root signatures: on ({CS_CANON_ROOT_ENV}/{CS_SINGLE_ROOT_ENV}); a pipeline \
                 whose bindings do not fit keeps its own"
            );
        }
        on
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CsCanonKind {
    Standard,
    ExtendedRt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    Stages,
    UserData,
    RootSrv,
    RootUav,
    RootCbv,
    Promotions,
    StaticSamplers,
    Budget,
}

impl Refusal {
    const ALL: [Refusal; 8] = [
        Refusal::Stages,
        Refusal::UserData,
        Refusal::RootSrv,
        Refusal::RootUav,
        Refusal::RootCbv,
        Refusal::Promotions,
        Refusal::StaticSamplers,
        Refusal::Budget,
    ];
}

/// How often canonical roots were taken, refused (by reason) or failed to
/// be made: one set for compute, one for graphics (`super::gfx_canon`).
pub(super) struct Counters {
    taken: AtomicU64,
    refused: [AtomicU64; Refusal::ALL.len()],
    failed: AtomicU64,
}

impl Counters {
    pub(super) const fn new() -> Self {
        Self { taken: AtomicU64::new(0), refused: [const { AtomicU64::new(0) }; Refusal::ALL.len()], failed: AtomicU64::new(0) }
    }

    pub(super) fn taken(&self) {
        self.taken.fetch_add(1, Relaxed);
    }

    pub(super) fn refused(&self, reason: Refusal) {
        self.refused[reason as usize].fetch_add(1, Relaxed);
    }

    pub(super) fn failed(&self) {
        self.failed.fetch_add(1, Relaxed);
    }

    pub(super) fn report(&self, what: &str) {
        let taken = self.taken.load(Relaxed);
        let failed = self.failed.load(Relaxed);
        let refused: Vec<String> = Refusal::ALL
            .iter()
            .zip(&self.refused)
            .filter_map(|(r, n)| Some(n.load(Relaxed)).filter(|&n| n != 0).map(|n| format!("{r:?} {n}")))
            .collect();
        if taken != 0 || failed != 0 || !refused.is_empty() {
            tracing::info!(taken, failed, refused = %refused.join(", "), "{what}: canonical root signatures");
        }
    }
}

static COUNTERS: Counters = Counters::new();

/// Logs how many compute pipelines took a canonical root.
pub(crate) fn report() {
    if enabled() {
        COUNTERS.report("compute pipelines");
    }
}

/// Per-shader binding destinations, independent of the shared signature.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct MappedStage {
    pub(super) user_data: Option<(u32, u32)>,
    pub(super) root_srvs: Vec<(u8, u32)>,
    pub(super) root_uavs: Vec<(u8, u32)>,
    pub(super) promoted_cbvs: Vec<(u8, u32, u32)>,
    promoted_srvs: Vec<(u8, u8, u32, u32, u32)>,
    // The host builds the table plans in shader order. Only their root
    // indices change, never the entries, bounds, shifts or sampler offsets.
    tables: u32,
    own: usize,
    bundle: Option<u8>,
    samplers: usize,
}

impl MappedStage {
    /// Compare with the host's already built binding plan before replacing
    /// any parameter indices. Reject new binding kinds until mapped here.
    fn matches(&self, s: &Stage) -> bool {
        let slots = |a: &[(u8, u32)], b: &[(u8, u32)]| a.iter().map(|v| v.0).eq(b.iter().map(|v| v.0));
        s.root_cbvs.is_empty()
            && self.promoted_srvs.iter().map(|v| (v.0, v.1, v.2, v.3))
                .eq(s.promoted_srvs.iter().map(|v| (v.0, v.1, v.2, v.3)))
            && s.promoted_table_srvs.len() == self.own
            && s.promoted_bundle.as_ref().map(|b| b.count) == self.bundle
            && s.promoted_samplers.len() == self.samplers
            && s.promoted_table_uavs.is_empty()
            && s.promoted_uav_bundle.is_none()
            && s.user_data.is_none_or(|(_, words)| self.user_data.is_some_and(|(_, n)| n >= words))
            && slots(&self.root_srvs, &s.root_srvs)
            && slots(&self.root_uavs, &s.root_uavs)
            && self.promoted_cbvs.iter().map(|v| (v.0, v.1)).eq(s.promoted_cbvs.iter().map(|v| (v.0, v.1)))
    }
}

/// Keep each range at a stable address while D3D12 borrows the parameter array.
#[derive(Default)]
pub(super) struct Layout {
    params: Vec<D3D12_ROOT_PARAMETER1>,
    ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>>,
    samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
    pub(super) stages: Vec<MappedStage>,
}

impl Layout {
    fn push(
        &mut self,
        kind: D3D12_ROOT_PARAMETER_TYPE,
        visibility: D3D12_SHADER_VISIBILITY,
        data: D3D12_ROOT_PARAMETER1_0,
    ) -> u32 {
        let index = self.params.len() as u32;
        self.params.push(D3D12_ROOT_PARAMETER1 {
            ParameterType: kind,
            Anonymous: data,
            ShaderVisibility: visibility,
        });
        index
    }

    pub(super) fn constants(
        &mut self,
        visibility: D3D12_SHADER_VISIBILITY,
        count: u32,
    ) -> (u32, u32) {
        let at = self.push(
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            visibility,
            D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: USER_DATA_SPACE,
                    Num32BitValues: count,
                },
            },
        );
        (at, count)
    }

    pub(super) fn tables(&mut self, visibility: D3D12_SHADER_VISIBILITY) -> u32 {
        self.table(visibility, D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: u32::from(SLOT_TABLES),
            RegisterSpace: ROOT_CBV_SPACE,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
            OffsetInDescriptorsFromTableStart: 0,
        })
    }

    fn table(&mut self, visibility: D3D12_SHADER_VISIBILITY, range: D3D12_DESCRIPTOR_RANGE1) -> u32 {
        self.ranges.push(Box::new(range));
        let table = D3D12_ROOT_DESCRIPTOR_TABLE1 {
            NumDescriptorRanges: 1,
            pDescriptorRanges: &**self.ranges.last().unwrap(),
        };
        self.push(
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            visibility,
            D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: table,
            },
        )
    }

    fn descriptor(
        &mut self,
        visibility: D3D12_SHADER_VISIBILITY,
        kind: D3D12_ROOT_PARAMETER_TYPE,
        reg: u8,
        flags: D3D12_ROOT_DESCRIPTOR_FLAGS,
    ) -> u32 {
        self.push(
            kind,
            visibility,
            D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: u32::from(reg),
                    RegisterSpace: ROOT_CBV_SPACE,
                    Flags: flags,
                },
            },
        )
    }

    pub(super) fn srv(
        &mut self,
        visibility: D3D12_SHADER_VISIBILITY,
        reg: u8,
        stores: bool,
    ) -> u32 {
        // Mirror host::build and draw::static_data_params. System data can
        // change asynchronously even for shaders with no stores.
        let flags = if matches!(reg, SLOT_SHIFTS | SLOT_STRIDES | SLOT_MEMORY)
            || (stores && !sites::is_rtas_slot(reg))
        {
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
        } else {
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
        };
        self.descriptor(visibility, D3D12_ROOT_PARAMETER_TYPE_SRV, reg, flags)
    }

    /// Position is the shader register. Preserve visibility and filtering.
    fn samplers(
        &mut self,
        visibility: D3D12_SHADER_VISIBILITY,
        samplers: &[StaticSampler],
    ) -> Result<(), Refusal> {
        if samplers.len() > SAMPLER_CAP - self.samplers.len() {
            return Err(Refusal::StaticSamplers);
        }
        for (n, s) in samplers.iter().enumerate() {
            if ![s.mip_lod_bias, s.min_lod, s.max_lod]
                .into_iter()
                .all(f32::is_finite)
            {
                return Err(Refusal::StaticSamplers);
            }
            let zero = |v: f32| if v == 0.0 { 0.0 } else { v };
            self.samplers.push(D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER(s.filter as i32),
                AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                MipLODBias: zero(s.mip_lod_bias),
                MaxAnisotropy: s.max_anisotropy,
                ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                MinLOD: zero(s.min_lod),
                MaxLOD: zero(s.max_lod),
                ShaderRegister: n as u32,
                RegisterSpace: SAMPLER_SPACE,
                ShaderVisibility: visibility,
            });
        }
        Ok(())
    }

    pub(super) fn map_stage(
        &mut self,
        t: &HostShader,
        visibility: D3D12_SHADER_VISIBILITY,
        constants: (u32, u32),
        promo_cap: u8,
        srvs: &[(u8, u32)],
        uavs: &[(u8, u32)],
        graphics_stores: Option<bool>,
    ) -> Result<(), Refusal> {
        if !t.promoted_table_uavs.is_empty()
            || (graphics_stores.is_none() && (!t.promoted_srvs.is_empty()
                || !t.promoted_table_srvs.is_empty() || !t.promoted_samplers.is_empty() || t.promoted_bundle != 0))
        {
            return Err(Refusal::Promotions);
        }
        if t.user_data.iter().any(|u| u.index >= constants.1) {
            return Err(Refusal::UserData);
        }
        // draw fills a zeroed slice of precisely this length, then patches
        // the live words. Even an empty stage must clear the previous PSO's
        // constants when the root signature stays bound.
        let user_data = (constants.1 != 0).then_some(constants);
        let map = |slots: &[u8], available: &[(u8, u32)], err| {
            let mut result = Vec::with_capacity(slots.len());
            for &slot in slots {
                let binding = available.iter().find(|b| b.0 == slot).ok_or(err)?;
                if result.contains(binding) {
                    return Err(err);
                }
                result.push(*binding);
            }
            Ok(result)
        };
        let mut root_srvs = map(&t.root_srvs, srvs, Refusal::RootSrv)?;
        let mut promoted_srvs = Vec::with_capacity(t.promoted_srvs.len());
        root_srvs.retain(|&(reg, param)| {
            if (PROMOTED_SRV_BASE..sites::SLOT_RTAS).contains(&reg)
                && let Some(&(_, slot, entry, bytes)) = t.promoted_srvs.iter().find(|v| v.0 == reg)
            {
                promoted_srvs.push((reg - PROMOTED_SRV_BASE, slot, entry, bytes, param));
                return false;
            }
            true
        });
        if promoted_srvs.len() != t.promoted_srvs.len() {
            return Err(Refusal::Promotions);
        }
        let root_uavs = map(&t.root_uavs, uavs, Refusal::RootUav)?;
        if t.root_cbvs.len() != t.promoted_cbvs.len() || t.root_cbvs.len() > usize::from(promo_cap) {
            return Err(Refusal::RootCbv);
        }
        // There is no draw-side binding for an unused CBV. Specialize the
        // suffix by register mask, never by table slot or entry. Sparse and
        // reordered declarations still bind the exact b-register in DXIL.
        let mut mask = 0u8;
        for &reg in &t.root_cbvs {
            let idx = reg.checked_sub(PROMOTED_CBV_BASE).ok_or(Refusal::RootCbv)?;
            if idx >= promo_cap || mask & (1 << idx) != 0 {
                return Err(Refusal::RootCbv);
            }
            mask |= 1 << idx;
        }
        let base = self.params.len() as u32;
        for idx in 0..promo_cap {
            if mask & (1 << idx) != 0 {
                self.descriptor(
                    visibility,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    PROMOTED_CBV_BASE + idx,
                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
                );
            }
        }
        let mut promoted_cbvs = Vec::with_capacity(t.root_cbvs.len());
        for &reg in &t.root_cbvs {
            let lower = (1u8 << (reg - PROMOTED_CBV_BASE)) - 1;
            let &(_, slot, entry) = t
                .promoted_cbvs
                .iter()
                .find(|p| p.0 == reg)
                .ok_or(Refusal::RootCbv)?;
            promoted_cbvs.push((slot, entry, base + (mask & lower).count_ones()));
        }
        let tables = self.params.len() as u32;
        let (own, bundled) = t.table_srv_split();
        let bundle = t.bundle_range();
        if bundled.len() != usize::from(t.promoted_bundle) || !bundled.is_empty() && bundle.is_none() {
            return Err(Refusal::Promotions);
        }
        if let Some(stores) = graphics_stores {
            // Preserve the host's separate ranges and its final contiguous
            // bundle, including static buffer bounds checks.
            for (i, &(reg, _, _, _)) in t.promoted_table_srvs.iter().enumerate() {
                if i > 0 && t.promoted_table_srvs[i - 1].0 >= reg {
                    return Err(Refusal::Promotions);
                }
            }
            let mut range = |kind, reg: u8, count: u8, flags| {
                self.table(visibility, D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: kind,
                    BaseShaderRegister: reg.into(),
                    RegisterSpace: PROMOTED_TABLE_SRV_SPACE,
                    NumDescriptors: count.into(),
                    Flags: flags,
                    OffsetInDescriptorsFromTableStart: 0,
                });
            };
            for &(reg, _, _, shape) in own {
                range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, reg, 1, super::host::table_srv_range_flags([shape], stores));
            }
            if let Some((reg, count)) = bundle {
                range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, reg, count,
                    super::host::table_srv_range_flags(bundled.iter().map(|v| v.3), stores));
            }
            let mut end = 0;
            for &(reg, _, _, count) in &t.promoted_samplers {
                if count == 0 || u32::from(reg) < end {
                    return Err(Refusal::Promotions);
                }
                end = u32::from(reg) + u32::from(count);
                range(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, reg, count, D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE);
            }
        }
        self.samplers(visibility, &t.static_samplers)?;
        if root_param_dwords(&self.params) > ROOT_SIGNATURE_DWORDS {
            return Err(Refusal::Budget);
        }
        self.stages.push(MappedStage {
            user_data,
            root_srvs,
            root_uavs,
            promoted_cbvs,
            promoted_srvs,
            tables,
            own: own.len(),
            bundle: bundle.map(|v| v.1),
            samplers: t.promoted_samplers.len(),
        });
        Ok(())
    }

    /// Use the existing device-specific root cache. Commit the remap only
    /// after creation succeeds, leaving the ordinary layout intact on error.
    pub(super) fn create<T>(
        self,
        bound: &mut [Stage],
        create: impl FnOnce(&[D3D12_ROOT_PARAMETER1], &[D3D12_STATIC_SAMPLER_DESC]) -> Option<T>,
    ) -> Option<T> {
        if bound.len() != self.stages.len() || !bound.iter().zip(&self.stages).all(|(s, m)| m.matches(s)) {
            return None;
        }
        let root = create(&self.params, &self.samplers)?;
        self.commit(bound);
        Some(root)
    }

    /// Move only after validating every stage, preserving the host's table plans.
    fn commit(self, bound: &mut [Stage]) {
        for (stage, mapping) in bound.iter_mut().zip(self.stages) {
            debug_assert!(stage.root_cbvs.is_empty());
            stage.user_data = mapping.user_data;
            stage.root_srvs = mapping.root_srvs;
            stage.root_uavs = mapping.root_uavs;
            stage.promoted_cbvs = mapping.promoted_cbvs;
            stage.promoted_srvs = mapping.promoted_srvs;
            let mut next = mapping.tables;
            for view in &mut stage.promoted_table_srvs {
                view.4 = next;
                next += 1;
            }
            if let Some(bundle) = &mut stage.promoted_bundle {
                bundle.param = next;
                next += 1;
            }
            for sampler in &mut stage.promoted_samplers {
                sampler.3 = next;
                next += 1;
            }
        }
    }

    #[cfg(test)]
    pub(super) fn check_bindings(&self, shaders: &[&HostShader]) {
        assert!(self.cost() <= ROOT_SIGNATURE_DWORDS);
        assert_eq!(self.stages.len(), shaders.len());
        let mut cbvs = 0;
        for (stage, t) in self.stages.iter().zip(shaders) {
            let vis = match t.stage {
                HwStage::Vs => D3D12_SHADER_VISIBILITY_VERTEX,
                HwStage::Ms => D3D12_SHADER_VISIBILITY_MESH,
                HwStage::Ps => D3D12_SHADER_VISIBILITY_PIXEL,
                HwStage::Cs => D3D12_SHADER_VISIBILITY_ALL,
                _ => panic!("unexpected stage"),
            };
            if let Some((at, n)) = stage.user_data {
                let param = self.params[at as usize];
                assert_eq!(param.ShaderVisibility, vis);
                assert_eq!(param.ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
                // SAFETY: check each parameter's tag before reading its union.
                let words = unsafe { param.Anonymous.Constants };
                assert_eq!((words.ShaderRegister, words.RegisterSpace, words.Num32BitValues), (0, USER_DATA_SPACE, n));
                assert!(n >= t.user_data_dwords());
            } else {
                assert!(t.user_data.is_empty());
            }
            let mut srvs = stage.root_srvs.clone();
            for &(idx, slot, entry, size, at) in &stage.promoted_srvs {
                let reg = PROMOTED_SRV_BASE + idx;
                assert!(t.promoted_srvs.contains(&(reg, slot, entry, size)));
                srvs.push((reg, at));
            }
            srvs.sort_by_key(|&(reg, _)| t.root_srvs.iter().position(|&r| r == reg));
            for (slots, mapped, kind) in [
                (&t.root_srvs, &srvs, D3D12_ROOT_PARAMETER_TYPE_SRV),
                (&t.root_uavs, &stage.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV),
            ] {
                assert_eq!(slots.len(), mapped.len());
                for (&reg, &(slot, at)) in slots.iter().zip(mapped) {
                    assert_eq!(slot, reg);
                    let p = self.params[at as usize];
                    if slot == SLOT_TABLES && kind == D3D12_ROOT_PARAMETER_TYPE_SRV {
                        assert_eq!(p.ShaderVisibility, vis);
                        assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);
                        // SAFETY: the layout still owns this boxed range.
                        let range = unsafe { *p.Anonymous.DescriptorTable.pDescriptorRanges };
                        assert_eq!(range.RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_SRV);
                        assert_eq!((range.BaseShaderRegister, range.RegisterSpace, range.NumDescriptors), (reg.into(), ROOT_CBV_SPACE, 1));
                    } else {
                        assert_eq!(p.ParameterType, kind);
                        assert_eq!(p.ShaderVisibility, if matches!(slot, SLOT_SHIFTS | SLOT_STRIDES) {
                            D3D12_SHADER_VISIBILITY_ALL
                        } else { vis });
                        let desc = unsafe { p.Anonymous.Descriptor };
                        assert_eq!((desc.ShaderRegister, desc.RegisterSpace), (reg.into(), ROOT_CBV_SPACE));
                    }
                }
            }
            let mut at = stage.tables as usize;
            let mut check_range = |kind, reg: u8, count: u8| {
                let p = self.params[at];
                at += 1;
                assert_eq!(p.ShaderVisibility, vis);
                assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);
                // SAFETY: the owning layout and boxed range are live.
                let r = unsafe { *p.Anonymous.DescriptorTable.pDescriptorRanges };
                assert_eq!(r.RangeType, kind);
                assert_eq!(r.NumDescriptors, u32::from(count));
                assert_eq!(r.RegisterSpace, PROMOTED_TABLE_SRV_SPACE);
                assert_eq!(r.BaseShaderRegister, u32::from(reg));
            };
            for &(reg, ..) in t.table_srv_split().0 {
                check_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, reg, 1);
            }
            if let Some((reg, count)) = t.bundle_range() {
                check_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, reg, count);
            }
            for &(reg, _, _, count) in &t.promoted_samplers {
                check_range(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, reg, count);
            }
            assert_eq!(stage.promoted_cbvs.len(), t.root_cbvs.len());
            for (&reg, &(slot, entry, at)) in t.root_cbvs.iter().zip(&stage.promoted_cbvs) {
                let param = self.params[at as usize];
                assert_eq!(param.ShaderVisibility, vis);
                assert_eq!(param.ParameterType, D3D12_ROOT_PARAMETER_TYPE_CBV);
                let desc = unsafe { param.Anonymous.Descriptor };
                assert_eq!((desc.ShaderRegister, desc.RegisterSpace), (reg.into(), ROOT_CBV_SPACE));
                assert!(t.promoted_cbvs.contains(&(reg, slot, entry)));
                cbvs += 1;
            }
        }
        assert_eq!(cbvs, self.params.iter().filter(|p| p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_CBV).count());
        assert_eq!(self.stages.iter().filter(|s| s.user_data.is_some()).count(),
            self.params.iter().filter(|p| p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS).count());
    }

    #[cfg(test)]
    pub(super) fn cost(&self) -> u32 {
        root_param_dwords(&self.params)
    }

    #[cfg(test)]
    pub(super) fn serialize(&self) -> Vec<u8> {
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: self.params.len() as u32,
                    pParameters: self.params.as_ptr(),
                    NumStaticSamplers: self.samplers.len() as u32,
                    pStaticSamplers: self.samplers.as_ptr(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                },
            },
        };
        // SAFETY: all parameters, boxed ranges and samplers outlive serialization.
        unsafe {
            let mut blob = None;
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).unwrap();
            let b = blob.unwrap();
            std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
                .to_vec()
        }
    }
}

fn map_compute_stage(t: &HostShader) -> Result<(CsCanonKind, Layout), Refusal> {
    if t.stage != HwStage::Cs {
        return Err(Refusal::Stages);
    }
    let (kind, limit, cap) = if t.root_uavs.is_empty()
        && t.root_srvs
            .iter()
            .all(|&s| matches!(s, SLOT_TABLES | SLOT_SHIFTS | SLOT_STRIDES))
        && t.user_data.iter().all(|u| u.index < 20)
    {
        (CsCanonKind::Standard, 20, 8)
    } else {
        (CsCanonKind::ExtendedRt, 28, 6)
    };
    let mut layout = Layout::default();
    let vis = D3D12_SHADER_VISIBILITY_ALL;
    let constants = layout.constants(vis, limit);
    let mut srvs = vec![(SLOT_TABLES, layout.tables(vis))];
    for reg in [SLOT_SHIFTS, SLOT_STRIDES] {
        srvs.push((reg, layout.srv(vis, reg, true)));
    }
    let mut uavs = Vec::new();
    if kind == CsCanonKind::ExtendedRt {
        srvs.push((SLOT_MEMORY, layout.srv(vis, SLOT_MEMORY, true)));
        uavs.push((
            SLOT_FAULTS,
            layout.descriptor(
                vis,
                D3D12_ROOT_PARAMETER_TYPE_UAV,
                SLOT_FAULTS,
                D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            ),
        ));
        for k in 0..sites::RTAS_VIEWS {
            let reg = sites::SLOT_RTAS + k;
            srvs.push((reg, layout.srv(vis, reg, true)));
        }
    }
    layout.map_stage(t, vis, constants, cap, &srvs, &uavs, None)?;
    Ok((kind, layout))
}

#[cfg(test)]
pub(super) fn check_compute(t: &HostShader) -> Option<Layout> {
    let (_, layout) = map_compute_stage(t).ok()?;
    layout.check_bindings(&[t]);
    Some(layout)
}

/// Call before the ordinary root is created, passing a closure over the
/// original device and flags. On None, use the unmodified pipeline path.
pub(crate) fn try_create<T>(
    bound: &mut [Stage],
    create: impl FnOnce(&[D3D12_ROOT_PARAMETER1], &[D3D12_STATIC_SAMPLER_DESC]) -> Option<T>,
) -> Option<T> {
    if !enabled() {
        return None;
    }
    let [stage] = bound else {
        return None;
    };
    let t = stage.translated();
    if t.replaced {
        return None;
    }
    let layout = match map_compute_stage(&t.host) {
        Ok((_, layout)) => layout,
        Err(reason) => {
            COUNTERS.refused(reason);
            return None;
        }
    };
    let made = layout.create(bound, create);
    if made.is_some() { COUNTERS.taken() } else { COUNTERS.failed() }
    made
}

/// The pipeline refused a canonical root at its creation: it is made again
/// with its own (counted as a failure).
pub(crate) fn pipeline_refused() {
    COUNTERS.failed();
}

#[cfg(test)]
pub(crate) fn shader(stage: HwStage, dwords: u32) -> HostShader {
    HostShader {
        stage,
        dxil: Vec::new(),
        user_data: dwords
            .checked_sub(1)
            .map(|index| larp_shader::emit::UserData {
                index,
                slot: 0,
                root: larp_shader::RootType::Constants,
                dword: 0,
            })
            .into_iter()
            .collect(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        promoted_cbvs: Vec::new(),
        promoted_srvs: Vec::new(),
        promoted_table_srvs: Vec::new(),
        promoted_bundle: 0,
        promoted_samplers: Vec::new(),
        promoted_table_uavs: Vec::new(),
        raw_uav_shift_base: 0,
        packed_shifts: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_roots_share_bytes_but_keep_each_binding_plan() {
        let empty = shader(HwStage::Cs, 0);
        let (kind, standard) = map_compute_stage(&empty).unwrap();
        assert_eq!(kind, CsCanonKind::Standard);
        assert_eq!(standard.cost(), 25);
        assert_eq!(standard.stages[0].user_data, Some((0, 20)));
        let mut t = shader(HwStage::Cs, 19);
        t.root_srvs = vec![SLOT_STRIDES, SLOT_TABLES, SLOT_SHIFTS];
        t.root_cbvs = vec![135, 128];
        t.promoted_cbvs = vec![(128, 0, 5), (135, 2, 65539)];
        let (_, mapped) = map_compute_stage(&t).unwrap();
        assert_ne!(standard.serialize(), mapped.serialize());
        t.root_cbvs.reverse();
        assert_eq!(map_compute_stage(&t).unwrap().1.serialize(), mapped.serialize());
        let stage = &mapped.stages[0];
        assert_eq!(stage.user_data, Some((0, 20)));
        assert_eq!(
            stage.root_srvs,
            [(SLOT_STRIDES, 3), (SLOT_TABLES, 1), (SLOT_SHIFTS, 2)]
        );
        assert_eq!(stage.promoted_cbvs, [(2, 65539, 5), (0, 5, 4)]);
        assert_eq!(mapped.ranges.len(), 1);
        assert_eq!(mapped.ranges[0].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_SRV);
        for &(_, _, i) in &stage.promoted_cbvs {
            let p = mapped.params[i as usize];
            assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_CBV);
            let d = unsafe { p.Anonymous.Descriptor };
            assert_eq!(d.RegisterSpace, ROOT_CBV_SPACE);
            assert_eq!(d.ShaderRegister, if i == 4 { 128 } else { 135 });
            assert_eq!(
                d.Flags,
                D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
            );
        }
    }

    #[test]
    fn every_compute_promotion_mask_has_exact_bindings_and_full_constants() {
        for (words, cap, limit) in [(0, 8, 20), (20, 8, 20), (21, 6, 28), (28, 6, 28)] {
            for mask in 0..1u32 << cap {
                let mut t = shader(HwStage::Cs, words);
                t.root_srvs = vec![SLOT_STRIDES, SLOT_SHIFTS, SLOT_TABLES];
                if words > 20 {
                    t.root_srvs.push(SLOT_MEMORY);
                    t.root_uavs.push(SLOT_FAULTS);
                    t.root_srvs.extend(sites::SLOT_RTAS..sites::SLOT_RTAS + sites::RTAS_VIEWS);
                }
                for i in (0..cap).rev().filter(|i| mask & (1 << i) != 0) {
                    t.root_cbvs.push(PROMOTED_CBV_BASE + i);
                    t.promoted_cbvs.push((PROMOTED_CBV_BASE + i, i, mask));
                }
                t.promoted_cbvs.reverse();
                let layout = check_compute(&t).unwrap();
                assert_eq!(layout.stages[0].user_data, Some((0, limit)));
                assert!(!layout.serialize().is_empty());
            }
        }
    }

    #[test]
    fn extended_layout_covers_all_acceleration_structures_and_faults() {
        let mut t = shader(HwStage::Cs, 28);
        t.root_srvs = vec![SLOT_MEMORY, SLOT_SHIFTS];
        t.root_srvs
            .extend(sites::SLOT_RTAS..sites::SLOT_RTAS + sites::RTAS_VIEWS);
        t.root_uavs.push(SLOT_FAULTS);
        let (kind, root) = map_compute_stage(&t).unwrap();
        assert_eq!(kind, CsCanonKind::ExtendedRt);
        assert_eq!(root.cost(), 45);
        let stage = &root.stages[0];
        assert_eq!(stage.root_uavs, [(SLOT_FAULTS, 5)]);
        for &(slot, i) in &stage.root_srvs {
            let p = root.params[i as usize];
            assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_SRV);
            let d = unsafe { p.Anonymous.Descriptor };
            assert_eq!(d.ShaderRegister, u32::from(slot));
            assert_eq!(
                d.Flags,
                if sites::is_rtas_slot(slot) {
                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                } else {
                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                }
            );
        }
        let blob = root.serialize();
        assert_eq!(
            blob,
            map_compute_stage(&shader(HwStage::Cs, 21))
                .unwrap()
                .1
                .serialize()
        );
        assert_ne!(
            blob,
            map_compute_stage(&shader(HwStage::Cs, 20))
                .unwrap()
                .1
                .serialize()
        );
    }

    #[test]
    fn sampler_order_filter_lod_and_anisotropy_are_part_of_the_signature() {
        let mut t = shader(HwStage::Cs, 12);
        let mut a = StaticSampler::from_words([0; 4]);
        a.max_lod = 12.0;
        let b = StaticSampler {
            filter: 0x55,
            max_anisotropy: 4,
            ..a
        };
        let blob = |samplers| {
            let mut t = t.clone();
            t.static_samplers = samplers;
            map_compute_stage(&t).unwrap().1.serialize()
        };
        let base = blob(vec![a, b]);
        assert_eq!(
            base,
            blob(vec![
                StaticSampler {
                    min_lod: -0.0,
                    mip_lod_bias: -0.0,
                    ..a
                },
                b
            ])
        );
        assert_ne!(base, blob(vec![b, a]));
        for changed in [
            StaticSampler {
                max_anisotropy: 16,
                ..b
            },
            StaticSampler { max_lod: 11.0, ..b },
            StaticSampler { filter: 0x15, ..b },
        ] {
            assert_ne!(base, blob(vec![a, changed]));
        }
        t.static_samplers = vec![a; SAMPLER_CAP + 1];
        assert_eq!(map_compute_stage(&t).err(), Some(Refusal::StaticSamplers));
        t.static_samplers = vec![StaticSampler {
            min_lod: f32::NAN,
            ..a
        }];
        assert_eq!(map_compute_stage(&t).err(), Some(Refusal::StaticSamplers));
    }

    #[test]
    fn canonical_roots_are_opt_in() {
        assert!(!parse_bool_env(None));
        assert!(!parse_bool_env(Some("")));
        assert!(!parse_bool_env(Some("0")));
        for on in ["1", " ON ", "true", "yes"] {
            assert!(parse_bool_env(Some(on)), "{on}");
        }
    }

    #[test]
    fn refusal_counters_cover_every_reason() {
        let c = Counters::new();
        for (i, &r) in Refusal::ALL.iter().enumerate() {
            assert_eq!(r as usize, i);
            c.refused(r);
        }
        c.taken();
        assert!(c.refused.iter().all(|n| n.load(Relaxed) == 1));
        assert_eq!(c.taken.load(Relaxed), 1);
    }

    #[test]
    fn refuse_unmapped_ambiguous_or_oversize_bindings() {
        let refused = |t: &HostShader, reason| assert_eq!(map_compute_stage(t).err(), Some(reason));
        refused(&shader(HwStage::Ps, 4), Refusal::Stages);
        refused(&shader(HwStage::Cs, 29), Refusal::UserData);
        let mut t = shader(HwStage::Cs, 4);
        t.root_srvs = vec![7];
        refused(&t, Refusal::RootSrv);
        t.root_srvs = vec![SLOT_TABLES; 2];
        refused(&t, Refusal::RootSrv);
        t.root_srvs.clear();
        t.root_uavs = vec![7];
        refused(&t, Refusal::RootUav);
        t.root_uavs.clear();
        t.root_cbvs = vec![0];
        refused(&t, Refusal::RootCbv);
        t.root_cbvs = vec![128, 128];
        t.promoted_cbvs = vec![(128, 1, 0), (129, 1, 1)];
        refused(&t, Refusal::RootCbv);
        t.root_cbvs = vec![134];
        t.promoted_cbvs = vec![(134, 1, 0)];
        t.root_srvs.push(SLOT_MEMORY);
        refused(&t, Refusal::RootCbv);
        t.root_srvs.clear();
        t.promoted_table_srvs.push((0, 1, 1, 1));
        refused(&t, Refusal::Promotions);
    }
}
