//! Ported from larp-more-better v0.6.3 (pipeline/dual.rs, GPL-3.0-or-later).
//!
//! Optional constant-specialized twins of a host pipeline (W11).
//!
//! A W11 profile (`LARP_UBER_CONSTS_SPEC`, [`crate::uber_spec`]) nominates
//! constant words of a compute or pixel program. A host pipeline whose stage
//! has a profile keeps its ordinary ("base") PSO and, beside it, a twin
//! made from a translation that folds those words to their profiled values
//! (or from `LARP_UBER_PRECOMPILED_DIR`). The twin shares the base's root
//! signature and binding ABI exactly; a command runs it only when every
//! assumed word is proven to hold its value ([`crate::uber_guard`]), and the
//! base everywhere else. The twin's blob is named from the base's name, the
//! assumptions and the twin's code: it never takes or overwrites a base
//! entry, and never enters the warm manifest.

use std::path::{Path, PathBuf};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::host::Stage;
use crate::uber_guard::{self, BoundCbv, ConstAssumptions, ConstKind, Hazards, Outcome, Predicate};

pub(crate) const PRECOMPILED_ENV: &str = "LARP_UBER_PRECOMPILED_DIR";

/// The kind a twin's blob is kept under (`super::blobs::pipeline`). Not
/// "graphics" even for a pixel twin: a graphics kind names the pipeline for
/// the warm manifest (`super::blobs::take_last_name`), which must keep the
/// base's name, and may pass a creation over while warming. A twin is never
/// a manifest entry; its blob is only counted with the compute ones.
pub(super) const BLOB_KIND: &str = "compute";

/// A made twin: its PSO, which stage of the pipeline it replaces and the
/// words it assumes.
pub(crate) struct Twin {
    pub(crate) pso: ID3D12PipelineState,
    /// Pre-cast like `HostPipeline::pso_unk`, for a bind that skips COM
    /// `QueryInterface`.
    pub(crate) pso_unk: Option<windows::core::IUnknown>,
    /// The index in `HostPipeline::stages` whose code it specializes.
    pub(crate) stage: usize,
    pub(crate) assumptions: &'static ConstAssumptions,
    /// Every assumed word is a root constant: decided exactly when the
    /// command is recorded ([`Twin::pick_by_roots`]).
    pub(crate) roots_only: bool,
    /// Its blob's name, for reports.
    pub(crate) name: String,
}

/// A twin's code and words, before its PSO is made.
pub(crate) struct Candidate {
    spec: crate::uber_spec::Candidate<'static>,
    stage: usize,
}

impl Candidate {
    pub(crate) fn bytecode(&self) -> D3D12_SHADER_BYTECODE {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: self.spec.code.as_ptr().cast(),
            BytecodeLength: self.spec.code.len(),
        }
    }

    /// The twin's blob name: from the base's full blob name (stages, root,
    /// fixed-function state), the assumptions and the twin's code, in the
    /// host cache's 32-hex-digit form ([`crate::uber_spec::Candidate::pso_key`]).
    pub(crate) fn pso_key(&self, base: &str) -> String {
        self.spec.pso_key(base)
    }

    pub(crate) fn finish(self, pso: ID3D12PipelineState, name: String) -> Twin {
        let roots_only = self.spec.assumptions.as_slice().iter().all(|w| w.kind == ConstKind::Ud);
        Twin {
            pso_unk: pso.cast::<windows::core::IUnknown>().ok(),
            pso,
            stage: self.stage,
            assumptions: self.spec.assumptions,
            roots_only,
            name,
        }
    }
}

/// Whether any twin can be made this run: the guard is on and a profile
/// was admitted.
pub(crate) fn enabled() -> bool {
    uber_guard::enabled() && crate::uber_spec::profile().is_some()
}

/// Whether stage `stage` of a pipeline can have a twin at all: the
/// unmodified translation of a compute or pixel program.
fn eligible(stage: &Stage) -> bool {
    matches!(stage.shader.stage, "compute" | "pixel")
        && !stage.quad
        && !stage.lean
        && !stage.fallback
        && !stage.translated().replaced
}

/// The twin code for stage `index` of a pipeline whose stage code is
/// `bytecode`: precompiled ([`PRECOMPILED_ENV`]) or translated with the
/// profile's assumptions. `None` leaves the pipeline with its base alone.
pub(crate) fn load(stage: &Stage, index: usize, bytecode: &[u8]) -> Option<Candidate> {
    if bytecode.is_empty() || !eligible(stage) {
        return None;
    }
    let assumptions = crate::uber_spec::profile()?.assumptions(&stage.shader.hash)?;
    let spec = match precompiled(stage, bytecode, assumptions) {
        Some(code) => crate::uber_spec::Candidate { code, assumptions },
        None => crate::uber_spec::Candidate::for_stage(stage, &stage.shader.container, bytecode)?,
    };
    if spec.code == bytecode {
        return None;
    }
    Some(Candidate { spec, stage: index })
}

/// The file a precompiled twin is looked for in: paired to the guest hash,
/// the exact base bytecode and the sorted assumptions, so that it can never
/// stand in for another base or another guard.
pub(crate) fn precompiled_path(dir: &Path, hash: &str, bytecode: &[u8], assumptions: &ConstAssumptions) -> PathBuf {
    let base = blake3::hash(bytecode);
    let spec = blake3::Hash::from_bytes(assumptions.cache_key());
    dir.join(format!("{hash}.{base}.{spec}.dxil"))
}

fn precompiled(stage: &Stage, bytecode: &[u8], assumptions: &ConstAssumptions) -> Option<Vec<u8>> {
    let dir = PathBuf::from(std::env::var_os(PRECOMPILED_ENV)?);
    let code = std::fs::read(precompiled_path(&dir, &stage.shader.hash, bytecode, assumptions)).ok()?;
    valid_container(&code).then_some(code)
}

/// A DXBC container with a DXIL part: what D3D12 can take as stage code.
fn valid_container(code: &[u8]) -> bool {
    larp_shader::Container::parse(code).is_ok_and(|c| c.part(larp_shader::FourCC::DXIL).is_some())
}

/// A compute pipeline's twin, made beside its base `base_name` with the
/// base's root signature. Its blob is kept like any compute pipeline's.
pub(crate) fn compute(
    stage: &Stage,
    bytecode: &[u8],
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    base_name: &str,
) -> Option<Twin> {
    let candidate = load(stage, 0, bytecode)?;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer the description never releases.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        CS: candidate.bytecode(),
        ..Default::default()
    };
    let name = candidate.pso_key(base_name);
    let made = super::blobs::pipeline(
        &name,
        BLOB_KIND,
        // SAFETY: the description and the twin's code outlive the call; the
        // cached blob outlives the attempt.
        |attempt| unsafe {
            let desc = super::host::with_cached(&desc, attempt.cached, |d, c| d.CachedPSO = c);
            attempt.create(larp_shader::emit::host::PipelineDesc::Compute(device, &desc))
        },
    );
    finish(candidate, made, name)
}

/// A graphics pipeline's pixel twin: `desc` is the base's description, the
/// twin's differs only in its pixel stage. `make` creates and caches a
/// description under a name, as the base's maker does but under
/// [`BLOB_KIND`].
pub(crate) fn graphics(
    stages: &[Stage],
    bytecode: &[&[u8]],
    desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    base_name: &str,
    make: impl FnOnce(&D3D12_GRAPHICS_PIPELINE_STATE_DESC, &str) -> windows::core::Result<ID3D12PipelineState>,
) -> Option<Twin> {
    // Only a pixel stage is profiled; the vertex stage keeps its code.
    let (index, stage) = stages.iter().enumerate().skip(1).find(|(_, s)| s.shader.stage == "pixel")?;
    let candidate = load(stage, index, bytecode.get(index)?)?;
    // SAFETY: a bitwise copy of a description of borrowed pointers, every
    // one of which outlives both creations; the copy is never dropped.
    let mut twin = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    twin.PS = candidate.bytecode();
    let name = candidate.pso_key(base_name);
    let made = make(&twin, &name);
    finish(candidate, made, name)
}

fn finish(candidate: Candidate, made: windows::core::Result<ID3D12PipelineState>, name: String) -> Option<Twin> {
    match made {
        Ok(pso) => {
            tracing::debug!(name, words = candidate.spec.assumptions.as_slice().len(), "W11 twin pipeline: made");
            Some(candidate.finish(pso, name))
        }
        Err(error) => {
            // The base stays the only pipeline: nothing is lost but the twin.
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(%error, name, "W11 twin pipeline: refused, the base runs alone"));
            None
        }
    }
}

/// Whether the root constants alone decide `assumptions`: `Some(true)` when
/// every assumed word is a root constant holding its value, `Some(false)`
/// when one differs or is missing, `None` when a CBV word needs a guard
/// that only the submission can evaluate ([`Predicate`]).
fn roots_decide<'a>(
    assumptions: &ConstAssumptions,
    mut constants: impl FnMut(u8) -> Option<&'a [u32]>,
) -> Result<Option<()>, Outcome> {
    let mut cbv = false;
    for word in assumptions.as_slice() {
        match word.kind {
            ConstKind::Ud => {
                let value = constants(word.table_slot).and_then(|words| words.get(word.byte_off as usize)).copied();
                match value {
                    Some(v) if v == word.value => {}
                    Some(_) => return Err(Outcome::Mismatch),
                    None => return Err(Outcome::Unmapped),
                }
            }
            ConstKind::Cbv => cbv = true,
        }
    }
    Ok((!cbv).then_some(()))
}

impl Twin {
    /// Records this command with the twin? Only a roots-only twin can be
    /// decided here, from the command's own root constants (the title's
    /// root parameter `slot` → its dwords): every word must hold its value.
    /// A twin with a CBV word is never picked here; its command uses
    /// [`Twin::capture`] and a predicate.
    pub(crate) fn pick_by_roots<'a>(&self, constants: impl FnMut(u8) -> Option<&'a [u32]>) -> bool {
        if !self.roots_only {
            return false;
        }
        let outcome = match roots_decide(self.assumptions, constants) {
            Ok(Some(())) => Outcome::Hit,
            Ok(None) => return false,
            Err(reason) => reason,
        };
        uber_guard::count(outcome);
        outcome == Outcome::Hit
    }

    /// The command's guard, captured from its roots and bound CBVs before
    /// they change: evaluate or publish it under the submission lock. An
    /// `Err` means the base, already decided (and counted).
    pub(crate) fn capture<'a>(
        &self,
        constants: impl FnMut(u8) -> Option<&'a [u32]>,
        cbv: impl FnMut(u8, u16) -> Option<BoundCbv>,
    ) -> Result<Predicate, Outcome> {
        Predicate::capture(self.assumptions, constants, cbv).inspect_err(|&reason| uber_guard::count(reason))
    }

    /// Captures and evaluates at once, for a caller that holds the
    /// submission lock and knows the hazards of the whole submission.
    pub(crate) fn select<'a>(
        &self,
        constants: impl FnMut(u8) -> Option<&'a [u32]>,
        cbv: impl FnMut(u8, u16) -> Option<BoundCbv>,
        hazards: &Hazards<'_>,
    ) -> bool {
        let Ok(predicate) = self.capture(constants, cbv) else {
            return false;
        };
        let outcome = predicate.evaluate(hazards);
        uber_guard::count(outcome);
        outcome == Outcome::Hit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uber_guard::ConstAssumption;

    fn ud(slot: u8, dword: u32, value: u32) -> ConstAssumption {
        ConstAssumption { kind: ConstKind::Ud, table_slot: slot, ud_index: 3, entry_idx: 0, byte_off: dword, value }
    }

    #[test]
    fn root_constants_decide_only_roots_only_twins() {
        let a = ConstAssumptions::new(vec![ud(2, 1, 9), ud(4, 0, 7)]).unwrap();
        let roots = |slot: u8| match slot {
            2 => Some(&[0u32, 9][..]),
            4 => Some(&[7u32][..]),
            _ => None,
        };
        assert_eq!(roots_decide(&a, roots), Ok(Some(())));
        assert_eq!(roots_decide(&a, |s| (s == 2).then_some(&[0u32, 9][..])), Err(Outcome::Unmapped));
        assert_eq!(roots_decide(&a, |s| if s == 2 { Some(&[0u32, 8][..]) } else { roots(s) }), Err(Outcome::Mismatch));
        // Too short a root: unmapped, never an out-of-bounds read.
        assert_eq!(roots_decide(&a, |s| if s == 2 { Some(&[0u32][..]) } else { roots(s) }), Err(Outcome::Unmapped));
        let with_cbv = ConstAssumptions::new(vec![
            ud(2, 1, 9),
            ConstAssumption { kind: ConstKind::Cbv, table_slot: 1, ud_index: 0, entry_idx: 2, byte_off: 8, value: 5 },
        ])
        .unwrap();
        // A matching root leaves the CBV word to the predicate.
        assert_eq!(roots_decide(&with_cbv, roots), Ok(None));
        // A mismatching root decides the base before any CBV is looked at.
        assert_eq!(roots_decide(&with_cbv, |_| Some(&[0u32, 0][..])), Err(Outcome::Mismatch));
    }

    #[test]
    fn precompiled_twins_are_paired_to_base_code_and_guards() {
        let a = ConstAssumptions::new(vec![ud(2, 1, 9)]).unwrap();
        let b = ConstAssumptions::new(vec![ud(2, 1, 10)]).unwrap();
        let dir = Path::new("twins");
        let path = precompiled_path(dir, "0123456789abcdef", b"base", &a);
        let name = path.file_name().unwrap().to_str().unwrap();
        assert!(name.starts_with("0123456789abcdef.") && name.ends_with(".dxil"));
        assert_eq!(name.split('.').count(), 4);
        assert_ne!(path, precompiled_path(dir, "0123456789abcdef", b"other", &a));
        assert_ne!(path, precompiled_path(dir, "0123456789abcdef", b"base", &b));
        assert_ne!(path, precompiled_path(dir, "fedcba9876543210", b"base", &a));
        assert_eq!(path, precompiled_path(dir, "0123456789abcdef", b"base", &a));
    }

    #[test]
    fn only_dxbc_containers_with_dxil_are_taken() {
        assert!(!valid_container(b""));
        assert!(!valid_container(b"DXIL not a container"));
        assert!(!valid_container(&[0u8; 64]));
    }

    #[test]
    fn twin_names_never_collide_with_their_base() {
        let a = ConstAssumptions::new(vec![ud(2, 1, 9)]).unwrap();
        let a: &'static ConstAssumptions = Box::leak(Box::new(a));
        let base = super::super::blobs::name("compute", b"root", &[b"code"], "");
        let candidate = Candidate { spec: crate::uber_spec::Candidate { code: b"twin".to_vec(), assumptions: a }, stage: 0 };
        let key = candidate.pso_key(&base);
        assert_eq!(key.len(), base.len());
        assert!(key.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(key, base);
        assert_eq!(key, candidate.pso_key(&base));
    }
}
