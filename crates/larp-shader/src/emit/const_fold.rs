//! Ported from larp-more-better v0.6.3 (const_fold.rs, GPL-3.0-or-later).
//!
//! Scoped substitutions for constant root words and statically addressed CBV loads.
//! Only the specialized translation may see these values. The base stays in its
//! normal cache and remains the fallback for every draw or dispatch.

use std::cell::RefCell;

use super::{HostShader, ShaderError};

/// Where an assumed constant lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConstKind {
    /// A root-constant dword: `table_slot` is the root parameter, `byte_off` the dword index.
    Ud,
    /// A dword of a table constant buffer: entry `entry_idx` of root table `table_slot`, at `byte_off`.
    Cbv,
}

/// One word the translation may treat as the constant `value`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConstAssumption {
    pub kind: ConstKind,
    pub table_slot: u8,
    pub ud_index: u8,
    pub entry_idx: u16,
    pub byte_off: u32,
    pub value: u32,
}

impl ConstAssumption {
    fn at(&self, kind: ConstKind, table_slot: u8, entry_idx: u16, byte_off: u32) -> bool {
        self.kind == kind
            && self.table_slot == table_slot
            && self.entry_idx == entry_idx
            && self.byte_off == byte_off
    }
}

/// The sorted assumptions one program is specialized to.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConstAssumptions(Vec<ConstAssumption>);

impl ConstAssumptions {
    fn new(mut list: Vec<ConstAssumption>) -> Option<Self> {
        list.sort_unstable();
        list.dedup();
        // Lookup uses logical location, independent of the profiling SGPR.
        // Reject ambiguous words even if their ud_index differs.
        for (i, a) in list.iter().enumerate() {
            if (a.kind == ConstKind::Ud && a.entry_idx != 0)
                || (a.kind == ConstKind::Cbv
                    && (!a.byte_off.is_multiple_of(4) || a.byte_off.checked_add(4).is_none()))
                || list[..i]
                    .iter()
                    .any(|b| b.at(a.kind, a.table_slot, a.entry_idx, a.byte_off))
            {
                return None;
            }
        }
        (!list.is_empty()).then_some(Self(list))
    }

    /// LMB W11 v1 encoding. Include this digest alongside the exact base and
    /// specialized bytecode identities, never in place of either.
    pub fn cache_key(&self) -> [u8; 32] {
        let mut hash = blake3::Hasher::new();
        hash.update(b"W11-UBER-CONST-FOLD-v1 ");
        hash.update(&(self.0.len() as u32).to_le_bytes());
        for word in &self.0 {
            hash.update(&[
                u8::from(word.kind == ConstKind::Cbv),
                word.table_slot,
                word.ud_index,
            ]);
            hash.update(&word.entry_idx.to_le_bytes());
            hash.update(&word.byte_off.to_le_bytes());
            hash.update(&word.value.to_le_bytes());
        }
        *hash.finalize().as_bytes()
    }

    /// Translate only the exact original program. Reject overrides, zero
    /// substitutions and changes to any host binding or metadata.
    pub fn specialize(
        &self,
        base: &HostShader,
        bytecode: &[u8],
        container: &[u8],
    ) -> Option<Vec<u8>> {
        if active() || bytecode.is_empty() {
            return None;
        }
        // Translated::store_dxil moves the bytes out of the host metadata.
        let mut original = super::translate(container).ok()?;
        if original.dxil != bytecode {
            return None;
        }
        if base.dxil.is_empty() {
            original.dxil.clear();
        }
        if original != *base {
            return None;
        }
        let (result, hits) = translate_with_const_assumptions(container, self);
        let mut candidate = result.ok()?;
        if hits == 0 || candidate.dxil == bytecode {
            return None;
        }
        let code = std::mem::replace(&mut candidate.dxil, original.dxil);
        (candidate == *base).then_some(code)
    }

    /// The assumed value at byte offset `byte_off` of entry `entry_idx` of root table `table_slot`.
    fn cbv(&self, table_slot: u8, entry_idx: u16, byte_off: u32) -> Option<u32> {
        self.0
            .iter()
            .find(|a| a.at(ConstKind::Cbv, table_slot, entry_idx, byte_off))
            .map(|a| a.value)
    }

    /// The assumed value of root-constant dword `dword` of root parameter `table_slot`.
    fn ud(&self, table_slot: u8, dword: u32) -> Option<u32> {
        self.0
            .iter()
            .find(|a| a.at(ConstKind::Ud, table_slot, 0, dword))
            .map(|a| a.value)
    }
}

impl HostShader {
    /// Build a validated set of guarded words from (root slot, user-data index,
    /// optional table entry, offset, value). A missing entry denotes a root
    /// constant with a dword index. Table offsets are in bytes.
    pub fn const_assumptions(
        words: impl IntoIterator<Item = (u8, u8, Option<u16>, u32, u32)>,
    ) -> Option<ConstAssumptions> {
        ConstAssumptions::new(
            words
                .into_iter()
                .map(
                    |(table_slot, ud_index, entry, byte_off, value)| ConstAssumption {
                        kind: if entry.is_some() {
                            ConstKind::Cbv
                        } else {
                            ConstKind::Ud
                        },
                        table_slot,
                        ud_index,
                        entry_idx: entry.unwrap_or_default(),
                        byte_off,
                        value,
                    },
                )
                .collect(),
        )
    }
}

struct Scope {
    assumptions: ConstAssumptions,
    hits: u32,
}

thread_local! {
    static LOWERING: RefCell<Option<Scope>> = const { RefCell::new(None) };
}

pub(super) fn active() -> bool {
    LOWERING.with(|scope| scope.borrow().is_some())
}

fn lookup(value: impl FnOnce(&ConstAssumptions) -> Option<u32>) -> Option<u32> {
    LOWERING.with(|slot| {
        let mut slot = slot.borrow_mut();
        let scope = slot.as_mut()?;
        let value = value(&scope.assumptions)?;
        scope.hits = scope.hits.saturating_add(1);
        Some(value)
    })
}

/// A statically addressed table load. Dynamic addresses cannot use this path.
pub(super) fn cbv_value(table_slot: u8, entry_idx: u16, byte_off: u32) -> Option<u32> {
    lookup(|a| a.cbv(table_slot, entry_idx, byte_off))
}

/// A root parameter of type Constants, indexed in dwords.
pub(super) fn ud_value(table_slot: u8, dword: u32) -> Option<u32> {
    lookup(|a| a.ud(table_slot, dword))
}

/// Translates one guarded twin. The caller must validate its ABI and guard
/// every assumption at execution. Ordinary translations never install a scope.
pub fn translate_with_const_assumptions(
    container: &[u8],
    assumptions: &ConstAssumptions,
) -> (Result<HostShader, ShaderError>, u32) {
    with_assumptions(assumptions, || super::translate(container))
}

fn with_assumptions<T>(assumptions: &ConstAssumptions, f: impl FnOnce() -> T) -> (T, u32) {
    struct Restore(Option<Scope>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LOWERING.with(|slot| slot.replace(self.0.take()));
        }
    }
    let _restore = Restore(LOWERING.with(|slot| {
        slot.replace(Some(Scope {
            assumptions: assumptions.clone(),
            hits: 0,
        }))
    }));
    let code = f();
    let hits = LOWERING.with(|slot| slot.borrow().as_ref().map_or(0, |scope| scope.hits));
    (code, hits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assumptions_match_exact_slot_entry_and_word() {
        let assumptions = ConstAssumptions::new(vec![ConstAssumption {
            kind: ConstKind::Cbv,
            table_slot: 2,
            ud_index: 0,
            entry_idx: 4,
            byte_off: 16,
            value: 23,
        }])
        .unwrap();
        assert_eq!(assumptions.cbv(2, 4, 16), Some(23));
        assert_eq!(assumptions.cbv(2, 4, 12), None);
        assert_eq!(assumptions.cbv(2, 5, 16), None);
        assert_eq!(assumptions.ud(2, 16), None);
        assert_eq!(cbv_value(2, 4, 16), None);
    }

    #[test]
    fn stable_key_and_unambiguous_locations() {
        let ud = (2, 7, None, 3, 9);
        let cbv = (2, 7, Some(0), 12, 0x80000000);
        let key = |words| HostShader::const_assumptions(words).unwrap().cache_key();
        assert_eq!(
            key([ud, cbv]),
            HostShader::const_assumptions([cbv, ud, ud])
                .unwrap()
                .cache_key()
        );
        for other in [
            (2, 7, None, 3, 10),
            (2, 8, None, 3, 9),
            (3, 7, None, 3, 9),
            (2, 7, Some(0), 4, 9),
        ] {
            assert_ne!(key([ud, cbv]), key([other, cbv]));
        }
        assert!(HostShader::const_assumptions([ud, (2, 8, None, 3, 10)]).is_none());
        assert!(HostShader::const_assumptions([(1, 0, Some(0), 3, 0)]).is_none());
        assert!(HostShader::const_assumptions([(1, 0, Some(0), u32::MAX - 3, 0)]).is_none());
        assert!(HostShader::const_assumptions([]).is_none());
    }

    #[test]
    fn scopes_isolate_hits_threads_and_unwinds() {
        let words =
            HostShader::const_assumptions([(2, 7, None, 3, 9), (2, 7, Some(0), 12, 0x80000000)])
                .unwrap();
        let inner = HostShader::const_assumptions([(2, 7, None, 3, 17)]).unwrap();
        let (_, hits) = with_assumptions(&words, || {
            assert_eq!(ud_value(2, 3), Some(9));
            assert_eq!(ud_value(2, 12), None);
            assert_eq!(cbv_value(2, 0, 12), Some(0x80000000));
            assert!(!std::thread::spawn(active).join().unwrap());
            assert_eq!(with_assumptions(&inner, || ud_value(2, 3)), (Some(17), 1));
            assert!(
                std::panic::catch_unwind(|| with_assumptions(&inner, || panic!("unwind"))).is_err()
            );
            assert_eq!(ud_value(2, 3), Some(9));
        });
        assert_eq!(hits, 3);
        assert!(!active());
        assert!(
            std::panic::catch_unwind(|| with_assumptions(&inner, || panic!("unwind"))).is_err()
        );
        assert!(!active());
        let (result, hits) = translate_with_const_assumptions(&[], &words);
        assert!(result.is_err());
        assert_eq!(hits, 0);
        assert!(!active());
    }
}
