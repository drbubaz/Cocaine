//! Ported from larp-more-better v0.6.3 (uber_guard.rs, GPL-3.0-or-later).
//!
//! Exact per-command guard for a single-bank constant-specialized twin.

use crate::shadow::Shadow;
use larp_shader::emit::HostShader;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ConstKind {
    Ud,
    Cbv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ConstAssumption {
    pub(crate) kind: ConstKind,
    pub(crate) table_slot: u8,
    pub(crate) ud_index: u8,
    pub(crate) entry_idx: u16,
    pub(crate) byte_off: u32,
    pub(crate) value: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConstAssumptions {
    words: Vec<ConstAssumption>,
    cache_key: [u8; 32],
}

// The shader crate owns validation and the W11 encoding. This adapter is
// shared by profiling, cache lookup and translation.
fn shader_word(w: &ConstAssumption) -> (u8, u8, Option<u16>, u32, u32) {
    (
        w.table_slot,
        w.ud_index,
        (w.kind == ConstKind::Cbv).then_some(w.entry_idx),
        w.byte_off,
        w.value,
    )
}

impl ConstAssumptions {
    pub(crate) fn new(mut words: Vec<ConstAssumption>) -> Option<Self> {
        if words
            .iter()
            .any(|w| w.kind == ConstKind::Ud && w.entry_idx != 0)
        {
            return None;
        }
        words.sort_unstable();
        words.dedup();
        let cache_key = HostShader::const_assumptions(words.iter().map(shader_word))?.cache_key();
        Some(Self { words, cache_key })
    }

    pub(crate) fn as_slice(&self) -> &[ConstAssumption] {
        &self.words
    }

    pub(crate) fn cache_key(&self) -> [u8; 32] {
        self.cache_key
    }

    /// Only call for the original, unmodified CS/PS. Use the returned bytes
    /// exclusively with a predicate built from this same set.
    pub(crate) fn specialize(
        &self,
        base: &HostShader,
        bytecode: &[u8],
        container: &[u8],
    ) -> Option<Vec<u8>> {
        if !enabled()
            || !matches!(
                base.stage,
                larp_shader::HwStage::Cs | larp_shader::HwStage::Ps
            )
        {
            return None;
        }
        HostShader::const_assumptions(self.words.iter().map(shader_word))?
            .specialize(base, bytecode, container)
    }
}

pub(crate) const PREDICATE_CBV_ENV: &str = "LARP_UBER_PREDICATE_CBV";

/// Explicit opt-in: `LARP_UBER_PREDICATE_CBV=1`, or a W11 profile named by
/// `LARP_UBER_CONSTS_SPEC` without `LARP_UBER_PREDICATE_CBV=0`. Without a
/// valid profile the caller can only use the base.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = enabled_from(
            std::env::var(PREDICATE_CBV_ENV).ok().as_deref(),
            std::env::var_os(crate::uber_spec::SPEC_ENV).is_some_and(|p| !p.is_empty()),
        );
        if on {
            tracing::info!("W11 guarded twins: on ({PREDICATE_CBV_ENV}, {})", crate::uber_spec::SPEC_ENV);
        }
        on
    })
}

fn enabled_from(predicate_cbv: Option<&str>, spec: bool) -> bool {
    let off = predicate_cbv.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    });
    parse_predicate_cbv_env(predicate_cbv) || (spec && !off)
}

pub(crate) fn parse_predicate_cbv_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Hit,
    Unmapped,
    GpuWritten,
    Mismatch,
    CopyOverlap,
    Repeat,
}

static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(crate) fn count(outcome: Outcome) {
    COUNTS[outcome as usize].fetch_add(1, Relaxed);
}

pub(crate) fn report() {
    if enabled() {
        let [
            hits,
            fb_unmapped,
            fb_gpu_written,
            fb_mismatch,
            fb_copy_overlap,
            fb_repeat,
        ] = COUNTS.each_ref().map(|c| c.load(Relaxed));
        tracing::info!(
            hits,
            fb_unmapped,
            fb_gpu_written,
            fb_mismatch,
            fb_copy_overlap,
            fb_repeat,
            "W11 guarded twins"
        );
    }
}

/// Half-open overlap between a watched dword and an operation's destination.
pub(crate) fn range_overlaps_word(word_addr: u64, dst: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    match (word_addr.checked_add(4), dst.checked_add(len)) {
        (Some(word_end), Some(dst_end)) => word_addr < dst_end && dst < word_end,
        _ => true,
    }
}

/// The exact view bound for this command. Return None from the resolver for
/// an absent/stale table, a null descriptor, a deferred scratch copy or a
/// binding whose backing resource cannot be identified.
pub(crate) struct BoundCbv {
    pub(crate) shadow: Arc<Shadow>,
    pub(crate) title_address: u64,
    pub(crate) byte_len: u64,
    pub(crate) bound_gpu_va: u64,
}

struct Source {
    shadow: Arc<Shadow>,
    offset: u64,
    word_addr: u64,
    expected: u32,
}

fn word_address(base: u64, len: u64, byte: u32) -> Option<u64> {
    let offset = u64::from(byte);
    if base == 0 || !base.is_multiple_of(4) || !byte.is_multiple_of(4) || offset + 4 > len {
        return None;
    }
    base.checked_add(len)?;
    base.checked_add(offset)
}

/// Rejects a source the GPU may write, or whose bytes are not the title's
/// own CPU-written ones, before anything is read from it.
fn check_source(s: &Source, hazards: &Hazards<'_>) -> Result<(), Outcome> {
    // Includes GPU-owned, uploaded, piece and fed copies.
    if s.shadow.only_held() || s.shadow.readback().is_some() || s.shadow.carded() || s.shadow.writes_pending() {
        return Err(Outcome::GpuWritten);
    }
    hazards.check(s.word_addr)
}

/// One dword at `byte_off` of the bound constant view `view`, read under the
/// same rules as a guard's source: unmapped, misaligned, out-of-view or
/// GPU-written words are refused with the reason, never read.
pub(crate) fn read_word(view: BoundCbv, byte_off: u32, hazards: &Hazards<'_>) -> Result<u32, Outcome> {
    let word = ConstAssumption {
        kind: ConstKind::Cbv,
        table_slot: 0,
        ud_index: 0,
        entry_idx: 0,
        byte_off,
        value: 0,
    };
    let source = Source::resolve(view, &word).ok_or(Outcome::Unmapped)?;
    if hazards.repeated {
        return Err(Outcome::Repeat);
    }
    check_source(&source, hazards)?;
    source.read().ok_or(Outcome::Unmapped)
}

impl Source {
    fn resolve(view: BoundCbv, word: &ConstAssumption) -> Option<Self> {
        let BoundCbv {
            shadow,
            title_address,
            byte_len,
            bound_gpu_va,
        } = view;
        let word_addr = word_address(title_address, byte_len, word.byte_off)?;
        let base = shadow.offset_in(title_address)?;
        if bound_gpu_va == 0
            || bound_gpu_va.checked_add(byte_len).is_none()
            || base.checked_add(byte_len)? > shadow.span().1
            || shadow.gpu(title_address) != bound_gpu_va
        {
            return None;
        }
        let offset = shadow.offset_in(word_addr)?;
        Some(Self {
            shadow,
            offset,
            word_addr,
            expected: word.value,
        })
    }

    fn read(&self) -> Option<u32> {
        let buffer = &self.shadow.buffer;
        let mut heap = D3D12_HEAP_PROPERTIES::default();
        unsafe { buffer.GetHeapProperties(Some(&mut heap), None) }.ok()?;
        if heap.Type != D3D12_HEAP_TYPE_UPLOAD
            && !(heap.Type == D3D12_HEAP_TYPE_CUSTOM
                && heap.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
                && heap.MemoryPoolPreference == D3D12_MEMORY_POOL_L0)
        {
            return None;
        }
        let begin = usize::try_from(self.offset).ok()?;
        let end = begin.checked_add(4)?;
        let desc = unsafe { buffer.GetDesc() };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            || end as u64 > desc.Width
            || end > isize::MAX as usize
        {
            return None;
        }
        let mut ptr = std::ptr::null_mut();
        // SAFETY: the checked range is part of the bound CPU-visible resource.
        // The submission lock prevents concurrent recording-side writes to the
        // guard slot, and callers have rejected GPU writes to this source.
        unsafe {
            buffer.Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: begin,
                    End: end,
                }),
                Some(&mut ptr),
            )
        }
        .ok()?;
        let result = if ptr.is_null() {
            None
        } else {
            let data = unsafe { ptr.cast::<u8>().add(begin) };
            Some(u32::from_le_bytes(std::array::from_fn(|i| unsafe {
                data.add(i).read_volatile()
            })))
        };
        unsafe { buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        result
    }
}

/// GPU destinations in title address space, each (start, length). Include
/// pending writes across the full submission. Unknown writes taint every CBV.
pub(crate) struct Hazards<'a> {
    pub(crate) repeated: bool,
    pub(crate) unknown_writes: bool,
    pub(crate) gpu_writes: &'a [(u64, u64)],
    pub(crate) copies: &'a [(u64, u64)],
}

impl Hazards<'_> {
    fn check(&self, addr: u64) -> Result<(), Outcome> {
        let overlaps = |&(dst, len): &(u64, u64)| range_overlaps_word(addr, dst, len);
        if self.copies.iter().any(overlaps) {
            return Err(Outcome::CopyOverlap);
        }
        let start = usize::try_from(addr).map_err(|_| Outcome::Unmapped)?;
        let end = start.checked_add(4).ok_or(Outcome::Unmapped)?;
        if self.unknown_writes
            || self.gpu_writes.iter().any(overlaps)
            || crate::host::flights_write(start, end)
            || crate::regions::touches_owned(start, 4)
        {
            return Err(Outcome::GpuWritten);
        }
        Ok(())
    }
}

fn compare(actual: Option<u32>, expected: u32) -> Result<(), Outcome> {
    match actual {
        Some(value) if value == expected => Ok(()),
        Some(_) => Err(Outcome::Mismatch),
        None => Err(Outcome::Unmapped),
    }
}

/// Resolve every word, with no way to silently drop a missing source.
fn capture<'a, T>(
    assumptions: &ConstAssumptions,
    mut constants: impl FnMut(u8) -> Option<&'a [u32]>,
    mut resolve: impl FnMut(&ConstAssumption) -> Option<T>,
) -> Result<Vec<T>, Outcome> {
    let mut sources = Vec::new();
    for word in assumptions.as_slice() {
        match word.kind {
            ConstKind::Ud => {
                let value = constants(word.table_slot)
                    .and_then(|words| words.get(word.byte_off as usize))
                    .copied();
                compare(value, word.value)?;
            }
            ConstKind::Cbv => sources.push(resolve(word).ok_or(Outcome::Unmapped)?),
        }
    }
    Ok(sources)
}

fn evaluate<T>(
    sources: &[T],
    hazards: &Hazards<'_>,
    mut check: impl FnMut(&T) -> Result<(), Outcome>,
    mut read: impl FnMut(&T) -> (Option<u32>, u32),
) -> Outcome {
    if hazards.repeated {
        return Outcome::Repeat;
    }
    if hazards.unknown_writes && !sources.is_empty() {
        return Outcome::GpuWritten;
    }
    // Disqualify the entire command before touching any mapped resource.
    for source in sources {
        if let Err(reason) = check(source) {
            return reason;
        }
    }
    for source in sources {
        let (value, expected) = read(source);
        if let Err(reason) = compare(value, expected) {
            return reason;
        }
    }
    Outcome::Hit
}

/// One command's immutable root snapshot and retained CBV bindings. Failures
/// during capture must record only the base PSO. Initialize a deferred
/// D3D12 predicate slot to 1 (base) until the submission lock is held.
pub(crate) struct Predicate {
    sources: Vec<Source>,
}

impl Predicate {
    /// Capture from the active graphics or compute roots before they change.
    pub(crate) fn capture<'a>(
        assumptions: &ConstAssumptions,
        constants: impl FnMut(u8) -> Option<&'a [u32]>,
        mut cbv: impl FnMut(u8, u16) -> Option<BoundCbv>,
    ) -> Result<Self, Outcome> {
        let sources = capture(assumptions, constants, |word| {
            Source::resolve(cbv(word.table_slot, word.entry_idx)?, word)
        })?;
        Ok(Self { sources })
    }

    /// Evaluate after uploads under the submission lock. The checked bytes
    /// must remain immutable until GPU completion. Replays use the base.
    pub(crate) fn evaluate(&self, hazards: &Hazards<'_>) -> Outcome {
        evaluate(
            &self.sources,
            hazards,
            |s| check_source(s, hazards),
            |s| (s.read(), s.expected),
        )
    }

    /// D3D12 skips the twin on nonzero and skips the base on zero. Use the
    /// command's own aligned upload slot, held until the list is joined.
    pub(crate) fn publish(&self, slot: &mut u64, hazards: &Hazards<'_>) {
        let outcome = self.evaluate(hazards);
        count(outcome);
        // SAFETY: exclusive access to one aligned, live upload word.
        unsafe { std::ptr::write_volatile(slot, u64::from(outcome != Outcome::Hit)) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_four_watched_bytes_are_tainted() {
        assert!(!range_overlaps_word(100, 96, 4));
        assert!(range_overlaps_word(100, 99, 2));
        assert!(range_overlaps_word(100, 103, 1));
        assert!(!range_overlaps_word(100, 104, 8));
        assert!(!range_overlaps_word(100, 100, 0));
        assert!(range_overlaps_word(u64::MAX, 0, 1));
        assert!(range_overlaps_word(100, u64::MAX, 2));
    }

    fn words() -> ConstAssumptions {
        let ud = ConstAssumption {
            kind: ConstKind::Ud,
            table_slot: 2,
            ud_index: 7,
            entry_idx: 0,
            byte_off: 1,
            value: 9,
        };
        let cbv = ConstAssumption {
            kind: ConstKind::Cbv,
            table_slot: 1,
            entry_idx: 4,
            byte_off: 4,
            value: 12,
            ..ud
        };
        ConstAssumptions::new(vec![
            ud,
            cbv,
            ConstAssumption {
                byte_off: 8,
                value: 13,
                ..cbv
            },
        ])
        .unwrap()
    }

    #[test]
    fn guard_and_translator_agree_on_the_exact_w11_key() {
        let a = words();
        let lowered = HostShader::const_assumptions([
            (1, 7, Some(4), 8, 13),
            (2, 7, None, 1, 9),
            (1, 7, Some(4), 4, 12),
        ])
        .unwrap();
        assert_eq!(a.cache_key(), lowered.cache_key());
        assert!(ConstAssumptions::new(vec![]).is_none());
        let mut conflict = a.words.clone();
        conflict.push(ConstAssumption {
            value: 0,
            ..conflict[0]
        });
        assert!(ConstAssumptions::new(conflict).is_none());
    }

    #[test]
    fn missing_or_changed_words_never_select_the_twin() {
        let a = words();
        let roots = |slot| (slot == 2).then_some([7, 9].as_slice());
        assert_eq!(capture(&a, |_| None, |_| Some(())), Err(Outcome::Unmapped));
        assert_eq!(
            capture(&a, |_| Some(&[9]), |_| Some(())),
            Err(Outcome::Unmapped)
        );
        assert_eq!(
            capture(&a, |_| Some(&[9, 0]), |_| Some(())),
            Err(Outcome::Mismatch)
        );
        assert_eq!(
            capture(&a, roots, |w| (w.byte_off == 4).then_some(())),
            Err(Outcome::Unmapped)
        );
        let sources = capture(&a, roots, |w| {
            assert_eq!((w.table_slot, w.entry_idx), (1, 4));
            Some((100 + u64::from(w.byte_off), w.value))
        })
        .unwrap();
        assert_eq!(sources, [(104, 12), (108, 13)]);
        let mut h = Hazards {
            repeated: false,
            unknown_writes: false,
            gpu_writes: &[],
            copies: &[],
        };
        let run = |h: &Hazards<'_>, last| {
            evaluate(
                &sources,
                h,
                |s| h.check(s.0),
                |s| (if s.0 == 108 { last } else { Some(12) }, s.1),
            )
        };
        assert_eq!(run(&h, Some(13)), Outcome::Hit);
        assert_eq!(run(&h, Some(12)), Outcome::Mismatch);
        assert_eq!(run(&h, None), Outcome::Unmapped);
        h.gpu_writes = &[(111, 1)];
        assert_eq!(
            evaluate(
                &sources,
                &h,
                |s| h.check(s.0),
                |_| panic!("hazard must precede reads")
            ),
            Outcome::GpuWritten
        );
        h.gpu_writes = &[(100, 4)];
        h.copies = &[(108, 1)];
        assert_eq!(run(&h, Some(13)), Outcome::CopyOverlap);
        h.copies = &[];
        h.unknown_writes = true;
        assert_eq!(run(&h, Some(13)), Outcome::GpuWritten);
        h.repeated = true;
        assert_eq!(run(&h, Some(13)), Outcome::Repeat);
    }

    #[test]
    fn only_complete_dwords_inside_the_bound_view_are_readable() {
        assert_eq!(word_address(100, 8, 4), Some(104));
        for (base, len, off) in [
            (0, 4, 0),
            (100, 7, 4),
            (100, 8, 1),
            (u64::MAX - 3, 4, 0),
            (100, u64::MAX, 0),
        ] {
            assert_eq!(word_address(base, len, off), None);
        }
    }

    #[test]
    fn a_profile_enables_the_guard_unless_it_is_turned_off() {
        assert!(!enabled_from(None, false));
        assert!(enabled_from(None, true));
        assert!(enabled_from(Some(" on "), false));
        assert!(enabled_from(Some("1"), true));
        for off in ["0", "OFF", " false ", "no"] {
            assert!(!enabled_from(Some(off), true), "{off}");
            assert!(!enabled_from(Some(off), false), "{off}");
        }
        // Unrecognised values neither force it on nor veto a profile.
        assert!(!enabled_from(Some("maybe"), false));
        assert!(enabled_from(Some("maybe"), true));
    }

    #[test]
    fn gpu_written_words_are_rejected_before_any_read() {
        let a = words();
        let sources = capture(&a, |_| Some(&[0, 9]), |w| Some((100 + u64::from(w.byte_off), w.value))).unwrap();
        let written: [(u64, u64); 1] = [(104, 4)];
        let h = Hazards { repeated: false, unknown_writes: false, gpu_writes: &written, copies: &[] };
        assert_eq!(
            evaluate(&sources, &h, |s| h.check(s.0), |_| panic!("a GPU-written word is never read")),
            Outcome::GpuWritten
        );
        // A write ending right before the word leaves it readable.
        let before: [(u64, u64); 1] = [(96, 8)];
        let h = Hazards { gpu_writes: &before, ..h };
        assert_eq!(evaluate(&sources, &h, |s| h.check(s.0), |s| (Some(s.1), s.1)), Outcome::Hit);
    }

    #[test]
    fn root_only_predicate_publishes_base_for_replays() {
        let a = ConstAssumptions::new(vec![words().words[0]]).unwrap();
        let predicate = Predicate::capture(&a, |_| Some(&[0, 9]), |_, _| None).unwrap();
        let mut h = Hazards {
            repeated: false,
            unknown_writes: true,
            gpu_writes: &[],
            copies: &[],
        };
        let mut slot = 1;
        predicate.publish(&mut slot, &h);
        assert_eq!(slot, 0);
        h.repeated = true;
        predicate.publish(&mut slot, &h);
        assert_eq!(slot, 1);
    }
}
