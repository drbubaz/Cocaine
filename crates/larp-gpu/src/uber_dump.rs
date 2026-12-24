//! W11 constant observations (`LARP_UBER_DUMP=<path>`): what a profile for
//! `LARP_UBER_CONSTS_SPEC` ([`crate::uber_spec`]) is made of.
//!
//! Like the promoted CBV path, observe CPU-authored title bytes even when
//! the host copy is in card memory. These recording-time samples nominate
//! constants only. They cannot authorize a twin at execution time.
//!
//! For each compute and pixel program bound, each root constant it reads and
//! each dword it loads from a fixed place of a table constant view is a
//! location; each command counts the value found there (the eight most
//! common kept, the rest as overflow). The file is rewritten whole, one
//! `larp-w11-v1` JSON line per location, by a background thread every
//! [`FLUSH_EVERY`] (started by the first observation) and by [`flush`].
//!
//! The draw path observes each bound command (`crate::draw::State::bind`):
//! a program's watched words are found once a thread ([`stage_words`]),
//! each constant view once a command, and a command's counts are added
//! under one lock.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use crate::pipeline::host::Stage;
use crate::uber_guard::{BoundCbv, ConstKind, Hazards};

pub(crate) const DUMP_ENV: &str = "LARP_UBER_DUMP";
pub(crate) const SCHEMA: &str = "larp-w11-v1";
/// Distinct values kept per location, as the profile expects.
pub(crate) const VALUES: usize = 8;
/// Dwords watched of one constant view, and locations of one program: the
/// heaviest programs read many hundred; a profile needs the first.
pub(crate) const VIEW_DWORDS: u32 = 64;
pub(crate) const STAGE_WORDS: usize = 256;
/// Locations kept in all: past this a new location is not watched.
pub(crate) const LOCATIONS: usize = 1 << 18;
/// Short enough that a one-minute run is written several times over.
const FLUSH_EVERY: Duration = Duration::from_secs(10);

/// The program stages a profile admits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ProgramStage {
    Cs,
    Ps,
}

impl ProgramStage {
    fn of(stage: &str) -> Option<Self> {
        match stage {
            "compute" => Some(Self::Cs),
            "pixel" => Some(Self::Ps),
            _ => None,
        }
    }

    fn text(self) -> &'static str {
        match self {
            Self::Cs => "cs",
            Self::Ps => "ps",
        }
    }
}

/// One watched word: a root constant (`table_slot`: the title's root
/// parameter, `byte_off`: its dword) or a dword of a table's constant view
/// (`entry_idx`: the view's entry in table `table_slot`, `byte_off`: bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Word {
    pub(crate) kind: ConstKind,
    pub(crate) table_slot: u8,
    pub(crate) ud_index: u8,
    pub(crate) entry_idx: u16,
    pub(crate) byte_off: u32,
}

/// What one command found at a word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Seen {
    Value(u32),
    /// The GPU writes it, or may.
    GpuWritten,
    /// Not bound, outside its view, or not CPU-visible.
    Unmapped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Location {
    hash: u64,
    stage: ProgramStage,
    word: Word,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Counts {
    draws: u64,
    gpu_written: u64,
    unmapped: u64,
    /// At most [`VALUES`], each value once.
    values: Vec<(u32, u64)>,
    overflow: u64,
}

impl Counts {
    fn add(&mut self, seen: Seen) {
        self.draws += 1;
        match seen {
            Seen::GpuWritten => self.gpu_written += 1,
            Seen::Unmapped => self.unmapped += 1,
            Seen::Value(v) => {
                if let Some(slot) = self.values.iter_mut().find(|(value, _)| *value == v) {
                    slot.1 += 1;
                } else if self.values.len() < VALUES {
                    self.values.push((v, 1));
                } else {
                    self.overflow += 1;
                }
            }
        }
    }
}

#[derive(Default)]
struct Observed {
    at: BTreeMap<Location, Counts>,
    /// Locations refused for lack of room.
    dropped: u64,
}

impl Observed {
    fn add(&mut self, location: Location, seen: Seen) {
        let room = self.at.len() < LOCATIONS;
        match self.at.get_mut(&location) {
            Some(counts) => counts.add(seen),
            None if room => self.at.entry(location).or_default().add(seen),
            None => self.dropped += 1,
        }
    }

    /// One JSON line per location, in location order.
    fn render(&self) -> String {
        let mut out = String::new();
        for (l, c) in &self.at {
            let values: Vec<String> = c.values.iter().map(|(v, n)| format!("[{v},{n}]")).collect();
            out += &format!(
                "{{\"schema\":\"{SCHEMA}\",\"hash\":\"{:016x}\",\"stage\":\"{}\",\"source_kind\":\"{}\",\"slot\":{},\
                 \"ud_index\":{},\"entry_idx\":{},\"cbv_byte_off\":{},\"total_draws\":{},\"gpu_written_skipped\":{},\
                 \"unmapped_or_oob\":{},\"unique_values_capped_8\":[{}],\"overflow_draws\":{}}}\n",
                l.hash,
                l.stage.text(),
                match l.word.kind {
                    ConstKind::Ud => "ud",
                    ConstKind::Cbv => "cbv",
                },
                l.word.table_slot,
                l.word.ud_index,
                l.word.entry_idx,
                l.word.byte_off,
                c.draws,
                c.gpu_written,
                c.unmapped,
                values.join(","),
                c.overflow,
            );
        }
        out
    }
}

static OBSERVED: Mutex<Option<Observed>> = Mutex::new(None);
static COMMANDS: AtomicU64 = AtomicU64::new(0);
static MISSING_VIEWS: AtomicU64 = AtomicU64::new(0);
static INVALID_VIEWS: AtomicU64 = AtomicU64::new(0);
static FAILED_READS: AtomicU64 = AtomicU64::new(0);

/// The file named by [`DUMP_ENV`], if any.
pub(crate) fn path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        let path = std::env::var_os(DUMP_ENV).filter(|p| !p.is_empty()).map(PathBuf::from);
        if let Some(path) = &path {
            tracing::info!(path = %path.display(), "W11 constant observations: dumped ({DUMP_ENV})");
        }
        path
    })
    .as_deref()
}

pub(crate) fn enabled() -> bool {
    path().is_some()
}

/// The words of a program the dump watches: the root constants it reads
/// and the dwords it loads from fixed places of its tables' constant views,
/// at most [`STAGE_WORDS`]. Empty for any stage a profile cannot use.
pub(crate) fn words(stage: &Stage) -> Vec<Word> {
    if ProgramStage::of(stage.shader.stage).is_none() || stage.quad || stage.lean || stage.fallback {
        return Vec::new();
    }
    let t = stage.translated();
    if t.replaced {
        return Vec::new();
    }
    words_of(&t.host)
}

fn words_of(host: &larp_shader::emit::HostShader) -> Vec<Word> {
    let mut words = Vec::new();
    for u in host.user_data.iter().filter(|u| u.root == larp_shader::RootType::Constants) {
        let Ok(ud_index) = u8::try_from(u.index) else { continue };
        words.push(Word { kind: ConstKind::Ud, table_slot: u.slot, ud_index, entry_idx: 0, byte_off: u.dword });
    }
    for &(slot, dword, end, _) in &host.constant_reads {
        // Match folded_constants: an interior descriptor offset must
        // never nominate the preceding aligned entry.
        if !dword.is_multiple_of(8) {
            continue;
        }
        // The table's user-data dword: what the profile's `ud_index` names.
        let ud_index = host
            .user_data
            .iter()
            .find(|u| u.slot == slot && u.root == larp_shader::RootType::Table)
            .and_then(|u| u8::try_from(u.index).ok())
            .unwrap_or(0);
        let Ok(entry_idx) = u16::try_from(dword / 8) else { continue };
        for n in 0..end.div_ceil(4).min(VIEW_DWORDS) {
            words.push(Word { kind: ConstKind::Cbv, table_slot: slot, ud_index, entry_idx, byte_off: n * 4 });
        }
    }
    words.sort_unstable();
    words.dedup();
    words.truncate(STAGE_WORDS);
    words
}

/// Counts what one command of `stage` (guest hash `hash`) found at each of
/// `seen`'s words, under one lock.
pub(crate) fn observe_all(hash: &str, stage: &'static str, seen: &[(Word, Seen)]) {
    let (Some(stage), Ok(hash)) = (ProgramStage::of(stage), u64::from_str_radix(hash, 16)) else {
        return;
    };
    if seen.is_empty() {
        return;
    }
    start_flusher();
    let mut observed = OBSERVED.lock().unwrap_or_else(|e| e.into_inner());
    let observed = observed.get_or_insert_with(Observed::default);
    for &(word, seen) in seen {
        observed.add(Location { hash, stage, word }, seen);
    }
}

/// [`words`] of `stage`, found once a thread per program and variant.
fn stage_words(stage: &Stage) -> Arc<[Word]> {
    type Key = (u64, &'static str, u8);
    thread_local! {
        static WORDS: RefCell<HashMap<Key, Arc<[Word]>>> = RefCell::new(HashMap::new());
    }
    let Ok(hash) = u64::from_str_radix(&stage.shader.hash, 16) else {
        return Arc::from(words(stage));
    };
    let key = (hash, stage.shader.stage, u8::from(stage.quad) | u8::from(stage.lean) << 1 | u8::from(stage.fallback) << 2);
    if let Some(words) = WORDS.with_borrow(|w| w.get(&key).cloned()) {
        return words;
    }
    let found: Arc<[Word]> = Arc::from(words(stage));
    WORDS.with_borrow_mut(|w| {
        if w.len() >= 1 << 14 {
            w.clear();
        }
        w.insert(key, Arc::clone(&found));
    });
    found
}

/// What one command found at each of `words`: root constants from
/// `constants`, view dwords read through `cbv` (each table entry resolved
/// once: the words come sorted by slot and entry).
fn resolve_words<'a, V>(
    words: &[Word],
    mut constants: impl FnMut(u8) -> Option<&'a [u32]>,
    mut cbv: impl FnMut(u8, u16, u32) -> Option<V>,
    mut read: impl FnMut(&V, u32) -> Seen,
) -> Vec<(Word, Seen)> {
    let mut seen = Vec::with_capacity(words.len());
    let key = |w: &Word| (w.kind, w.table_slot, w.entry_idx);
    for group in words.chunk_by(|a, b| key(a) == key(b)) {
        let (kind, slot, entry) = key(&group[0]);
        match kind {
            ConstKind::Ud => {
                let roots = constants(slot).unwrap_or_default();
                for &w in group {
                    seen.push((w, roots.get(w.byte_off as usize).copied().map_or(Seen::Unmapped, Seen::Value)));
                }
            }
            ConstKind::Cbv => {
                // words_of emits a sorted prefix. Don't snapshot the rest
                // of the descriptor when the shader asks for just one word.
                let end = group.last().unwrap().byte_off.saturating_add(4);
                let view = cbv(slot, entry, end);
                for &w in group {
                    seen.push((w, view.as_ref().map_or(Seen::Unmapped, |v| read(v, w.byte_off))));
                }
            }
        }
    }
    seen
}

/// The binding callback has decoded the descriptor (including its full VA).
/// The GPU address identifies the backing allocation, never a CPU pointer.
/// In particular, offset_in includes a slab offset while span is title-relative.
fn capture_view(view: BoundCbv, end: u32, hazards: &Hazards<'_>) -> Snapshot {
    let BoundCbv { shadow, title_address: base, byte_len, bound_gpu_va } = view;
    if base.checked_add(byte_len).is_none()
        || shadow.offset_in(base).is_none()
        || bound_gpu_va == 0
        || bound_gpu_va.checked_add(byte_len).is_none()
        || shadow.gpu(base) != bound_gpu_va
    {
        INVALID_VIEWS.fetch_add(1, Relaxed);
        return Snapshot::default();
    }

    // A descriptor can include alignment padding. Never sample padding
    // or reject valid leading words because the very last byte is absent.
    let byte_len = byte_len.min(shadow.left(base)).min(u64::from(end));
    // Uploaded objects can leave the CPU-only class after a GPU write.
    // Like promoted_constant_shadow, allow fed memory only outside the
    // GPU-written frame heaps. Before their first publication this fails closed.
    let gpu_only = shadow.owned() || shadow.pieces_buffer() || shadow.readback().is_some();
    Snapshot::capture(base, byte_len, hazards, |at, len| {
        gpu_only
            || (shadow.fed() && crate::heapfeed::touches_cards_own(at as u64, len as u64))
            || (shadow.uploaded() && !crate::bufobj::in_one(at, len))
    })
}

struct Snapshot([Seen; VIEW_DWORDS as usize]);

impl Default for Snapshot {
    fn default() -> Self {
        Self([Seen::Unmapped; VIEW_DWORDS as usize])
    }
}

impl Snapshot {
    fn word(&self, byte_off: u32) -> Seen {
        if !byte_off.is_multiple_of(4) {
            return Seen::Unmapped;
        }
        self.0.get((byte_off / 4) as usize).copied().unwrap_or(Seen::Unmapped)
    }

    /// Snapshot the title bytes that feed the upload, before submission.
    /// The shadow may still hold the previous frame or be write-combined.
    /// This is profiling evidence only. A twin still needs its own guard.
    fn capture(base: u64, len: u64, hazards: &Hazards<'_>, gpu_only: impl Fn(usize, usize) -> bool) -> Self {
        let mut snapshot = Self::default();
        if crate::shadow::in_null_page(base) || !base.is_multiple_of(4) || base.checked_add(len).is_none() {
            return snapshot;
        }
        let count = (len / 4).min(u64::from(VIEW_DWORDS)) as usize;
        let out = &mut snapshot.0[..count];
        if count == 0 {
            return snapshot;
        }
        if hazards.repeated || hazards.unknown_writes {
            out.fill(Seen::GpuWritten);
            return snapshot;
        }
        // Check the actual flight ranges, not writes_pending() on a whole
        // ring. Batch the usual clean prefix into one checked title read.
        let busy = |at: usize, n: usize| {
            let end = at + n;
            gpu_only(at, n)
                || crate::regions::touches_owned(at, n)
                || crate::host::flights_write(at, end)
                || hazards.gpu_writes.iter().chain(hazards.copies).any(|&(dst, size)| {
                    size != 0 && dst.checked_add(size).is_none_or(|to| dst < end as u64 && (at as u64) < to)
                })
        };
        let mut bytes = [0; VIEW_DWORDS as usize * 4];
        let bytes = &mut bytes[..count * 4];
        if !busy(base as usize, bytes.len()) && crate::host::read_into(base as *const u8, bytes) {
            for (slot, word) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *slot = Seen::Value(u32::from_le_bytes(*word));
            }
        } else {
            // A partial overlap or missing page does not invalidate neighbors.
            for (i, slot) in out.iter_mut().enumerate() {
                let at = base as usize + 4 * i;
                let mut word = [0; 4];
                if busy(at, 4) {
                    *slot = Seen::GpuWritten;
                } else if crate::host::read_into(at as *const u8, &mut word) {
                    *slot = Seen::Value(u32::from_le_bytes(word));
                } else {
                    FAILED_READS.fetch_add(1, Relaxed);
                }
            }
        }
        snapshot
    }
}

/// Observes one command of `stage`: each of its [`words`], root constants
/// from `constants` (the title's root parameter → its dwords), view words
/// through `cbv` (table root parameter, entry → the bound view).
pub(crate) fn observe_stage<'a>(
    stage: &Stage,
    mut constants: impl FnMut(u8) -> Option<&'a [u32]>,
    mut cbv: impl FnMut(u8, u16) -> Option<BoundCbv>,
    hazards: &Hazards<'_>,
) {
    if !enabled() || ProgramStage::of(stage.shader.stage).is_none() {
        return;
    }
    let words = stage_words(stage);
    if words.is_empty() {
        return;
    }
    COMMANDS.fetch_add(1, Relaxed);
    let seen = resolve_words(
        &words,
        &mut constants,
        |slot, entry, end| {
            let view = cbv(slot, entry);
            if view.is_none() {
                MISSING_VIEWS.fetch_add(1, Relaxed);
            }
            view.map(|v| capture_view(v, end, hazards))
        },
        Snapshot::word,
    );
    observe_all(&stage.shader.hash, stage.shader.stage, &seen);
}

fn start_flusher() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Relaxed) || path().is_none() {
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-uber-dump".into()).spawn(|| {
        loop {
            std::thread::sleep(FLUSH_EVERY);
            if let Some(Err(e)) = flush() {
                tracing::warn!(error = %e, "W11 constant observations: not written");
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "W11 constant observations: no writer thread, written only when asked");
    }
}

/// Writes every observation so far to [`path`], whole (a temporary file
/// renamed over it). `None` without a dump file; else the lines written.
pub(crate) fn flush() -> Option<std::io::Result<usize>> {
    let path = path()?;
    let (text, lines, dropped) = {
        let observed = OBSERVED.lock().unwrap_or_else(|e| e.into_inner());
        let observed = observed.as_ref()?;
        (observed.render(), observed.at.len(), observed.dropped)
    };
    Some(write_whole(path, text.as_bytes()).map(|()| {
        tracing::info!(
            lines,
            dropped,
            commands = COMMANDS.load(Relaxed),
            missing_cbv_views = MISSING_VIEWS.load(Relaxed),
            invalid_cbv_views = INVALID_VIEWS.load(Relaxed),
            failed_cbv_word_reads = FAILED_READS.load(Relaxed),
            path = %path.display(),
            "W11 constant observations: written"
        );
        lines
    }))
}

fn write_whole(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".partial");
    let temporary = PathBuf::from(temporary);
    {
        let mut file = std::fs::File::create(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(&temporary, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_shader::emit::UserData;

    fn location(word: Word) -> Location {
        Location { hash: 0x0123_4567_89ab_cdef, stage: ProgramStage::Cs, word }
    }

    fn cbv(byte_off: u32) -> Word {
        Word { kind: ConstKind::Cbv, table_slot: 2, ud_index: 7, entry_idx: 1, byte_off }
    }

    const CLEAN: Hazards<'static> = Hazards { repeated: false, unknown_writes: false, gpu_writes: &[], copies: &[] };

    #[test]
    fn capture_reads_the_title_address_and_byte_offset_of_a_table_cbv() {
        let data = [0xdead_beefu32, 7, 0x1234_5678, 99];
        let address = data[1..].as_ptr() as u64;
        let mut table = [[0u32; 8]; 2];
        let handle = table[1].as_mut_ptr() as u64;
        let desc = [address as u32, (address >> 32) as u32, 10, 0];
        crate::descriptor::create_cbv(std::ptr::null(), &desc, handle);
        let seen = resolve_words(
            &[cbv(0), cbv(4), cbv(8)],
            |_| None,
            |_, entry, end| {
                assert_eq!(end, 12);
                let handle = table.as_ptr() as u64 + u64::from(entry) * 32;
                let crate::descriptor::View::Constant(base, size) = crate::descriptor::view(handle)? else {
                    return None;
                };
                assert_eq!(base, address);
                Some(Snapshot::capture(base, size.into(), &CLEAN, |_, _| false))
            },
            Snapshot::word,
        );
        assert_eq!(seen, [(cbv(0), Seen::Value(7)), (cbv(4), Seen::Value(0x1234_5678)), (cbv(8), Seen::Unmapped)]);
    }

    #[test]
    fn ring_writes_and_copy_destinations_only_exclude_overlapping_words() {
        let data = [1u32, 2, 3, 4, 5];
        let base = data.as_ptr() as u64;
        let hazards = Hazards { gpu_writes: &[(base + 7, 1)], copies: &[(base + 12, 1)], ..CLEAN };
        let view = Snapshot::capture(base, 20, &hazards, |at, len| at + len > base as usize + 16);
        assert_eq!(view.word(0), Seen::Value(1));
        assert_eq!(view.word(4), Seen::GpuWritten);
        assert_eq!(view.word(8), Seen::Value(3));
        assert_eq!(view.word(12), Seen::GpuWritten);
        assert_eq!(view.word(16), Seen::GpuWritten);
        assert_eq!(view.word(1), Seen::Unmapped);
        assert_eq!(view.word(20), Seen::Unmapped);
        for hazards in [
            Hazards { repeated: true, ..CLEAN },
            Hazards { unknown_writes: true, ..CLEAN },
            Hazards { copies: &[(u64::MAX, 2)], ..CLEAN },
        ] {
            assert_eq!(Snapshot::capture(base, 4, &hazards, |_, _| false).word(0), Seen::GpuWritten);
        }
        for (at, size) in [(0, 4), (base + 1, 4), (base, 3), (u64::MAX - 3, 4)] {
            assert_eq!(Snapshot::capture(at, size, &CLEAN, |_, _| false).word(0), Seen::Unmapped);
        }
    }

    #[test]
    fn gpu_written_and_unmapped_words_are_counted_never_valued() {
        let mut c = Counts::default();
        c.add(Seen::GpuWritten);
        c.add(Seen::Unmapped);
        c.add(Seen::Value(3));
        c.add(Seen::Value(3));
        assert_eq!((c.draws, c.gpu_written, c.unmapped), (4, 1, 1));
        assert_eq!(c.values, [(3, 2)]);
    }

    #[test]
    fn values_are_capped_at_eight_and_the_rest_overflow() {
        let mut c = Counts::default();
        for v in 0..12 {
            c.add(Seen::Value(v));
        }
        c.add(Seen::Value(0));
        assert_eq!(c.values.len(), VALUES);
        assert_eq!(c.values[0], (0, 2));
        assert_eq!(c.overflow, 4);
        assert_eq!(c.draws, 13);
    }

    #[test]
    fn the_dump_is_a_profile_the_spec_reader_admits() {
        let mut o = Observed::default();
        for _ in 0..99 {
            o.add(location(cbv(8)), Seen::Value(5));
        }
        o.add(location(cbv(8)), Seen::Value(6));
        let ud = Word { kind: ConstKind::Ud, table_slot: 3, ud_index: 4, entry_idx: 0, byte_off: 1 };
        for _ in 0..50 {
            o.add(location(ud), Seen::Value(11));
        }
        // A word the GPU wrote even once is never admitted.
        for _ in 0..50 {
            o.add(location(cbv(12)), Seen::Value(1));
        }
        o.add(location(cbv(12)), Seen::GpuWritten);
        let text = o.render();
        assert_eq!(text.lines().count(), 3);
        assert!(text.lines().all(|l| l.starts_with("{\"schema\":\"larp-w11-v1\",\"hash\":\"0123456789abcdef\"")));
        let profile = crate::uber_spec::profile_of_capped(&text, 10, 8).unwrap();
        assert_eq!((profile.records, profile.rejected), (3, 1));
        let words = profile.assumptions("0123456789abcdef").unwrap().as_slice();
        assert_eq!(words.len(), 2);
        assert!(words.iter().any(|w| w.kind == ConstKind::Cbv && w.byte_off == 8 && w.value == 5 && w.entry_idx == 1));
        assert!(words.iter().any(|w| w.kind == ConstKind::Ud && w.byte_off == 1 && w.value == 11 && w.table_slot == 3));
    }

    #[test]
    fn locations_past_the_cap_are_dropped_not_grown() {
        let mut o = Observed::default();
        for n in 0..LOCATIONS as u32 {
            o.at.insert(location(cbv(n * 4)), Counts::default());
        }
        o.add(location(cbv(u32::MAX - 3)), Seen::Value(1));
        assert_eq!((o.at.len(), o.dropped), (LOCATIONS, 1));
        o.add(location(cbv(0)), Seen::Value(1));
        assert_eq!(o.at[&location(cbv(0))].draws, 1);
    }

    #[test]
    fn watched_words_are_root_constants_and_fixed_view_dwords() {
        let mut host = crate::pipeline::cs_canon::shader(larp_shader::HwStage::Cs, 0);
        host.user_data = vec![
            UserData { index: 4, slot: 3, root: larp_shader::RootType::Constants, dword: 1 },
            UserData { index: 7, slot: 2, root: larp_shader::RootType::Table, dword: 0 },
        ];
        // Table 2, view at dword 8 (entry 1): 10 bytes read at fixed places.
        host.constant_reads = vec![(2, 8, 10, 0), (2, 9, 128, 0), (2, 16, 4096, 3)];
        let words = words_of(&host);
        let ud = words.iter().filter(|w| w.kind == ConstKind::Ud).collect::<Vec<_>>();
        assert_eq!(ud.len(), 1);
        assert_eq!((ud[0].table_slot, ud[0].ud_index, ud[0].byte_off), (3, 4, 1));
        let first: Vec<u32> = words.iter().filter(|w| w.entry_idx == 1 && w.kind == ConstKind::Cbv).map(|w| w.byte_off).collect();
        assert_eq!(first, [0, 4, 8]);
        assert!(words.iter().filter(|w| w.kind == ConstKind::Cbv).all(|w| w.ud_index == 7));
        // A large view is watched up to its first VIEW_DWORDS dwords.
        assert_eq!(words.iter().filter(|w| w.entry_idx == 2).count(), VIEW_DWORDS as usize);
    }

    #[test]
    fn the_file_is_replaced_whole() {
        let dir = std::env::temp_dir().join(format!("larp-uber-dump-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("w11.jsonl");
        write_whole(&path, b"first\n").unwrap();
        write_whole(&path, b"second\n").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"second\n");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no partial file left");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_command_resolves_each_constant_view_once_and_reads_roots_directly() {
        let ud = Word { kind: ConstKind::Ud, table_slot: 3, ud_index: 4, entry_idx: 0, byte_off: 1 };
        let missing_root = Word { byte_off: 5, ..ud };
        let mut words = vec![ud, missing_root, cbv(0), cbv(4), cbv(8), Word { entry_idx: 2, ..cbv(0) }];
        words.sort_unstable();
        let mut asked = Vec::new();
        let seen = resolve_words(
            &words,
            |slot| (slot == 3).then_some(&[10u32, 11][..]),
            |slot, entry, end| {
                asked.push((slot, entry, end));
                // Entry 2 is not bound: its words are unmapped.
                (entry == 1).then_some(100u64)
            },
            // A word the guard refuses (the GPU writes it) is never valued.
            |base, off| if off == 8 { Seen::GpuWritten } else { Seen::Value((*base + u64::from(off)) as u32) },
        );
        assert_eq!(asked, [(2, 1, 12), (2, 2, 4)], "one resolution per bound view");
        let at = |w: Word| seen.iter().find(|(x, _)| *x == w).map(|(_, s)| *s).unwrap();
        assert_eq!(at(ud), Seen::Value(11));
        assert_eq!(at(missing_root), Seen::Unmapped);
        assert_eq!(at(cbv(0)), Seen::Value(100));
        assert_eq!(at(cbv(4)), Seen::Value(104));
        assert_eq!(at(cbv(8)), Seen::GpuWritten);
        assert_eq!(at(Word { entry_idx: 2, ..cbv(0) }), Seen::Unmapped);
        assert_eq!(seen.len(), words.len());
    }

    #[test]
    fn a_minute_long_run_is_written_several_times() {
        assert!(FLUSH_EVERY <= Duration::from_secs(15));
        // Nothing observed of an unknown stage or a hash that is not one.
        observe_all("0123456789abcdef", "vertex", &[(cbv(0), Seen::Value(1))]);
        observe_all("not hex", "compute", &[(cbv(0), Seen::Value(1))]);
        observe_all("0123456789abcdef", "compute", &[]);
        assert!(OBSERVED.lock().unwrap().is_none());
    }
}

// The runtime W11 loader accepts files and caches the first lookup for the
// process. Export separately, before starting the title. With an absolute,
// new LARP_UBER_CONSTS_SPEC path, run:
// cargo test -p larp-gpu --lib uber_dump::openworld::export_profile -- --ignored
#[cfg(test)]
mod openworld {
    use super::*;
    use crate::uber_guard::{Outcome, Predicate};
    use ProgramStage::{Cs, Ps};

    // RTX 4080 open-world capture. One value on every draw, no skips,
    // >=500 draws. Kept only ABI-identical specializations accepted by the
    // SDK validator with fewer DXIL instructions and no extra branches or
    // loads. Prefer fewer guards on ties. Hash, stage, draws and root words
    // (slot, user-data index, dword within slot, value).
    type RootWord = (u8, u8, u32, u32);
    #[rustfmt::skip]
    const PROFILES: &[(u64, ProgramStage, u64, &[RootWord])] = &[
        (0x008f3e09ac72b1e0, Cs, 2124, &[(2, 6, 0, 35)]),
        (0x015832d72477fb26, Cs, 3410, &[(2, 6, 0, 16)]),
        (0x015ccbad26579e10, Cs, 3410, &[(2, 6, 0, 148)]),
        (0x029e551efc53f959, Cs, 2830, &[(2, 6, 0, 345)]),
        (0x02af016b81284952, Cs, 2557, &[(2, 6, 0, 147)]),
        (0x043df98be0270424, Cs, 3410, &[(2, 6, 0, 180)]),
        (0x0452fc2d2e2fc4c3, Cs, 1706, &[(1, 5, 0, 32), (1, 6, 1, 17), (1, 7, 2, 9972), (1, 8, 3, 9971)]),
        (0x04d46e7934e1fe24, Cs, 2122, &[(2, 6, 0, 172)]),
        (0x0512c381f84c2ae9, Cs, 2559, &[(2, 6, 0, 82)]),
        (0x058b0f6379a8e312, Cs, 852, &[(1, 5, 0, 256), (1, 6, 1, 6)]),
        (0x05b939a0705f27ed, Cs, 2557, &[(2, 6, 0, 68)]),
        (0x05d0579c2cacd393, Cs, 2559, &[(2, 6, 0, 136)]),
        (0x05ef21a2132db12d, Cs, 2557, &[(2, 6, 0, 97)]),
        (0x06989306fb3b54c2, Cs, 2557, &[(2, 6, 0, 293)]),
        (0x06bb6e728c7c99bf, Cs, 2557, &[(2, 8, 2, 362)]),
        (0x072f5fe96efd27e1, Cs, 2122, &[(2, 6, 0, 61)]),
        (0x0753e7f1ebeb1681, Cs, 2830, &[(2, 6, 0, 34)]),
        (0x08f914eec26d44e7, Cs, 2557, &[(2, 6, 0, 64)]),
        (0x0926a680fc26dcba, Cs, 3410, &[(2, 6, 0, 36)]),
        (0x09a142d26deecbba, Cs, 2557, &[(2, 6, 0, 150)]),
        (0x0a12de46c4d5db08, Cs, 1576, &[(2, 6, 0, 299)]),
        (0x0ae69044bfd15035, Cs, 2830, &[(2, 6, 0, 212)]),
        (0x0b07d50b76014236, Cs, 2559, &[(2, 6, 0, 150)]),
        (0x0b3d156291158496, Cs, 2557, &[(2, 6, 0, 287)]),
        (0x0bb64e3e583c4899, Cs, 3410, &[(2, 6, 0, 132)]),
        (0x0d0e7097e89fd890, Cs, 2830, &[(2, 6, 0, 4)]),
        (0x0eb0579a045e2602, Ps, 1076, &[(4, 14, 1, 47861808)]),
        (0x0ee452e79fc5b98c, Cs, 2559, &[(2, 6, 0, 77)]),
        (0x0efa55e3d4952b26, Cs, 2557, &[(2, 6, 0, 98)]),
        (0x0f1ea383d368b3c9, Cs, 2557, &[(2, 6, 0, 349)]),
        (0x11276d0c8bbe180a, Cs, 852, &[(2, 6, 0, 2)]),
        (0x11bb63dffff08dcc, Cs, 2557, &[(2, 6, 0, 230)]),
        (0x12efa84143ac3f9c, Cs, 2830, &[(2, 6, 0, 167)]),
        (0x130d3d04172e5456, Cs, 2557, &[(2, 8, 2, 361)]),
        (0x137de2f8a7ef881c, Cs, 2830, &[(2, 6, 0, 35)]),
        (0x142dd782c6bed4ac, Cs, 853, &[(2, 6, 0, 981467136), (2, 7, 1, 981467136), (2, 8, 2, 965249161), (2, 9, 3, 972208598)]),
        (0x149cb3508b989d0e, Cs, 2559, &[(2, 6, 0, 13)]),
        (0x1512b6b81c4072ed, Cs, 2830, &[(2, 6, 0, 194)]),
        (0x157d961dc763b8a4, Cs, 2557, &[(2, 6, 0, 109)]),
        (0x16622000e3a30bf0, Cs, 2122, &[(2, 6, 0, 274)]),
        (0x16e698c250d4e48e, Cs, 2559, &[(2, 6, 0, 290)]),
        (0x17af15c4015cb4b6, Cs, 2490, &[(2, 6, 0, 0)]),
        (0x18406421ee8b6e8f, Cs, 3410, &[(2, 6, 0, 156)]),
        (0x19c48e8df2525284, Cs, 2557, &[(2, 6, 0, 325)]),
        (0x19e215b47ff9112a, Cs, 852, &[(1, 5, 0, 256), (1, 6, 1, 6)]),
        (0x1a00e7214715d63f, Cs, 34909, &[(4, 10, 1, 0)]),
        (0x1b20028fc5fae124, Cs, 2122, &[(2, 6, 0, 117)]),
        (0x1b76b94a7050f184, Ps, 2563, &[(4, 14, 1, 47721184)]),
        (0x1c02f8131c508c75, Cs, 2122, &[(2, 6, 0, 85)]),
        (0x1c4b3c0547e3e6fa, Cs, 853, &[(2, 6, 0, 0)]),
        (0x1d495a6ae4665a95, Cs, 2124, &[(2, 6, 0, 154)]),
        (0x1e4947eada3d9ee3, Cs, 2830, &[(2, 6, 0, 11)]),
        (0x1f69e52b2cb228b9, Cs, 853, &[(2, 6, 0, 0)]),
        (0x1f7d589e25ac7ae7, Cs, 3410, &[(2, 6, 0, 10)]),
        (0x1f8e2bb1d26f9a53, Cs, 2557, &[(2, 6, 0, 181)]),
        (0x20117840e7be70c8, Cs, 2559, &[(2, 6, 0, 1)]),
        (0x203f78efece5bbdf, Cs, 2122, &[(2, 6, 0, 275)]),
        (0x21976b76134eb419, Cs, 2559, &[(2, 6, 0, 209)]),
        (0x22f2cc5708df88be, Cs, 1923, &[(2, 6, 0, 247)]),
        (0x230256e20bfd61ab, Cs, 3410, &[(2, 6, 0, 278)]),
        (0x231d2daa66789312, Cs, 2830, &[(2, 6, 0, 94)]),
        (0x245c03778498b495, Cs, 2559, &[(2, 6, 0, 178)]),
        (0x2582aab1c7e668e5, Cs, 2557, &[(2, 6, 0, 16)]),
        (0x25a77d8c961f70c3, Cs, 2559, &[(2, 6, 0, 10)]),
        (0x269902fbf875d9f9, Ps, 729, &[(4, 14, 1, 50170144)]),
        (0x269b802f878c24e1, Cs, 5497, &[(1, 5, 0, 0)]),
        (0x291be4e50b1272f1, Cs, 2557, &[(2, 6, 0, 290)]),
        (0x2964f72e06633f7c, Cs, 2122, &[(2, 6, 0, 167)]),
        (0x29be03ccaa4e353a, Cs, 2559, &[(2, 6, 0, 118)]),
        (0x29c54ea8f4458adc, Cs, 3125, &[(1, 5, 0, 16), (1, 6, 1, 70479)]),
        (0x2a227f58578215a1, Cs, 3410, &[(2, 6, 0, 204)]),
        (0x2a5cb98cf0749a82, Cs, 2559, &[(2, 6, 0, 287)]),
        (0x2bb23624d292d127, Cs, 2559, &[(2, 6, 0, 349)]),
        (0x2c2cefe06f048390, Cs, 3410, &[(2, 6, 0, 349)]),
        (0x2c3c2602cf51d780, Cs, 3410, &[(2, 6, 0, 39)]),
        (0x2cc4c197ee29e291, Cs, 853, &[(2, 9, 3, 0)]),
        (0x2cc6decf9a73aedd, Cs, 2122, &[(2, 6, 0, 35)]),
        (0x2de553a08b3f5873, Ps, 852, &[(2, 10, 0, 1)]),
        (0x2def80b5a6667abc, Cs, 2830, &[(2, 6, 0, 282)]),
        (0x2ec1dd27e95fdd16, Cs, 2559, &[(2, 6, 0, 104)]),
        (0x2f12d0f639fb7ed0, Cs, 2559, &[(2, 6, 0, 97)]),
        (0x31bc42e2ea163a1a, Cs, 2559, &[(2, 6, 0, 81)]),
        (0x32738648a576fea0, Cs, 2559, &[(2, 6, 0, 278)]),
        (0x32eae53ef2498b71, Cs, 2260, &[(2, 6, 0, 138)]),
        (0x334cf8d4ab5e2968, Cs, 2102, &[(2, 6, 0, 299)]),
        (0x34121970d8a2e435, Cs, 2559, &[(2, 6, 0, 293)]),
        (0x34992f2b65a789a5, Cs, 852, &[(2, 6, 0, 1)]),
        (0x356b9eb924b82c31, Cs, 2559, &[(2, 6, 0, 258)]),
        (0x38b8a084895dbeae, Cs, 2559, &[(2, 6, 0, 107)]),
        (0x3932709b61f074d0, Cs, 2558, &[(2, 9, 3, 0)]),
        (0x3934246fb674f317, Cs, 2557, &[(2, 6, 0, 82)]),
        (0x39613a32023e4def, Cs, 2557, &[(2, 6, 0, 171)]),
        (0x3a6594961b9247e7, Cs, 2830, &[(2, 6, 0, 61)]),
        (0x3b471c122be79b3e, Cs, 18913, &[(1, 5, 0, 32), (1, 6, 1, 17)]),
        (0x3b47ec04e064477f, Cs, 3410, &[(2, 6, 0, 287)]),
        (0x3b741eb770b99f1f, Cs, 2122, &[(2, 6, 0, 134)]),
        (0x3b7b226a0af45f46, Cs, 2557, &[(2, 6, 0, 203)]),
        (0x3b9d6c2ddaae83d8, Cs, 3410, &[(2, 6, 0, 120)]),
        (0x3bc3bfd1cec35a7f, Cs, 2830, &[(2, 6, 0, 134)]),
        (0x3c5edc2725a39f30, Cs, 3410, &[(2, 6, 0, 281)]),
        (0x3cfb50ada169b379, Cs, 853, &[(2, 7, 1, 16384), (2, 8, 2, 270)]),
        (0x3d10c5ac254b9a3d, Cs, 1435, &[(2, 6, 0, 121)]),
        (0x3d547602bdedb4eb, Cs, 3410, &[(2, 6, 0, 198)]),
        (0x3d7af3f375b862bd, Cs, 2557, &[(2, 6, 0, 156)]),
        (0x3fa1fda35402c93f, Cs, 2122, &[(2, 6, 0, 212)]),
        (0x4121071b5398393a, Cs, 3410, &[(2, 6, 0, 182)]),
        (0x41217059b1eb768a, Cs, 2557, &[(2, 6, 0, 180)]),
        (0x422a5efe85d59e6a, Cs, 2559, &[(2, 6, 0, 161)]),
        (0x422ae0b850e3624e, Cs, 2559, &[(2, 6, 0, 180)]),
        (0x422b8982321f5205, Cs, 1706, &[(2, 6, 0, 981467136), (2, 7, 1, 981467136), (2, 8, 2, 965249161), (2, 9, 3, 972208598)]),
        (0x42f717f1b4d18e94, Cs, 1053, &[(2, 6, 0, 0)]),
        (0x44a9625f01769f33, Cs, 2557, &[(2, 6, 0, 107)]),
        (0x44dfb4c9f4f58355, Cs, 3410, &[(2, 6, 0, 321)]),
        (0x4518151afe8c6c09, Cs, 24750, &[(2, 8, 2, 1)]),
        (0x4536a8bd77616602, Ps, 852, &[(2, 10, 0, 1)]),
        (0x46447d58f4954cd1, Ps, 6086, &[(1, 9, 0, 5)]),
        (0x46539424133f9b74, Cs, 3410, &[(2, 6, 0, 118)]),
        (0x470abab5c440c9c8, Cs, 3410, &[(2, 6, 0, 158)]),
        (0x476446edcac7d521, Cs, 2557, &[(2, 6, 0, 27)]),
        (0x479975ca9ff7e370, Cs, 3410, &[(2, 6, 0, 97)]),
        (0x482d518532477e6f, Cs, 2559, &[(2, 6, 0, 31)]),
        (0x48426bae580a080c, Cs, 709, &[(2, 6, 0, 0), (2, 7, 1, 8)]),
        (0x495c6013589afd60, Cs, 2229, &[(2, 6, 0, 1)]),
        (0x49adec105943fef3, Ps, 852, &[(2, 10, 0, 1)]),
        (0x49c9aea86d416b02, Cs, 2122, &[(2, 6, 0, 344)]),
        (0x4a55d212cc63c4ad, Cs, 3410, &[(2, 6, 0, 6)]),
        (0x4c573a76d2eeba04, Cs, 2557, &[(2, 6, 0, 31)]),
        (0x4c780a471589d843, Cs, 3410, &[(2, 6, 0, 82)]),
        (0x4e69dc8770bf27fc, Cs, 2830, &[(2, 6, 0, 275)]),
        (0x4f93dfc3d999393f, Cs, 2559, &[(2, 6, 0, 148)]),
        (0x4f9e4161d703f789, Cs, 2559, &[(2, 6, 0, 98)]),
        (0x4faa43fd81d9aae1, Ps, 853, &[(1, 9, 0, 1056964608), (1, 10, 1, 1065353216), (1, 12, 3, 141561600)]),
        (0x4fb416369fc50b6e, Cs, 1835, &[(1, 5, 0, 0), (1, 6, 1, 16)]),
        (0x5002dc855d7c1bdd, Cs, 3410, &[(2, 6, 0, 31)]),
        (0x501f0865fdf45dfd, Cs, 2122, &[(2, 6, 0, 11)]),
        (0x50477cd6f2bd62e8, Cs, 2559, &[(2, 6, 0, 236)]),
        (0x5068b601735705a4, Cs, 2557, &[(2, 6, 0, 81)]),
        (0x50fe6dbe276e004f, Cs, 2557, &[(2, 6, 0, 132)]),
        (0x511b165e8c6f13f1, Cs, 3410, &[(2, 6, 0, 9)]),
        (0x515371262d6da9f5, Cs, 2557, &[(2, 6, 0, 213)]),
        (0x517535025e084ebd, Cs, 2557, &[(2, 6, 0, 25)]),
        (0x52ab310c43b9f99c, Cs, 2122, &[(2, 6, 0, 302)]),
        (0x52b84c47ea411af2, Cs, 2557, &[(2, 6, 0, 158)]),
        (0x537522c620805a34, Cs, 2557, &[(2, 6, 0, 161)]),
        (0x55679a0547649d0b, Cs, 2490, &[(2, 6, 0, 0)]),
        (0x565cc0b38920b229, Cs, 853, &[(2, 6, 0, 1015759766)]),
        (0x569d5818db7555f3, Cs, 3410, &[(2, 6, 0, 122)]),
        (0x57a99301636eec5a, Cs, 3410, &[(2, 6, 0, 209)]),
        (0x58a085bb8210cccc, Cs, 2557, &[(2, 6, 0, 122)]),
        (0x5b47ab4f89743d00, Cs, 2559, &[(2, 6, 0, 122)]),
        (0x5c9d6316a51968c5, Cs, 2559, &[(2, 6, 0, 9)]),
        (0x5d061e6aed59c57d, Cs, 2557, &[(2, 6, 0, 281)]),
        (0x5d4ad8bda6371f79, Cs, 2557, &[(2, 6, 0, 236)]),
        (0x5dc3b25986622949, Cs, 853, &[(2, 6, 0, 0)]),
        (0x5dc7c4abc75d1545, Cs, 2557, &[(2, 6, 0, 178)]),
        (0x5e98acb32ee72e90, Cs, 2559, &[(2, 6, 0, 213)]),
        (0x5ececdeb8cd235c2, Cs, 2557, &[(2, 6, 0, 36)]),
        (0x5f970e9e47594541, Cs, 2557, &[(2, 6, 0, 226)]),
        (0x60009ff452b7bb54, Cs, 2124, &[(2, 6, 0, 313)]),
        (0x61d7c3333b73892d, Cs, 2830, &[(2, 6, 0, 85)]),
        (0x631d7f5bc2692fd2, Cs, 3410, &[(2, 6, 0, 64)]),
        (0x6336cb3769fc53d7, Cs, 853, &[(2, 6, 0, 0)]),
        (0x63cb9879559651fa, Cs, 1743, &[(2, 6, 0, 265)]),
        (0x6a19b6c520023886, Cs, 2557, &[(2, 6, 0, 6)]),
        (0x6a20509b65f9a5f1, Cs, 3410, &[(2, 6, 0, 331)]),
        (0x6a608f2053e604b5, Cs, 3014, &[(2, 6, 0, 138)]),
        (0x6b6db9f1a526daeb, Ps, 729, &[(4, 14, 1, 50132800)]),
        (0x6c86597c4a6c9c5a, Cs, 3410, &[(2, 6, 0, 359)]),
        (0x6debf18bceee5f8d, Cs, 2557, &[(2, 6, 0, 331)]),
        (0x710a6eca5746445e, Cs, 2124, &[(2, 6, 0, 201)]),
        (0x7168dd781ca7efb9, Cs, 853, &[(2, 6, 0, 0)]),
        (0x71d5752d4d13974c, Cs, 3410, &[(2, 6, 0, 40)]),
        (0x72f552f4553fb5f9, Cs, 709, &[(2, 6, 0, 0), (2, 7, 1, 8)]),
        (0x72f84d6cdf836fe5, Cs, 2559, &[(2, 6, 0, 204)]),
        (0x7333603e0e1b4e90, Ps, 596, &[(4, 14, 1, 49972256)]),
        (0x738c1f4089f14c47, Cs, 2559, &[(2, 6, 0, 181)]),
        (0x741a9dbb11726187, Cs, 3410, &[(2, 6, 0, 109)]),
        (0x7477b30d3a90be1a, Cs, 2557, &[(2, 6, 0, 204)]),
        (0x74930ddd74e36464, Cs, 2122, &[(2, 6, 0, 360)]),
        (0x74f02289c9df5432, Cs, 2559, &[(2, 6, 0, 325)]),
        (0x7514cdc54e3c9502, Cs, 2557, &[(2, 6, 0, 216)]),
        (0x764ca63daec9c616, Cs, 14843, &[(1, 5, 0, 402653216), (1, 6, 1, 17)]),
        (0x769ba9fabad0ed7a, Ps, 512, &[(4, 14, 1, 47718272)]),
        (0x76cfc8733e521f35, Cs, 1418, &[(2, 6, 0, 91)]),
        (0x77af7adee63083f5, Cs, 2830, &[(2, 6, 0, 274)]),
        (0x792af18f4ca4c474, Cs, 5413, &[(1, 7, 2, 70479), (1, 8, 3, 32)]),
        (0x79d3f9f9b164ec42, Cs, 2124, &[(2, 6, 0, 333)]),
        (0x7b956e1f6d56609f, Cs, 2559, &[(2, 6, 0, 260)]),
        (0x7cb338ecaeac0aa9, Cs, 3410, &[(2, 6, 0, 290)]),
        (0x7ce830739b018ff3, Cs, 1914, &[(2, 6, 0, 121)]),
        (0x7e36d2a6d7c6a341, Cs, 2559, &[(2, 6, 0, 203)]),
        (0x7f05ddab771799a9, Cs, 2557, &[(2, 6, 0, 118)]),
        (0x7f6c3d8d319e6d29, Cs, 2830, &[(2, 6, 0, 154)]),
        (0x82849f7a614208eb, Cs, 2559, &[(2, 6, 0, 1015021568), (2, 7, 1, 1015021568)]),
        (0x82a2ad6d07417d36, Cs, 709, &[(2, 7, 1, 41), (2, 8, 2, 1)]),
        (0x82ba5eae46a856a4, Ps, 7673, &[(1, 9, 0, 5)]),
        (0x8592f1d4f8035dc0, Cs, 2122, &[(2, 6, 0, 313)]),
        (0x871583f211e7dae3, Cs, 2124, &[(2, 6, 0, 34)]),
        (0x87479c005e2b4043, Cs, 3410, &[(2, 6, 0, 195)]),
        (0x87bf9e3f2bf2f052, Cs, 14843, &[(1, 5, 0, 402653216), (1, 6, 1, 17), (1, 7, 2, 9972), (1, 8, 3, 9971)]),
        (0x896cd6b48e0b735e, Cs, 3410, &[(2, 6, 0, 81)]),
        (0x89cc3adb9b3b587e, Cs, 3410, &[(2, 6, 0, 13)]),
        (0x89d08e561897d4e5, Cs, 1691, &[(2, 6, 0, 0)]),
        (0x8b789540787ce9b8, Cs, 2557, &[(2, 6, 0, 40)]),
        (0x8c9910d177e922b6, Cs, 3410, &[(2, 6, 0, 325)]),
        (0x8d7bf99583310094, Cs, 2559, &[(2, 6, 0, 288)]),
        (0x8dd8d739047fe557, Cs, 5969, &[(2, 7, 1, 32)]),
        (0x8e8696b916e3b141, Cs, 2557, &[(2, 6, 0, 174)]),
        (0x8f8dd4e691330c74, Cs, 2124, &[(2, 6, 0, 360)]),
        (0x8f9eb68d0c6dd5cf, Cs, 14315, &[(2, 8, 2, 3)]),
        (0x913193ef9fec8415, Ps, 568, &[(4, 14, 1, 51583568)]),
        (0x9146291b38ea9ce1, Cs, 50636, &[(1, 5, 0, 32)]),
        (0x91cbe89832eb575b, Ps, 523, &[(1, 9, 0, 5)]),
        (0x9209777e8face9dd, Cs, 1706, &[(2, 6, 0, 0)]),
        (0x92646708c3651a59, Cs, 2557, &[(2, 6, 0, 288)]),
        (0x9453e092e33f7f9c, Cs, 3410, &[(2, 6, 0, 145)]),
        (0x965b1fd9c61467ee, Cs, 2124, &[(2, 6, 0, 345)]),
        (0x970c4fbb3b017c0e, Cs, 860, &[(1, 5, 0, 1), (1, 6, 1, 0)]),
        (0x97c8165dc4f77bea, Cs, 2557, &[(2, 6, 0, 195)]),
        (0x9a6eb0b35e956927, Cs, 3410, &[(2, 6, 0, 98)]),
        (0x9aa61fc93f91d095, Cs, 2557, &[(2, 6, 0, 220)]),
        (0x9afd549c4f530901, Cs, 2559, &[(2, 6, 0, 1048576000), (2, 7, 1, 1048576000)]),
        (0x9cfd9c092e1d5a97, Cs, 2557, &[(2, 6, 0, 13)]),
        (0x9d33c85e9bea59ff, Ps, 729, &[(4, 14, 1, 50163248)]),
        (0x9d4962b03185c07b, Cs, 3410, &[(2, 6, 0, 77)]),
        (0x9dc1b86497754e73, Cs, 3410, &[(2, 6, 0, 293)]),
        (0x9eeba5c4a5cc1bff, Cs, 2322, &[(2, 6, 0, 265)]),
        (0x9ef9a9d818b27236, Cs, 853, &[(2, 6, 0, 3)]),
        (0x9f017d9011377efa, Cs, 18913, &[(1, 5, 0, 32), (1, 6, 1, 17), (1, 7, 2, 9972), (1, 8, 3, 9971)]),
        (0x9f1e01df5796c330, Cs, 3410, &[(2, 6, 0, 84)]),
        (0x9faf21803c0d8eea, Cs, 708, &[(1, 5, 0, 0)]),
        (0xa0a074e2d868e618, Cs, 2830, &[(2, 6, 0, 360)]),
        (0xa1266cc7391ae0d6, Cs, 2122, &[(2, 6, 0, 244)]),
        (0xa2352b9e2e9687eb, Cs, 3410, &[(2, 6, 0, 258)]),
        (0xa3f168d1790bbff9, Cs, 3410, &[(2, 6, 0, 181)]),
        (0xa4169662a3549d17, Cs, 3410, &[(2, 6, 0, 203)]),
        (0xa47d0bb7c7e1e8ca, Cs, 3410, &[(2, 6, 0, 216)]),
        (0xa4df980a1c65fdbe, Cs, 2557, &[(2, 6, 0, 260)]),
        (0xa5399b214713f180, Cs, 3410, &[(2, 6, 0, 177)]),
        (0xa65398c11dbc32ca, Cs, 604, &[(2, 6, 0, 166)]),
        (0xa73284b60aa303ed, Cs, 2830, &[(2, 6, 0, 244)]),
        (0xa7d9b706b3465142, Cs, 2557, &[(2, 6, 0, 9)]),
        (0xa97b0de6386eca68, Cs, 2557, &[(2, 6, 0, 145)]),
        (0xa9c43aa1a29e7b32, Cs, 3410, &[(2, 6, 0, 107)]),
        (0xaa107f09071811ca, Cs, 2830, &[(2, 6, 0, 172)]),
        (0xaac91f96d7555409, Cs, 3410, &[(2, 6, 0, 245)]),
        (0xad17f5c4f7acac25, Cs, 2559, &[(2, 6, 0, 226)]),
        (0xad1cf51b8a6c7096, Cs, 2557, &[(2, 6, 0, 245)]),
        (0xad8767d2da8435b8, Cs, 3410, &[(2, 6, 0, 236)]),
        (0xadc76ddaa3a13d20, Cs, 3410, &[(2, 6, 0, 59)]),
        (0xaf4285d1da44a96e, Cs, 2559, &[(2, 6, 0, 177)]),
        (0xaf702fa3ced4e6be, Cs, 853, &[(2, 6, 0, 240), (2, 7, 1, 135)]),
        (0xafc5e62226ffbbc0, Cs, 2559, &[(2, 6, 0, 109)]),
        (0xb084beb3ae6e27e3, Cs, 2830, &[(2, 6, 0, 344)]),
        (0xb0b6a2622d6e72f0, Cs, 2559, &[(2, 6, 0, 331)]),
        (0xb2ff2ef0d6c98dd7, Cs, 2122, &[(2, 6, 0, 4)]),
        (0xb3a428c1444c8e47, Cs, 2830, &[(2, 6, 0, 313)]),
        (0xb48d48f8304e5bd3, Cs, 853, &[(2, 6, 0, 361)]),
        (0xb585907117661f1b, Cs, 853, &[(1, 5, 0, 2048)]),
        (0xb74ef432b1989b12, Cs, 3410, &[(2, 6, 0, 25)]),
        (0xb7c35ddedb2c5cc3, Cs, 2122, &[(2, 6, 0, 345)]),
        (0xb7fc9aa161dbdff0, Cs, 3410, &[(2, 6, 0, 161)]),
        (0xb83629b90cd2b7bc, Cs, 1835, &[(1, 5, 0, 0), (1, 8, 3, 262144)]),
        (0xba0853e333e60933, Cs, 2559, &[(2, 6, 0, 359)]),
        (0xbb9c70158c1e22f8, Cs, 2122, &[(2, 6, 0, 333)]),
        (0xbe87288ad49b521b, Cs, 2559, &[(2, 6, 0, 321)]),
        (0xbff3758517ad9142, Cs, 2557, &[(2, 6, 0, 84)]),
        (0xc1488f485ad606fb, Cs, 2490, &[(1, 6, 1, 16)]),
        (0xc18e21e30faad154, Cs, 2124, &[(2, 6, 0, 4)]),
        (0xc1c7f6c2e8d5d2a5, Cs, 2557, &[(2, 6, 0, 136)]),
        (0xc3cb00c582d26394, Cs, 2557, &[(2, 6, 0, 59)]),
        (0xc4023b5da8f2ce0d, Cs, 1741, &[(2, 6, 0, 265)]),
        (0xc47e03e0e3946741, Cs, 1414, &[(1, 5, 0, 0)]),
        (0xc5eea4706e290002, Cs, 3410, &[(2, 6, 0, 264)]),
        (0xc60a8cc2683470c3, Cs, 2559, &[(2, 6, 0, 220)]),
        (0xc706ecc8ef573459, Ps, 852, &[(2, 10, 0, 1)]),
        (0xc7fd991b910dc7fe, Cs, 853, &[(2, 6, 0, 0)]),
        (0xc8a92fb86f31447f, Cs, 2557, &[(2, 6, 0, 120)]),
        (0xc8d82097d68afeae, Cs, 2557, &[(2, 6, 0, 148)]),
        (0xc985aaf507dd3152, Cs, 2122, &[(2, 6, 0, 154)]),
        (0xcad2edef5ecea3ba, Cs, 853, &[(2, 6, 0, 0)]),
        (0xccb2ef0f61223a15, Cs, 3410, &[(2, 6, 0, 67)]),
        (0xce4aa8c4600d85c5, Cs, 2557, &[(2, 6, 0, 258)]),
        (0xce6c326aa0ed4e08, Ps, 513, &[(4, 14, 1, 50170144)]),
        (0xcfb21609d5f6a845, Cs, 2557, &[(2, 6, 0, 80)]),
        (0xd0130073bb6f7a7d, Cs, 3410, &[(2, 6, 0, 260)]),
        (0xd1991e2e80101115, Ps, 1537, &[(4, 14, 1, 47721360)]),
        (0xd2b169b82f67ec5b, Cs, 852, &[(2, 6, 0, 1)]),
        (0xd2c52fcd936985b4, Cs, 2122, &[(2, 6, 0, 94)]),
        (0xd3917417a4e4f05d, Cs, 580, &[(2, 6, 0, 179)]),
        (0xd4138679ab986ea5, Cs, 21804, &[(4, 10, 1, 0)]),
        (0xd43289c11944a7a1, Cs, 2557, &[(2, 6, 0, 278)]),
        (0xd46dfa0a902264ca, Cs, 3410, &[(2, 6, 0, 288)]),
        (0xd5131e7000dad14f, Cs, 2559, &[(2, 6, 0, 25)]),
        (0xd5c18b9fbcd08f36, Cs, 2124, &[(2, 6, 0, 167)]),
        (0xd5ef4f2bb16d9fa3, Cs, 2557, &[(2, 6, 0, 104)]),
        (0xd6dba265fd10bc2b, Cs, 2557, &[(2, 6, 0, 77)]),
        (0xd6e3a104264dd4c6, Cs, 2122, &[(2, 6, 0, 194)]),
        (0xd70abcabd018addd, Ps, 729, &[(4, 14, 1, 48098864)]),
        (0xd7792cca59ed128f, Cs, 3410, &[(2, 6, 0, 213)]),
        (0xd7ad7fcacbe52893, Cs, 3410, &[(2, 6, 0, 171)]),
        (0xd84645aebf8dca8f, Cs, 2559, &[(2, 6, 0, 64)]),
        (0xd84c0ca92452e526, Cs, 3410, &[(2, 6, 0, 104)]),
        (0xd9075dd50b1cca09, Cs, 2559, &[(2, 6, 0, 171)]),
        (0xdb40744873920422, Cs, 2557, &[(2, 6, 0, 264)]),
        (0xdbdad6ff83aadb1c, Cs, 3410, &[(2, 6, 0, 27)]),
        (0xdc8af7c2fbf4bfa7, Ps, 845, &[(2, 13, 3, 1065353216)]),
        (0xdd18ab2b9c21b361, Cs, 2122, &[(2, 6, 0, 282)]),
        (0xdd24ff46af3ae6ee, Cs, 3280, &[(2, 8, 2, 1)]),
        (0xde314b30ec34ee35, Cs, 1063, &[(2, 6, 0, 91)]),
        (0xde63a341789daddc, Cs, 3410, &[(2, 6, 0, 178)]),
        (0xdede4add85d1b300, Cs, 853, &[(1, 5, 0, 259200)]),
        (0xdf28ea82c24dc056, Cs, 2557, &[(2, 6, 0, 359)]),
        (0xdf68734027b2d0c3, Cs, 3410, &[(2, 6, 0, 174)]),
        (0xdffafa6052629c85, Cs, 2557, &[(2, 6, 0, 198)]),
        (0xe09b484b7400df95, Cs, 3410, &[(2, 6, 0, 191)]),
        (0xe0ba27015903a5f3, Cs, 2559, &[(2, 6, 0, 27)]),
        (0xe211ec7b25919742, Cs, 2557, &[(2, 6, 0, 191)]),
        (0xe2bbb611de6511d4, Cs, 2557, &[(2, 6, 0, 177)]),
        (0xe35b7de6a9d2bfd4, Cs, 708, &[(1, 5, 0, 0)]),
        (0xe5742545a3591526, Cs, 2122, &[(2, 6, 0, 34)]),
        (0xe5929e833978d558, Cs, 2830, &[(2, 6, 0, 333)]),
        (0xe596f88f20c3ec8f, Cs, 2557, &[(2, 6, 0, 209)]),
        (0xe5d41b7e3006b249, Cs, 2562, &[(2, 6, 0, 247)]),
        (0xe62845424338161f, Cs, 2559, &[(2, 6, 0, 39)]),
        (0xe74c876bd581859b, Cs, 2559, &[(2, 6, 0, 36)]),
        (0xe79dd4bd900b4200, Cs, 2557, &[(2, 6, 0, 67)]),
        (0xe81277c8be37103b, Cs, 3410, &[(2, 6, 0, 147)]),
        (0xe82463dae16a79ee, Cs, 3410, &[(2, 6, 0, 220)]),
        (0xe90b8dcb8b4cfc6b, Cs, 2559, &[(2, 6, 0, 245)]),
        (0xea55f4b164fa2fb0, Cs, 3410, &[(2, 6, 0, 80)]),
        (0xebd66fe3453f755d, Cs, 3410, &[(2, 6, 0, 150)]),
        (0xec4528c014a996ca, Cs, 852, &[(1, 5, 0, 256)]),
        (0xec8170ec97875620, Cs, 2559, &[(2, 6, 0, 67)]),
        (0xecdc3a46f8db7a5d, Cs, 3410, &[(2, 6, 0, 68)]),
        (0xefc770e7f2c27b03, Cs, 2559, &[(2, 6, 0, 59)]),
        (0xefdb8133aabc37fe, Cs, 2830, &[(2, 6, 0, 117)]),
        (0xf018c205b5199d39, Cs, 2830, &[(2, 6, 0, 302)]),
        (0xf0641885a8311319, Cs, 2830, &[(2, 6, 0, 201)]),
        (0xf09b1760a72a26af, Cs, 2559, &[(2, 6, 0, 174)]),
        (0xf1914c6c99d9577d, Cs, 1921, &[(2, 6, 0, 247)]),
        (0xf32e9279590aa073, Cs, 2557, &[(2, 6, 0, 10)]),
        (0xf60ea2c9d69cac35, Cs, 2557, &[(2, 6, 0, 321)]),
        (0xf639f0fc07d7a39b, Cs, 2557, &[(2, 6, 0, 182)]),
        (0xf6da51317fcef92e, Cs, 2559, &[(2, 6, 0, 198)]),
        (0xf73607ad12ab905d, Cs, 3410, &[(2, 6, 0, 230)]),
        (0xf91ef42e5b381cb9, Cs, 2124, &[(2, 6, 0, 274)]),
        (0xf96d5cb8d72d9461, Cs, 2122, &[(2, 6, 0, 201)]),
        (0xfa056dc3e38cde75, Cs, 3410, &[(2, 6, 0, 136)]),
        (0xfc5e66f8f873d3bb, Cs, 1706, &[(1, 5, 0, 32), (1, 6, 1, 17)]),
        (0xfce7d2cbef0f4a24, Cs, 2559, &[(2, 6, 0, 132)]),
        (0xfd3c748e840337a9, Cs, 853, &[(2, 6, 0, 0)]),
        (0xfd9778f48ea9e227, Cs, 2559, &[(2, 6, 0, 230)]),
        (0xfdfd1675ebbd57bc, Cs, 3410, &[(2, 6, 0, 226)]),
        (0xfe0c502f0ee290a7, Cs, 2559, &[(2, 6, 0, 68)]),
        (0xffa23aec3187f880, Cs, 2557, &[(2, 6, 0, 39)]),
    ];

    fn profile_text() -> String {
        let mut observed = Observed::default();
        for &(hash, stage, draws, words) in PROFILES {
            for &(table_slot, ud_index, byte_off, value) in words {
                let word = Word { kind: ConstKind::Ud, table_slot, ud_index, entry_idx: 0, byte_off };
                let counts = Counts { draws, values: vec![(value, draws)], ..Counts::default() };
                assert!(observed.at.insert(Location { hash, stage, word }, counts).is_none());
            }
        }
        observed.render()
    }

    #[test]
    fn every_profile_requires_all_its_root_words() {
        let profile = crate::uber_spec::profile_of_capped(
            &profile_text(), 500, crate::uber_spec::MAX_ASSUMPTIONS_PER_HASH,
        ).unwrap();
        assert_eq!(profile.rejected, 0);
        assert_eq!(profile.by_hash.len(), PROFILES.len());
        for &(hash, _, _, words) in PROFILES {
            let assumptions = profile.assumptions(&format!("{hash:016x}")).unwrap();
            assert_eq!(assumptions.as_slice().len(), words.len());
            let mut roots = BTreeMap::<u8, Vec<u32>>::new();
            for &(slot, _, dword, value) in words {
                let slot = roots.entry(slot).or_default();
                slot.resize(slot.len().max(dword as usize + 1), 0);
                slot[dword as usize] = value;
            }
            let check = |roots: &BTreeMap<u8, Vec<u32>>| {
                Predicate::capture(assumptions, |s| roots.get(&s).map(Vec::as_slice), |_, _| unreachable!())
            };
            assert!(check(&roots).is_ok(), "{hash:016x}");
            assert!(matches!(check(&BTreeMap::new()), Err(Outcome::Unmapped)));
            for &(slot, _, dword, _) in words {
                roots.get_mut(&slot).unwrap()[dword as usize] ^= 1;
                assert!(matches!(check(&roots), Err(Outcome::Mismatch)), "{hash:016x}");
                roots.get_mut(&slot).unwrap()[dword as usize] ^= 1;
            }
        }
    }

    #[test]
    #[ignore = "exports the verified root-only profile to a new LARP_UBER_CONSTS_SPEC file"]
    fn export_profile() {
        let path = PathBuf::from(std::env::var_os(crate::uber_spec::SPEC_ENV).expect("set LARP_UBER_CONSTS_SPEC"));
        assert!(path.is_absolute(), "use an absolute path for the runtime profile");
        let mut file = std::fs::File::create_new(path).unwrap();
        file.write_all(profile_text().as_bytes()).unwrap();
        file.sync_all().unwrap();
        drop(file);
        let loaded = crate::uber_spec::profile().expect("enable W11 and use the default profile limits");
        assert_eq!(loaded.by_hash.len(), PROFILES.len());
        assert_eq!(loaded.rejected, 0);
    }
}
