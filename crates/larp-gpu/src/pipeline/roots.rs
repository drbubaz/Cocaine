//! Ported from larp-more-better v0.6.3 (pipeline/roots.rs, GPL-3.0-or-later).
//!
//! The root signatures of the title's host pipelines: one object each for
//! the whole run, made in the same order in every run.
//!
//! What the driver's shader cache has of a pipeline depends on the root
//! signatures alive when the pipeline is made and on the order they were
//! made in, not on the pipeline alone. A serialized root signature has one
//! object, kept for the run ([`get`]), and the list of them is kept on disk
//! in the order they were first made ([`FILE`] beside the pipelines' blobs:
//! a tag, then each behind its length). A run makes the listed ones first,
//! in that order, before the first of the title's pipelines ([`replay`], or
//! the first [`get`]), and appends what it meets new.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12RootSignature};

pub(super) const FILE: &str = "root-signatures.bin";
pub(super) const LOCK: &str = "root-signatures.lock";
pub(super) const TAG: &[u8; 8] = b"VICROOT1";
/// A record longer than this is damage, not a root signature: D3D12 caps a
/// root signature at 64 DWORDs of parameters plus 2032 static samplers.
const MAX_RECORD: usize = 1 << 20;

/// What this process knows of the list's file: the length of its whole
/// part it has read, and the hash of each record in it. An append reads
/// only what other writers added past `seen`, so a run that meets
/// thousands of new root signatures does not read the list again each time.
#[derive(Default)]
struct Known {
    seen: usize,
    listed: HashSet<[u8; 32]>,
}

impl Known {
    fn has(&self, root: &[u8]) -> bool {
        self.listed.contains(blake3::hash(root).as_bytes())
    }

    fn note(&mut self, root: &[u8]) {
        self.listed.insert(*blake3::hash(root).as_bytes());
    }
}

/// Each serialized description's one object, and the list it is kept in.
struct Registry<T> {
    /// By serialized description.
    made: HashMap<Vec<u8>, T>,
    /// The folder of the list; `None` once it cannot be written.
    dir: Option<PathBuf>,
    known: Known,
}

impl<T: Clone> Registry<T> {
    /// The listed descriptions in `dir`, each made by `make` in the list's
    /// order, and the list's file cut back to its last whole record (a
    /// kill can leave half of one). Returns how many `make` refused.
    fn listed(
        dir: Option<&Path>,
        mut make: impl FnMut(&[u8]) -> windows::core::Result<T>,
    ) -> (Self, u32) {
        let mut made = HashMap::new();
        let mut known = Known::default();
        let Some(dir) = dir else {
            return (Self { made, dir: None, known }, 0);
        };
        let path = dir.join(FILE);
        let mut refused = 0u32;
        let cut = with_list_lock(dir, || {
            // Replay and repair use the same snapshot, including when
            // thousands of older, per-PSO signatures precede shared ones.
            let bytes = match std::fs::read(&path) {
                Ok(bytes) => bytes,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
                Err(e) => return Err(e),
            };
            let (records, whole) = parse(&bytes);
            made.reserve(records.len());
            known.listed.reserve(records.len());
            for root in records {
                known.note(root);
                if made.contains_key(root) {
                    continue;
                }
                match make(root) {
                    Ok(again) => {
                        made.insert(root.to_vec(), again);
                    }
                    Err(_) => refused += 1,
                }
            }
            if whole == 0 {
                std::fs::write(&path, TAG)?;
                known.seen = TAG.len();
            } else {
                if whole != bytes.len() {
                    std::fs::OpenOptions::new().write(true).open(&path)?.set_len(whole as u64)?;
                }
                known.seen = whole;
            }
            Ok(())
        });
        if let Err(e) = &cut {
            tracing::warn!(
                error = %e,
                path = %path.display(),
                "host root signatures: the list cannot be written, the next run makes those of this one in another order"
            );
        }
        (Self { made, dir: cut.ok().map(|()| dir.to_path_buf()), known }, refused)
    }

    /// The run's one object for `bytes`: made by `make` and appended to the
    /// list when new.
    fn get(
        &mut self,
        bytes: &[u8],
        make: impl FnOnce(&[u8]) -> windows::core::Result<T>,
    ) -> windows::core::Result<T> {
        if let Some(root) = self.made.get(bytes) {
            return Ok(root.clone());
        }
        let root = make(bytes)?;
        self.made.insert(bytes.to_vec(), root.clone());
        if let Some(dir) = self.dir.as_deref()
            && let Err(e) = append(dir, bytes, &mut self.known)
        {
            tracing::warn!(
                error = %e,
                "host root signatures: the list is not written, the next run makes those of this one in another order"
            );
            self.dir = None;
        }
        Ok(root)
    }
}

static ROOTS: Mutex<Option<Registry<ID3D12RootSignature>>> = Mutex::new(None);

fn create(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    // SAFETY: a serialized root signature, whole (made by
    // `D3D12SerializeVersionedRootSignature` or listed by a run that did).
    unsafe { device.CreateRootSignature(0, bytes) }
}

fn registry<'a>(
    roots: &'a mut Option<Registry<ID3D12RootSignature>>,
    device: &ID3D12Device,
) -> &'a mut Registry<ID3D12RootSignature> {
    roots.get_or_insert_with(|| {
        let began = std::time::Instant::now();
        let (registry, refused) =
            Registry::listed(super::blobs::dir().map(PathBuf::as_path), |bytes| create(device, bytes));
        tracing::info!(
            listed = registry.made.len(),
            refused,
            ms = began.elapsed().as_millis() as u64,
            "host root signatures: those of earlier runs are made again, in the order they were first made (the \
             driver's shader cache has a pipeline by them); the run keeps each and lists what it meets new"
        );
        registry
    })
}

/// The root signature of the serialized description `bytes`: the run's one
/// object for it. The first call makes the listed ones, in their order;
/// one not listed is made here and appended to the list.
pub(crate) fn get(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    let mut roots = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    registry(&mut roots, device).get(bytes, |bytes| create(device, bytes))
}

/// Makes the listed root signatures now, in their order, if no pipeline has
/// yet: at startup, before the first pipeline worker takes a job, so that
/// the order never depends on which pipeline a worker happens to make first.
pub(crate) fn replay(device: &ID3D12Device) -> usize {
    let mut roots = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    registry(&mut roots, device).made.len()
}

/// Runs `f` holding the list's file lock, shared by every process that
/// writes this folder's list (a game and an offline precompile alike).
pub(super) fn with_list_lock<T>(dir: &Path, f: impl FnOnce() -> std::io::Result<T>) -> std::io::Result<T> {
    // The very first start comes here before anything else has made the
    // folder. Without it that run's order was lost, and the second start
    // made its pipelines anew instead of finding them in the driver's cache.
    std::fs::create_dir_all(dir)?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(LOCK))?;
    lock.lock()?;
    // The lock is released when `lock` is dropped, after `f`.
    f()
}

/// The whole records of a list, and the length of its whole part (0 when
/// it does not begin with [`TAG`]).
pub(super) fn parse(bytes: &[u8]) -> (Vec<&[u8]>, usize) {
    let Some(rest) = bytes.strip_prefix(TAG) else {
        return (Vec::new(), 0);
    };
    let (list, whole) = records(rest);
    (list, TAG.len() + whole)
}

/// The whole records at the start of `rest` (a list past its tag, or past
/// a whole part already read), and their length.
fn records(mut rest: &[u8]) -> (Vec<&[u8]>, usize) {
    let (mut list, mut whole) = (Vec::new(), 0);
    while let Some((len, after)) = rest.split_first_chunk::<4>() {
        let len = u32::from_le_bytes(*len) as usize;
        if len == 0 || len > MAX_RECORD {
            break;
        }
        let Some((root, after)) = after.split_at_checked(len) else {
            break;
        };
        list.push(root);
        whole += 4 + root.len();
        rest = after;
    }
    (list, whole)
}

/// Appends `root` to the list in `dir` unless it is listed already: by any
/// run or process, `known` holding what this one has read of it.
fn append(dir: &Path, root: &[u8], known: &mut Known) -> std::io::Result<()> {
    with_list_lock(dir, || {
        let (file, whole) = open_cut(&dir.join(FILE), known.seen, |added, whole_file| {
            if whole_file {
                // Read from its start (first, or the file was replaced):
                // nothing known before holds.
                known.listed.clear();
            }
            for &record in added {
                known.note(record);
            }
            known.has(root)
        })?;
        known.seen = whole;
        if let Some(mut file) = file {
            let mut record = (root.len() as u32).to_le_bytes().to_vec();
            record.extend_from_slice(root);
            file.write_all(&record)?;
            known.seen += record.len();
            known.note(root);
        }
        Ok(())
    })
}

/// The list's file open at the end of its whole part, cut there, with the
/// tag written if it had none, and that end; `None` for the file when `has`
/// finds what is wanted listed already. `from`: the length of a whole part
/// read before, of which only what follows is read and given to `has` (all
/// of it, and `has` told so, when the file is shorter or no longer tagged).
fn open_cut(
    path: &Path,
    from: usize,
    has: impl FnOnce(&[&[u8]], bool) -> bool,
) -> std::io::Result<(Option<std::fs::File>, usize)> {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?;
    let len = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
    let mut head = [0u8; TAG.len()];
    let tagged = len >= TAG.len() && file.read_exact(&mut head).is_ok() && &head == TAG;
    let from = if tagged && (TAG.len()..=len).contains(&from) { from } else { 0 };
    file.seek(SeekFrom::Start(from as u64))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    let (added, whole) = if from == 0 {
        parse(&bytes)
    } else {
        let (added, read) = records(&bytes);
        (added, from + read)
    };
    if has(&added, from == 0) {
        return Ok((None, whole));
    }
    if whole != len {
        file.set_len(whole as u64)?;
        file.seek(SeekFrom::Start(whole as u64))?;
    }
    if whole == 0 {
        file.write_all(TAG)?;
        return Ok((Some(file), TAG.len()));
    }
    Ok((Some(file), whole))
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    fn list(roots: &[Vec<u8>]) -> Vec<u8> {
        let mut out = TAG.to_vec();
        for root in roots {
            out.extend_from_slice(&(root.len() as u32).to_le_bytes());
            out.extend_from_slice(root);
        }
        out
    }

    fn fixture(label: &str) -> PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "larp-roots-{label}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn vicroot1_round_trips_and_ignores_foreign_or_damaged_tails() {
        let roots = vec![b"one".to_vec(), vec![0u8; 300], b"x".to_vec()];
        let bytes = list(&roots);
        let (parsed, whole) = parse(&bytes);
        assert_eq!(whole, bytes.len());
        assert_eq!(parsed, roots.iter().map(Vec::as_slice).collect::<Vec<_>>());
        // A half-written record (a kill mid-append) is cut off.
        let mut torn = bytes.clone();
        torn.extend_from_slice(&10u32.to_le_bytes());
        torn.extend_from_slice(b"short");
        assert_eq!(parse(&torn), (parsed.clone(), bytes.len()));
        // A half-written length too.
        let mut torn = bytes.clone();
        torn.extend_from_slice(&[7, 0]);
        assert_eq!(parse(&torn).1, bytes.len());
        // Zero and absurd lengths are damage, not records.
        for len in [0u32, u32::MAX] {
            let mut damaged = bytes.clone();
            damaged.extend_from_slice(&len.to_le_bytes());
            damaged.extend_from_slice(&[1; 16]);
            assert_eq!(parse(&damaged).1, bytes.len());
        }
        // Not ours, or empty: nothing listed, nothing whole.
        assert_eq!(parse(b"VICROOT2\x01\0\0\0a"), (Vec::new(), 0));
        assert_eq!(parse(b""), (Vec::new(), 0));
        assert_eq!(parse(TAG), (Vec::new(), TAG.len()));
    }

    #[test]
    fn a_run_makes_the_listed_in_order_dedups_and_appends_only_new() {
        let dir = fixture("order");
        let earlier = vec![b"b".to_vec(), b"a".to_vec(), b"c".to_vec()];
        let mut file = list(&earlier);
        // A kill left half of a fourth.
        file.extend_from_slice(&9u32.to_le_bytes());
        file.extend_from_slice(b"hal");
        std::fs::write(dir.join(FILE), &file).unwrap();

        let mut order = Vec::new();
        let (mut registry, refused) = Registry::<u32>::listed(Some(&dir), |bytes| {
            order.push(bytes.to_vec());
            if bytes == b"c" { Err(windows::core::Error::empty()) } else { Ok(order.len() as u32) }
        });
        assert_eq!(order, earlier, "made again in the order first made");
        assert_eq!(refused, 1);
        // The torn tail is cut at startup.
        assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), list(&earlier));

        let mut made = 0;
        // Listed and made: the same object, never made again.
        assert_eq!(registry.get(b"b", |_| { made += 1; Ok(99) }).unwrap(), 1);
        assert_eq!(registry.get(b"a", |_| { made += 1; Ok(99) }).unwrap(), 2);
        assert_eq!(made, 0);
        // Listed but refused at startup: made now, not listed twice.
        assert_eq!(registry.get(b"c", |_| Ok(7)).unwrap(), 7);
        // New: made once and appended once.
        assert_eq!(registry.get(b"new", |_| Ok(8)).unwrap(), 8);
        assert_eq!(registry.get(b"new", |_| panic!("made twice")).unwrap(), 8);
        // A refused creation is not kept or listed.
        assert!(registry.get(b"bad", |_| Err(windows::core::Error::empty())).is_err());
        let bytes = std::fs::read(dir.join(FILE)).unwrap();
        let (listed, whole) = parse(&bytes);
        assert_eq!(whole, bytes.len());
        assert_eq!(listed, [&b"b"[..], b"a", b"c", b"new"]);

        // The next run makes all four in that order.
        let mut next = Vec::new();
        let (registry, refused) = Registry::<u32>::listed(Some(&dir), |bytes| {
            next.push(bytes.to_vec());
            Ok(0)
        });
        assert_eq!((registry.made.len(), refused), (4, 0));
        assert_eq!(next, [b"b".to_vec(), b"a".to_vec(), b"c".to_vec(), b"new".to_vec()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn replay_keeps_one_object_per_shared_signature_across_many_pipelines() {
        let dir = fixture("shared");
        let roots = (0..32u32).map(|id| id.to_le_bytes().to_vec()).collect::<Vec<_>>();
        let bytes = list(&roots);
        std::fs::write(dir.join(FILE), &bytes).unwrap();
        let (mut registry, refused) = Registry::listed(Some(&dir), |bytes| {
            Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
        });
        assert_eq!(refused, 0);
        for i in 0..100_000 {
            let key = (i * 13) % roots.len();
            assert_eq!(registry.get(&roots[key], |_| panic!("duplicate creation")).unwrap(), key as u32);
        }
        assert_eq!(registry.made.len(), roots.len());
        assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), bytes);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_first_start_makes_the_folder_and_keeps_its_order() {
        let dir = fixture("first").join("cache").join("pipelines");
        let (mut registry, refused) = Registry::<u8>::listed(Some(&dir), |_| panic!("nothing listed"));
        assert_eq!((refused, registry.dir.as_deref()), (0, Some(dir.as_path())));
        registry.get(b"b", |_| Ok(1)).unwrap();
        registry.get(b"a", |_| Ok(2)).unwrap();
        assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), list(&[b"b".to_vec(), b"a".to_vec()]));
        let _ = std::fs::remove_dir_all(dir.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn without_a_cache_folder_roots_are_kept_but_not_listed() {
        let (mut registry, refused) = Registry::<u8>::listed(None, |_| panic!("nothing listed"));
        assert_eq!(refused, 0);
        assert_eq!(registry.get(b"r", |_| Ok(1)).unwrap(), 1);
        assert_eq!(registry.get(b"r", |_| Ok(2)).unwrap(), 1);
        assert!(registry.dir.is_none());
    }

    #[test]
    fn appends_read_only_the_tail_and_see_other_writers() {
        let dir = fixture("tail");
        let (mut a, mut b) = (Known::default(), Known::default());
        append(&dir, b"one", &mut a).unwrap();
        assert_eq!(a.seen, TAG.len() + 4 + 3);
        // Another writer appends two; `a` learns of them from the tail.
        append(&dir, b"two", &mut b).unwrap();
        append(&dir, b"three", &mut b).unwrap();
        append(&dir, b"two", &mut a).unwrap();
        append(&dir, b"one", &mut b).unwrap();
        let bytes = std::fs::read(dir.join(FILE)).unwrap();
        assert_eq!(parse(&bytes).0, [&b"one"[..], b"two", b"three"]);
        assert_eq!((a.seen, b.seen), (bytes.len(), bytes.len()));
        // A torn tail from a killed writer is cut, not read past.
        let mut torn = bytes.clone();
        torn.extend_from_slice(&40u32.to_le_bytes());
        torn.extend_from_slice(b"half");
        std::fs::write(dir.join(FILE), &torn).unwrap();
        append(&dir, b"four", &mut a).unwrap();
        assert_eq!(parse(&std::fs::read(dir.join(FILE)).unwrap()).0, [&b"one"[..], b"two", b"three", b"four"]);
        // A file replaced by a shorter one is read again whole.
        std::fs::write(dir.join(FILE), list(&[b"x".to_vec()])).unwrap();
        append(&dir, b"one", &mut a).unwrap();
        let bytes = std::fs::read(dir.join(FILE)).unwrap();
        assert_eq!(parse(&bytes), (vec![&b"x"[..], b"one"], bytes.len()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_foreign_file_is_replaced_by_a_tagged_list() {
        let dir = fixture("foreign");
        std::fs::write(dir.join(FILE), b"not a root list at all").unwrap();
        let (mut registry, _) = Registry::<u8>::listed(Some(&dir), |_| panic!("nothing whole"));
        registry.get(b"r1", |_| Ok(1)).unwrap();
        assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), list(&[b"r1".to_vec()]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn racing_appends_under_the_lock_keep_every_root_signature_once() {
        let dir = fixture("race");
        let ours: Vec<Vec<u8>> = (0..4u8).flat_map(|t| (0..8u8).map(move |i| vec![b'g', t, i])).collect();
        let shared: Vec<Vec<u8>> = (0..6u8).map(|i| vec![b's', i]).collect();
        let expected: HashSet<Vec<u8>> = ours.iter().chain(&shared).cloned().collect();
        for _ in 0..10 {
            let _ = std::fs::remove_file(dir.join(FILE));
            std::thread::scope(|s| {
                for chunk in ours.chunks(8) {
                    let (dir, shared) = (&dir, &shared);
                    s.spawn(move || {
                        // Each thread stands for a process with its own
                        // knowledge of the file.
                        let mut known = Known::default();
                        for root in chunk.iter().chain(shared) {
                            append(dir, root, &mut known).unwrap();
                            append(dir, root, &mut known).unwrap();
                            // And one that knows nothing reads it all.
                            append(dir, root, &mut Known::default()).unwrap();
                        }
                    });
                }
            });
            let bytes = std::fs::read(dir.join(FILE)).unwrap();
            let (listed, whole) = parse(&bytes);
            assert_eq!(whole, bytes.len());
            assert_eq!(listed.len(), expected.len(), "each listed once");
            let listed: HashSet<Vec<u8>> = listed.into_iter().map(<[u8]>::to_vec).collect();
            assert_eq!(listed, expected);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
