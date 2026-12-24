// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from larp-more-better v0.6.3, pipeline/{blobs,created}.rs.

//! Disk operations for one pipeline cache. Blob files are driver-specific,
//! while the two creation catalogs live in the parent cache directory.
//! Hold one BlobStore per entries directory for the lifetime of its writers.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use larp_pipeline::packfile::{MAX_PAYLOAD_LEN, ReadOutcome, packfile_cache_enabled};

use super::BlobsPack;
use crate::pipeline::catalog::{Catalog, ContainerBytes};

const TAG: &[u8; 8] = b"VICBLOB1";
const HEADER: usize = 32;

pub(crate) struct BlobStore {
    dir: PathBuf,
    pack: Option<BlobsPack>,
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "pipeline::blobs still owns the live IO calls")
)]
impl BlobStore {
    pub(crate) fn open(entries: &Path, max_queue_bytes: u64) -> Self {
        Self::open_with(entries, max_queue_bytes, packfile_cache_enabled())
    }

    fn open_with(entries: &Path, max_queue_bytes: u64, enabled: bool) -> Self {
        Self {
            dir: entries.to_owned(),
            pack: if enabled {
                BlobsPack::open(entries, max_queue_bytes)
            } else {
                None
            },
        }
    }

    /// Keep the legacy directory index lazy. A pack hit needs no file probes.
    pub(crate) fn contains(&self, name: &str, legacy_contains: impl FnOnce() -> bool) -> bool {
        self.pack.as_ref().is_some_and(|pack| pack.contains(name)) || legacy_contains()
    }

    pub(crate) fn read(&self, name: &str) -> ReadOutcome {
        if let Some(pack) = &self.pack {
            match pack.read(name) {
                ReadOutcome::Miss => {}
                ReadOutcome::Hit(bytes) if bytes.is_empty() => return ReadOutcome::Corrupt,
                other => return other,
            }
        }
        if !valid_name(name) {
            return ReadOutcome::Miss;
        }
        let path = legacy_path(&self.dir, name);
        // Tequila and LMB use <first two hex digits>/<remaining digits>
        // without an extension. Also accept explicit .blob files.
        let mut legacy = read_legacy(&path);
        if legacy == ReadOutcome::Miss {
            legacy = read_legacy(&path.with_extension("blob"));
        }
        if legacy == ReadOutcome::Miss {
            legacy = read_legacy(&self.dir.join(name).with_extension("blob"));
        }
        if let (Some(pack), ReadOutcome::Hit(bytes)) = (&self.pack, &legacy) {
            pack.promote(name, bytes);
        }
        legacy
    }

    /// Called by the blob writer. Do not fall through to loose writes on
    /// queue pressure or a read-only pack held by a second process.
    pub(crate) fn write(
        &self,
        name: &str,
        blob: Arc<[u8]>,
        replace: bool,
        patience: Duration,
    ) -> io::Result<bool> {
        if blob.is_empty() || blob.len() > MAX_PAYLOAD_LEN || !valid_name(name) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        if let Some(pack) = &self.pack {
            return Ok(pack.write(name, blob, replace, patience));
        }
        let path = legacy_path(&self.dir, name);
        if !replace && matches!(read_legacy(&path), ReadOutcome::Hit(_)) {
            return Ok(true);
        }
        write_legacy(&path, &blob)?;
        Ok(true)
    }

    pub(crate) fn invalidate(&self, name: &str) {
        if let Some(pack) = &self.pack {
            pack.invalidate(name);
        }
    }

    pub(crate) fn flush(&self, timeout: Duration) -> bool {
        self.pack.as_ref().is_none_or(|pack| pack.flush(timeout))
    }
}

fn valid_name(name: &str) -> bool {
    name.len() == 32 && name.bytes().all(|b| b.is_ascii_hexdigit())
}

fn legacy_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(&name[..2]).join(&name[2..])
}

fn read_legacy(path: &Path) -> ReadOutcome {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return ReadOutcome::Miss,
        Err(_) => return ReadOutcome::Corrupt,
    };
    let mut header = [0; HEADER];
    if file.read_exact(&mut header).is_err() || &header[..8] != TAG {
        return ReadOutcome::Corrupt;
    }
    let len = u64::from_le_bytes(header[8..16].try_into().unwrap());
    if len == 0
        || len > MAX_PAYLOAD_LEN as u64
        || file.metadata().ok().map(|m| m.len()) != Some(HEADER as u64 + len)
    {
        return ReadOutcome::Corrupt;
    }
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(len as usize).is_err() {
        return ReadOutcome::Corrupt;
    }
    bytes.resize(len as usize, 0);
    if file.read_exact(&mut bytes).is_err()
        || file.read(&mut [0]).ok() != Some(0)
        || header[16..] != blake3::hash(&bytes).as_bytes()[..16]
    {
        return ReadOutcome::Corrupt;
    }
    ReadOutcome::Hit(bytes)
}

fn write_legacy(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(path.parent().unwrap())?;
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("{}.{}.tmp", std::process::id(), seq));
    let mut file = File::create_new(&tmp)?;
    let result = (move || {
        file.write_all(TAG)?;
        file.write_all(&(bytes.len() as u64).to_le_bytes())?;
        file.write_all(&blake3::hash(bytes).as_bytes()[..16])?;
        file.write_all(bytes)?;
        file.sync_data()
    })()
    .and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

const SHADERS: &str = "created-shaders.bin";
const SHADERS_TAG: &[u8; 8] = b"VICPSHD1";
const PIPELINES: &str = "created-pipelines.bin";
const PIPELINES_TAG: &[u8; 8] = b"VICPSOS1";

/// Let the creation parser reject malformed subobjects in addition to the
/// framing checks. The returned length is the last safe append boundary.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "pipeline::created still owns catalog replay")
)]
pub(crate) fn visit_pipelines(
    dir: &Path,
    mut accept: impl FnMut(&[u8]) -> bool,
) -> io::Result<u64> {
    let mut whole = 0;
    Catalog::visit(&dir.join(PIPELINES), |bytes| {
        whole = records(bytes, PIPELINES_TAG, |_, body| accept(body));
    })?;
    Ok(whole)
}

/// Keep only ranges during validation. If the last record was torn, Catalog
/// unmaps it before handing out any references to the surviving prefix.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "pipeline::created still owns shader replay")
)]
pub(in crate::pipeline) fn visit_shaders(
    dir: &Path,
    mut accept: impl FnMut(blake3::Hash, ContainerBytes),
) -> io::Result<u64> {
    let mut ranges = Vec::new();
    let catalog = Arc::new(Catalog::open(&dir.join(SHADERS), |bytes| {
        records(bytes, SHADERS_TAG, |start, body| {
            ranges.push(start..start + body.len());
            true
        })
    })?);
    for range in ranges {
        let bytes = catalog.container(range);
        accept(blake3::hash(&bytes), bytes);
    }
    Ok(catalog.len() as u64)
}

fn records(bytes: &[u8], tag: &[u8; 8], mut visit: impl FnMut(usize, &[u8]) -> bool) -> u64 {
    let Some(mut tail) = bytes.strip_prefix(tag) else {
        return 0;
    };
    while let Some((len, rest)) = tail.split_first_chunk::<4>() {
        let Some((body, after)) = rest.split_at_checked(u32::from_le_bytes(*len) as usize) else {
            break;
        };
        if !visit(bytes.len() - rest.len(), body) {
            break;
        }
        tail = after;
    }
    (bytes.len() - tail.len()) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::time::Duration;

    const NAME: &str = "0123456789abcdef0123456789abcdef";
    const SECOND: &str = "fedcba9876543210fedcba9876543210";
    const WAIT: Duration = Duration::from_secs(10);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "larp-blob-io-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn store(&self, enabled: bool) -> BlobStore {
            BlobStore::open_with(&self.0, 1 << 20, enabled)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn put(store: &BlobStore, name: &str, bytes: &[u8]) {
        assert!(store.write(name, bytes.into(), true, WAIT).unwrap());
        assert_eq!(store.read(name), ReadOutcome::Hit(bytes.to_vec()));
        assert!(store.flush(WAIT));
    }

    #[test]
    fn packed_reads_skip_legacy_probes_and_match_lmb_wire_format() {
        let dir = TempDir::new();
        let bytes = b"compiled driver PSO with a nonaligned length";
        put(&dir.store(true), NAME, bytes);
        let mut files: Vec<_> = fs::read_dir(&dir.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        files.sort();
        assert_eq!(files, ["blobs.data", "blobs.index", "blobs.lock"]);
        let data = fs::read(dir.0.join("blobs.data")).unwrap();
        assert_eq!(&data[52..56], b"LPKR");
        assert_eq!(&data[56..88], blake3::hash(NAME.as_bytes()).as_bytes());
        assert_eq!(&data[88..92], &(bytes.len() as u32).to_le_bytes());
        assert_eq!(
            &data[92..96],
            &zlib_rs::crc32::crc32(0, bytes).to_le_bytes()
        );
        assert_eq!(&data[100..], bytes);
        let store = dir.store(true);
        assert!(store.contains(NAME, || panic!("legacy probe on pack hit")));
        assert_eq!(store.read(NAME), ReadOutcome::Hit(bytes.to_vec()));
        store.invalidate(NAME);
        assert_eq!(store.read(NAME), ReadOutcome::Miss);
        assert!(store.flush(WAIT));
        drop(store);
        assert_eq!(dir.store(true).read(NAME), ReadOutcome::Miss);
    }

    #[test]
    fn legacy_hits_migrate_and_driver_replacements_win_after_reopen() {
        let dir = TempDir::new();
        let old = dir.store(false);
        put(&old, NAME, b"legacy");
        let path = dir.0.join("01").join(&NAME[2..]);
        assert_eq!(&fs::read(&path).unwrap()[..8], TAG);
        assert!(!dir.0.join("blobs.data").exists());
        let pack = dir.store(true);
        assert!(pack.contains(NAME, || path.exists()));
        assert_eq!(pack.read(NAME), ReadOutcome::Hit(b"legacy".to_vec()));
        assert!(pack.flush(WAIT));
        drop(pack);
        let pack = dir.store(true);
        assert!(pack.contains(NAME, || false));
        put(&pack, NAME, b"recompiled");
        drop(pack);
        assert_eq!(
            dir.store(true).read(NAME),
            ReadOutcome::Hit(b"recompiled".to_vec())
        );
        assert_eq!(old.read(NAME), ReadOutcome::Hit(b"legacy".to_vec()));
    }

    #[test]
    fn malformed_loose_blobs_are_never_promoted() {
        let dir = TempDir::new();
        let path = dir.0.join(format!("{NAME}.blob"));
        write_legacy(&path, b"payload").unwrap();
        let original = fs::read(&path).unwrap();
        let store = dir.store(true);
        for at in [0, 8, 16, HEADER] {
            let mut corrupt = original.clone();
            corrupt[at] ^= 1;
            fs::write(&path, corrupt).unwrap();
            assert_eq!(store.read(NAME), ReadOutcome::Corrupt);
        }
        for n in [0, HEADER - 1, HEADER, original.len() - 1] {
            fs::write(&path, &original[..n]).unwrap();
            assert_eq!(store.read(NAME), ReadOutcome::Corrupt);
        }
        assert!(!store.contains(NAME, || false));
        fs::write(&path, original).unwrap();
        assert_eq!(store.read(NAME), ReadOutcome::Hit(b"payload".to_vec()));
        assert!(store.contains(NAME, || false));
    }

    #[test]
    fn missing_last_payload_byte_recovers_prefix_and_falls_back_to_legacy() {
        let dir = TempDir::new();
        put(&dir.store(false), SECOND, b"fallback");
        let store = dir.store(true);
        put(&store, NAME, b"intact");
        put(&store, SECOND, b"lost");
        drop(store);
        let path = dir.0.join("blobs.data");
        let file = File::options().write(true).open(&path).unwrap();
        file.set_len(file.metadata().unwrap().len() - 1).unwrap();
        drop(file);
        let recovered = dir.store(true);
        assert_eq!(recovered.read(NAME), ReadOutcome::Hit(b"intact".to_vec()));
        assert_eq!(
            recovered.read(SECOND),
            ReadOutcome::Hit(b"fallback".to_vec())
        );
        assert!(recovered.flush(WAIT));
        drop(recovered);
        assert!(dir.store(true).contains(SECOND, || false));
    }

    fn shaders(path: &Path, mmap: bool) -> Catalog {
        Catalog::open_with(path, mmap, |bytes| records(bytes, SHADERS_TAG, |_, _| true)).unwrap()
    }

    #[test]
    fn mapped_ranges_survive_concurrent_appends_and_reject_stale_saves() {
        let dir = TempDir::new();
        let path = dir.0.join(SHADERS);
        let first = b"first shader".as_slice();
        let second = b"second".as_slice();
        let empty = shaders(&path, true);
        assert_eq!(empty.len(), 0);
        let end = empty.append(&path, SHADERS_TAG, [first]).unwrap();
        let view = Arc::new(shaders(&path, true));
        assert_eq!(view.mapped(), cfg!(windows));
        let copy = shaders(&path, false);
        assert!(!copy.mapped());
        assert_eq!(view.bytes(), copy.bytes());
        let range = view.container(12..end as usize);
        assert_eq!(range.is_mapped(), cfg!(windows));
        std::thread::scope(|scope| {
            scope.spawn(|| view.append(&path, SHADERS_TAG, [second]).unwrap());
            assert_eq!(&*range, first);
        });
        assert_eq!(view.bytes(), copy.bytes());
        assert!(copy.append(&path, SHADERS_TAG, [first]).is_err());
        drop(view);
        assert_eq!(&*range, first);
        let mut found = Vec::new();
        let whole = visit_shaders(&dir.0, |hash, bytes| {
            assert_eq!(hash, blake3::hash(&bytes));
            found.push(bytes.to_vec());
        })
        .unwrap();
        assert_eq!(found, [first, second]);
        assert_eq!(whole, end + 4 + second.len() as u64);
    }

    #[test]
    fn torn_catalogs_release_the_mapping_before_repair() {
        let dir = TempDir::new();
        let path = dir.0.join(SHADERS);
        let whole = Catalog::empty()
            .append(&path, SHADERS_TAG, [b"ok".as_slice()])
            .unwrap();
        for tail in [b"\x03\0".as_slice(), b"\x03\0\0\0no", b"\xff\xff\xff\xff"] {
            let mut file = File::options().append(true).open(&path).unwrap();
            file.write_all(tail).unwrap();
            drop(file);
            let view = shaders(&path, true);
            assert_eq!(view.full_len(), whole + tail.len() as u64);
            assert_eq!(view.len() as u64, whole);
            assert!(!view.mapped());
            assert_eq!(view.append(&path, SHADERS_TAG, []).unwrap(), whole);
            assert_eq!(&view.bytes()[12..], b"ok");
        }
    }

    #[test]
    fn pipeline_replay_stops_before_rejected_or_incomplete_records() {
        let dir = TempDir::new();
        let path = dir.0.join(PIPELINES);
        Catalog::empty()
            .append(&path, PIPELINES_TAG, [b"a".as_slice(), b"b", b"c"])
            .unwrap();
        assert_eq!(visit_pipelines(&dir.0, |body| body != b"b").unwrap(), 13);
        let full = fs::read(&path).unwrap();
        for n in 0..=full.len() {
            fs::write(&path, &full[..n]).unwrap();
            let end = visit_pipelines(&dir.0, |_| true).unwrap();
            assert_eq!(
                end,
                if n < 8 {
                    0
                } else {
                    8 + 5 * ((n as u64 - 8) / 5)
                }
            );
        }
    }

    #[test]
    fn environment_switches_are_independent() {
        // Isolate OnceLock and the process environment from other tests.
        const CHILD: &str = "LARP_TEST_BLOB_DISK_SWITCHES";
        if let Ok(expected) = std::env::var(CHILD) {
            let dir = TempDir::new();
            let store = BlobStore::open(&dir.0, 1 << 20);
            put(&store, NAME, b"test");
            assert_eq!(dir.0.join("blobs.data").exists(), expected.starts_with('1'));
            let path = dir.0.join(SHADERS);
            Catalog::empty()
                .append(&path, SHADERS_TAG, [b"test".as_slice()])
                .unwrap();
            let mut mapped = None;
            visit_shaders(&dir.0, |_, bytes| mapped = Some(bytes.is_mapped())).unwrap();
            assert_eq!(mapped, Some(cfg!(windows) && expected.ends_with('1')));
            return;
        }
        for expected in ["11", "10", "01", "00"] {
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "--exact",
                "pipeline::blobs_pack::disk::tests::environment_switches_are_independent",
            ])
            .env(CHILD, expected)
            .env_remove("LARP_PACKFILE_CACHE")
            .env_remove("LARP_CATALOG_MMAP");
            if expected.starts_with('0') {
                cmd.env("LARP_PACKFILE_CACHE", "0");
            }
            if expected.ends_with('0') {
                cmd.env("LARP_CATALOG_MMAP", "0");
            }
            let output = cmd.output().unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stdout)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        }
    }
}
