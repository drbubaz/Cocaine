// Performance changes adapted from VODKA v0.7.7 (d494eb0, 2475487), GPL-3.0-or-later.
//! The decoded-result store keeps file-backed BCPack results across runs,
//! and large plain zlib ones with `LARP_DSTORAGE_STORE_ZLIB=1`.
//!
//! An entry is keyed by what decides its bytes: the file as the title
//! opened it (its path, size and modification time), the source offset and
//! size, the size between the zlib and BCPack stages (with zlib), the
//! options' decoding bits and the destination size. A request from a
//! memory source is never served, and a decode that failed is never
//! stored.
//!
//! BCPack uses data.bin and index.bin. Plain zlib uses numbered pairs
//! `zlib-<generation>.dat` and `.idx`, oldest generation loaded first. Each
//! pair has the same format. The data file contains records appended one
//! after another (magic, path length, key, path, decoded bytes), and
//! the index has one fixed record per entry (key, where its data record
//! starts, its lengths, the decoded bytes' CRC-32, the record's own CRC-32),
//! written after the data record. Both start with the store's identity: a
//! magic and the BLAKE3 of the store's format, the BCPack decoder's source
//! and tables, and its BC7 reading mode. Another identity empties both.
//! At startup each index is streamed. A record whose CRC fails or that
//! points past the data is ignored, a torn record at the end and data no
//! record names (a run killed while writing) are cut off. A hit reads the
//! record and checks its magic, key, path and CRC before it is served; one
//! that fails is dropped from the index and decoded again.
//!
//! Entries are written by one thread from a queue of at most 256 MiB of
//! decoded bytes; a result that does not fit is not stored (counted). The
//! BCPack budget is `LARP_DSTORAGE_CACHE_GB` (256 GiB by default). Plain
//! zlib has a separate `LARP_DSTORAGE_ZLIB_CAP_MB` budget (up to 8192 MiB
//! by default). Only the writer rotates segments, evicting the least recently
//! used closed pairs. Recency starts in generation order on each launch.
//! Both leave `LARP_KEEP_MIN_FREE_MB` free on the cache volume (4 GiB
//! by default, minimum 2 GiB).

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::os::windows::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

use windows_sys::Win32::Foundation::{ERROR_INVALID_FUNCTION, ERROR_NOT_SUPPORTED, GENERIC_READ, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::ReOpenFile;
use windows_sys::Win32::System::IO::DeviceIoControl;
use windows_sys::Win32::System::Ioctl::{FILE_ZERO_DATA_INFORMATION, FSCTL_SET_SPARSE, FSCTL_SET_ZERO_DATA};

use super::scratch::{RETAIN_CAP, Scratch};
use super::{BCPACK, MEMORY_SOURCE, Request, ZLIB};

/// `LARP_DSTORAGE_CACHE_CHECK=1`, diagnostics builds: a hit is decoded
/// as well and the two compared.
pub(crate) fn check() -> bool {
    static CHECK: OnceLock<bool> = OnceLock::new();
    cfg!(feature = "diagnostics")
        && *CHECK.get_or_init(|| std::env::var_os("LARP_DSTORAGE_CACHE_CHECK").is_some_and(|v| v == "1"))
}

const MAGIC: &[u8; 16] = b"larp dstorage\0\0\0";
/// The layout of the two files.
const FORMAT: u32 = 1;
/// Magic and identity.
const HEADER: u64 = 48;
const KEY: usize = 48;
/// Key, data offset, path length, decoded length, decoded CRC, own CRC.
const INDEX_RECORD: usize = KEY + 8 + 4 + 4 + 4 + 4;
const RECORD_MAGIC: u32 = u32::from_le_bytes(*b"LDSR");
/// Magic, path length, key.
const RECORD_HEAD: usize = 4 + 4 + KEY;
/// Decoded bytes waiting for the writer.
const QUEUE_BYTES: u64 = 256 << 20;
const ZLIB_STORE_MIN_BYTES: u32 = 16 * 1024;
const DEFAULT_CAP_GB: u64 = 256;
const DEFAULT_ZLIB_CAP_MB: u64 = 8192;
const SEGMENT_BYTES: u64 = 256 << 20;
const LARGE_ADMISSION_BYTES: usize = 64 << 10;
const ADAPTIVE_FILTER_PCT: u64 = 60;
const GHOST_SLOTS: usize = 65_536;
// Allow for allocation rounding on both the data and index files.
const DISK_MARGIN: u64 = 4 << 20;
/// Payloads up to this size are merged with their record header into one write.
const WRITE_MERGE_MAX: usize = 64 << 10;
/// Group adjacent records in writer scratch (@fantastic-candy, #2826).
/// A single record header and its merged payload can exceed this.
const WRITE_GROUP_BYTES: usize = 256 << 10;
/// Maximum entries and payload bytes coalesced into one index write.
const WRITE_BATCH_MAX: usize = 32;
const WRITE_BATCH_BYTES: usize = 16 << 20;
/// Records read per chunk when loading `index.bin` at startup (~64 KiB).
const INDEX_CHUNK_RECORDS: usize = (64 << 10) / INDEX_RECORD;

const FILE_SHARE_READ: u32 = 1;
const FILE_SHARE_WRITE: u32 = 2;
const FILE_SHARE_DELETE: u32 = 4;
const SEGMENT_SHARE: u32 = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
const MAX_RETRIES: usize = 32;

/// Cache-line-isolated wrapper to prevent false sharing between worker-updated
/// and writer-updated counters.
#[repr(align(64))]
struct Aligned<T>(T);

impl<T> std::ops::Deref for Aligned<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

/// Once installed in STORE, the store is being read, serving, or failed
/// to open (nothing served or stored).
const LOADING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

// Worker-updated counts since the last report, isolated on their own cache line.
static HITS: Aligned<AtomicU64> = Aligned(AtomicU64::new(0));
static HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static BAD: AtomicU64 = AtomicU64::new(0);
// Otherwise eligible BCPack and large plain zlib requests from memory.
static MEMORY: AtomicU64 = AtomicU64::new(0);
static UNREADY: AtomicU64 = AtomicU64::new(0);
static UNKNOWN_FILE: AtomicU64 = AtomicU64::new(0);
static CHECKED: AtomicU64 = AtomicU64::new(0);
static DIFFERENT: AtomicU64 = AtomicU64::new(0);

// Writer-thread-only counts and store size, isolated from worker counters.
static STORED: Aligned<AtomicU64> = Aligned(AtomicU64::new(0));
static STORED_BYTES: AtomicU64 = AtomicU64::new(0);
static DUPLICATES: AtomicU64 = AtomicU64::new(0);
static DATA_END: AtomicU64 = AtomicU64::new(0);
static GHOST_ADMITTED: AtomicU64 = AtomicU64::new(0);
static GHOST_REFUSED: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

// A growing map only stalls readers of the same shard. Adapted from
// @fantastic-candy (skuza-oss/vodka#2181) for the batched writer.
const SHARD_BITS: u32 = 4;
const INDEX_SHARDS: usize = 1 << SHARD_BITS;
type IndexMap = HashMap<Key, Loc, BuildHasherDefault<KeyHasher>>;

/// Lock-free 2-way direct-mapped fingerprint table (~512 KiB RAM) used by
/// adaptive 2-hit BCPack admission so one-hit large blocks never pollute the
/// SSD once `data.bin` fills past `ADAPTIVE_FILTER_PCT`.
struct GhostFilter {
    slots: Box<[AtomicU64]>,
}

impl GhostFilter {
    fn new(enabled: bool) -> Self {
        let count = if enabled { GHOST_SLOTS } else { 0 };
        let slots = (0..count).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice();
        Self { slots }
    }

    /// Returns `true` if `key` was already seen in the filter (2nd+ hit),
    /// otherwise records its fingerprint and returns `false`.
    fn admit(&self, key: &Key) -> bool {
        if self.slots.is_empty() {
            return true;
        }
        let h1 = fnv(&key.0);
        let mut h2_hasher = KeyHasher::default();
        key.hash(&mut h2_hasher);
        let h2 = h2_hasher.finish();
        let tag = h2 | 1;
        let mask = self.slots.len() - 1;
        let i0 = (h1 as usize) & mask;
        let i1 = i0 ^ 1;
        for slot in [&self.slots[i0], &self.slots[i1]] {
            match slot.compare_exchange(0, tag, Relaxed, Relaxed) {
                Ok(_) => return false,
                Err(existing) if existing == tag => return true,
                Err(_) => {}
            }
        }
        let pick = if (h2 & 2) == 0 { i0 } else { i1 };
        self.slots[pick].swap(tag, Relaxed) == tag
    }
}

fn two_hit_admission(value: Option<&str>, ram_gib: Option<u64>, cap: u64) -> bool {
    cap != 0 && match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => cap <= 32 << 30 || ram_gib.is_some_and(|ram| ram <= 24),
    }
}

fn at_percent(bytes: u64, cap: u64, percent: u64) -> bool {
    u128::from(bytes) * 100 >= u128::from(cap) * u128::from(percent)
}

struct Store {
    data: PathBuf,
    bcpack_cap: u64,
    zlib_cap: u64,
    auto_cap: bool,
    clock: AtomicU64,
    free_floor: u64,
    // Only the writer updates these. Producers can skip a queue copy when
    // a record cannot fit. The writer checks again for every queued record.
    bcpack_bytes: AtomicU64,
    zlib_bytes: AtomicU64,
    effective_zlib_cap: AtomicU64,
    state: AtomicU8,
    /// By the exact 48-byte request key: where the entry's data record is.
    index: [RwLock<IndexMap>; INDEX_SHARDS],
    entries: AtomicU64,
    #[cfg(test)]
    checksummed_bytes: AtomicU64,
    ghost: GhostFilter,
    queue: Mutex<VecDeque<Entry>>,
    wake: Condvar,
    writing: AtomicBool,
    low_space_logged: AtomicBool,
    segment_error_logged: AtomicBool,
    pending: AtomicU64,
    dropped: AtomicU64,
    over_cap: AtomicU64,
}

impl Store {
    fn new(dir: &Path, cap: u64) -> Self {
        Self {
            data: dir.join("data.bin"),
            bcpack_cap: cap,
            zlib_cap: DEFAULT_ZLIB_CAP_MB << 20,
            auto_cap: false,
            clock: AtomicU64::new(0),
            free_floor: retention_floor(None),
            bcpack_bytes: AtomicU64::new(HEADER),
            zlib_bytes: AtomicU64::new(0),
            effective_zlib_cap: AtomicU64::new(DEFAULT_ZLIB_CAP_MB << 20),
            state: AtomicU8::new(LOADING),
            index: std::array::from_fn(|_| RwLock::new(IndexMap::default())),
            entries: AtomicU64::new(0),
            #[cfg(test)]
            checksummed_bytes: AtomicU64::new(0),
            ghost: GhostFilter::new(two_hit_admission(None, None, cap)),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
            writing: AtomicBool::new(true),
            low_space_logged: AtomicBool::new(false),
            segment_error_logged: AtomicBool::new(false),
            pending: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            over_cap: AtomicU64::new(0),
        }
    }

    fn allows_keep(&self, key: &Key, len: usize, bcpack_bytes: u64) -> bool {
        if key.plain_zlib() {
            return true;
        }
        if self.bcpack_cap == 0 {
            return false;
        }
        if self.ghost.slots.is_empty()
            || len <= LARGE_ADMISSION_BYTES
            || !at_percent(bcpack_bytes, self.bcpack_cap, ADAPTIVE_FILTER_PCT)
        {
            return true;
        }
        let admitted = self.ghost.admit(key);
        let count = if admitted { &GHOST_ADMITTED } else { &GHOST_REFUSED };
        count.fetch_add(1, Relaxed);
        admitted
    }

    fn shard(&self, key: &Key) -> &RwLock<IndexMap> {
        &self.index[key.shard()]
    }

    fn lookup(&self, key: &Key) -> Option<Loc> {
        self.shard(key)
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .cloned()
    }

    fn evict(&self, key: &Key, bad: &Loc) {
        let mut index = self.shard(key).write().unwrap_or_else(|e| e.into_inner());
        // A delayed failure must not remove a newer replacement.
        if index.get(key) == Some(bad) {
            index.remove(key);
            self.entries.fetch_sub(1, Relaxed);
        }
    }

    fn payload_crc(&self, bytes: &[u8]) -> u32 {
        #[cfg(test)]
        self.checksummed_bytes
            .fetch_add(bytes.len() as u64, Relaxed);
        zlib_rs::crc32::crc32(0, bytes)
    }

    fn stop_writing(&self) {
        // Serialize closure with put's last admission check. Free potentially
        // large payloads only after releasing the queue lock.
        let discarded = {
            let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            self.writing.store(false, Release);
            std::mem::take(&mut *queue)
        };
        drop(discarded);
    }

    fn fail_startup(&self) {
        self.stop_writing();
        self.state.store(FAILED, Release);
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Loc {
    segment: Option<Arc<SegmentReader>>,
    offset: u64,
    path_len: u32,
    len: u32,
    crc: u32,
}

impl Loc {
    fn record_len(&self) -> u64 {
        (RECORD_HEAD + self.path_len as usize + self.len as usize) as u64
    }
}

struct Entry {
    key: Key,
    path: Arc<str>,
    bytes: Kept,
}

static STORE: OnceLock<Store> = OnceLock::new();

fn current_store() -> Option<&'static Store> {
    #[cfg(test)]
    if let Some(store) = tests::LOCAL_STORE.get() {
        return Some(store);
    }
    STORE.get()
}

/// Discard only optional copies still waiting for disk. The writer's
/// current batch and destinations in progress retain their reservations.
pub(super) fn release_queued() {
    let Some(store) = current_store() else { return };
    let discarded = std::mem::take(&mut *store.queue.lock().unwrap_or_else(|e| e.into_inner()));
    store.dropped.fetch_add(discarded.len() as u64, Relaxed);
    drop(discarded);
}

/// Plain zlib results are not kept unless asked for (VODKA v0.9.0, fd610c0,
/// GPL-3.0-or-later). The title streams more than the budget holds, so the
/// store turned over all the time while playing (about 7 GB an hour on one
/// PC), and inflating a chunk again takes less time than that writing cost.
fn store_zlib_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let asked = std::env::var("LARP_DSTORAGE_STORE_ZLIB").ok();
        // The unit tests below are about the store with both kinds in it.
        if cfg!(test) { asked.as_deref() != Some("0") } else { zlib_store_asked(asked.as_deref()) }
    })
}

fn zlib_store_asked(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let v = v.trim();
        v == "1" || ["on", "true", "yes"].iter().any(|on| v.eq_ignore_ascii_case(on))
    })
}

fn parse_cap_bytes(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_CAP_GB)
        .saturating_mul(1 << 30)
}

fn parse_zlib_cap_bytes(raw: Option<&str>) -> Option<u64> {
    raw?.trim()
        .parse::<u64>()
        .ok()
        .map(|mb| mb.saturating_mul(1 << 20))
}

// Match the pipeline retention floor, including invalid and unsafe overrides.
fn retention_floor(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .and_then(|mb| mb.checked_mul(1 << 20))
        .filter(|&bytes| bytes >= 2 << 30)
        .unwrap_or(4 << 30)
}

fn disk_budget(free: u64, floor: u64) -> u64 {
    // storage::disk_free returns u64::MAX when GetDiskFreeSpaceExW fails.
    if free == u64::MAX {
        return 0;
    }
    free.saturating_sub(floor).saturating_sub(DISK_MARGIN)
}

/// Keeps decoded results in `dir` (a folder of the cache) across runs. The
/// store is read on a thread of its own; until it is, nothing is served.
pub(crate) fn open(dir: PathBuf) {
    let cap = parse_cap_bytes(std::env::var("LARP_DSTORAGE_CACHE_GB").ok().as_deref());
    let mut store = Store::new(&dir, cap);
    let raw = std::env::var("LARP_DSTORAGE_ZLIB_CAP_MB").ok();
    let zlib_cap = parse_zlib_cap_bytes(raw.as_deref());
    store.auto_cap = zlib_cap.is_none();
    store.zlib_cap = zlib_cap.unwrap_or(DEFAULT_ZLIB_CAP_MB << 20);
    // Producers can queue during loading. The writer rechecks the final cap.
    store.effective_zlib_cap.store(store.zlib_cap, Relaxed);
    store.free_floor = retention_floor(std::env::var("LARP_KEEP_MIN_FREE_MB").ok().as_deref());
    store.ghost = GhostFilter::new(two_hit_admission(
        std::env::var("LARP_DSTORAGE_TWO_HIT").ok().as_deref(),
        super::total_ram_gib(),
        cap,
    ));
    if STORE.set(store).is_err() {
        return;
    }
    let Some(store) = STORE.get() else { return };
    let started = std::thread::Builder::new()
        .name("dstorage store".into())
        .spawn(move || {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
            };
            // SAFETY: the pseudo-handle refers to this store thread only.
            if unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) } == 0 {
                tracing::debug!("dstorage store: host declined background priority");
            }
            let _policy = if larp_core::thread_policy::soft_background_enabled() {
                Some(larp_core::thread_policy::apply_background_thread("dstorage store"))
            } else {
                crate::modules::placement::bind_background_ecores(true);
                None
            };
            match load(store, &dir) {
                Ok(files) => {
                    store.state.store(READY, Release);
                    write(store, files);
                }
                Err(error) => {
                    store.fail_startup();
                    tracing::warn!(dir = %dir.display(), %error, "dstorage store: cannot be opened; nothing is stored or served");
                }
            }
        });
    if let Err(error) = started {
        store.fail_startup();
        tracing::warn!(%error, "dstorage store: could not start writer, decoding directly");
    }
}

/// The store's identity: its format and the decoder (its source and
/// tables), which fix an entry's bytes. A change to what a key means or
/// to the stages before the decoder (`super::unpacked_source`) raises
/// [`FORMAT`].
fn identity() -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&FORMAT.to_le_bytes());
    for part in larp_formats::bcpack::IDENTITY {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    // the A/B switch changes what the decoder writes for BC7
    hash.update(&[u8::from(larp_formats::bcpack::old_bc7_reading())]);
    *hash.finalize().as_bytes()
}

// The writer owns all rotation state. A lookup clones the segment under
// its existing shard lock, before eviction can make the key unreachable.
struct SegmentReader {
    data: std::fs::File,
    slots: OnceLock<Box<[OnceLock<Option<std::fs::File>>]>>,
    last_used: AtomicU64,
}

impl PartialEq for SegmentReader {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for SegmentReader {}

impl SegmentReader {
    // Separate synchronous file objects keep workers from serializing on
    // one Windows handle. All slots die with the last pinned location.
    fn reader(&self) -> &std::fs::File {
        let (slot, count) = super::READER_SLOT.get();
        let slots = self.slots.get_or_init(|| (0..count).map(|_| OnceLock::new()).collect());
        slots.get(slot)
            .and_then(|slot| slot.get_or_init(|| self.reopen()).as_ref())
            .unwrap_or(&self.data)
    }

    fn reopen(&self) -> Option<std::fs::File> {
        // SAFETY: self holds the primary handle open throughout the call.
        let handle = unsafe { ReOpenFile(self.data.as_raw_handle(), GENERIC_READ, SEGMENT_SHARE, 0) };
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            // A pinned reader may first run after the pair was unlinked.
            return None;
        }
        // SAFETY: ReOpenFile returned a new, independently owned handle.
        Some(unsafe { std::fs::File::from_raw_handle(handle) })
    }

    fn touch(&self, store: &Store) {
        let epoch = store.clock.fetch_add(1, Relaxed);
        self.last_used.fetch_max(epoch, Relaxed);
    }
}

struct Segment {
    id: u64,
    reader: Arc<SegmentReader>,
    keys: SegmentKeys,
    pair: Pair,
}

struct Files {
    base: Pair,
    header: [u8; HEADER as usize],
    // Only the newest pair can be appended to.
    segments: Vec<Segment>,
    // Retired pairs stay charged until both names have been removed.
    retries: VecDeque<(u64, u64)>,
    next_id: u64,
    used: u64,
    cap: u64,
}

struct Pair {
    data: std::fs::File,
    index: std::fs::File,
    data_end: u64,
    index_end: u64,
    holes: u64,
}

impl Pair {
    fn charged(&self) -> u64 {
        self.data_end - self.holes
    }
}

pub(super) fn read_all_at(file: &std::fs::File, mut out: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !out.is_empty() {
        match super::shield::file_read(|| file.seek_read(out, at))? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                out = &mut out[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

fn write_all_at(file: &std::fs::File, mut bytes: &[u8], mut at: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        match file.seek_write(bytes, at)? {
            0 => return Err(std::io::ErrorKind::WriteZero.into()),
            n => {
                bytes = &bytes[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

fn open_pair(data_path: &Path, index_path: &Path, header: &[u8]) -> std::io::Result<Pair> {
    let open = |path: &Path| {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            // A second process does not write the same store.
            .share_mode(FILE_SHARE_READ)
            .open(path)
    };
    // The first handle excludes other writers throughout initialization
    // and use. Acquire both before truncating either. Their paired headers
    // are the identity marker, so no separate lock file can go stale.
    let data = open(data_path)?;
    let index = open(index_path)?;
    let data_len = data.metadata()?.len();
    let index_len = index.metadata()?.len();
    let ours = |file: &std::fs::File, len: u64| -> std::io::Result<bool> {
        if len < HEADER {
            return Ok(false); // new file or interrupted header write
        }
        let mut found = [0u8; HEADER as usize];
        // A transient read failure is not evidence of another decoder.
        read_all_at(file, &mut found, 0)?;
        Ok(found == header)
    };
    let data_matches = ours(&data, data_len)?;
    let index_matches = ours(&index, index_len)?;
    if !data_matches || !index_matches {
        index.set_len(0)?;
        data.set_len(0)?;
        write_all_at(&data, header, 0)?;
        write_all_at(&index, header, 0)?;
    }
    Ok(Pair {
        data,
        index,
        data_end: HEADER,
        index_end: HEADER,
        holes: 0,
    })
}

type SegmentKeys = [Vec<Key>; INDEX_SHARDS];

// No input marks the file sparse. A range zeroes just those bytes,
// allowing the filesystem to deallocate enclosed allocation units.
fn sparse_control(data: &std::fs::File, range: Option<&FILE_ZERO_DATA_INFORMATION>) -> std::io::Result<()> {
    let (code, input, size) = match range {
        None => (FSCTL_SET_SPARSE, std::ptr::null(), 0),
        Some(r) => (FSCTL_SET_ZERO_DATA, std::ptr::from_ref(r).cast(), std::mem::size_of_val(r) as u32),
    };
    let mut returned = 0;
    // SAFETY: the handle, optional input and byte count live through this
    // synchronous call. Neither control returns an output buffer.
    let ok = unsafe {
        DeviceIoControl(
            data.as_raw_handle(), code, input, size, std::ptr::null_mut(), 0,
            &mut returned, std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

fn restore(
    pair: &mut Pair,
    maps: &mut [IndexMap; INDEX_SHARDS],
    mut segment: Option<(&Arc<SegmentReader>, &mut SegmentKeys)>,
) -> std::io::Result<()> {
    let (data, index) = (&pair.data, &pair.index);
    let data_len = data.metadata()?.len();
    let index_len = index.metadata()?.len();
    let whole = usize::try_from((index_len - HEADER) / INDEX_RECORD as u64)
        .map_err(|_| std::io::ErrorKind::InvalidData)?;
    // A damaged or sparse index can advertise an enormous record count.
    // Bound speculative allocation and grow only for validated records.
    if segment.is_none() {
        for map in &mut *maps {
            map.try_reserve((whole / INDEX_SHARDS).min(64 * 1024))
                .map_err(|_| std::io::ErrorKind::OutOfMemory)?;
        }
    }
    let (mut data_end, mut bad) = (HEADER, 0u64);
    let mut index_end = HEADER;
    let mut chunk = vec![0u8; INDEX_CHUNK_RECORDS.min(whole.max(1)) * INDEX_RECORD];
    let mut holes: Vec<FILE_ZERO_DATA_INFORMATION> = Vec::new();
    let mut sparse_failed = false;
    let mut remaining = whole;
    let mut at = HEADER;
    'chunks: while remaining > 0 {
        let take = remaining.min(INDEX_CHUNK_RECORDS);
        let bytes = take * INDEX_RECORD;
        read_all_at(index, &mut chunk[..bytes], at)?;
        for (i, record) in chunk[..bytes].chunks_exact(INDEX_RECORD).enumerate() {
            let word = |off: usize| {
                u32::from_le_bytes(record[off..off + 4].try_into().unwrap_or_default())
            };
            let own = word(INDEX_RECORD - 4);
            let loc = Loc {
                segment: segment.as_ref().map(|(reader, _)| Arc::clone(reader)),
                offset: u64::from_le_bytes(record[KEY..KEY + 8].try_into().unwrap_or_default()),
                path_len: word(KEY + 8),
                len: word(KEY + 12),
                crc: word(KEY + 16),
            };
            if zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]) != own
                || loc.len > word(40) // destination size in the key, zlib can be shorter
                || loc.offset < data_end
                || loc.offset.saturating_add(loc.record_len()) > data_len
            {
                bad += 1;
                continue;
            }
            let key = Key(record[..KEY].try_into().unwrap_or([0; KEY]));
            if let Some((_, keys)) = segment.as_mut() {
                if !key.plain_zlib() {
                    bad += 1;
                    continue;
                }
                keys[key.shard()].push(key);
            }
            let end = loc.offset + loc.record_len();
            let legacy = segment.is_none() && key.plain_zlib();
            if legacy && !sparse_failed {
                // Only an unsupported filesystem warrants losing the suffix.
                // Transient failures leave all offsets intact for a later run.
                if holes.is_empty() && let Err(error) = sparse_control(data, None) {
                    if matches!(error.raw_os_error().map(|e| e as u32), Some(ERROR_INVALID_FUNCTION | ERROR_NOT_SUPPORTED)) {
                        tracing::warn!(%error, "dstorage store: sparse files unsupported, trimming legacy suffix");
                        break 'chunks;
                    }
                    tracing::warn!(%error, "dstorage store: cannot mark legacy data sparse");
                    sparse_failed = true;
                } else if let Some(last) = holes.last_mut()
                    && last.BeyondFinalZero == loc.offset as i64
                {
                    last.BeyondFinalZero = end as i64;
                } else {
                    holes.push(FILE_ZERO_DATA_INFORMATION {
                        FileOffset: loc.offset as i64,
                        BeyondFinalZero: end as i64,
                    });
                }
            }
            index_end = at + ((i + 1) * INDEX_RECORD) as u64;
            data_end = end;
            if legacy {
                continue;
            }
            // A later record of a key (one stored again after a bad read) wins.
            let map = &mut maps[key.shard()];
            map.try_reserve(1).map_err(|_| std::io::ErrorKind::OutOfMemory)?;
            map.insert(key, loc);
        }
        remaining -= take;
        at += bytes as u64;
    }
    if index_len > index_end {
        index.set_len(index_end)?;
    }
    if data_len > data_end {
        data.set_len(data_end)?;
    }
    if bad > 0 || index_len != index_end || data_len != data_end {
        tracing::info!(
            bad_records = bad,
            trimmed_index_bytes = index_len - index_end,
            unindexed_data_bytes = data_len - data_end,
            "dstorage store: recovered pair"
        );
    }
    // The index remains intact. Repeating a completed or interrupted
    // migration zeroes exactly the same ranges and never moves BCPack.
    for range in holes {
        if let Err(error) = sparse_control(data, Some(&range)) {
            tracing::warn!(%error, "dstorage store: cannot reclaim legacy data");
            break;
        }
        pair.holes += (range.BeyondFinalZero - range.FileOffset) as u64;
    }
    pair.data_end = data_end;
    pair.index_end = index_end;
    Ok(())
}

fn segment_paths(dir: &Path, id: u64) -> (PathBuf, PathBuf) {
    let stem = dir.join(format!("zlib-{id:016x}"));
    (stem.with_extension("dat"), stem.with_extension("idx"))
}

fn open_segment(dir: &Path, id: u64, header: &[u8]) -> std::io::Result<Segment> {
    let (data, index) = segment_paths(dir, id);
    let pair = open_pair(&data, &index, header)?;
    let reader = Arc::new(SegmentReader {
        data: OpenOptions::new()
            .read(true)
            .share_mode(SEGMENT_SHARE)
            .open(data)?,
        slots: OnceLock::new(),
        last_used: AtomicU64::new(0),
    });
    Ok(Segment {
        id,
        pair,
        reader,
        keys: Default::default(),
    })
}

fn default_zlib_cap(used: u64, free: u64, floor: u64) -> u64 {
    // Unknown space permits no growth but does not justify evicting records.
    if free == u64::MAX {
        return (DEFAULT_ZLIB_CAP_MB << 20).min(used);
    }
    let available = disk_budget(free, floor);
    // A write transfers bytes from available to used without raising the
    // next launch's cap. Reserve half the combined space for other users.
    (DEFAULT_ZLIB_CAP_MB << 20).min(used.saturating_add(available) / 2)
}

fn load(store: &Store, dir: &Path) -> std::io::Result<Files> {
    // The caller checks the cache path and normally creates it. It can
    // disappear before this worker runs. Concurrent create_dir_all is safe.
    std::fs::create_dir_all(dir)?;
    let mut header = [0u8; HEADER as usize];
    header[..16].copy_from_slice(MAGIC);
    header[16..].copy_from_slice(&identity());
    // Hold the base writer handles throughout discovery and rotation. Their
    // sharing mode excludes a second writer, including older versions.
    let mut base = open_pair(&store.data, &dir.join("index.bin"), &header)?;
    let mut maps = std::array::from_fn(|_| IndexMap::default());
    restore(&mut base, &mut maps, None)?;
    let mut files = Files {
        base,
        header,
        segments: Vec::new(),
        retries: VecDeque::new(),
        next_id: 0,
        used: 0,
        cap: store.zlib_cap,
    };
    let mut ids = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                tracing::warn!(%error, "dstorage store: skipping unreadable directory entry");
                continue;
            }
        };
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if let Some(stem) = name.strip_prefix("zlib-")
            && let Some(hex) = stem
                .strip_suffix(".dat")
                .or_else(|| stem.strip_suffix(".idx"))
            && hex.len() == 16
            && let Ok(id) = u64::from_str_radix(hex, 16)
        {
            // Even an orphan may still have a delete-pending reader.
            files.next_id = files.next_id.max(id.saturating_add(1));
            match entry.file_type() {
                // Left alone when not in use: no reading, no deleting.
                Ok(kind) if kind.is_file() && store_zlib_enabled() => ids.push(id),
                Ok(_) => {}
                Err(error) => tracing::warn!(id, %error, "dstorage store: cannot inspect segment"),
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    for id in ids {
        match restore_segment(dir, id, &header, &mut maps) {
            Ok(Some(segment)) => {
                segment.reader.touch(store);
                files.used += segment.pair.data_end - HEADER;
                files.segments.push(segment);
            }
            Ok(None) => {}
            Err(error) => tracing::warn!(id, %error, "dstorage store: skipping unavailable segment"),
        }
    }
    if store.auto_cap {
        let free = super::super::storage::disk_free(dir);
        files.cap = default_zlib_cap(files.used, free, store.free_floor);
    }
    let entries: usize = maps.iter().map(IndexMap::len).sum();
    store.entries.store(entries as u64, Relaxed);
    for (shard, map) in store.index.iter().zip(maps) {
        *shard.write().unwrap_or_else(|e| e.into_inner()) = map;
    }
    while files.used > files.cap && !files.segments.is_empty() && files.retries.len() < MAX_RETRIES {
        files.retire(store, dir, files.segments.len());
    }
    files.publish(store);
    tracing::info!(
        dir = %dir.display(),
        entries = store.entries.load(Relaxed),
        mb = (files.base.charged() + files.used) >> 20,
        bcpack_cap_gb = store.bcpack_cap >> 30,
        zlib_mb = files.used >> 20,
        zlib_cap_mb = files.cap >> 20,
        zlib = store_zlib_enabled(),
        "dstorage store: read"
    );
    Ok(files)
}

fn restore_segment(
    dir: &Path,
    id: u64,
    header: &[u8],
    maps: &mut [IndexMap; INDEX_SHARDS],
) -> std::io::Result<Option<Segment>> {
    let (data, index) = segment_paths(dir, id);
    if !data.try_exists()? || !index.try_exists()? {
        // Never pair an orphan with newly written bytes.
        remove_pair(&data, &index)?;
        return Ok(None);
    }
    let mut segment = open_segment(dir, id, header)?;
    // Commit only after the last read and tail repair succeed. Otherwise a
    // failed segment could shadow older, valid locations and pin its file.
    let mut staged: [IndexMap; INDEX_SHARDS] = Default::default();
    restore(
        &mut segment.pair,
        &mut staged,
        Some((&segment.reader, &mut segment.keys)),
    )?;
    if segment.pair.data_end == HEADER {
        drop(segment);
        remove_pair(&data, &index)?;
        return Ok(None);
    }
    for (map, additions) in maps.iter_mut().zip(staged) {
        map.extend(additions);
    }
    Ok(Some(segment))
}

fn remove_pair(data: &Path, index: &Path) -> std::io::Result<()> {
    for path in [index, data] {
        if let Err(error) = std::fs::remove_file(path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            return Err(error);
        }
    }
    Ok(())
}

impl Files {
    fn publish(&self, store: &Store) {
        store.bcpack_bytes.store(self.base.charged(), Relaxed);
        store.effective_zlib_cap.store(self.cap, Relaxed);
        store.zlib_bytes.store(self.used, Relaxed);
        DATA_END.store(self.base.charged() + self.used, Relaxed);
    }

    fn needs_headroom_check(&self, store: &Store) -> bool {
        store.auto_cap && self.cap < (RECORD_HEAD as u64 + u64::from(ZLIB_STORE_MIN_BYTES))
            && self.next_id != u64::MAX
    }

    // Retry one pair per batch, rotating persistent locks to the back.
    fn retry_unlink(&mut self, store: &Store, dir: &Path) {
        let Some((id, bytes)) = self.retries.pop_front() else { return };
        let (data, index) = segment_paths(dir, id);
        if remove_pair(&data, &index).is_ok() {
            self.used -= bytes;
            self.publish(store);
        } else {
            self.retries.push_back((id, bytes));
        }
    }

    fn retire(&mut self, store: &Store, dir: &Path, closed: usize) -> bool {
        // Do not invalidate another pair unless we can track a failed unlink.
        if self.retries.len() == MAX_RETRIES || closed == 0 {
            return false;
        }
        let victim = self.segments[..closed]
            .iter()
            .enumerate()
            .min_by_key(|(_, segment)| segment.reader.last_used.load(Relaxed))
            .map(|(i, _)| i)
            .expect("at least one closed segment");
        let segment = self.segments.remove(victim);
        // Never scan the whole store or hold a shard across file operations.
        // A replacement in a different generation must survive.
        for (shard, keys) in store.index.iter().zip(&segment.keys) {
            for chunk in keys.chunks(128) {
                let mut index = shard.write().unwrap_or_else(|e| e.into_inner());
                let before = index.len();
                for key in chunk {
                    if index
                        .get(key)
                        .and_then(|loc| loc.segment.as_ref())
                        .is_some_and(|reader| Arc::ptr_eq(reader, &segment.reader))
                    {
                        index.remove(key);
                    }
                }
                store
                    .entries
                    .fetch_sub((before - index.len()) as u64, Relaxed);
            }
        }
        let _zone = larp_tracy::zone!("dstorage: a segment of the store goes");
        let id = segment.id;
        let bytes = segment.pair.data_end - HEADER;
        let (data, index) = segment_paths(dir, id);
        // Close both writer handles first. Windows defers physical deletion
        // until the last share-delete reader releases its Arc. Never reuse
        // the filename during this run or credit space before sampling free.
        drop(segment);
        if let Err(error) = remove_pair(&data, &index) {
            tracing::warn!(id, %error, "dstorage store: deferring segment deletion");
            self.retries.push_back((id, bytes));
            return false;
        }
        self.used -= bytes;
        self.publish(store);
        true
    }
}

#[cfg(test)]
enum WriteOutcome {
    Stored,
    Duplicate,
}

/// Use the production writer for single-record round-trip fixtures too.
#[cfg(test)]
fn append_entry(
    store: &Store,
    files: &mut Files,
    entry: &Entry,
    write_buf: &mut Vec<u8>,
) -> std::io::Result<WriteOutcome> {
    let duplicate = store.lookup(&entry.key).is_some();
    append_batch(
        store,
        files,
        std::slice::from_ref(entry),
        write_buf,
        &mut Vec::new(),
    )?;
    assert!(store.lookup(&entry.key).is_some());
    Ok(if duplicate {
        WriteOutcome::Duplicate
    } else {
        WriteOutcome::Stored
    })
}

/// Appends a batch of entries to `files` and publishes them into `store.index`
/// with one index write and one write lock per affected shard per group.
/// Data records always land before their index records for crash recovery.
fn append_batch(
    store: &Store,
    files: &mut Files,
    batch: &[Entry],
    write_buf: &mut Vec<u8>,
    index_buf: &mut Vec<u8>,
) -> std::io::Result<()> {
    append_batch_with(
        store, files, batch, write_buf, index_buf,
        super::super::storage::disk_free, write_all_at,
    )
}

/// Visit selected batch positions in queue order.
fn positions(mut mask: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(i)
    })
}

fn append_batch_with(
    store: &Store,
    files: &mut Files,
    batch: &[Entry],
    write_buf: &mut Vec<u8>,
    index_buf: &mut Vec<u8>,
    mut disk_free: impl FnMut(&Path) -> u64,
    write_at: impl Fn(&std::fs::File, &[u8], u64) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let dir = store.data.parent().unwrap_or(Path::new("."));
    files.retry_unlink(store, dir);
    let mut over_cap = 0u64;
    let mut oversized = 0u64;
    // One bit per queue position. Probe each shard under a single read
    // lock, then visit the surviving entries in their original FIFO order.
    const _: () = assert!(WRITE_BATCH_MAX <= u32::BITS as usize);
    assert!(batch.len() <= WRITE_BATCH_MAX);
    let mut groups = [0u32; INDEX_SHARDS];
    for (i, entry) in batch.iter().enumerate() {
        // Equal keys share a shard. Keep the first payload, even when it
        // is later refused by a size or space limit. Compare outside locks.
        let group = &mut groups[entry.key.shard()];
        if !positions(*group).any(|j| batch[j].key == entry.key) {
            *group |= 1 << i;
        }
    }
    let mut pending_mask = 0u32;
    for (shard, group) in store.index.iter().zip(groups) {
        if group == 0 {
            continue;
        }
        let index = shard.read().unwrap_or_else(|e| e.into_inner());
        for i in positions(group) {
            if !index.contains_key(&batch[i].key) {
                pending_mask |= 1 << i;
            }
        }
    }
    let count = pending_mask.count_ones() as usize;
    if count < batch.len() {
        DUPLICATES.fetch_add((batch.len() - count) as u64, Relaxed);
    }
    let mut pending_entries = Vec::with_capacity(count);
    for i in positions(pending_mask) {
        let entry = &batch[i];
        if u32::try_from(entry.path.len()).is_err() || u32::try_from(entry.bytes.data.len()).is_err() {
            oversized += 1;
        } else {
            pending_entries.push(entry);
        }
    }
    if oversized > 0 {
        store.dropped.fetch_add(oversized, Relaxed);
    }
    if pending_entries.is_empty() && !files.needs_headroom_check(store) {
        return Ok(());
    }

    // Group by destination so mixed batches still coalesce writes. Charge
    // each pending group before writing, including new headers. The disk
    // sample is conservative even when retirement is deferred by a reader.
    pending_entries.sort_by_key(|entry| !entry.key.plain_zlib());
    let free = disk_free(dir);
    let mut available = disk_budget(free, store.free_floor);
    // A failed free-space query is not evidence of disk pressure.
    let mut pressure_attempted = free == u64::MAX;
    if files.needs_headroom_check(store) {
        files.cap = default_zlib_cap(files.used, free, store.free_floor);
        files.publish(store);
    }
    let target = SEGMENT_BYTES.min(files.cap / 4);
    let mut pending = pending_entries.as_slice();
    'groups: while let Some(entry) = pending.first() {
        let zlib = entry.key.plain_zlib();
        let size = |e: &Entry| (RECORD_HEAD + e.path.len() + e.bytes.data.len()) as u64;
        let len = size(entry);
        let limit = if zlib {
            files.cap
        } else {
            store.bcpack_cap.saturating_sub(files.base.charged())
        };
        if len > limit {
            over_cap += 1;
            pending = &pending[1..];
            continue;
        }
        // Seal the active pair when the next record will not fit. A single
        // record larger than the target can occupy a segment of its own.
        let rotate = zlib
            && files
                .segments
                .last()
                .is_none_or(|s| s.pair.data_end - HEADER + len > target);
        let headers = if rotate { 2 * HEADER } else { 0 };
        let growth = headers + len + INDEX_RECORD as u64;
        if zlib && growth > available && !pressure_attempted {
            // Recheck actual headroom once per batch. A pinned reader or
            // another application may still be holding the reclaimed space.
            let closed = files.segments.len() - usize::from(!rotate);
            if closed > 0 {
                pressure_attempted = true;
                files.retire(store, dir, closed);
                available = disk_budget(disk_free(dir), store.free_floor);
            }
        }
        if growth > available {
            if !store.low_space_logged.swap(true, Relaxed) {
                tracing::warn!(
                    floor_mb = store.free_floor >> 20,
                    "dstorage store: insufficient or unknown free space, skipping writes"
                );
            }
            pending = &pending[1..];
            continue;
        }
        // Keep filling an open segment across evictions. Sealing a short
        // one every time we touch the cap would fragment the store.
        while zlib && len > files.cap.saturating_sub(files.used) {
            let closed = files.segments.len() - usize::from(!rotate);
            if pressure_attempted || !files.retire(store, dir, closed) {
                over_cap += 1;
                pending = &pending[1..];
                continue 'groups;
            }
        }
        if rotate {
            let id = files.next_id;
            let Some(next) = id.checked_add(1) else {
                tracing::warn!("dstorage store: segment id exhausted");
                files.cap = 0;
                files.publish(store);
                pending = &pending[1..];
                continue;
            };
            files.next_id = next;
            match open_segment(dir, id, &files.header) {
                Ok(segment) => files.segments.push(segment),
                Err(error) => {
                    if !store.segment_error_logged.swap(true, Relaxed) {
                        tracing::warn!(id, %error, "dstorage store: cannot create segment");
                    }
                    pending = &pending[1..];
                    continue;
                }
            }
            available -= headers;
        }
        let room = if zlib {
            let active = files.segments.last().unwrap();
            (files.cap - files.used).min(
                target
                    .saturating_sub(active.pair.data_end - HEADER)
                    .max(len),
            )
        } else {
            limit
        };
        let mut group_len = 1;
        let mut bytes = len;
        available -= len + INDEX_RECORD as u64;
        for next in &pending[1..] {
            let n = size(next);
            if next.key.plain_zlib() != zlib
                || n > room - bytes
                || n + INDEX_RECORD as u64 > available
            {
                break;
            }
            bytes += n;
            group_len += 1;
            available -= n + INDEX_RECORD as u64;
        }
        let (group, rest) = pending.split_at(group_len);
        pending = rest;
        let (pair, segment) = if zlib {
            let active = files.segments.last_mut().unwrap();
            (&mut active.pair, Some((&active.reader, &mut active.keys)))
        } else {
            (&mut files.base, None)
        };
        append_group(store, pair, segment, group, write_buf, index_buf, &write_at)?;
        if zlib {
            files.used += bytes;
        }
        files.publish(store);
    }
    if over_cap > 0 {
        store.over_cap.fetch_add(over_cap, Relaxed);
    }
    Ok(())
}

fn append_group(
    store: &Store,
    pair: &mut Pair,
    segment: Option<(&Arc<SegmentReader>, &mut SegmentKeys)>,
    pending: &[&Entry],
    write_buf: &mut Vec<u8>,
    index_buf: &mut Vec<u8>,
    write_at: impl Fn(&std::fs::File, &[u8], u64) -> std::io::Result<()>,
) -> std::io::Result<()> {
    // The buffered bytes are the contiguous suffix ending at end.
    let flush_data = |buf: &mut Vec<u8>, end: u64| -> std::io::Result<()> {
        if !buf.is_empty() {
            write_at(&pair.data, buf, end - buf.len() as u64)?;
            buf.clear();
        }
        Ok(())
    };
    write_buf.clear();
    index_buf.clear();
    index_buf.reserve(pending.len() * INDEX_RECORD);
    let mut committed = Vec::with_capacity(pending.len());
    let mut next_data_end = pair.data_end;
    let mut stored_bytes = 0u64;
    for entry in pending {
        let bytes = &entry.bytes.data;
        let path_len = entry.path.len() as u32;
        let len = bytes.len() as u32;
        let head_len = RECORD_HEAD + entry.path.len();
        let loc = Loc {
            segment: segment.as_ref().map(|(reader, _)| Arc::clone(reader)),
            offset: next_data_end,
            path_len,
            len,
            crc: store.payload_crc(bytes),
        };
        let merge = bytes.len() <= WRITE_MERGE_MAX;
        let buffered = if merge {
            head_len + bytes.len()
        } else {
            head_len
        };
        if write_buf.len() + buffered > WRITE_GROUP_BYTES {
            flush_data(write_buf, loc.offset)?;
        }
        write_buf.reserve(buffered);
        write_buf.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
        write_buf.extend_from_slice(&loc.path_len.to_le_bytes());
        write_buf.extend_from_slice(&entry.key.0);
        write_buf.extend_from_slice(entry.path.as_bytes());
        if merge {
            write_buf.extend_from_slice(bytes);
        } else {
            // Flush through the header, then write the large payload without copying it.
            let payload_at = loc.offset + head_len as u64;
            flush_data(write_buf, payload_at)?;
            write_at(&pair.data, bytes, payload_at)?;
        }
        let mut record = [0u8; INDEX_RECORD];
        record[..KEY].copy_from_slice(&entry.key.0);
        record[KEY..KEY + 8].copy_from_slice(&loc.offset.to_le_bytes());
        record[KEY + 8..KEY + 12].copy_from_slice(&loc.path_len.to_le_bytes());
        record[KEY + 12..KEY + 16].copy_from_slice(&loc.len.to_le_bytes());
        record[KEY + 16..KEY + 20].copy_from_slice(&loc.crc.to_le_bytes());
        let own = zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]);
        record[INDEX_RECORD - 4..].copy_from_slice(&own.to_le_bytes());
        index_buf.extend_from_slice(&record);
        next_data_end += loc.record_len();
        stored_bytes += u64::from(loc.len);
        committed.push((entry.key, loc));
    }

    flush_data(write_buf, next_data_end)?;
    if write_buf.capacity() > RETAIN_CAP {
        *write_buf = Vec::new();
    }
    write_at(&pair.index, index_buf, pair.index_end)?;
    pair.data_end = next_data_end;
    pair.index_end += index_buf.len() as u64;
    let stored_count = committed.len() as u64;
    if let Some((reader, keys)) = segment {
        reader.touch(store);
        for (key, _) in &committed {
            keys[key.shard()].push(*key);
        }
    }
    // Only reorder the in-memory publication, after both writes succeed.
    // Never hold two shard locks, including during a resize.
    committed.sort_unstable_by_key(|(key, _)| key.shard());
    for group in committed.chunk_by(|a, b| a.0.shard() == b.0.shard()) {
        let mut index = store
            .shard(&group[0].0)
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let before = index.len();
        index.extend(group.iter().cloned());
        store
            .entries
            .fetch_add((index.len() - before) as u64, Relaxed);
    }
    STORED.fetch_add(stored_count, Relaxed);
    STORED_BYTES.fetch_add(stored_bytes, Relaxed);
    Ok(())
}

/// Drain a FIFO prefix. A single large decode must still make progress, but
/// never take the following entry if it would put the batch over budget.
fn take_batch(queue: &mut VecDeque<Entry>, batch: &mut Vec<Entry>) {
    let mut bytes = 0;
    let mut count = 0;
    for entry in queue.iter().take(WRITE_BATCH_MAX) {
        let next = bytes + entry.bytes.data.len();
        if count != 0 && next > WRITE_BATCH_BYTES {
            break;
        }
        bytes = next;
        count += 1;
    }
    batch.extend(queue.drain(..count));
}

/// The writer drains queued entries in batches, writes each group's data
/// first, flushes its index records in one write, then publishes them
/// one shard at a time. Stops cleanly after any write error so
/// late-enqueued entries do not overwrite or spam logs.
fn write(store: &Store, mut files: Files) {
    let mut write_buf = Vec::new();
    let mut index_buf = Vec::new();
    let mut batch = Vec::with_capacity(WRITE_BATCH_MAX);
    loop {
        batch.clear();
        {
            let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if !store.writing.load(Acquire) {
                    return;
                }
                if !queue.is_empty() {
                    take_batch(&mut queue, &mut batch);
                    break;
                }
                // When the cap rejects every producer there may be no new
                // batch to notice space returning. Do all I/O outside the lock.
                if files.needs_headroom_check(store) || !files.retries.is_empty() {
                    let (guard, timeout) = store.wake
                        .wait_timeout(queue, std::time::Duration::from_secs(30))
                        .unwrap_or_else(|e| e.into_inner());
                    queue = guard;
                    if timeout.timed_out() && queue.is_empty() {
                        break;
                    }
                } else {
                    queue = store.wake.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        let writing = larp_tracy::zone!("dstorage: written to the store");
        let written = append_batch(store, &mut files, &batch, &mut write_buf, &mut index_buf);
        drop(writing);
        if let Err(error) = written {
            tracing::warn!(%error, "dstorage store: a write failed; nothing more is stored in this run");
            store.stop_writing();
            return;
        }
    }
}

/// A file the title opened, as the store tells it apart: its path as the
/// title gave it (lower case), its size and its modification time.
pub(crate) struct FileId {
    path: Arc<str>,
    path_hash: u64,
    pub(super) size: u64,
    time: u64,
}

impl FileId {
    pub(super) fn basename(&self) -> Option<&str> {
        self.path.rsplit(['/', '\\']).next().filter(|name| !name.is_empty())
    }

    pub(crate) fn of(path: &str, file: &std::fs::File) -> Option<FileId> {
        let meta = file.metadata().ok()?;
        let path: Arc<str> = path.to_lowercase().into();
        Some(FileId {
            path_hash: fnv(path.as_bytes()),
            path,
            size: meta.file_size(),
            time: meta.last_write_time(),
        })
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// What decides a request's decoded bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key([u8; KEY]);

impl Hash for Key {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        for chunk in self.0.chunks_exact(8) {
            state.write_u64(u64::from_le_bytes(chunk.try_into().unwrap_or_default()));
        }
    }
}

impl Key {
    fn plain_zlib(&self) -> bool {
        // The final format-1 word contains only ZLIB and the BCPack mask.
        u32::from_le_bytes(self.0[44..].try_into().unwrap()) == ZLIB as u32
    }

    fn shard(&self) -> usize {
        // Mix path and aligned offset. The full key still decides equality.
        let path = u64::from_le_bytes(self.0[..8].try_into().unwrap());
        let offset = u64::from_le_bytes(self.0[24..32].try_into().unwrap());
        ((path ^ offset).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SHARD_BITS)) as usize
    }

    fn of(file: &FileId, request: &Request) -> Key {
        let mut key = [0u8; KEY];
        let decoding = request.options & (ZLIB | BCPACK);
        // BCPACK is a format mask. Preserve the format-1 intermediate for
        // every two-stage format, including individual BC1 through BC7.
        let intermediate = if decoding & ZLIB != 0 && decoding & BCPACK != 0 {
            request.intermediate_size
        } else {
            0
        };
        let words = [file.path_hash, file.size, file.time, request.offset];
        for (i, w) in words.iter().enumerate() {
            key[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        let small = [request.source_size, intermediate, request.destination_size, decoding as u32];
        for (i, w) in small.iter().enumerate() {
            key[32 + i * 4..36 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        Key(key)
    }
}

/// A request the store could serve or keep.
pub(crate) struct Wanted<'a> {
    key: Key,
    file: &'a FileId,
}

/// Keep all BCPack formats and skip small plain zlib reads where a store
/// lookup and a larger disk read can cost more than inflating the source.
pub(crate) fn wanted<'a>(request: &Request, file: Option<&'a FileId>) -> Option<Wanted<'a>> {
    let bcpack = request.options & BCPACK != 0;
    let plain_zlib = !bcpack
        && request.options & ZLIB != 0
        && request.destination_size >= ZLIB_STORE_MIN_BYTES
        && store_zlib_enabled();
    if !bcpack && !plain_zlib {
        return None;
    }
    match current_store()?.state.load(Acquire) {
        LOADING | READY => {}
        _ => return None,
    }
    if request.options & MEMORY_SOURCE != 0 {
        MEMORY.fetch_add(1, Relaxed);
        return None;
    }
    let Some(file) = file else {
        UNKNOWN_FILE.fetch_add(1, Relaxed);
        return None;
    };
    Some(Wanted {
        key: Key::of(file, request),
        file,
    })
}

/// Per-thread reader handle for cache hits.
struct Reader {
    open: Option<(PathBuf, std::fs::File)>,
}

impl Reader {
    const fn new() -> Self {
        Self { open: None }
    }

    fn file_for(&mut self, path: &Path) -> Option<&std::fs::File> {
        let matches = self.open.as_ref().is_some_and(|(p, _)| p == path);
        if !matches {
            self.open = OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
                .open(path)
                .ok()
                .map(|file| (path.to_path_buf(), file));
        }
        self.open.as_ref().map(|(_, file)| file)
    }
}

thread_local! {
    static READER: RefCell<Reader> = const { RefCell::new(Reader::new()) };
}

/// A stored result read back: the thread-local scratch buffer returned on
/// drop, and the slice of decoded bytes inside it.
pub(crate) struct Stored {
    record: Scratch,
    start: usize,
}

impl Stored {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.record[self.start..]
    }
}

/// Why a stored result was not served: this thread lacks a data file handle
/// or scratch space, or the record did not check (dropped from the index).
enum Unread {
    NoReader,
    Bad,
}

/// Decoded bytes held for the writer; their room in its queue is given
/// back when they are dropped.
pub(crate) struct Kept {
    data: Vec<u8>,
    store: &'static Store,
}

impl Drop for Kept {
    fn drop(&mut self) {
        let n = self.data.len() as u64;
        // Return the reservation only after freeing the payload. Another
        // producer may claim the entire allowance immediately.
        drop(std::mem::take(&mut self.data));
        self.store.pending.fetch_sub(n, Relaxed);
    }
}

impl Store {
    fn keep(&'static self, bytes: &[u8]) -> Option<Kept> {
        if !self.writing.load(Acquire) {
            return None;
        }
        // A rejected reservation must never consume another producer's room.
        let n = bytes.len() as u64;
        let reserved = self.pending.fetch_update(Relaxed, Relaxed, |used| {
            used.checked_add(n).filter(|&total| total <= QUEUE_BYTES)
        });
        if reserved.is_err() {
            self.dropped.fetch_add(1, Relaxed);
            return None;
        }
        // A disk cache is optional. A failed copy allocation must leave
        // the decoded destination and all future reservations usable.
        let mut data = Vec::new();
        if data.try_reserve_exact(bytes.len()).is_err() {
            self.pending.fetch_sub(n, Relaxed);
            self.dropped.fetch_add(1, Relaxed);
            return None;
        }
        data.extend_from_slice(bytes);
        Some(Kept { data, store: self })
    }
}

impl Wanted<'_> {
    pub(super) fn may_be_cached(&self) -> bool {
        STORE.get().is_some_and(|store| {
            store
                .shard(&self.key)
                .try_read()
                .map_or(true, |index| index.contains_key(&self.key))
        })
    }

    /// The stored result, checked, if there is one.
    pub(crate) fn get(&self) -> Option<Stored> {
        let _zone = larp_tracy::zone!("dstorage: read from the store");
        let store = current_store()?;
        if store.state.load(Acquire) != READY {
            UNREADY.fetch_add(1, Relaxed);
            return None;
        }
        self.get_from(store)
    }

    fn get_from(&self, store: &Store) -> Option<Stored> {
        let Some(loc) = store.lookup(&self.key) else {
            MISSES.fetch_add(1, Relaxed);
            return None;
        };
        match self.read(store, &loc) {
            Ok(stored) => {
                HITS.fetch_add(1, Relaxed);
                HIT_BYTES.fetch_add(u64::from(loc.len), Relaxed);
                Some(stored)
            }
            Err(Unread::NoReader) => {
                UNREADY.fetch_add(1, Relaxed);
                None
            }
            Err(Unread::Bad) => {
                BAD.fetch_add(1, Relaxed);
                store.evict(&self.key, &loc);
                None
            }
        }
    }

    /// A segment handle stays alive through the complete checked read.
    fn read(&self, store: &Store, loc: &Loc) -> Result<Stored, Unread> {
        // Reject a corrupt path length before allocating scratch memory.
        if loc.path_len as usize != self.file.path.len() {
            return Err(Unread::Bad);
        }
        let need = usize::try_from(loc.record_len()).map_err(|_| Unread::Bad)?;
        let record = READER.with(|cell| {
            let mut reader = cell.try_borrow_mut().map_err(|_| Unread::NoReader)?;
            let file = match &loc.segment {
                Some(segment) => segment.reader(),
                None => reader.file_for(&store.data).ok_or(Unread::NoReader)?,
            };
            let mut record = Scratch::read(need).map_err(|_| Unread::NoReader)?;
            read_all_at(file, &mut record, loc.offset).map_err(|_| Unread::Bad)?;
            Ok(record)
        })?;
        let start = RECORD_HEAD + loc.path_len as usize;
        let slice = &record[..];
        let ok = slice[..4] == RECORD_MAGIC.to_le_bytes()
            && slice[4..8] == loc.path_len.to_le_bytes()
            && slice[8..RECORD_HEAD] == self.key.0
            && slice[RECORD_HEAD..start] == *self.file.path.as_bytes()
            && zlib_rs::crc32::crc32(0, &slice[start..]) == loc.crc;
        if ok {
            if let Some(segment) = &loc.segment {
                segment.touch(store);
            }
            Ok(Stored { record, start })
        } else {
            Err(Unread::Bad)
        }
    }

    /// A copy of `bytes` for the writer, if its queue has room for them.
    pub(crate) fn keep(&self, bytes: &[u8]) -> Option<Kept> {
        let _zone = larp_tracy::zone!("dstorage: copied for the store");
        let store = current_store()?;
        let bcpack_bytes = store.bcpack_bytes.load(Relaxed);
        let remaining = if self.key.plain_zlib() {
            // Only an intrinsically oversized record cannot fit after rotation.
            // Queue reservations still bound all outstanding copies.
            store.effective_zlib_cap.load(Relaxed)
        } else {
            store.bcpack_cap.saturating_sub(bcpack_bytes)
        };
        if (RECORD_HEAD + self.file.path.len() + bytes.len()) as u64 > remaining {
            store.over_cap.fetch_add(1, Relaxed);
            return None;
        }
        if !store.allows_keep(&self.key, bytes.len(), bcpack_bytes) {
            return None;
        }
        store.keep(bytes)
    }

    /// Hands a request's decoded bytes (its decode and destination done) to
    /// the writer.
    pub(crate) fn put(self, bytes: Kept) {
        let store = bytes.store;
        let entry = Entry {
            key: self.key,
            path: self.file.path.clone(),
            bytes,
        };
        let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
        if !store.writing.load(Acquire) {
            return;
        }
        let was_empty = queue.is_empty();
        queue.push_back(entry);
        drop(queue);
        if was_empty {
            store.wake.notify_one();
        }
    }

    /// The check's result: the stored bytes against a decode of the same
    /// request (`None`: the decode failed). The first mismatches are said.
    pub(crate) fn checked(&self, request: &Request, stored: &[u8], decoded: Option<&[u8]>) {
        CHECKED.fetch_add(1, Relaxed);
        if decoded == Some(stored) {
            return;
        }
        let n = DIFFERENT.fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            let first = decoded.map(|d| d.iter().zip(stored).position(|(a, b)| a != b));
            tracing::warn!(
                mismatches = n,
                path = &*self.file.path,
                offset = request.offset,
                source_size = request.source_size,
                destination_size = request.destination_size,
                options = format_args!("{:#x}", request.options),
                stored = stored.len(),
                decoded = ?decoded.map(<[u8]>::len),
                first_difference = ?first,
                "dstorage store: a stored result differs from its decode"
            );
        }
    }
}

/// The store's line of the diagnostics report.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let store = STORE.get();
    let state = store.map_or("off", |s| match s.state.load(Acquire) {
        LOADING => "being read",
        READY if !s.writing.load(Acquire) => "on, not writing",
        READY => "on",
        _ => "failed",
    });
    let mb = |b: u64| b as f64 / 1e6;
    tracing::debug!(
        two_hit_admitted = take(&GHOST_ADMITTED),
        two_hit_refused = take(&GHOST_REFUSED),
        "dstorage store ({state}): BCPack and plain zlib requests served {} ({:.1} MB), not found {}, bad entries {}, \
         not looked up: memory source {}, store not read yet {}, file not known {}; stored {} ({:.1} MB), \
         already stored {}, not stored: writer's queue full {}, over the cap {}; in the store {} entries, \
         {:.2} GB; checked {}, different {}",
        take(&HITS),
        mb(take(&HIT_BYTES)),
        take(&MISSES),
        take(&BAD),
        take(&MEMORY),
        take(&UNREADY),
        take(&UNKNOWN_FILE),
        take(&STORED),
        mb(take(&STORED_BYTES)),
        take(&DUPLICATES),
        store.map_or(0, |s| take(&s.dropped)),
        store.map_or(0, |s| take(&s.over_cap)),
        store.map_or(0, |s| s.entries.load(Relaxed)),
        DATA_END.load(Relaxed) as f64 / 1e9,
        take(&CHECKED),
        take(&DIFFERENT),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::LazyLock;

    thread_local! {
        pub(super) static LOCAL_STORE: std::cell::Cell<Option<&'static Store>> = const { std::cell::Cell::new(None) };
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Relaxed);
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let dir = std::env::temp_dir().join(format!(
                "larp-dstorage-store-{label}-{}-{stamp}-{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = READER.try_with(|cell| {
                if let Ok(mut reader) = cell.try_borrow_mut()
                    && reader.open.as_ref().is_some_and(|(p, _)| p.starts_with(&self.0))
                {
                    reader.open = None;
                }
            });
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn fake_file(path: &str) -> FileId {
        let lower: Arc<str> = path.to_lowercase().into();
        FileId {
            path_hash: fnv(lower.as_bytes()),
            path: lower,
            size: 123_456,
            time: 789_012,
        }
    }

    fn fake_request(offset: u64, len: u32) -> Request {
        Request {
            options: BCPACK,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            destination_size: len,
            source: std::ptr::null(),
            offset,
            source_size: len / 2,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn fake_key(file: &FileId, offset: u64, len: u32) -> Key {
        Key::of(file, &fake_request(offset, len))
    }

    #[test]
    fn plain_zlib_key_is_distinct_from_bcpack_and_ignores_intermediate_size() {
        let file = FileId {
            path: "test.rpf".into(),
            path_hash: 0x0807060504030201,
            size: 0x100f0e0d0c0b0a09,
            time: 0x1817161514131211,
        };
        let mut req = Request {
            options: ZLIB,
            source_size: 0x24232221,
            intermediate_size: 0x28272625,
            ..fake_request(0x201f1e1d1c1b1a19, 0x2c2b2a29)
        };
        let plain = Key::of(&file, &req).0;
        assert_eq!(plain, Key::of(&file, &Request { intermediate_size: 0, ..req }).0);
        assert_eq!(FORMAT, 1);
        // Fixed format-1 bytes, including each four-bit format number.
        let mut golden = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
            17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
            33, 34, 35, 36, 0, 0, 0, 0, 41, 42, 43, 44, 1, 0, 0, 0,
        ];
        assert_eq!(plain, golden);
        for format in 1..=15 {
            for zlib in [false, true] {
                req.options = (format << 1) | u64::from(zlib);
                golden[44] = req.options as u8;
                golden[36..40].copy_from_slice(if zlib { &[37, 38, 39, 40] } else { &[0; 4] });
                let key = Key::of(&file, &req).0;
                assert_eq!(key, golden);
                assert_ne!(key, plain);
            }
        }
    }

    #[test]
    fn plain_zlib_roundtrip_stores_serves_and_skips_small_and_memory() {
        use super::super::{Destination, FILE_VTABLE, File, Instance, Object, Served, execute, inflate_cache};

        // Only this test thread sees the fixture. Drain its queue synchronously
        // so corruption and eviction cannot race the writer.
        static LOCAL: OnceLock<Store> = OnceLock::new();
        let dir = TempDir::new("plain-zlib");
        let store = LOCAL.get_or_init(|| Store::new(&dir.0, 16 << 20));
        let mut files = load(store, &dir.0).unwrap();
        store.state.store(READY, Release);
        LOCAL_STORE.set(Some(store));
        let size = ZLIB_STORE_MIN_BYTES;
        let payload = vec![0x33; size as usize - 7];
        let mut buf = vec![0; zlib_rs::compress_bound(payload.len())];
        let (stream, status) = zlib_rs::compress_slice(&mut buf, &payload, Default::default());
        assert_eq!(status, zlib_rs::ReturnCode::Ok);
        let path = dir.0.join("test.rpf");
        std::fs::write(&path, &*stream).unwrap();
        let open = || {
            let handle = std::fs::File::open(&path).unwrap();
            let id = FileId::of("test.rpf", &handle).unwrap();
            Instance {
                base: Object::new("dstorage file", &FILE_VTABLE),
                refs: std::sync::atomic::AtomicU32::new(1),
                state: File::new(handle, Some(id)),
            }
        };
        let first = open();
        let file = first.state.id.as_ref();
        let mut req = Request {
            options: ZLIB,
            source: std::ptr::from_ref(&first).cast(),
            source_size: stream.len() as u32,
            ..fake_request(0, size)
        };
        assert!(wanted(&Request { destination_size: size - 1, ..req }, file).is_none());
        assert!(wanted(&Request { options: ZLIB | MEMORY_SOURCE, ..req }, file).is_none());
        assert!(wanted(&req, None).is_none());
        assert!(wanted(&Request { options: 2, ..req }, file).is_some());
        if std::env::var("LARP_DSTORAGE_STORE_ZLIB").as_deref() == Ok("0") {
            assert!(wanted(&req, file).is_none());
            LOCAL_STORE.set(None);
            return;
        }
        let key = wanted(&req, file).unwrap().key;
        let run = |mut req: Request| {
            let mut out = vec![0xa5; req.destination_size as usize];
            req.destination = out.as_mut_ptr().cast();
            let served = execute(&req, Some(&Destination::Title), None).unwrap();
            assert_eq!(&out[..payload.len()], payload);
            if req.destination_size == size {
                assert_eq!(&out[payload.len()..], &[0xa5; 7]);
            }
            served
        };
        let flush = |files: &mut Files| {
            let entry = store.queue.lock().unwrap().pop_front().unwrap();
            assert_eq!(entry.bytes.data, payload);
            append_entry(store, files, &entry, &mut Vec::new()).unwrap();
        };
        assert!(matches!(run(req), Served::Decoded));
        flush(&mut files);
        // Reopening changes the RAM generation but preserves the disk key.
        drop(files);
        let mut files = load(store, &dir.0).unwrap();
        let second = open();
        req.source = std::ptr::from_ref(&second).cast();
        req.intermediate_size = u32::MAX;
        inflate_cache::tests::LIMIT.set(Some(1 << 20));
        assert!(matches!(run(req), Served::Stored));
        assert!(matches!(inflate_cache::lookup(&req), inflate_cache::Lookup::Hit(_)));
        // RAM hits use the decoded path, bypassing both disk and the writer.
        assert!(matches!(run(req), Served::Decoded));
        assert!(store.queue.lock().unwrap().is_empty());

        // Bypass RAM so this request must detect the bad CRC and evict.
        inflate_cache::tests::LIMIT.set(Some(0));
        let active = &files.segments.last().unwrap().pair;
        write_all_at(&active.data, &[0xff], active.data_end - 1).unwrap();
        assert!(matches!(run(req), Served::Decoded));
        inflate_cache::tests::LIMIT.set(None);
        assert!(store.lookup(&key).is_none());
        flush(&mut files);
        assert_eq!(wanted(&req, file).unwrap().get().unwrap().bytes(), payload);

        // Destinations above the RAM limit use the direct decode path but
        // must still keep only the verified prefix and reuse it on disk.
        let large = Request { destination_size: (4 << 20) + 1, ..req };
        assert!(matches!(run(large), Served::Decoded));
        flush(&mut files);
        assert!(matches!(run(large), Served::Stored));

        // An incomplete stream must never enter the queue, including on replay.
        let mut out = vec![0xa5; size as usize];
        req.destination = out.as_mut_ptr().cast();
        req.source_size -= 1;
        assert!(execute(&req, Some(&Destination::Title), None).is_err());
        assert!(store.queue.lock().unwrap().is_empty());
        LOCAL_STORE.set(None);
    }

    fn make_entry(file: &FileId, offset: u64, payload: &[u8]) -> Entry {
        static FIXTURE: LazyLock<Store> = LazyLock::new(|| Store::new(Path::new(""), u64::MAX));
        let key = fake_key(file, offset, payload.len() as u32);
        Entry {
            key,
            path: file.path.clone(),
            bytes: FIXTURE.keep(payload).expect("reserve fixture payload"),
        }
    }

    #[test]
    fn concurrent_first_open_has_one_writer_and_complete_headers() {
        let root = TempDir::new("first-open");
        let dir = root.0.join("missing").join("dstorage");
        let barrier = std::sync::Barrier::new(8);
        // Keep successful handles alive until every contender has finished.
        let results = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..8).map(|_| scope.spawn(|| {
                let store = Store::new(&dir, 1 << 20);
                barrier.wait();
                load(&store, &dir)
            })).collect();
            workers.into_iter().map(|worker| worker.join().unwrap()).collect::<Vec<_>>()
        });
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
        for error in results.iter().filter_map(|r| r.as_ref().err()) {
            assert_eq!(error.raw_os_error(), Some(32)); // ERROR_SHARING_VIOLATION
        }
        let mut reader = Reader::new();
        let data = reader.file_for(&dir.join("data.bin")).unwrap();
        let mut header = [0; HEADER as usize];
        read_all_at(data, &mut header, 0).unwrap();
        assert_eq!(&header[..16], MAGIC);
        assert_eq!(header[16..], identity());
        assert_eq!(std::fs::read(dir.join("index.bin")).unwrap(), header);
        drop(results);
        let store = Store::new(&dir, 1 << 20);
        let files = load(&store, &dir).unwrap();
        assert_eq!((files.base.data_end, files.base.index_end), (HEADER, HEADER));
    }

    #[test]
    fn interrupted_first_open_recovers_only_after_both_handles_are_owned() {
        let dir = TempDir::new("torn-header");
        let data = dir.0.join("data.bin");
        let index = dir.0.join("index.bin");
        std::fs::write(&data, MAGIC).unwrap();
        let locked = OpenOptions::new().write(true).create_new(true).share_mode(0)
            .open(&index).unwrap();
        let store = Store::new(&dir.0, 1 << 20);
        assert!(load(&store, &dir.0).is_err());
        assert_eq!(&std::fs::read(&data).unwrap(), MAGIC);
        drop(locked);
        let files = load(&store, &dir.0).unwrap();
        assert_eq!(files.base.data.metadata().unwrap().len(), HEADER);
        assert_eq!(files.base.index.metadata().unwrap().len(), HEADER);
        assert_eq!(std::fs::read(&data).unwrap(), std::fs::read(&index).unwrap());
    }

    #[test]
    fn pressure_discards_waiting_copies_without_disabling_writes() {
        static LOCAL: LazyLock<Store> = LazyLock::new(|| Store::new(Path::new(""), u64::MAX));
        let store = &*LOCAL;
        let file = fake_file("textures.rpf");
        let wanted = |offset| Wanted { key: fake_key(&file, offset, 4), file: &file };
        wanted(0).put(store.keep(&[1; 4]).unwrap());
        let active = store.queue.lock().unwrap().pop_front().unwrap();
        wanted(4).put(store.keep(&[2; 4]).unwrap());
        LOCAL_STORE.set(Some(store));
        release_queued();
        release_queued();
        LOCAL_STORE.set(None);
        assert_eq!(store.dropped.load(Relaxed), 1);
        assert_eq!(store.pending.load(Relaxed), 4);
        assert_eq!(active.bytes.data, [1; 4]);
        drop(active);
        wanted(8).put(store.keep(&[3; 4]).unwrap());
        assert_eq!(store.queue.lock().unwrap().pop_front().unwrap().bytes.data, [3; 4]);
        assert_eq!(store.pending.load(Relaxed), 0);
    }

    #[test]
    fn startup_failure_drains_queue_and_rejects_delayed_put() {
        static LOCAL: LazyLock<Store> = LazyLock::new(|| Store::new(Path::new(""), u64::MAX));
        let store = &*LOCAL;
        let file = fake_file("textures.rpf");
        let wanted = |offset| Wanted { key: fake_key(&file, offset, 4), file: &file };
        assert_eq!(store.state.load(Acquire), LOADING);

        // Two decodes finish during load. Only one reaches put before startup fails.
        wanted(0).put(store.keep(&[1; 4]).expect("queued"));
        let delayed = store.keep(&[2; 4]).expect("still writing destination");
        assert_eq!(store.queue.lock().unwrap().len(), 1);
        assert_eq!(store.pending.load(Relaxed), 8);

        store.fail_startup();
        assert_eq!(store.state.load(Acquire), FAILED);
        assert!(!store.writing.load(Acquire));
        assert!(store.queue.lock().unwrap().is_empty());
        assert_eq!(store.pending.load(Relaxed), 4);
        assert!(store.keep(&[3; 4]).is_none());

        wanted(4).put(delayed);
        assert!(store.queue.lock().unwrap().is_empty());
        assert_eq!(store.pending.load(Relaxed), 0);
    }

    #[test]
    fn writer_refuses_full_queue_without_charging_bytes() {
        static LOCAL: LazyLock<Store> = LazyLock::new(|| Store::new(Path::new(""), u64::MAX));
        let store = &*LOCAL;
        // Simulate an almost-full queue without allocating 256 MiB.
        store.pending.store(QUEUE_BYTES - 1, Relaxed);
        assert!(store.keep(&[0; 2]).is_none());
        assert_eq!(store.dropped.load(Relaxed), 1);
        assert_eq!(store.pending.load(Relaxed), QUEUE_BYTES - 1);
        let last = store.keep(&[0]).expect("exact fit");
        assert_eq!(store.pending.load(Relaxed), QUEUE_BYTES);
        drop(last);
        assert_eq!(store.pending.fetch_sub(QUEUE_BYTES - 1, Relaxed), QUEUE_BYTES - 1);

        assert_eq!(store.pending.load(Relaxed), 0);
    }

    #[test]
    fn cap_parsing_saturates_without_overflow() {
        assert_eq!(parse_cap_bytes(None), DEFAULT_CAP_GB << 30);
        assert_eq!(parse_cap_bytes(Some("0")), 0);
        assert_eq!(parse_cap_bytes(Some(" 64 ")), 64 << 30);
        assert_eq!(parse_cap_bytes(Some("not-a-number")), DEFAULT_CAP_GB << 30);
        assert_eq!(parse_cap_bytes(Some("18446744073709551615")), u64::MAX);
        assert!(!zlib_store_asked(None) && !zlib_store_asked(Some("0")) && !zlib_store_asked(Some("off")));
        assert!(zlib_store_asked(Some("1")) && zlib_store_asked(Some(" On ")) && zlib_store_asked(Some("true")));
        assert_eq!(parse_zlib_cap_bytes(None), None);
        assert_eq!(parse_zlib_cap_bytes(Some("bad")), None);
        assert_eq!(parse_zlib_cap_bytes(Some("0")), Some(0));
        assert_eq!(parse_zlib_cap_bytes(Some(" 64 ")), Some(64 << 20));
        assert_eq!(parse_zlib_cap_bytes(Some("18446744073709551615")), Some(u64::MAX));
        for raw in [None, Some("0"), Some("2047"), Some("bad"), Some("18446744073709551615")] {
            assert_eq!(retention_floor(raw), 4 << 30);
        }
        assert_eq!(retention_floor(Some(" 2048 ")), 2 << 30);
        assert_eq!(retention_floor(Some("8192")), 8 << 30);
    }

    fn zlib_entry(file: &FileId, offset: u64, payload: &[u8]) -> Entry {
        let mut entry = make_entry(file, offset, payload);
        entry.key = Key::of(file, &Request {
            options: ZLIB,
            ..fake_request(offset, payload.len() as u32)
        });
        entry
    }

    #[test]
    fn zlib_cap_survives_reload_and_leaves_the_entire_bcpack_budget_available() {
        let dir = TempDir::new("zlib-cap");
        let file = fake_file("assets.rpf");
        let payload = vec![7; ZLIB_STORE_MIN_BYTES as usize];
        let record = (RECORD_HEAD + file.path.len() + payload.len()) as u64;
        let new_store = || Store {
            zlib_cap: record,
            ..Store::new(&dir.0, HEADER + 2 * record)
        };
        let store = new_store();
        let mut files = load(&store, &dir.0).unwrap();
        let batch = [
            zlib_entry(&file, 1, &payload),
            zlib_entry(&file, 2, &payload),
            make_entry(&file, 3, &payload),
        ];
        append_batch(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new()).unwrap();
        assert_eq!(store.zlib_bytes.load(Relaxed), record);
        assert_eq!(store.bcpack_bytes.load(Relaxed), HEADER + record);
        assert_eq!(store.over_cap.load(Relaxed), 0);
        assert_eq!(store.checksummed_bytes.load(Relaxed), 3 * payload.len() as u64);
        drop(files);

        static REOPENED: OnceLock<Store> = OnceLock::new();
        let store = REOPENED.get_or_init(new_store);
        let mut files = load(store, &dir.0).unwrap();
        assert_eq!(store.zlib_bytes.load(Relaxed), record);
        let wanted = |key| Wanted { key, file: &file };
        LOCAL_STORE.set(Some(store));
        assert!(wanted(batch[0].key).keep(&payload).is_some());
        assert_eq!(store.pending.load(Relaxed), 0);
        let two_stage = Key::of(&file, &Request {
            options: ZLIB | 2,
            ..fake_request(4, payload.len() as u32)
        });
        let kept = wanted(two_stage).keep(&payload).expect("BCPack still has room");
        wanted(two_stage).put(kept);
        LOCAL_STORE.set(None);
        let last = store.queue.lock().unwrap().pop_front().unwrap();
        let pending = [zlib_entry(&file, 1, &payload), last];
        append_batch(store, &mut files, &pending, &mut Vec::new(), &mut Vec::new()).unwrap();
        assert_eq!(files.base.data_end, HEADER + 2 * record);
        assert_eq!(store.zlib_bytes.load(Relaxed), record);
        assert_eq!(store.bcpack_bytes.load(Relaxed), store.bcpack_cap);
        assert!(store.lookup(&batch[1].key).is_none());
        for key in [batch[0].key, batch[2].key, two_stage] {
            assert_eq!(wanted(key).get_from(store).unwrap().bytes(), payload);
        }
    }

    #[test]
    fn ghost_filter_admits_large_bcpack_on_second_hit_past_60_percent() {
        let dir = TempDir::new("ghost");
        let store = Store::new(&dir.0, 100 << 20);
        let file = fake_file("G:/data/ghost.rpf");
        let key = fake_key(&file, 0, 64 << 10);
        assert!(store.allows_keep(&key, 1 << 20, 59 << 20));
        assert!(store.allows_keep(&key, 64 << 10, 60 << 20));
        assert!(!store.allows_keep(&key, (64 << 10) + 1, 60 << 20));
        assert!(store.allows_keep(&key, (64 << 10) + 1, 60 << 20));
        assert!(store.allows_keep(&Key::of(&file, &Request { options: ZLIB, ..fake_request(0, 128 << 10) }), 128 << 10, 99 << 20));
        assert_eq!(store.ghost.slots.len(), GHOST_SLOTS);
        assert!(two_hit_admission(None, Some(24), 256 << 30));
        assert!(two_hit_admission(None, Some(64), 32 << 30));
        assert!(!two_hit_admission(None, Some(64), 256 << 30));
        assert!(two_hit_admission(Some("1"), Some(64), 256 << 30));
        assert!(!two_hit_admission(Some("0"), Some(16), 16 << 30));
    }

    #[test]
    fn plain_zlib_queues_while_loading() {
        static LOCAL: OnceLock<Store> = OnceLock::new();
        let dir = TempDir::new("loading-zlib");
        let store = LOCAL.get_or_init(|| Store::new(&dir.0, 16 << 20));
        assert_eq!(store.state.load(Acquire), LOADING);
        LOCAL_STORE.set(Some(store));
        let file = fake_file("road.rpf");
        let req = Request { options: ZLIB, ..fake_request(0, ZLIB_STORE_MIN_BYTES) };
        let hit = Wanted { key: Key::of(&file, &req), file: &file };
        let bytes = hit.keep(&vec![7; ZLIB_STORE_MIN_BYTES as usize]);
        LOCAL_STORE.set(None);
        hit.put(bytes.expect("accept zlib before the index is ready"));
        let entry = store.queue.lock().unwrap().pop_front().unwrap();
        assert!(entry.key == Key::of(&file, &req));
    }

    #[test]
    fn zlib_lru_rotates_whole_segments_and_restores_survivors() {
        let dir = TempDir::new("lru");
        let file = fake_file("city.rpf");
        let size = ZLIB_STORE_MIN_BYTES as usize;
        let record = (RECORD_HEAD + file.path.len() + size) as u64;
        let reopen = || Store {
            zlib_cap: 8 * record,
            ..Store::new(&dir.0, HEADER)
        };
        let batch: Vec<_> = (0..40)
            .map(|i| zlib_entry(&file, i, &vec![i as u8; size]))
            .collect();
        let wanted = |i: usize| Wanted {
            key: batch[i].key,
            file: &file,
        };
        {
            let store = reopen();
            let mut files = load(&store, &dir.0).unwrap();
            let append = |files: &mut Files, group: &[Entry]| {
                append_batch(&store, files, group, &mut Vec::new(), &mut Vec::new()).unwrap();
                assert!(files.used <= files.cap);
                assert_eq!(files.used, store.zlib_bytes.load(Relaxed));
            };
            append(&mut files, &batch[..8]);
            assert_eq!(files.segments.len(), 4);
            assert_eq!(wanted(0).get_from(&store).unwrap().bytes(), vec![0; size]);
            append(&mut files, &batch[8..10]);
            for i in 0..10 {
                assert_eq!(wanted(i).get_from(&store).is_some(), !matches!(i, 2 | 3));
            }
            // Multiple rotations in the same batch must debit unpublished
            // records too. A segment hit protects both records in that pair.
            append(&mut files, &batch[10..]);
            assert_eq!(files.used, files.cap);
            assert_eq!(store.entries.load(Relaxed), 8);
            assert_eq!(store.over_cap.load(Relaxed), 0);
            assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 2 + 4 * 2);
        }
        let store = reopen();
        let mut files = load(&store, &dir.0).unwrap();
        for i in 0..40 {
            let hit = wanted(i).get_from(&store);
            assert_eq!(hit.is_some(), i >= 32);
            if let Some(hit) = hit {
                assert_eq!(hit.bytes(), vec![i as u8; size]);
            }
        }
        append_entry(&store, &mut files, &batch[0], &mut Vec::new()).unwrap();
        assert!(wanted(32).get_from(&store).is_none());
        assert!(wanted(0).get_from(&store).is_some());
    }

    #[test]
    fn pressure_preserves_open_segment_and_oversized_entries_do_not_evict() {
        let dir = TempDir::new("partial");
        let file = fake_file("route.rpf");
        let record = (RECORD_HEAD + file.path.len() + 1024) as u64;
        let store = Store {
            zlib_cap: 9 * record,
            ..Store::new(&dir.0, HEADER)
        };
        let mut files = load(&store, &dir.0).unwrap();
        let batch: Vec<_> = (0..10)
            .map(|i| zlib_entry(&file, i, &[i as u8; 1024]))
            .collect();
        append_batch(
            &store,
            &mut files,
            &batch[..9],
            &mut Vec::new(),
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(files.used, files.cap);
        let active = files.segments.last().unwrap().id;
        let oversized = zlib_entry(&file, 10, &vec![0; files.cap as usize]);
        append_batch(
            &store,
            &mut files,
            &[oversized],
            &mut Vec::new(),
            &mut Vec::new(),
        )
        .unwrap();
        append_batch_with(
            &store,
            &mut files,
            &batch[9..],
            &mut Vec::new(),
            &mut Vec::new(),
            |_| u64::MAX,
            write_all_at,
        )
        .unwrap();
        assert_eq!(store.entries.load(Relaxed), 9);
        assert_eq!(store.checksummed_bytes.load(Relaxed), 9 * 1024);
        append_entry(&store, &mut files, &batch[9], &mut Vec::new()).unwrap();
        assert_eq!(files.segments.last().unwrap().id, active);
        assert_eq!(files.segments.len(), 4);
        assert_eq!(files.used, 8 * record);
        // One large record can displace multiple closed segments.
        let large = zlib_entry(&file, 11, &vec![5; 6 * record as usize]);
        append_entry(&store, &mut files, &large, &mut Vec::new()).unwrap();
        assert!(files.used <= files.cap);
        assert_eq!(files.segments.len(), 2);
        assert_eq!(store.entries.load(Relaxed), 3);
    }

    #[test]
    fn segment_workers_reuse_independent_handles() {
        use super::super::READER_SLOT;
        let dir = TempDir::new("readers");
        let store = Store::new(&dir.0, HEADER);
        let mut files = load(&store, &dir.0).unwrap();
        let entry = zlib_entry(&fake_file("road.rpf"), 1, &[5; 1024]);
        append_entry(&store, &mut files, &entry, &mut Vec::new()).unwrap();
        let reader = &files.segments[0].reader;
        std::thread::scope(|scope| {
            let worker = |slot| scope.spawn(move || {
                READER_SLOT.set((slot, 2));
                let handle = reader.reader();
                assert!(std::ptr::eq(handle, reader.reader()));
                assert!(!std::ptr::eq(handle, &reader.data));
                handle.as_raw_handle() as usize
            });
            let (a, b) = (worker(0), worker(1));
            assert_ne!(a.join().unwrap(), b.join().unwrap());
        });
    }

    #[test]
    fn pinned_zlib_readers_finish_after_retirement_and_same_key_replacement() {
        let dir = TempDir::new("pinned");
        let file = fake_file("highway.rpf");
        let size = 128 << 10;
        let store = Store {
            zlib_cap: (RECORD_HEAD + file.path.len() + size) as u64,
            ..Store::new(&dir.0, HEADER)
        };
        let mut files = load(&store, &dir.0).unwrap();
        let first = zlib_entry(&file, 0, &vec![7; size]);
        let wanted = Wanted {
            key: first.key,
            file: &file,
        };
        let mut buf = Vec::new();
        append_entry(&store, &mut files, &first, &mut buf).unwrap();
        let (old_data, old_index) = segment_paths(&dir.0, files.segments[0].id);
        let pinned = std::sync::Barrier::new(9);
        let retired = RwLock::new(());
        std::thread::scope(|scope| {
            let gate = retired.write().unwrap();
            for _ in 0..8 {
                scope.spawn(|| {
                    let loc = store.lookup(&first.key);
                    pinned.wait();
                    let _guard = retired.read().unwrap();
                    let loc = loc.unwrap();
                    let read = wanted.read(&store, &loc).ok().expect("retired record");
                    assert_eq!(read.bytes(), vec![7; size]);
                    // Even an identical replacement with the same offset and
                    // CRC cannot be removed by a stale bad-read callback.
                    store.evict(&first.key, &loc);
                    assert_eq!(wanted.get_from(&store).unwrap().bytes(), read.bytes());
                });
            }
            pinned.wait();
            let next = zlib_entry(&file, 1, &vec![9; size]);
            append_entry(&store, &mut files, &next, &mut buf).unwrap();
            assert!(store.lookup(&first.key).is_none());
            append_entry(&store, &mut files, &first, &mut buf).unwrap();
            drop(gate);
        });
        assert!(!old_index.exists() && !old_data.exists());
        assert_eq!(store.entries.load(Relaxed), 1);
    }

    #[test]
    fn zlib_recovery_trims_bad_index_and_data_tails_and_reclaims_orphans() {
        let dir = TempDir::new("zlib-tails");
        let file = fake_file("road.rpf");
        let entries: Vec<_> = (0..3)
            .map(|i| zlib_entry(&file, i, &[i as u8; 256]))
            .collect();
        for damage in 0..3 {
            let store = Store::new(&dir.0, HEADER);
            let mut files = load(&store, &dir.0).unwrap();
            append_batch(
                &store,
                &mut files,
                &entries,
                &mut Vec::new(),
                &mut Vec::new(),
            )
            .unwrap();
            let pair = &files.segments[0].pair;
            match damage {
                0 => pair.index.set_len(pair.index_end - 1).unwrap(),
                1 => pair.data.set_len(pair.data_end - 1).unwrap(),
                _ => write_all_at(&pair.index, &[0xff; 4], pair.index_end - 4).unwrap(),
            }
            drop(files);
            drop(store);
            let (orphan, _) = segment_paths(&dir.0, 22);
            let (_, torn) = segment_paths(&dir.0, 23);
            std::fs::write(&orphan, b"unindexed").unwrap();
            std::fs::write(&torn, b"orphan index").unwrap();
            let store = Store::new(&dir.0, HEADER);
            let files = load(&store, &dir.0).unwrap();
            assert!(!orphan.exists() && !torn.exists());
            assert_eq!(files.next_id, 24);
            assert_eq!(files.segments.len(), 1);
            let pair = &files.segments[0].pair;
            let (data, index) = legacy_files(&entries[..2]);
            assert_eq!(pair.data.metadata().unwrap().len(), data.len() as u64);
            assert_eq!(pair.index.metadata().unwrap().len(), index.len() as u64);
            assert_eq!(files.used, data.len() as u64 - HEADER);
            assert!(store.lookup(&entries[2].key).is_none());
            for entry in &entries[..2] {
                let wanted = Wanted {
                    key: entry.key,
                    file: &file,
                };
                assert_eq!(
                    wanted.get_from(&store).unwrap().bytes(),
                    &entry.bytes.data[..]
                );
            }
        }
    }

    #[test]
    fn legacy_zlib_first_reclaims_ranges_and_preserves_interleaved_bcpack() {
        let dir = TempDir::new("mixed");
        let file = fake_file("legacy.rpf");
        let batch = [
            zlib_entry(&file, 0, &vec![9; 256 << 10]),
            make_entry(&file, 1, &[1; 64]),
            zlib_entry(&file, 2, &vec![2; 128 << 10]),
            zlib_entry(&file, 3, &vec![3; 128 << 10]),
            make_entry(&file, 4, &[4; 64]),
        ];
        let (mut data, index) = legacy_files(&batch);
        std::fs::write(dir.0.join("data.bin"), &data).unwrap();
        std::fs::write(dir.0.join("index.bin"), &index).unwrap();
        let mut at = HEADER as usize;
        for entry in &batch {
            let end = at + RECORD_HEAD + entry.path.len() + entry.bytes.data.len();
            if entry.key.plain_zlib() {
                data[at..end].fill(0);
            }
            at = end;
        }
        let record = (RECORD_HEAD + file.path.len() + 64) as u64;
        let cap = HEADER + 3 * record;
        for pass in 0..2 {
            let store = Store::new(&dir.0, cap);
            let mut files = load(&store, &dir.0).unwrap();
            assert_eq!(store.entries.load(Relaxed), 2);
            assert_eq!(files.base.data_end, data.len() as u64);
            assert_eq!(files.base.index_end, index.len() as u64);
            assert_eq!(store.bcpack_bytes.load(Relaxed), HEADER + 2 * record);
            assert_eq!(std::fs::read(&store.data).unwrap(), data);
            assert_eq!(std::fs::read(dir.0.join("index.bin")).unwrap(), index);
            for entry in &batch {
                let wanted = Wanted { key: entry.key, file: &file };
                if entry.key.plain_zlib() {
                    assert!(store.lookup(&entry.key).is_none());
                } else {
                    assert_eq!(wanted.get_from(&store).unwrap().bytes(), &entry.bytes.data[..]);
                }
            }
            if pass == 1 {
                let extra = make_entry(&file, 5, &[5; 64]);
                append_entry(&store, &mut files, &extra, &mut Vec::new()).unwrap();
                assert_eq!(store.bcpack_bytes.load(Relaxed), cap);
                assert_eq!(store.lookup(&extra.key).unwrap().offset, data.len() as u64);
                append_batch(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new()).unwrap();
                assert_eq!(store.entries.load(Relaxed), 6);
            }
        }
        let store = Store { zlib_cap: 0, ..Store::new(&dir.0, cap) };
        let mut files = load(&store, &dir.0).unwrap();
        append_batch(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new()).unwrap();
        assert!(files.segments.is_empty());
        assert_eq!(store.zlib_bytes.load(Relaxed), 0);
        assert_eq!(store.entries.load(Relaxed), 3);
        assert_eq!(store.checksummed_bytes.load(Relaxed), 0);
    }

    #[test]
    fn default_zlib_budget_leaves_headroom_and_counts_reusable_space() {
        let floor = 4 << 30;
        let cap = |used, available| default_zlib_cap(used, floor + DISK_MARGIN + available, floor);
        assert_eq!(cap(0, 40 << 30), 8 << 30);
        assert_eq!(cap(0, 2 << 30), 1 << 30);
        assert_eq!(cap(2 << 30, 2 << 30), 2 << 30);
        assert_eq!(cap(3 << 30, 1 << 30), 2 << 30);
        assert_eq!(cap(2 << 30, 0), 1 << 30);
        assert_eq!(default_zlib_cap(0, 3 << 30, floor), 0);
    }

    #[test]
    fn failed_free_space_query_preserves_existing_zlib_up_to_default_limit() {
        assert_eq!(default_zlib_cap(0, u64::MAX, 4 << 30), 0);
        assert_eq!(default_zlib_cap(3 << 30, u64::MAX, 4 << 30), 3 << 30);
        assert_eq!(default_zlib_cap(9 << 30, u64::MAX, 4 << 30), 8 << 30);
    }

    #[test]
    fn producers_check_the_published_auto_cap_before_copying() {
        static LOCAL: OnceLock<Store> = OnceLock::new();
        let dir = TempDir::new("effective");
        let store = LOCAL.get_or_init(|| Store { auto_cap: true, ..Store::new(&dir.0, 1 << 20) });
        let mut files = load(store, &dir.0).unwrap();
        let file = fake_file("road.rpf");
        let payload = vec![3; ZLIB_STORE_MIN_BYTES as usize];
        let entry = zlib_entry(&file, 0, &payload);
        let wanted = Wanted { key: entry.key, file: &file };
        LOCAL_STORE.set(Some(store));
        files.cap = 0;
        for cap in [0, u64::from(ZLIB_STORE_MIN_BYTES), 1 << 20] {
            append_batch_with(
                store, &mut files, &[], &mut Vec::new(), &mut Vec::new(),
                |_| store.free_floor + DISK_MARGIN + 2 * cap, write_all_at,
            ).unwrap();
            assert_eq!(files.cap, cap);
            assert_eq!(wanted.keep(&payload).is_some(), cap == 1 << 20);
            assert_eq!(store.pending.load(Relaxed), 0);
        }
        LOCAL_STORE.set(None);
    }

    #[test]
    fn floor_retires_one_cold_pair_and_resamples_before_writing() {
        let dir = TempDir::new("pressure");
        let file = fake_file("assets.rpf");
        let payload = vec![3; ZLIB_STORE_MIN_BYTES as usize];
        let record = (RECORD_HEAD + file.path.len() + payload.len()) as u64;
        let store = Store { zlib_cap: 4 * record, ..Store::new(&dir.0, HEADER) };
        let mut files = load(&store, &dir.0).unwrap();
        let entries: Vec<_> = (0..7).map(|i| zlib_entry(&file, i, &payload)).collect();
        append_batch(&store, &mut files, &entries[..4], &mut Vec::new(), &mut Vec::new()).unwrap();
        let old = segment_paths(&dir.0, files.segments[0].id).0;
        let floor = store.free_floor;
        let mut samples = 0;
        append_batch_with(
            &store, &mut files, &entries[4..5], &mut Vec::new(), &mut Vec::new(),
            |_| {
                samples += 1;
                if old.exists() { floor } else { floor + DISK_MARGIN + 2 * record }
            },
            write_all_at,
        ).unwrap();
        assert_eq!(samples, 2);
        assert_eq!(files.used, 4 * record);
        assert!(store.lookup(&entries[0].key).is_none());
        assert!(store.lookup(&entries[4].key).is_some());
        // An external writer absorbs the freed space. Stop after one try.
        append_batch_with(
            &store, &mut files, &entries[5..], &mut Vec::new(), &mut Vec::new(),
            |_| floor, write_all_at,
        ).unwrap();
        assert_eq!(files.used, 3 * record);
        assert_eq!(files.segments.len(), 3);
        assert!(entries[5..].iter().all(|e| store.lookup(&e.key).is_none()));
    }

    #[test]
    fn locked_segment_stays_charged_until_retry_and_bcpack_keeps_working() {
        let dir = TempDir::new("locked");
        let file = fake_file("road.rpf");
        let record = (RECORD_HEAD + file.path.len() + 1024) as u64;
        let store = Store { zlib_cap: record, ..Store::new(&dir.0, 1 << 20) };
        let mut files = load(&store, &dir.0).unwrap();
        let first = zlib_entry(&file, 1, &[1; 1024]);
        append_entry(&store, &mut files, &first, &mut Vec::new()).unwrap();
        let (data, index) = segment_paths(&dir.0, files.segments[0].id);
        let lock = OpenOptions::new().read(true).share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .open(&data).unwrap();
        let pending = [zlib_entry(&file, 2, &[2; 1024]), make_entry(&file, 3, &[3; 1024])];
        append_batch(&store, &mut files, &pending, &mut Vec::new(), &mut Vec::new()).unwrap();
        assert_eq!(files.retries.len(), 1);
        assert!(data.exists() && !index.exists());
        assert_eq!(store.zlib_bytes.load(Relaxed), record);
        assert!(store.lookup(&first.key).is_none());
        assert!(store.lookup(&pending[0].key).is_none());
        assert!(store.lookup(&pending[1].key).is_some());
        drop(lock);
        append_entry(&store, &mut files, &pending[0], &mut Vec::new()).unwrap();
        assert!(files.retries.is_empty() && !data.exists());
        assert_eq!(files.used, record);
        assert_eq!(store.entries.load(Relaxed), 2);
        drop(files);
        // A segment that cannot be opened on startup leaves the base usable.
        let (data, _) = segment_paths(&dir.0, 1);
        let _lock = OpenOptions::new().read(true).share_mode(FILE_SHARE_READ).open(data).unwrap();
        let reopened = Store::new(&dir.0, 1 << 20);
        let files = load(&reopened, &dir.0).unwrap();
        assert_eq!(files.next_id, 2);
        assert!(files.segments.is_empty());
        let wanted = Wanted { key: pending[1].key, file: &file };
        assert_eq!(wanted.get_from(&reopened).unwrap().bytes(), &[3; 1024]);
    }

    #[test]
    fn free_space_floor_skips_both_formats_preserves_reads_and_resumes() {
        let dir = TempDir::new("disk-floor");
        let store = Store::new(&dir.0, 16 << 20);
        let mut files = load(&store, &dir.0).unwrap();
        let file = fake_file("assets.rpf");
        let saved = make_entry(&file, 0, &[9; 32]);
        append_entry(&store, &mut files, &saved, &mut Vec::new()).unwrap();
        let ends = (files.base.data_end, files.base.index_end);
        let payload = vec![3; ZLIB_STORE_MIN_BYTES as usize];
        let pending = [zlib_entry(&file, 1, &payload), make_entry(&file, 2, &payload)];
        let growth = (RECORD_HEAD + file.path.len() + payload.len() + INDEX_RECORD) as u64;
        let floor = store.free_floor + DISK_MARGIN;
        let append = |files: &mut Files, free| {
            append_batch_with(
                &store, files, &pending, &mut Vec::new(), &mut Vec::new(),
                |path| {
                    assert_eq!(path, dir.0);
                    free
                },
                write_all_at,
            ).unwrap();
        };
        for free in [0, u64::MAX, store.free_floor, floor + growth - 1] {
            append(&mut files, free);
            assert_eq!((files.base.data_end, files.base.index_end), ends);
            assert_eq!((files.base.data.metadata().unwrap().len(), files.base.index.metadata().unwrap().len()), ends);
            assert_eq!(store.zlib_bytes.load(Relaxed), 0);
            assert_eq!(store.checksummed_bytes.load(Relaxed), 32);
            assert!(pending.iter().all(|entry| store.lookup(&entry.key).is_none()));
            let hit = Wanted { key: saved.key, file: &file };
            assert_eq!(hit.get_from(&store).unwrap().bytes(), &[9; 32]);
        }
        assert!(store.low_space_logged.load(Relaxed));
        // Enough for either record, one byte short of both including their index.
        append(&mut files, floor + 2 * growth - 1);
        assert!(store.lookup(&pending[0].key).is_some());
        assert!(store.lookup(&pending[1].key).is_none());
        append(&mut files, floor + growth);
        drop(files);
        let reopened = Store::new(&dir.0, store.bcpack_cap);
        let _files = load(&reopened, &dir.0).unwrap();
        for entry in [&saved, &pending[0], &pending[1]] {
            let hit = Wanted { key: entry.key, file: &file };
            assert_eq!(hit.get_from(&reopened).unwrap().bytes(), entry.bytes.data);
        }
    }

    #[test]
    fn roundtrip_write_reload_and_read_small_and_large_entries() {
        let dir = TempDir::new("roundtrip");
        let store = Store::new(&dir.0, 64 << 20);
        let mut files = load(&store, &dir.0).expect("load new store");
        let file = fake_file("G:\\data\\textures.rpf");

        let small: Vec<u8> = (0..4096u32).map(|i| (i.wrapping_mul(31) & 0xff) as u8).collect();
        let large: Vec<u8> = (0..(WRITE_MERGE_MAX + 8192))
            .map(|i| ((i * 17 + 3) & 0xff) as u8)
            .collect();

        let e_small = make_entry(&file, 0x1000, &small);
        // Same archive and offset share a shard. Sizes still distinguish keys.
        let e_large = make_entry(&file, 0x1000, &large);
        let mut write_buf = Vec::new();
        assert!(matches!(
            append_entry(&store, &mut files, &e_small, &mut write_buf).expect("write small"),
            WriteOutcome::Stored
        ));
        assert!(matches!(
            append_entry(&store, &mut files, &e_small, &mut write_buf).expect("dup small"),
            WriteOutcome::Duplicate
        ));
        assert!(matches!(
            append_entry(&store, &mut files, &e_large, &mut write_buf).expect("write large"),
            WriteOutcome::Stored
        ));

        let w_small = Wanted { key: e_small.key, file: &file };
        let w_large = Wanted { key: e_large.key, file: &file };
        assert_eq!(w_small.get_from(&store).expect("hit small").bytes(), small.as_slice());
        assert_eq!(w_large.get_from(&store).expect("hit large").bytes(), large.as_slice());

        // Append torn trailing bytes to both files and verify reload truncates cleanly.
        write_all_at(&files.base.index, &[0xAB; 13], files.base.index_end).expect("torn index");
        write_all_at(&files.base.data, &[0xCD; 77], files.base.data_end).expect("unindexed data");
        let expected_index_end = files.base.index_end;
        let expected_data_end = files.base.data_end;
        drop(files);
        READER.with(|c| c.borrow_mut().open = None);

        let reloaded = Store::new(&dir.0, 64 << 20);
        let reloaded_files = load(&reloaded, &dir.0).expect("reload store");
        assert_eq!(reloaded_files.base.index_end, expected_index_end);
        assert_eq!(reloaded_files.base.data_end, expected_data_end);
        assert_eq!(w_small.get_from(&reloaded).expect("reloaded small").bytes(), small.as_slice());
        assert_eq!(w_large.get_from(&reloaded).expect("reloaded large").bytes(), large.as_slice());
    }

    #[test]
    fn reader_scratch_buffer_reused_and_outlier_not_retained() {
        let dir = TempDir::new("scratch");
        let store = Store::new(&dir.0, 64 << 20);
        let mut files = load(&store, &dir.0).expect("load store");
        let file = fake_file("G:\\data\\mips.rpf");

        let normal = vec![0x5Au8; 256 << 10];
        let outlier = vec![0xA5u8; RETAIN_CAP + 4096];
        let e_normal = make_entry(&file, 0x100, &normal);
        let e_outlier = make_entry(&file, 0x200, &outlier);
        let mut write_buf = Vec::new();
        append_entry(&store, &mut files, &e_normal, &mut write_buf).expect("write normal");
        append_entry(&store, &mut files, &e_outlier, &mut write_buf).expect("write outlier");

        let w_normal = Wanted { key: e_normal.key, file: &file };
        let first_ptr = {
            let s = w_normal.get_from(&store).expect("first read");
            assert_eq!(s.bytes(), normal.as_slice());
            s.record.as_ptr() as usize
        };
        let second_ptr = {
            let s = w_normal.get_from(&store).expect("second read");
            assert_eq!(s.bytes(), normal.as_slice());
            s.record.as_ptr() as usize
        };
        assert_eq!(first_ptr, second_ptr, "steady-state cache hits must reuse the scratch buffer");

        let w_outlier = Wanted { key: e_outlier.key, file: &file };
        {
            let s = w_outlier.get_from(&store).expect("outlier read");
            assert_eq!(s.bytes(), outlier.as_slice());
            assert!(s.record.len() > RETAIN_CAP);
        }
        // An oversized record must not displace the normal buffer. Archive
        // reads can use that same allocation on the next miss.
        assert_eq!(Scratch::read(4096).unwrap().as_ptr() as usize, first_ptr);
    }

    #[test]
    fn reader_recovers_after_transient_open_failure() {
        let dir = TempDir::new("recover");
        let store = Store::new(&dir.0, 16 << 20);
        let file = fake_file("G:\\data\\transient.rpf");
        let payload = vec![0x33u8; 4096];
        let entry = make_entry(&file, 0x400, &payload);
        let wanted = Wanted { key: entry.key, file: &file };

        // Before `data.bin` exists, `read` returns `NoReader` without permanently
        // poisoning the thread-local reader handle.
        let dummy_loc = Loc {
            segment: None,
            offset: HEADER,
            path_len: file.path.len() as u32,
            len: payload.len() as u32,
            crc: zlib_rs::crc32::crc32(0, &payload),
        };
        assert!(matches!(wanted.read(&store, &dummy_loc), Err(Unread::NoReader)));

        // Once the store is created, the same thread immediately succeeds.
        let mut files = load(&store, &dir.0).expect("load store");
        let mut write_buf = Vec::new();
        append_entry(&store, &mut files, &entry, &mut write_buf).expect("write entry");
        let stored = wanted.get_from(&store).expect("reader must recover and hit");
        assert_eq!(stored.bytes(), payload.as_slice());
    }

    #[test]
    fn corrupt_record_evicted_without_affecting_other_keys() {
        let dir = TempDir::new("corrupt");
        let store = Store::new(&dir.0, 16 << 20);
        let mut files = load(&store, &dir.0).expect("load store");
        let file = fake_file("G:\\data\\crc.rpf");

        let a = vec![0x11u8; 1024];
        let b = vec![0x22u8; 1024];
        let e_a = make_entry(&file, 0x10, &a);
        let e_b = make_entry(&file, 0x20, &b);
        let mut write_buf = Vec::new();
        append_entry(&store, &mut files, &e_a, &mut write_buf).expect("write a");
        append_entry(&store, &mut files, &e_b, &mut write_buf).expect("write b");

        // Flip one byte inside `a`'s payload.
        let loc_a = store.lookup(&e_a.key).unwrap();
        let payload_at = loc_a.offset + (RECORD_HEAD + loc_a.path_len as usize) as u64;
        write_all_at(&files.base.data, &[0xFF], payload_at).expect("corrupt a");

        let w_a = Wanted { key: e_a.key, file: &file };
        let w_b = Wanted { key: e_b.key, file: &file };
        assert!(w_a.get_from(&store).is_none());
        assert!(store.lookup(&e_a.key).is_none());
        assert_eq!(w_b.get_from(&store).expect("b intact").bytes(), b.as_slice());
    }

    #[test]
    fn warm_store_recovers_damaged_entry_until_decoder_identity_changes() {
        let dir = TempDir::new("warm-recovery");
        let file = fake_file("G:\\data\\warm.rpf");
        let entry = make_entry(&file, 0x100, &[0x42; 64]);
        let wanted = Wanted { key: entry.key, file: &file };
        let reopen = || {
            let store = Store::new(&dir.0, 16 << 20);
            let files = load(&store, &dir.0).expect("open store");
            (store, files)
        };
        let mut buf = Vec::new();
        {
            let (store, mut files) = reopen();
            append_entry(&store, &mut files, &entry, &mut buf).expect("seed entry");
            write_all_at(&files.base.data, &[0xff], files.base.data_end - 1).expect("damage payload");
        }
        {
            let (store, mut files) = reopen();
            assert!(store.lookup(&entry.key).is_some());
            assert!(wanted.get_from(&store).is_none());
            assert!(matches!(
                append_entry(&store, &mut files, &entry, &mut buf).expect("replace damaged entry"),
                WriteOutcome::Stored
            ));
        }
        READER.with(|c| c.borrow_mut().open = None);
        {
            let (store, files) = reopen();
            assert_eq!(wanted.get_from(&store).expect("replacement wins").bytes(), &[0x42; 64]);

            // Both files agree with each other but belong to a different decoder.
            let mut stale = identity();
            stale[0] ^= 1;
            for handle in [&files.base.data, &files.base.index] {
                write_all_at(handle, &stale, MAGIC.len() as u64).expect("change decoder identity");
            }
        }
        READER.with(|c| c.borrow_mut().open = None);
        let (store, files) = reopen();
        assert!(wanted.get_from(&store).is_none());
        assert_eq!(files.base.data.metadata().unwrap().len(), HEADER);
        assert_eq!(files.base.index.metadata().unwrap().len(), HEADER);
    }

    #[test]
    fn over_cap_skips_payload_crc_and_keeps_later_exact_fit() {
        let dir = TempDir::new("batch-cap");
        let file = fake_file("batch.rpf");
        let batch = [
            make_entry(&file, 0x100, &[1; 4096]),
            make_entry(&file, 0x200, &[7; 64]),
        ];
        let cap = HEADER + (RECORD_HEAD + file.path.len() + 64) as u64;
        let store = Store::new(&dir.0, cap);
        let mut files = load(&store, &dir.0).unwrap();
        append_batch(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new()).unwrap();
        assert_eq!(files.base.data_end, cap);
        assert_eq!(store.over_cap.load(Relaxed), 1);
        assert_eq!(store.checksummed_bytes.load(Relaxed), 64);
        assert_eq!(store.entries.load(Relaxed), 1);
        assert!(store.lookup(&batch[0].key).is_none());
        let hit = Wanted {
            key: batch[1].key,
            file: &file,
        };
        assert_eq!(hit.get_from(&store).unwrap().bytes(), &[7; 64]);
    }

    #[test]
    fn reads_legacy_format_one_with_unchanged_decoder_identity() {
        assert_eq!(FORMAT, 1);
        let mut hash = blake3::Hasher::new();
        hash.update(&1u32.to_le_bytes());
        for part in larp_formats::bcpack::IDENTITY {
            hash.update(&(part.len() as u64).to_le_bytes());
            hash.update(part);
        }
        hash.update(&[larp_formats::bcpack::old_bc7_reading() as u8]);
        let decoder = hash.finalize();
        assert_eq!(&identity(), decoder.as_bytes());

        // Build a v1 pair independently of the current writer and shard layout.
        let dir = TempDir::new("legacy");
        let file = fake_file("v1.rpf");
        let key = fake_key(&file, 0x1000, 4);
        let mut header = b"larp dstorage\0\0\0".to_vec();
        header.extend_from_slice(decoder.as_bytes());
        let mut data = header.clone();
        data.extend_from_slice(b"LDSR");
        data.extend_from_slice(&6u32.to_le_bytes());
        data.extend_from_slice(&key.0);
        data.extend_from_slice(b"v1.rpfabcd");
        let mut record = key.0.to_vec();
        record.extend_from_slice(&48u64.to_le_bytes());
        record.extend_from_slice(&6u32.to_le_bytes());
        record.extend_from_slice(&4u32.to_le_bytes());
        record.extend_from_slice(&zlib_rs::crc32::crc32(0, b"abcd").to_le_bytes());
        record.extend_from_slice(&zlib_rs::crc32::crc32(0, &record).to_le_bytes());
        header.extend_from_slice(&record);
        std::fs::write(dir.0.join("data.bin"), &data).unwrap();
        std::fs::write(dir.0.join("index.bin"), &header).unwrap();
        let store = Store::new(&dir.0, 1 << 20);
        let files = load(&store, &dir.0).unwrap();
        assert_eq!(files.base.data_end, data.len() as u64);
        assert_eq!(files.base.index_end, header.len() as u64);
        let wanted = Wanted { key, file: &file };
        assert_eq!(wanted.get_from(&store).unwrap().bytes(), b"abcd");
    }

    #[test]
    fn shard_writes_allow_unrelated_hits_and_stale_evictions_cannot_remove_replacements() {
        let dir = TempDir::new("shards");
        let file = fake_file("aligned.rpf");
        let store = Store::new(&dir.0, 1 << 20);
        let mut files = load(&store, &dir.0).unwrap();
        assert_eq!(store.index.len(), 16);
        let batch: Vec<_> = (0..16)
            .map(|shard| {
                let offset = (0..1024)
                    .map(|i| i * 65536)
                    .find(|&off| fake_key(&file, off, 64).shard() == shard)
                    .unwrap();
                make_entry(&file, offset, &[shard as u8; 64])
            })
            .collect();
        let mut write = Vec::new();
        let mut index = Vec::new();
        append_batch(&store, &mut files, &batch, &mut write, &mut index).unwrap();
        assert_eq!(store.entries.load(Relaxed), 16);
        let key = batch[1].key;
        let replacement = make_entry(
            &file,
            u64::from_le_bytes(key.0[24..32].try_into().unwrap()),
            &[9; 64],
        );
        let old = store.lookup(&key).unwrap();
        std::thread::scope(|scope| {
            let busy = store.index[0].write().unwrap();
            let (tx, rx) = std::sync::mpsc::channel();
            let store = &store;
            let file = &file;
            let files = &mut files;
            let prior = old.clone();
            scope.spawn(move || {
                let wanted = Wanted { key, file };
                assert_eq!(wanted.get_from(store).unwrap().bytes(), &[1; 64]);
                store.evict(&key, &prior);
                assert_eq!(store.entries.load(Relaxed), 15);
                append_batch(store, files, &[replacement], &mut write, &mut index).unwrap();
                tx.send(()).unwrap();
            });
            let progress = rx.recv_timeout(std::time::Duration::from_secs(5));
            drop(busy);
            progress.expect("unrelated shard blocked");
            store.evict(&key, &old);
        });
        assert_eq!(store.entries.load(Relaxed), 16);
        let wanted = Wanted { key, file: &file };
        assert_eq!(wanted.get_from(&store).unwrap().bytes(), &[9; 64]);
    }

    #[test]
    fn batches_stop_before_crossing_16_mib_and_drain_an_oversized_entry_alone() {
        let file = fake_file("batch.rpf");
        let mib = 1 << 20;
        let payload = vec![0; 16 * mib + 1];
        let mut queue: VecDeque<_> = [15 * mib, mib + 1, 15 * mib - 1, 16 * mib + 1, 1]
            .into_iter()
            .enumerate()
            .map(|(i, len)| make_entry(&file, i as u64, &payload[..len]))
            .collect();
        let mut batch = Vec::new();
        for expected in [&[15 * mib][..], &[mib + 1, 15 * mib - 1], &[16 * mib + 1], &[1]] {
            batch.clear();
            take_batch(&mut queue, &mut batch);
            assert_eq!(batch.iter().map(|entry| entry.bytes.data.len()).collect::<Vec<_>>(), expected);
        }
        assert!(queue.is_empty());
    }

    // Encode the original single-record v1 layout independently of append_batch,
    // append_entry (which calls it), Loc and the writer's size constants.
    fn legacy_files(batch: &[Entry]) -> (Vec<u8>, Vec<u8>) {
        let mut data = b"larp dstorage\0\0\0".to_vec();
        data.extend_from_slice(&identity());
        let mut index = data.clone();
        for entry in batch {
            let offset = data.len() as u64;
            let path_len = (entry.path.len() as u32).to_le_bytes();
            let bytes = &entry.bytes.data;
            data.extend_from_slice(b"LDSR");
            data.extend_from_slice(&path_len);
            data.extend_from_slice(&entry.key.0);
            data.extend_from_slice(entry.path.as_bytes());
            data.extend_from_slice(bytes);

            let mut record = entry.key.0.to_vec();
            record.extend_from_slice(&offset.to_le_bytes());
            record.extend_from_slice(&path_len);
            record.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            record.extend_from_slice(&zlib_rs::crc32::crc32(0, bytes).to_le_bytes());
            record.extend_from_slice(&zlib_rs::crc32::crc32(0, &record).to_le_bytes());
            index.extend_from_slice(&record);
        }
        (data, index)
    }

    #[test]
    fn grouped_records_match_single_writes_across_flushes() {
        let dir = TempDir::new("grouped");
        let single_dir = TempDir::new("single");
        let store = Store::new(&dir.0, 64 << 20);
        let single = Store::new(&single_dir.0, store.bcpack_cap);
        let mut files = load(&store, &dir.0).unwrap();
        let mut single_files = load(&single, &single_dir.0).unwrap();
        let file = fake_file("batch.rpf");
        let small = WRITE_MERGE_MAX;
        // Four headers put the fourth record over the group limit. Follow it with
        // a direct payload, then leave two small records for the final flush.
        let batch: Vec<_> = [small, small, small, small, small + 1, 17, 99]
            .into_iter()
            .enumerate()
            .map(|(i, len)| make_entry(&file, i as u64, &vec![i as u8; len]))
            .collect();
        append_batch(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new()).unwrap();
        let mut buf = Vec::new();
        for entry in &batch {
            append_entry(&single, &mut single_files, entry, &mut buf).unwrap();
        }
        drop(files);
        drop(single_files);
        let (data, index) = legacy_files(&batch);
        for (name, expected) in [("data.bin", data), ("index.bin", index)] {
            let grouped = std::fs::read(dir.0.join(name)).unwrap();
            let individual = std::fs::read(single_dir.0.join(name)).unwrap();
            assert!(grouped == expected, "{name} differs from v1");
            assert!(grouped == individual, "{name} differs");
        }

        let reopened = Store::new(&dir.0, store.bcpack_cap);
        let _files = load(&reopened, &dir.0).unwrap();
        for entry in &batch {
            let hit = Wanted {
                key: entry.key,
                file: &file,
            };
            assert_eq!(
                hit.get_from(&reopened).unwrap().bytes(),
                &entry.bytes.data[..]
            );
        }
    }

    #[test]
    fn exact_group_limit_direct_payload_and_oversized_header_preserve_offsets() {
        let dir = TempDir::new("group-limits");
        let store = Store::new(&dir.0, 64 << 20);
        let mut files = load(&store, &dir.0).unwrap();
        let file = fake_file("limit.rpf");
        let head = RECORD_HEAD + file.path.len();
        let long = fake_file(&"a".repeat(256 << 10));
        let mut batch: Vec<_> = (0..4)
            .map(|i| make_entry(&file, i, &vec![1; (64 << 10) - head]))
            .collect();
        batch.push(make_entry(&file, 4, &vec![2; 64 << 10]));
        batch.push(make_entry(&file, 5, &vec![3; (64 << 10) + 1]));
        batch.push(make_entry(&long, 6, &[4]));
        batch.push(make_entry(&file, 7, &[5]));
        let writes = RefCell::new(Vec::new());
        append_batch_with(
            &store, &mut files, &batch, &mut vec![99; 42], &mut Vec::new(),
            |_| 8 << 30,
            |file, bytes, at| {
                writes.borrow_mut().push((at, bytes.len()));
                write_all_at(file, bytes, at)
            },
        ).unwrap();
        let mut offset = HEADER;
        let mut expected = Vec::new();
        for len in [256 << 10, 2 * head + (64 << 10), (64 << 10) + 1, RECORD_HEAD + long.path.len() + 1, head + 1] {
            expected.push((offset, len));
            offset += len as u64;
        }
        expected.push((HEADER, batch.len() * INDEX_RECORD));
        assert_eq!(writes.into_inner(), expected);
        assert_eq!(files.base.data_end, offset);
        let (data, index) = legacy_files(&batch);
        assert_eq!(files.base.index_end, index.len() as u64);
        assert!(std::fs::read(dir.0.join("data.bin")).unwrap() == data);
        assert!(std::fs::read(dir.0.join("index.bin")).unwrap() == index);
        let mut queue = (0..33).map(|i| make_entry(&file, i, &[1])).collect();
        batch.clear();
        take_batch(&mut queue, &mut batch);
        assert_eq!((batch.len(), queue.len()), (32, 1));
    }

    #[test]
    fn partial_data_and_torn_index_writes_publish_nothing_and_reopen_only_complete_records() {
        let file = fake_file("failure.rpf");
        let batch: Vec<_> = [65536, 65536, 65536, 65536, 65537, 7]
            .into_iter()
            .enumerate()
            .map(|(i, len)| {
                let payload = vec![i as u8; len];
                make_entry(&file, i as u64, &payload)
            })
            .collect();
        // First group, second group through the header, direct payload,
        // final suffix, then index (one full record plus a torn one).
        for fail_at in 0..5 {
            let dir = TempDir::new("torn");
            let store = Store::new(&dir.0, 64 << 20);
            let mut files = load(&store, &dir.0).unwrap();
            let calls = std::cell::Cell::new(0);
            let result = append_batch_with(
                &store, &mut files, &batch, &mut Vec::new(), &mut Vec::new(),
                |_| 8 << 30,
                |f, bytes, at| {
                    let i = calls.get();
                    calls.set(i + 1);
                    if i == fail_at {
                        let partial = if i == 4 { INDEX_RECORD + 5 } else { bytes.len() / 2 };
                        write_all_at(f, &bytes[..partial], at)?;
                        return Err(std::io::ErrorKind::WriteZero.into());
                    }
                    write_all_at(f, bytes, at)
                },
            );
            assert!(result.is_err());
            assert_eq!(calls.get(), fail_at + 1);
            assert_eq!((files.base.data_end, files.base.index_end), (HEADER, HEADER));
            assert_eq!(store.zlib_bytes.load(Relaxed), 0);
            assert!(batch.iter().all(|entry| store.lookup(&entry.key).is_none()));
            drop(files);

            let reopened = Store::new(&dir.0, store.bcpack_cap);
            let files = load(&reopened, &dir.0).unwrap();
            let kept = usize::from(fail_at == 4);
            let (data, index) = legacy_files(&batch[..kept]);
            assert_eq!(reopened.zlib_bytes.load(Relaxed), 0);
            assert_eq!(reopened.bcpack_bytes.load(Relaxed), data.len() as u64);
            assert_eq!((files.base.data_end, files.base.index_end), (data.len() as u64, index.len() as u64));
            assert!(std::fs::read(dir.0.join("data.bin")).unwrap() == data);
            assert!(std::fs::read(dir.0.join("index.bin")).unwrap() == index);
            for (i, entry) in batch.iter().enumerate() {
                assert_eq!(reopened.lookup(&entry.key).is_some(), i < kept);
            }
        }
    }

    #[test]
    fn failed_group_write_leaves_the_index_untouched() {
        let dir = TempDir::new("group-error");
        let store = Store::new(&dir.0, 64 << 20);
        let mut files = load(&store, &dir.0).unwrap();
        files.base.data = std::fs::File::open(&store.data).unwrap(); // read-only
        let file = fake_file("batch.rpf");
        let batch = [
            make_entry(&file, 1, &[1; 17]),
            make_entry(&file, 2, &[2; 99]),
        ];
        let mut buf = Vec::new();
        assert!(append_batch(&store, &mut files, &batch, &mut buf, &mut Vec::new()).is_err());
        // Both records reached the same failed write.
        assert_eq!(buf.len(), 2 * (RECORD_HEAD + file.path.len()) + 17 + 99);
        assert_eq!((files.base.data_end, files.base.index_end), (HEADER, HEADER));
        assert_eq!(files.base.index.metadata().unwrap().len(), HEADER);
        assert!(batch.iter().all(|entry| store.lookup(&entry.key).is_none()));
    }

    #[test]
    fn large_batch_keeps_first_payload_and_skips_persisted_keys() {
        let dir = TempDir::new("dedup");
        let store = Store::new(&dir.0, 64 << 20);
        let mut files = load(&store, &dir.0).unwrap();
        let file = fake_file("batch.rpf");
        let mut write_buf = Vec::new();
        let mut index_buf = Vec::new();
        let existing = make_entry(&file, 0, &[99; 8]);
        append_batch(&store, &mut files, &[existing], &mut write_buf, &mut index_buf).unwrap();
        let mut batch: Vec<_> = (0..WRITE_BATCH_MAX)
            .map(|i| make_entry(&file, (i % 12) as u64, &[i as u8; 8]))
            .collect();
        // A unique final record exercises the highest batch bit through
        // both the FIFO write and shard publication.
        let last = WRITE_BATCH_MAX - 1;
        batch[last] = make_entry(&file, 12, &[77; 8]);
        append_batch(&store, &mut files, &batch, &mut write_buf, &mut index_buf).unwrap();
        assert_eq!(store.entries.load(Relaxed), 13);
        assert_eq!(files.base.index_end, HEADER + 13 * INDEX_RECORD as u64);
        let loc = store.lookup(&batch[last].key).unwrap();
        assert_eq!(loc.offset + loc.record_len(), files.base.data_end);
        for (i, entry) in batch.iter().take(12).enumerate() {
            let wanted = Wanted { key: entry.key, file: &file };
            let expected = if i == 0 { 99 } else { i as u8 };
            assert_eq!(wanted.get_from(&store).unwrap().bytes(), &[expected; 8]);
        }
    }

    #[test]
    fn batched_write_deduplicates_and_reloads_cleanly() {
        let dir = TempDir::new("batch");
        let store = Store::new(&dir.0, 64 << 20);
        let mut files = load(&store, &dir.0).expect("load store");
        let file = fake_file("G:\\data\\batch.rpf");

        let a: Vec<u8> = (0..8192u32).map(|i| (i * 13 & 0xff) as u8).collect();
        let b: Vec<u8> = (0..(WRITE_MERGE_MAX + 4096)).map(|i| (i * 29 & 0xff) as u8).collect();
        let batch = vec![
            make_entry(&file, 0x100, &a),
            make_entry(&file, 0x100, &a), // intra-batch duplicate
            make_entry(&file, 0x200, &b),
        ];
        let mut write_buf = Vec::new();
        let mut index_buf = Vec::new();
        append_batch(&store, &mut files, &batch, &mut write_buf, &mut index_buf).expect("append batch");
        assert_eq!(store.entries.load(Relaxed), 2);
        assert_eq!(files.base.index_end, HEADER + 2 * INDEX_RECORD as u64);

        let w_a = Wanted { key: batch[0].key, file: &file };
        let w_b = Wanted { key: batch[2].key, file: &file };
        assert_eq!(w_a.get_from(&store).expect("hit a").bytes(), a.as_slice());
        assert_eq!(w_b.get_from(&store).expect("hit b").bytes(), b.as_slice());

        // Reloading from disk must see the exact same two entries.
        drop(files);
        READER.with(|c| c.borrow_mut().open = None);
        let reloaded = Store::new(&dir.0, 64 << 20);
        let reloaded_files = load(&reloaded, &dir.0).expect("reload batched store");
        assert_eq!(reloaded_files.base.index_end, HEADER + 2 * INDEX_RECORD as u64);
        assert_eq!(w_a.get_from(&reloaded).expect("reloaded a").bytes(), a.as_slice());
        assert_eq!(w_b.get_from(&reloaded).expect("reloaded b").bytes(), b.as_slice());
    }

    #[test]
    fn streaming_index_load_spans_multiple_chunks() {
        let dir = TempDir::new("chunks");
        let count = INDEX_CHUNK_RECORDS + 37;
        let store = Store::new(&dir.0, 64 << 20);
        let mut files = load(&store, &dir.0).expect("load store");
        let file = fake_file("G:\\data\\many.rpf");
        let mut write_buf = Vec::new();
        let mut keys = Vec::with_capacity(count);
        for i in 0..count {
            let payload = [(i & 0xff) as u8; 64];
            let entry = make_entry(&file, (i as u64) * 64, &payload);
            keys.push(entry.key);
            append_entry(&store, &mut files, &entry, &mut write_buf).expect("write");
        }
        drop(files);
        READER.with(|c| c.borrow_mut().open = None);

        let reloaded = Store::new(&dir.0, 64 << 20);
        let _files = load(&reloaded, &dir.0).expect("reload store");
        assert_eq!(reloaded.entries.load(Relaxed), count as u64);
        for &idx in &[0, INDEX_CHUNK_RECORDS - 1, INDEX_CHUNK_RECORDS, count - 1] {
            let w = Wanted { key: keys[idx], file: &file };
            let got = w.get_from(&reloaded).expect("entry present");
            assert_eq!(got.bytes(), vec![(idx & 0xff) as u8; 64].as_slice());
        }
    }

}
