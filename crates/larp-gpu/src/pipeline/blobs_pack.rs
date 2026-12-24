// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from larp-more-better v0.6.3, pipeline/blobs_pack.rs.

//! Adapter for LMB's driver-scoped blobs.data and blobs.index.
//! The cache directory has already been selected for the adapter, driver,
//! capture mode and host. Never share a pack across those scopes.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use larp_pipeline::packfile::{PackfileOptions, PackfileStore, ReadOutcome, WriterHook};

use super::make;

#[path = "disk.rs"]
pub(crate) mod disk;

const PACK_NAME: &str = "blobs";
const SCOPE_DOMAIN: &[u8] = b"larp-gpu-blobs-pack-v1\0";

fn scope_digest(dir: &Path) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(SCOPE_DOMAIN);
    if let Some(leaf) = dir.file_name() {
        h.update(leaf.as_encoded_bytes());
    }
    *h.finalize().as_bytes()
}

fn key_for_name(name: &str) -> [u8; 32] {
    *blake3::hash(name.as_bytes()).as_bytes()
}

fn writer_policy() -> WriterHook {
    let current_bulk = Mutex::new(None);
    WriterHook(Arc::new(move || {
        make::sync_worker_priority(
            make::bulk_building(),
            &mut current_bulk.lock().unwrap_or_else(|e| e.into_inner()),
        );
    }))
}

struct BlobsPack {
    store: PackfileStore,
}

impl BlobsPack {
    fn open(dir: &Path, max_queue_bytes: u64) -> Option<Self> {
        let options = PackfileOptions {
            max_queue_bytes,
            writer_thread_name: Some("larp-blob-pack".to_owned()),
            before_batch: Some(writer_policy()),
            ..PackfileOptions::default()
        };
        match PackfileStore::open_with_options(dir, PACK_NAME, scope_digest(dir), options) {
            Ok(store) => {
                let st = store.open_stats();
                tracing::debug!(
                    dir = %dir.display(),
                    entries = st.live_entries,
                    data_mb = st.data_bytes >> 20,
                    rebuilt = st.rebuilt_index,
                    merged_shards = st.merged_shards,
                    read_only = store.is_read_only(),
                    "pipeline blobs: packfile opened"
                );
                Some(Self { store })
            }
            Err(error) => {
                tracing::warn!(%error, dir = %dir.display(),
                    "pipeline blobs: packfile open failed, using legacy files");
                None
            }
        }
    }

    fn contains(&self, name: &str) -> bool {
        self.store.contains(&key_for_name(name))
    }

    fn read(&self, name: &str) -> ReadOutcome {
        self.store.get_checked(&key_for_name(name))
    }

    fn write(&self, name: &str, blob: Arc<[u8]>, replace: bool, patience: Duration) -> bool {
        self.store
            .put_waiting(key_for_name(name), blob, replace, patience, || true)
    }

    fn promote(&self, name: &str, bytes: &[u8]) {
        // A concurrent replacement takes precedence. Copy the payload only
        // after the writer reserves queue space, without waiting for room.
        self.store
            .put_bytes_waiting(key_for_name(name), bytes, false, Duration::ZERO, || false);
    }

    fn invalidate(&self, name: &str) {
        self.store.delete(key_for_name(name));
    }

    fn flush(&self, timeout: Duration) -> bool {
        matches!(self.store.flush_timeout(timeout), Ok(true))
    }
}
