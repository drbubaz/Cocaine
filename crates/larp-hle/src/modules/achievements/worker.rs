// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later (862f596).
//! One lazy worker owns the store and toast queue. It sleeps indefinitely
//! between updates except for the one-shot import and toast deadlines.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use larp_gpu::overlay::Panel;

use super::{
    AchievementNotice, AchievementStore, AchievementsConfig, QUIET_IMPORT_WINDOW, ToastsMode,
    current_unix_secs, parse_progress_update, sound,
};

const HOLD: Duration = Duration::from_millis(4500);
const MENU_RETRY: Duration = Duration::from_millis(250);
const QUEUE_CAP: usize = 16;

#[derive(Default)]
struct Batch {
    updates: Vec<(u32, u8)>,
    indices: BTreeMap<u32, usize>,
    summary: bool,
}

impl Batch {
    // At most one entry per validated ID. Keep first-seen order across
    // concurrent reports, and never let a retry roll progress back.
    fn merge(&mut self, updates: Vec<(u32, u8)>) {
        for (id, pct) in updates {
            if let Some(&idx) = self.indices.get(&id) {
                self.updates[idx].1 = self.updates[idx].1.max(pct);
            } else {
                self.indices.insert(id, self.updates.len());
                self.updates.push((id, pct));
            }
        }
    }

    fn empty(&self) -> bool {
        !self.summary && self.updates.is_empty()
    }
}

#[derive(Default)]
struct Inbox {
    pending: Mutex<Batch>,
    ready: Condvar,
}

impl Inbox {
    fn next(&self, deadline: Option<Instant>) -> Batch {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        while pending.empty() {
            if let Some(until) = deadline {
                let Some(left) = until.checked_duration_since(Instant::now()) else {
                    break;
                };
                pending = self
                    .ready
                    .wait_timeout(pending, left)
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            } else {
                pending = self.ready.wait(pending).unwrap_or_else(|e| e.into_inner());
            }
        }
        std::mem::take(&mut *pending)
    }
}

static STARTED: OnceLock<bool> = OnceLock::new();

#[cfg(test)]
pub(in crate::modules) fn worker_started() -> bool {
    STARTED.get().is_some()
}

fn post(f: impl FnOnce(&mut Batch)) {
    static INBOX: OnceLock<Inbox> = OnceLock::new();
    let inbox = INBOX.get_or_init(Inbox::default);
    if !STARTED.get_or_init(|| {
        std::thread::Builder::new()
            .name("cocaine-achievements".into())
            .spawn(move || run(inbox))
            .map_err(|error| tracing::warn!(%error, "could not start achievement worker"))
            .is_ok()
    }) {
        return;
    }
    f(&mut inbox.pending.lock().unwrap_or_else(|e| e.into_inner()));
    inbox.ready.notify_one();
}

/// The caller already validated the POST URL and the body length. Only
/// numeric progress escapes the call, never guest pointers or credentials.
pub(in crate::modules) fn observe(body: &[u8]) {
    if let Some(updates) = parse_progress_update(body)
        && !updates.is_empty()
    {
        post(|pending| pending.merge(updates));
    }
}

pub(in crate::modules) fn show_summary() {
    post(|pending| pending.summary = true);
}

fn external_mod_active() -> bool {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleA;
    // LMB's known notifiers. Look up loaded modules only, so disabled or
    // failed mods never suppress the built-in toast.
    [
        c"achievements.dll",
        c"achievements-with-graphics.dll",
        c"local_achievements.dll",
        c"vicetrack.dll",
        c"rage9_ach_notifier.dll",
        c"meritline.dll",
    ]
    .iter()
    .any(|name| {
        // SAFETY: static NUL-terminated ASCII name. No handle is retained.
        unsafe { !GetModuleHandleA(name.as_ptr().cast()).is_null() }
    })
}

fn save(store: &AchievementStore) -> std::io::Result<()> {
    use std::io::Write as _;
    let Some(path) = &store.json_path else {
        return Ok(());
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // The sibling achievements.txt belongs to third-party mods. Import it
    // read-only, and atomically replace only our own schema-v1 store.
    let tmp = path.with_extension(format!("json.{}.new", std::process::id()));
    let mut file = std::fs::File::create_new(&tmp)?;
    let result = (|| {
        file.write_all(store.serialize_json().as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(tmp);
    }
    result
}

fn enqueue(queue: &mut VecDeque<AchievementNotice>, notice: AchievementNotice) {
    // Don't show stale progress after an unlock or queue repeated summaries.
    queue.retain(|n| n.id != notice.id);
    if queue.len() == QUEUE_CAP {
        queue.pop_front();
    }
    queue.push_back(notice);
}

fn run(inbox: &Inbox) {
    let mut store = AchievementStore::load_for_title(&crate::runtime::title());
    let cfg = AchievementsConfig {
        toasts: match std::env::var("LARP_ACHIEVEMENT_TOASTS").as_deref() {
            Ok("off" | "0") => ToastsMode::Off,
            Ok("on" | "1") => ToastsMode::On,
            _ => ToastsMode::Auto,
        },
        progress_toasts: std::env::var("LARP_ACHIEVEMENT_PROGRESS").as_deref() == Ok("1"),
    };
    let volume = std::env::var("LARP_ACHIEVEMENT_VOLUME")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
        .unwrap_or(50)
        .min(100);
    let paths: Vec<_> = store
        .json_path
        .iter()
        .filter_map(|path| path.parent())
        .flat_map(|dir| dir.ancestors().take(2))
        .map(|dir| dir.join("achievement-sound.wav"))
        .collect();
    let overrides: Vec<_> = paths.iter().map(|p| p.as_path()).collect();

    let mut queue = VecDeque::with_capacity(QUEUE_CAP);
    let mut active = None;
    let mut deadline = None;
    loop {
        let batch = inbox.next(deadline);
        let now = Instant::now();
        let mut dirty = store.maybe_finish_quiet_window(now);
        if !batch.updates.is_empty() {
            let outcome = store.apply_updates(
                &batch.updates,
                now,
                current_unix_secs(),
                &cfg,
                external_mod_active(),
            );
            dirty |= outcome.dirty;
            for notice in outcome.notices {
                enqueue(&mut queue, notice);
            }
        }
        if batch.summary {
            enqueue(&mut queue, store.summary());
        }
        if dirty && let Err(error) = save(&store) {
            tracing::warn!(%error, "could not save achievement progress");
        }

        let now = Instant::now();
        if active.as_ref().is_some_and(|(until, _)| *until <= now) {
            active = None; // dropping the guard only hides its own generation
        }
        if active.is_none()
            && let Some(next) = queue.front()
            && let Some(guard) = Panel::try_show_achievement(
                next.heading,
                &next.title,
                &next.badge,
                next.tier.is_rare(),
            )
        {
            active = Some((Instant::now() + HOLD, guard));
            if next.chime && volume > 0 {
                sound::play_chime(next.tier, volume, &overrides);
            }
            queue.pop_front();
        }
        deadline = active
            .as_ref()
            .map(|(until, _)| *until)
            .or_else(|| (!queue.is_empty()).then(|| Instant::now() + MENU_RETRY));
        if !store.seeded_quiet_import
            && let Some(start) = store.quiet_window_started
        {
            let end = start + QUIET_IMPORT_WINDOW;
            deadline = Some(deadline.map_or(end, |d| d.min(end)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::achievements::{Title, catalog::Catalog};

    #[test]
    fn reports_coalesce_without_reordering_or_regressing() {
        let mut batch = Batch::default();
        batch.merge(vec![(3, 20), (1, 100), (3, 80)]);
        batch.merge(vec![(3, 30), (1, 50), (7, 10)]);
        assert_eq!(batch.updates, [(3, 80), (1, 100), (7, 10)]);
        assert_eq!(batch.indices.len(), 3);
    }

    #[test]
    fn fifo_is_bounded_and_unlock_supersedes_pending_progress() {
        let catalog = Catalog::builtin_primary();
        let mut queue = VecDeque::with_capacity(QUEUE_CAP);
        for id in 1..=QUEUE_CAP as u32 + 1 {
            enqueue(
                &mut queue,
                AchievementNotice::progress(catalog.resolve(id), 50),
            );
        }
        assert_eq!(queue.len(), QUEUE_CAP);
        assert_eq!(queue.front().unwrap().id, 2);
        assert_eq!(queue.front().unwrap().title, "Secret achievement");
        assert!(!queue.front().unwrap().chime);
        enqueue(&mut queue, AchievementNotice::unlock(catalog.resolve(2)));
        assert_eq!(queue.len(), QUEUE_CAP);
        assert_eq!(queue.front().unwrap().id, 3);
        assert_eq!(queue.back().unwrap().id, 2);
        assert!(queue.back().unwrap().chime);
    }

    #[test]
    fn quiet_deadline_persists_without_a_second_post_and_leaves_mod_file_intact() {
        let dir = std::env::temp_dir().join(format!("cocaine-quiet-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let txt = dir.join("achievements.txt");
        std::fs::write(&txt, "1\t100\n# external\n").unwrap();
        let title = Title {
            id: 0x7952_987a,
            storage: dir.join("storage"),
            ..Default::default()
        };
        let mut store = AchievementStore::load_for_title(&title);
        let now = Instant::now();
        let cfg = AchievementsConfig::default();
        let first = store.apply_updates(&[(2, 100)], now, 1, &cfg, false);
        assert!(first.notices.is_empty());
        save(&store).unwrap();
        assert!(store.maybe_finish_quiet_window(now + QUIET_IMPORT_WINDOW));
        save(&store).unwrap();
        let mut loaded = AchievementStore::load_for_title(&title);
        assert!(loaded.seeded_quiet_import);
        let live = loaded.apply_updates(&[(1, 100), (2, 100), (3, 100)], now, 2, &cfg, false);
        assert_eq!(live.notices.len(), 1);
        assert_eq!(live.notices[0].id, 3);
        assert_eq!(
            std::fs::read_to_string(txt).unwrap(),
            "1\t100\n# external\n"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
