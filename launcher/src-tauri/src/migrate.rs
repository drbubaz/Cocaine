use std::{
    env, fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{bindings, config::Config};

const DEFAULT_TITLE: &str = "7952987A";

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VodkaImportOptions {
    pub saves: bool,
    #[serde(default)]
    pub mods: bool,
    pub settings: bool,
    pub bindings: bool,
    pub launcher_options: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VodkaProfilePreview {
    pub found: bool,
    pub auto_detected: bool,
    pub source_dir: PathBuf,
    pub data_dir: PathBuf,
    pub same_as_current: bool,
    pub save_slots: usize,
    pub save_files: usize,
    pub save_bytes: u64,
    /// When the last save there was written; 0 without saves.
    pub save_newest_unix: u64,
    pub mod_names: Vec<String>,
    pub mod_dirs: Vec<String>,
    pub has_settings_ini: bool,
    pub has_bindings_ini: bool,
    pub bindings_path: Option<PathBuf>,
    pub has_launcher_config: bool,
    pub detected_game_dir: Option<String>,
    pub detected_cache_dir: Option<String>,
    pub detected_options_summary: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VodkaImportReport {
    pub files_copied: u64,
    pub backup_path: PathBuf,
    pub imported_sections: Vec<String>,
    /// What the player should know beside what was imported.
    pub notes: Vec<String>,
    pub config: Config,
}

/// The folders a Cocaine 1 or VODKA profile, or its mods, can be in.
fn profile_roots() -> Vec<PathBuf> {
    let beside = env::current_exe().ok().and_then(|exe| exe.parent()?.parent().map(Path::to_path_buf));
    let desktop = env::var_os("USERPROFILE").map(|home| PathBuf::from(home).join("Desktop"));
    let mut roots = Vec::new();
    for dir in [beside, desktop].into_iter().flatten() {
        // The plain name first: it wins when nothing else tells two folders apart.
        roots.push(dir.join("Cocaine"));
        for port in folders_in(&dir).into_iter().filter(|dir| is_port_folder(dir)) {
            let inner = folders_in(&port);
            roots.push(port);
            roots.extend(inner.into_iter().filter(|dir| {
                dir.join("launcher-config.json").is_file() || dir.join("vodka.exe").is_file()
            }));
        }
    }
    let app_folder = |key: &str, name: &str| env::var_os(key).map(|dir| PathBuf::from(dir).join(name));
    roots.extend(app_folder("APPDATA", "app.skuza.vodka"));
    roots.extend(app_folder("LOCALAPPDATA", "COCAINE"));
    roots.push(PathBuf::from("F:/UserData/vodka-launcher"));
    let mut seen = std::collections::HashSet::new();
    roots.retain(|dir| dir.is_dir() && seen.insert(canonical_or_owned(dir)));
    roots
}

fn folders_in(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .map(|entry| entry.path())
        .collect();
    found.sort();
    found
}

fn is_port_folder(dir: &Path) -> bool {
    let name = dir.file_name().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
    name.contains("cocaine") || name.contains("vodka")
}

/// This launcher's own profile, which is never a source.
#[derive(Clone, Copy)]
struct Own<'a> {
    base: &'a Path,
    data: &'a Path,
}

impl Own<'_> {
    fn is(&self, layout: &Layout) -> bool {
        canonical_or_owned(&layout.root) == canonical_or_owned(self.base)
            || canonical_or_owned(&layout.data_dir) == canonical_or_owned(self.data)
    }
}

/// The profile to offer: the one played last. Going by folder name alone offered a
/// Cocaine 1 folder without saves although the saves were in VODKA's own profile.
fn best_layout(roots: &[PathBuf], own: Own) -> Option<Layout> {
    let layouts: Vec<Layout> = roots.iter().map(|root| resolve_layout(root)).filter(|l| !own.is(l)).collect();
    let mut best: Option<(SystemTime, &Layout)> = None;
    for layout in &layouts {
        if let Some(time) = newest_save(&layout.data_dir)
            && best.is_none_or(|(newest, _)| time > newest)
        {
            best = Some((time, layout));
        }
    }
    best.map(|(_, layout)| layout)
        .or_else(|| layouts.iter().find(|layout| layout.config.is_some()))
        .or_else(|| layouts.first())
        .cloned()
}

fn canonical_or_owned(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_owned())
}

#[derive(Clone, Debug)]
struct Layout {
    root: PathBuf,
    data_dir: PathBuf,
    config: Option<Config>,
    /// Cocaine 1's extra mods folder (`paths.modsDir`), which `Config` does not have.
    extra_mods: Option<PathBuf>,
}

/// Reads the launcher-config.json of another version. One value this version cannot read
/// must not hide the rest: with it the old data folder was lost, and with that the saves.
fn read_config(root: &Path) -> (Option<Config>, Option<PathBuf>) {
    let Some(json) = fs::read(root.join("launcher-config.json")).ok().and_then(|bytes| {
        let text = String::from_utf8(bytes).ok()?;
        serde_json::from_str::<serde_json::Value>(text.trim_start_matches('\u{feff}')).ok()
    }) else {
        return (None, None);
    };
    let extra = json
        .pointer("/paths/modsDir")
        .and_then(|dir| dir.as_str())
        .filter(|dir| !dir.trim().is_empty())
        .map(|dir| root.join(dir));
    let config = serde_json::from_value::<Config>(json.clone()).ok().or_else(|| {
        let mut readable = serde_json::Map::new();
        for section in ["paths", "launch"] {
            let mut kept = serde_json::Map::new();
            for (key, value) in json.get(section).and_then(|s| s.as_object()).into_iter().flatten() {
                let alone = serde_json::json!({ section: { key.as_str(): value } });
                if serde_json::from_value::<Config>(alone).is_ok() {
                    kept.insert(key.clone(), value.clone());
                }
            }
            readable.insert(section.to_owned(), kept.into());
        }
        serde_json::from_value(readable.into()).ok()
    });
    (config, extra)
}

/// Resolves a profile from its root (with `launcher-config.json` or `data\`), or from its
/// `data`, `7952987A` or `saves` folder. Of several data folders, the one played last.
fn resolve_layout(input: &Path) -> Layout {
    let (config, extra_mods) = read_config(input);
    let named = |dir: &Path, name: &str| dir.file_name().is_some_and(|n| n.eq_ignore_ascii_case(name));
    let mut data_dirs = Vec::new();
    if let Some(config) = &config
        && !config.paths.data_dir.as_os_str().is_empty()
    {
        data_dirs.push(input.join(&config.paths.data_dir));
    }
    data_dirs.push(input.join("data"));
    if input.join(DEFAULT_TITLE).is_dir() {
        data_dirs.push(input.to_owned());
    }
    let title = if named(input, "saves") { input.parent() } else { Some(input) };
    if let Some(title) = title.filter(|dir| named(dir, DEFAULT_TITLE)) {
        data_dirs.extend(title.parent().map(Path::to_owned));
    }
    let mut played: Option<(SystemTime, &PathBuf)> = None;
    for dir in &data_dirs {
        if let Some(time) = newest_save(dir)
            && played.is_none_or(|(newest, _)| time > newest)
        {
            played = Some((time, dir));
        }
    }
    let data_dir = played
        .map(|(_, dir)| dir)
        .or_else(|| data_dirs.iter().find(|dir| dir.is_dir()))
        .cloned()
        .unwrap_or_else(|| input.join("data"));
    Layout { root: input.to_owned(), data_dir, config, extra_mods }
}

/// The profile at `source`. If it holds no saves (the program's folder was picked while the
/// profile is in AppData), the saves are taken from the profile that was played last.
fn source_layout(source: &Path, roots: &[PathBuf], own: Own) -> Layout {
    let mut layout = resolve_layout(source);
    if !own.is(&layout)
        && newest_save(&layout.data_dir).is_none()
        && let Some(played) = best_layout(roots, own).filter(|l| newest_save(&l.data_dir).is_some())
    {
        layout.data_dir = played.data_dir;
        layout.config = layout.config.or(played.config);
    }
    layout
}

/// When the last save under `data_dir` was written; `None` without saves.
fn newest_save(data_dir: &Path) -> Option<SystemTime> {
    fn newest(dir: &Path) -> Option<SystemTime> {
        fs::read_dir(dir)
            .ok()?
            .flatten()
            .filter_map(|entry| {
                let kind = entry.file_type().ok()?;
                if kind.is_dir() {
                    newest(&entry.path())
                } else if kind.is_file() {
                    entry.metadata().ok()?.modified().ok()
                } else {
                    None
                }
            })
            .max()
    }
    title_dirs(data_dir)
        .iter()
        .filter_map(|title| newest(&data_dir.join(title).join("saves")))
        .max()
}

/// Puts a copy of `from` in place of `title\sub`. The save it replaces stays beside it as
/// `sub-backup-<time>`, which the launcher can restore. Copied over each other, the two would mix:
/// the game takes the highest version of each save, so a few minutes played here hid the old saves.
fn replace_folder(from: &Path, title: &Path, sub: &str) -> Result<u64> {
    let target = title.join(sub);
    let stage = title.join(format!(".{sub}-import"));
    if stage.exists() {
        fs::remove_dir_all(&stage).with_context(|| format!("Clearing {}", stage.display()))?;
    }
    let copied = match copy_tree_clean(from, &stage) {
        Ok(copied) => copied,
        Err(error) => {
            let _ = fs::remove_dir_all(&stage);
            return Err(error);
        }
    };
    let mut backup = None;
    if target.exists() {
        let stamp = timestamp_slug();
        let mut dir = title.join(format!("{sub}-backup-{stamp}"));
        let mut n = 1u32;
        while dir.exists() {
            dir = title.join(format!("{sub}-backup-{stamp}-{n}"));
            n += 1;
        }
        fs::rename(&target, &dir).with_context(|| format!("Backing up {}", target.display()))?;
        backup = Some(dir);
    }
    if let Err(error) = fs::rename(&stage, &target) {
        if let Some(dir) = backup {
            fs::rename(&dir, &target).with_context(|| format!("The previous saves are in {}", dir.display()))?;
        }
        return Err(error).with_context(|| format!("Installing {}", target.display()));
    }
    Ok(copied)
}

/// More than this is not a mods folder but, say, Downloads.
const MAX_MOD_FILES: usize = 5000;

/// The mods folders of a profile, in the order Cocaine 1 reads them.
fn mods_folders(layout: &Layout) -> Vec<PathBuf> {
    let exe = layout.config.as_ref().map(|c| &c.paths.larp_exe).filter(|exe| !exe.as_os_str().is_empty());
    let mut dirs: Vec<PathBuf> = layout.extra_mods.iter().cloned().collect();
    dirs.push(layout.root.join("mods"));
    dirs.extend(exe.and_then(|exe| layout.root.join(exe).parent().map(|dir| dir.join("mods"))));
    dirs.push(layout.data_dir.join("titles").join(DEFAULT_TITLE).join("mods"));
    if layout.root.file_name().is_some_and(|name| name.eq_ignore_ascii_case("mods")) {
        dirs.push(layout.root.clone());
    }
    dirs
}

/// One file to copy, and where to below `mods\`.
#[derive(Clone, Debug)]
struct ModFile {
    from: PathBuf,
    to: PathBuf,
    /// The `.dll` or `.asi` name, for a mod rather than a file that belongs to one.
    name: Option<String>,
}

/// Every file of the mods folder `dir`, so that a mod finds its own files again. Empty when
/// it holds no mod, or is not a folder of mods.
fn mod_files_of(dir: &Path) -> Vec<ModFile> {
    let holds_program = ["cocaine.exe", "vodka.exe", "larp.exe", crate::config::GAME_EXE]
        .iter()
        .any(|exe| dir.join(exe).exists());
    if holds_program {
        return Vec::new();
    }
    let mut files = Vec::new();
    let mut pending = vec![(PathBuf::new(), 0usize)];
    while let Some((rel, depth)) = pending.pop() {
        for entry in fs::read_dir(dir.join(&rel)).into_iter().flatten().flatten() {
            let Ok(kind) = entry.file_type() else { continue };
            let name = entry.file_name().to_string_lossy().into_owned();
            let to = rel.join(entry.file_name());
            if kind.is_dir() {
                if depth < 16 && !(depth == 0 && name.eq_ignore_ascii_case(larp_modman::REMOVED_DIR)) {
                    pending.push((to, depth + 1));
                }
                continue;
            }
            if !kind.is_file() || (depth == 0 && name.eq_ignore_ascii_case(larp_modman::OFF_MARKER)) {
                continue;
            }
            // Cocaine 1 turns a mod off by its name (`Name.dll.off`), this version by its folder.
            let parked = name
                .rsplit_once('.')
                .filter(|(base, end)| {
                    ["off", "disabled"].iter().any(|off| end.eq_ignore_ascii_case(off))
                        && larp_modman::mod_kind(Path::new(base)).is_some()
                })
                .map(|(base, _)| base.to_owned());
            let is_mod = larp_modman::mod_kind(Path::new(&name)).is_some();
            files.push(match parked {
                Some(base) => ModFile {
                    from: entry.path(),
                    to: Path::new(larp_modman::DISABLED_DIR).join(&rel).join(&base),
                    name: Some(base),
                },
                None => ModFile { from: entry.path(), to, name: is_mod.then_some(name) },
            });
            if files.len() > MAX_MOD_FILES {
                return Vec::new();
            }
        }
    }
    if files.iter().all(|file| file.name.is_none()) {
        return Vec::new();
    }
    files.sort_by(|a, b| a.to.cmp(&b.to));
    files
}

/// The mods of `layout`; when it has none, those of the first other profile that has some.
/// With them, the folders they are in.
fn find_mods(layout: &Layout, roots: &[PathBuf], own: Own, target: Option<&Path>) -> (Vec<PathBuf>, Vec<ModFile>) {
    let others = roots.iter().map(|root| resolve_layout(root)).filter(|other| !own.is(other));
    for source in std::iter::once(layout.clone()).chain(others) {
        let mut seen: std::collections::HashSet<PathBuf> = target.map(canonical_or_owned).into_iter().collect();
        let (mut dirs, mut files) = (Vec::new(), Vec::new());
        for dir in mods_folders(&source) {
            if dir.is_dir() && seen.insert(canonical_or_owned(&dir)) {
                let found = mod_files_of(&dir);
                if !found.is_empty() {
                    dirs.push(dir);
                    files.extend(found);
                }
            }
        }
        if !files.is_empty() {
            return (dirs, files);
        }
    }
    (Vec::new(), Vec::new())
}

fn mod_names(files: &[ModFile]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for name in files.iter().filter_map(|file| file.name.as_ref()) {
        if !names.iter().any(|known| known.eq_ignore_ascii_case(name)) {
            names.push(name.clone());
        }
    }
    names
}

/// The mods folder beside this version's cocaine.exe.
fn own_mods_dir(config: &Config) -> Result<PathBuf> {
    Ok(crate::process::runtime_dir(&config.paths.larp_exe)?.join("mods"))
}

fn same_content(a: &Path, b: &Path) -> bool {
    let size = |path: &Path| fs::metadata(path).map(|meta| meta.len()).ok();
    size(a) == size(b) && matches!((fs::read(a), fs::read(b)), (Ok(a), Ok(b)) if a == b)
}

#[derive(Debug, Default)]
struct ModsCopied {
    files: u64,
    mods: Vec<String>,
    /// Installed here already, the same file.
    present: Vec<String>,
    /// Installed here already in another version, which stays.
    kept: Vec<String>,
}

/// Copies `files` into `target`. Nothing there is ever overwritten.
fn copy_mods(files: &[ModFile], target: &Path) -> Result<ModsCopied> {
    for dir in [target.to_owned(), canonical_or_owned(target.parent().unwrap_or(target))] {
        ensure!(
            larp_modman::game_folder_of(&dir).is_none(),
            "cocaine.exe is inside the game folder, where Cocaine never writes"
        );
    }
    fs::create_dir_all(target).with_context(|| format!("Creating {}", target.display()))?;
    let installed = larp_modman::list(target).with_context(|| format!("Reading {}", target.display()))?;
    let mut done = ModsCopied::default();
    let mut taken = std::collections::HashSet::new();
    for file in files {
        if let Some(name) = &file.name {
            // Of two mods with one name, Cocaine 1 loads the first.
            if !taken.insert(name.to_ascii_lowercase()) {
                continue;
            }
            if let Some(here) = installed.iter().find(|entry| entry.name.eq_ignore_ascii_case(name)) {
                let list = if same_content(&file.from, &here.path) { &mut done.present } else { &mut done.kept };
                list.push(name.clone());
                continue;
            }
        }
        let to = target.join(&file.to);
        if to.exists() {
            continue;
        }
        if let Some(parent) = to.parent() {
            fs::create_dir_all(parent).with_context(|| format!("Creating {}", parent.display()))?;
        }
        let mut part = to.clone().into_os_string();
        part.push(".part");
        let part = PathBuf::from(part);
        if let Err(error) = fs::copy(&file.from, &part).and_then(|_| fs::rename(&part, &to)) {
            let _ = fs::remove_file(&part);
            return Err(error).with_context(|| format!("Copying {}", file.from.display()));
        }
        done.files += 1;
        done.mods.extend(file.name.clone());
    }
    Ok(done)
}

fn title_dirs(data_dir: &Path) -> Vec<String> {
    let mut names = Vec::new();
    if let Ok(entries) = fs::read_dir(data_dir) {
        for entry in entries.flatten() {
            if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !name.starts_with("backup-") && !name.starts_with("saves-backup-") && !name.starts_with("saves-auto-") && name != "titles" {
                    names.push(name);
                }
            }
        }
    }
    if names.is_empty() && data_dir.join(DEFAULT_TITLE).is_dir() {
        names.push(DEFAULT_TITLE.to_owned());
    }
    names.sort();
    names
}

fn count_tree_stats(dir: &Path) -> (usize, usize, u64) {
    let mut slots = 0usize;
    let mut files = 0usize;
    let mut bytes = 0u64;
    let Ok(entries) = fs::read_dir(dir) else {
        return (0, 0, 0);
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("SARC") {
            slots += 1;
        }
        let path = entry.path();
        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            let (s, f, b) = count_tree_stats(&path);
            slots += s;
            files += f;
            bytes += b;
        } else if let Ok(meta) = entry.metadata() {
            files += 1;
            bytes += meta.len();
        }
    }
    (slots, files, bytes)
}

fn locate_bindings_ini(
    source_dir: &Path,
    data_dir: &Path,
    vodka_cfg: Option<&Config>,
) -> Option<PathBuf> {
    if let Some(cfg) = vodka_cfg {
        if !cfg.paths.bindings.as_os_str().is_empty() && cfg.paths.bindings.is_file() {
            return Some(cfg.paths.bindings.clone());
        }
        if !cfg.paths.game_dir.as_os_str().is_empty() {
            let in_game = cfg.paths.game_dir.join("bindings.ini");
            if in_game.is_file() {
                return Some(in_game);
            }
        }
    }
    for candidate in [source_dir.join("bindings.ini"), data_dir.join("bindings.ini")] {
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn summarize_launch_options(cfg: &Config) -> String {
    let l = &cfg.launch;
    let mut parts = Vec::new();
    parts.push(if l.console == "series-x" {
        "Series X".to_owned()
    } else {
        "Series S".to_owned()
    });
    if l.resolution != "default" && !l.resolution.is_empty() {
        parts.push(l.resolution.clone());
    }
    if l.ultrawide {
        parts.push("Ultrawide".to_owned());
    }
    if let Some(mb) = l.mip_bias {
        parts.push(format!("Mip Bias {mb:.1}"));
    }
    if let Some(km) = l.kept_mips_mb {
        parts.push(format!("Mip Cache {km} MB"));
    }
    parts.push(format!("{} workers", l.subrender_workers));
    parts.join(" · ")
}

/// Inspects a VODKA profile folder (read-only) and returns a preview of everything available to import.
pub fn inspect_vodka_profile(
    cocaine_base: &Path,
    config: &Config,
    custom_dir: Option<&Path>,
) -> VodkaProfilePreview {
    inspect(cocaine_base, config, custom_dir, &profile_roots())
}

fn inspect(cocaine_base: &Path, config: &Config, custom_dir: Option<&Path>, roots: &[PathBuf]) -> VodkaProfilePreview {
    let auto_detected = custom_dir.is_none();
    let own_data = own_data_dir(cocaine_base, config);
    let own = Own { base: cocaine_base, data: &own_data };
    let candidate = custom_dir
        .map(Path::to_owned)
        .or_else(|| best_layout(roots, own).map(|layout| layout.root))
        .unwrap_or_default();

    if candidate.as_os_str().is_empty() || !candidate.is_dir() {
        return VodkaProfilePreview {
            found: false,
            auto_detected,
            source_dir: candidate,
            data_dir: PathBuf::new(),
            same_as_current: false,
            save_slots: 0,
            save_files: 0,
            save_bytes: 0,
            save_newest_unix: 0,
            mod_names: Vec::new(),
            mod_dirs: Vec::new(),
            has_settings_ini: false,
            has_bindings_ini: false,
            bindings_path: None,
            has_launcher_config: false,
            detected_game_dir: None,
            detected_cache_dir: None,
            detected_options_summary: String::new(),
        };
    }

    let layout = source_layout(&candidate, roots, own);
    let same_as_current = own.is(&layout);
    let (_, mods) = if same_as_current {
        Default::default()
    } else {
        find_mods(&layout, roots, own, own_mods_dir(config).ok().as_deref())
    };
    let mod_dirs = {
        let mut dirs: Vec<String> = Vec::new();
        for dir in mods.iter().filter(|m| m.name.is_some()).filter_map(|m| m.from.parent()) {
            let dir = dir.to_string_lossy().into_owned();
            if !dirs.contains(&dir) {
                dirs.push(dir);
            }
        }
        dirs
    };
    let Layout { root: source_dir, data_dir, config: vodka_cfg, .. } = layout;
    let newest = newest_save(&data_dir);
    let has_saves = newest.is_some();
    let save_newest_unix = newest
        .and_then(|time| time.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map_or(0, |time| time.as_secs());

    let mut save_slots = 0usize;
    let mut save_files = 0usize;
    let mut save_bytes = 0u64;
    let mut has_settings_ini = false;

    for title in title_dirs(&data_dir) {
        let tdir = data_dir.join(&title);
        for sub in ["saves", "storage"] {
            let sub_path = tdir.join(sub);
            if has_saves && sub_path.is_dir() {
                let (s, f, b) = count_tree_stats(&sub_path);
                save_slots += s;
                save_files += f;
                save_bytes += b;
            }
        }
        if tdir.join("settings.ini").is_file() {
            has_settings_ini = true;
        }
    }

    let bindings_path = locate_bindings_ini(&source_dir, &data_dir, vodka_cfg.as_ref());
    let has_bindings_ini = bindings_path.is_some();
    let has_launcher_config = vodka_cfg.is_some();
    let detected_game_dir = vodka_cfg
        .as_ref()
        .filter(|c| !c.paths.game_dir.as_os_str().is_empty())
        .map(|c| c.paths.game_dir.to_string_lossy().into_owned());
    let detected_cache_dir = vodka_cfg
        .as_ref()
        .filter(|c| !c.paths.cache_dir.as_os_str().is_empty())
        .map(|c| c.paths.cache_dir.to_string_lossy().into_owned());
    let detected_options_summary = vodka_cfg
        .as_ref()
        .map(summarize_launch_options)
        .unwrap_or_default();

    let found = !same_as_current
        && (save_files > 0 || !mods.is_empty() || has_settings_ini || has_bindings_ini || has_launcher_config);

    VodkaProfilePreview {
        found,
        auto_detected,
        source_dir,
        data_dir,
        same_as_current,
        save_slots,
        save_files,
        save_bytes,
        save_newest_unix,
        mod_names: mod_names(&mods),
        mod_dirs,
        has_settings_ini,
        has_bindings_ini,
        bindings_path,
        has_launcher_config,
        detected_game_dir,
        detected_cache_dir,
        detected_options_summary,
    }
}

fn copy_tree_clean(from: &Path, to: &Path) -> Result<u64> {
    fs::create_dir_all(to)
        .with_context(|| format!("Creating directory {}", to.display()))?;
    let mut copied = 0u64;
    for entry in fs::read_dir(from)
        .with_context(|| format!("Reading directory {}", from.display()))?
    {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with("backup-") || name_str.starts_with("saves-backup-") || name_str.starts_with("saves-auto-") {
            continue;
        }
        let target = to.join(&name);
        if entry.file_type()?.is_dir() {
            copied += copy_tree_clean(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), &target).with_context(|| {
                format!("Copying {} to {}", entry.path().display(), target.display())
            })?;
            copied += 1;
        }
    }
    Ok(copied)
}

fn timestamp_slug() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    // Convert Unix seconds into readable UTC YYYYMMDD-HHMMSS without external crates.
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    // Civil date from days since 1970-01-01 (Howard Hinnant algorithm).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}{m:02}{d:02}-{hh:02}{mm:02}{ss:02}")
}

fn own_data_dir(base: &Path, config: &Config) -> PathBuf {
    if config.paths.data_dir.as_os_str().is_empty() {
        base.join("data")
    } else {
        config.paths.data_dir.clone()
    }
}

fn backup_cocaine_profile(cocaine_base: &Path, current_config: &Config) -> Result<PathBuf> {
    let stamp = timestamp_slug();
    let mut backup_dir = cocaine_base.join(format!("backup-before-import-{stamp}"));
    let mut n = 1u32;
    while backup_dir.exists() {
        backup_dir = cocaine_base.join(format!("backup-before-import-{stamp}-{n}"));
        n += 1;
    }
    fs::create_dir_all(&backup_dir)
        .with_context(|| format!("Creating backup folder {}", backup_dir.display()))?;

    let cfg_file = cocaine_base.join("launcher-config.json");
    if cfg_file.is_file() {
        fs::copy(&cfg_file, backup_dir.join("launcher-config.json"))?;
    }

    let existing_bindings = bindings::resolve_path(
        &current_config.paths.bindings,
        &current_config.paths.game_dir,
        cocaine_base,
    );
    if existing_bindings.is_file() {
        fs::copy(&existing_bindings, backup_dir.join("bindings.ini"))?;
    }

    let teq_data = own_data_dir(cocaine_base, current_config);
    if teq_data.is_dir() {
        for title in title_dirs(&teq_data) {
            let src_title = teq_data.join(&title);
            let dst_title = backup_dir.join("data").join(&title);
            let settings_file = src_title.join("settings.ini");
            if settings_file.is_file() {
                fs::create_dir_all(&dst_title)?;
                fs::copy(&settings_file, dst_title.join("settings.ini"))?;
            }
            for sub in ["saves", "storage"] {
                let sub_dir = src_title.join(sub);
                if sub_dir.is_dir() {
                    let _ = copy_tree_clean(&sub_dir, &dst_title.join(sub))?;
                }
            }
        }
    }

    Ok(backup_dir)
}

/// Selectively imports data from a VODKA profile into TEQUILA.
///
/// Guarantees:
/// - **Copy-only**: never writes to, renames, or deletes any file in `source_dir`.
/// - **Automatic backup**: backs up existing TEQUILA profile files into
///   `<tequila_base>/backup-before-import-<timestamp>` before writing anything.
/// - **Identity preserved**: never overwrites TEQUILA's `larpExe` (`cocaine.exe`),
///   isolated `dataDir`, `shaderReplace`, or launcher `theme`.
pub fn import_from_vodka(
    cocaine_base: &Path,
    current_config: Config,
    source_dir: &Path,
    options: &VodkaImportOptions,
) -> Result<VodkaImportReport> {
    import(cocaine_base, current_config, source_dir, options, &profile_roots())
}

fn import(
    cocaine_base: &Path,
    mut current_config: Config,
    source_dir: &Path,
    options: &VodkaImportOptions,
    roots: &[PathBuf],
) -> Result<VodkaImportReport> {
    ensure!(
        options.saves || options.mods || options.settings || options.bindings || options.launcher_options,
        "Select at least one item to import from Cocaine 1"
    );
    ensure!(
        source_dir.is_dir(),
        "Cocaine 1 folder does not exist: {}",
        source_dir.display()
    );

    let teq_data_dir = own_data_dir(cocaine_base, &current_config);
    let own = Own { base: cocaine_base, data: &teq_data_dir };
    let layout = source_layout(source_dir, roots, own);
    ensure!(!own.is(&layout), "The selected folder is already Cocaine's own profile folder");
    let mods = if options.mods {
        let target = own_mods_dir(&current_config)?;
        let (_, files) = find_mods(&layout, roots, own, Some(&target));
        Some((target, files))
    } else {
        None
    };
    let Layout { root: resolved_root, data_dir: vodka_data_dir, config: vodka_cfg, .. } = layout;

    let backup_path = backup_cocaine_profile(cocaine_base, &current_config)?;

    let mut files_copied = 0u64;
    let mut imported_sections = Vec::new();
    let mut notes = Vec::new();
    let titles = title_dirs(&vodka_data_dir);

    // 1. Game saves (`saves/` + `storage/` under each TitleID)
    if options.saves {
        let mut save_copied = 0u64;
        for title in &titles {
            let src_title = vodka_data_dir.join(title);
            let dst_title = teq_data_dir.join(title);
            // Without a save there is nothing to put in place of the ones here.
            if count_tree_stats(&src_title.join("saves")).1 == 0 {
                continue;
            }
            fs::create_dir_all(&dst_title).with_context(|| format!("Creating {}", dst_title.display()))?;
            for sub in ["saves", "storage"] {
                let src_sub = src_title.join(sub);
                if src_sub.is_dir() {
                    save_copied += replace_folder(&src_sub, &dst_title, sub)?;
                }
            }
        }
        if save_copied > 0 {
            files_copied += save_copied;
            imported_sections.push(format!("Game saves ({save_copied} files)"));
        } else {
            notes.push(format!("No game saves found in {}", vodka_data_dir.display()));
        }
    }

    // Mods, beside this version's cocaine.exe. A failure here must not hide that the saves are in place.
    if let Some((target, files)) = mods {
        match copy_mods(&files, &target) {
            _ if files.is_empty() => notes.push(format!("No mods found in {}", resolved_root.display())),
            Ok(done) => {
                files_copied += done.files;
                if !done.mods.is_empty() {
                    imported_sections.push(format!("Mods ({})", done.mods.join(", ")));
                }
                if !done.present.is_empty() {
                    notes.push(format!("Already installed: {}", done.present.join(", ")));
                    if done.mods.is_empty() {
                        imported_sections.push("Mods".to_owned());
                    }
                }
                if !done.kept.is_empty() {
                    notes.push(format!("Another version is installed here and was kept: {}", done.kept.join(", ")));
                }
            }
            Err(error) => notes.push(format!("Mods could not be copied: {error:#}")),
        }
    }

    // 2. Graphics & game settings (`settings.ini`)
    if options.settings {
        let mut settings_copied = 0u64;
        for title in &titles {
            let src_ini = vodka_data_dir.join(title).join("settings.ini");
            if src_ini.is_file() {
                let dst_title = teq_data_dir.join(title);
                fs::create_dir_all(&dst_title)?;
                fs::copy(&src_ini, dst_title.join("settings.ini")).with_context(|| {
                    format!("Copying {}", src_ini.display())
                })?;
                settings_copied += 1;
            }
        }
        if settings_copied > 0 {
            files_copied += settings_copied;
            imported_sections.push("Graphics settings (settings.ini)".to_owned());
        }
    }

    // 3. Controls / keybinds (`bindings.ini`) — copied into TEQUILA's own profile folder
    // so TEQUILA never mutates VODKA's original bindings file.
    if options.bindings
        && let Some(src_bindings) = locate_bindings_ini(&resolved_root, &vodka_data_dir, vodka_cfg.as_ref())
    {
        fs::create_dir_all(cocaine_base)?;
        let dst_bindings = cocaine_base.join("bindings.ini");
        if canonical_or_owned(&src_bindings) != canonical_or_owned(&dst_bindings) {
            fs::copy(&src_bindings, &dst_bindings).with_context(|| {
                format!("Copying {}", src_bindings.display())
            })?;
        }
        current_config.paths.bindings = dst_bindings;
        files_copied += 1;
        imported_sections.push("Controls (bindings.ini)".to_owned());
    }

    // 4. Launcher paths & launch options — strictly preserving TEQUILA's larpExe,
    // isolated dataDir, shaderReplace, and launcher theme!
    if options.launcher_options
        && let Some(vcfg) = vodka_cfg
    {
        if !vcfg.paths.game_dir.as_os_str().is_empty() && vcfg.paths.game_dir.is_dir() {
            current_config.paths.game_dir = vcfg.paths.game_dir;
        }
        // The shader cache stays Tequila's own: adopting VODKA's cache folder
        // made Tequila write into VODKA's profile, and clearing one cleared both.
        if current_config.paths.cache_dir.as_os_str().is_empty() {
            current_config.paths.cache_dir = cocaine_base.join("cache");
        }

        // Preserve TEQUILA's isolated dataDir (ensure non-empty)
        if current_config.paths.data_dir.as_os_str().is_empty() {
            current_config.paths.data_dir = teq_data_dir.clone();
        }

        // Merge launch options with TEQUILA's safety invariants
        let mut launch = vcfg.launch;
        // 0 is Auto, in Cocaine 1 too.
        if launch.subrender_workers != 0 {
            launch.subrender_workers = launch.subrender_workers.clamp(5, 8);
        }
        if launch.rt != "hardware" {
            launch.rt = "hardware".into();
        }
        current_config.launch = launch;
        // Note: current_config.paths.larp_exe, current_config.paths.shader_replace,
        // current_config.paths.data_dir, current_config.paths.cache_dir and
        // current_config.theme are intentionally untouched!

        imported_sections.push("Game paths & launch options".to_owned());
    }

    if imported_sections.is_empty() {
        bail!("None of the selected items were found in {}. {}", source_dir.display(), notes.join(". "));
    }

    // A value only the old version knows must not fail the import after the saves are in place.
    current_config.repair_values();
    current_config.save(cocaine_base)?;

    Ok(VodkaImportReport {
        files_copied,
        backup_path,
        imported_sections,
        notes,
        config: current_config,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{LaunchOptions, Paths, Theme};

    #[test]
    fn inspect_and_import_preserves_source_and_cocaine_identity() {
        let tmp = tempfile::tempdir().unwrap();
        let vodka_root = tmp.path().join("app.skuza.vodka");
        let vodka_data = vodka_root.join("data");
        let vodka_game = tmp.path().join("GameDir");
        let vodka_cache = tmp.path().join("SharedCache");
        fs::create_dir_all(&vodka_game).unwrap();
        fs::create_dir_all(&vodka_cache).unwrap();

        let save_slot = vodka_data
            .join(DEFAULT_TITLE)
            .join("saves")
            .join("0009000000000001")
            .join("t")
            .join("SARC0001~slot");
        let storage_dir = vodka_data.join(DEFAULT_TITLE).join("storage").join("slot0");
        fs::create_dir_all(&save_slot).unwrap();
        fs::create_dir_all(&storage_dir).unwrap();
        fs::write(save_slot.join("save.dat"), b"STORY_SAVE_BYTES").unwrap();
        fs::write(storage_dir.join("profile.bin"), b"STORAGE_BYTES").unwrap();
        fs::write(
            vodka_data.join(DEFAULT_TITLE).join("settings.ini"),
            b"[picture]\nhdr = on\n",
        )
        .unwrap();
        fs::write(vodka_root.join("bindings.ini"), b"[mouse]\nsensitivity = 1.5\n").unwrap();

        let vodka_cfg = Config {
            paths: Paths {
                game_dir: vodka_game.clone(),
                larp_exe: tmp.path().join("vodka.exe"),
                data_dir: vodka_data.clone(),
                cache_dir: vodka_cache.clone(),
                bindings: vodka_root.join("bindings.ini"),
                shader_replace: tmp.path().join("vodka-shaders"),
            },
            launch: LaunchOptions {
                console: "series-x".into(),
                ultrawide: true,
                mip_bias: Some(-0.6),
                kept_mips_mb: Some(2048),
                subrender_workers: 8,
                ..LaunchOptions::default()
            },
            theme: Theme {
                preset: "obsidian".into(),
                colors: Default::default(),
            },
            ..Config::default()
        };
        vodka_cfg.save(&vodka_root).unwrap();

        // Prepare existing TEQUILA profile
        let teq_base = tmp.path().join("app.cocaine.v2");
        let teq_data = teq_base.join("data");
        let teq_exe = tmp.path().join("cocaine.exe");
        let teq_shaders = tmp.path().join("cocaine-shaders");
        fs::create_dir_all(teq_data.join(DEFAULT_TITLE).join("saves")).unwrap();
        fs::write(teq_data.join(DEFAULT_TITLE).join("settings.ini"), b"[picture]\nhdr = off\n").unwrap();
        fs::write(teq_data.join(DEFAULT_TITLE).join("saves").join("old.dat"), b"OLD").unwrap();

        let teq_cfg = Config {
            paths: Paths {
                game_dir: PathBuf::new(),
                larp_exe: teq_exe.clone(),
                data_dir: teq_data.clone(),
                cache_dir: teq_base.join("cache"),
                bindings: PathBuf::new(),
                shader_replace: teq_shaders.clone(),
            },
            launch: LaunchOptions::default(),
            theme: Theme::default(), // sunset (default theme)
            ..Config::default()
        };
        teq_cfg.save(&teq_base).unwrap();

        // 1. Inspect (read-only)
        let preview = inspect_vodka_profile(&teq_base, &teq_cfg, Some(&vodka_root));
        assert!(preview.found);
        assert!(!preview.same_as_current);
        assert_eq!(preview.save_slots, 1);
        assert_eq!(preview.save_files, 2);
        assert!(preview.has_settings_ini);
        assert!(preview.has_bindings_ini);
        assert!(preview.has_launcher_config);
        assert!(preview.detected_options_summary.contains("Series X"));

        // 2. Import all 4 sections
        let report = import_from_vodka(
            &teq_base,
            teq_cfg,
            &vodka_root,
            &VodkaImportOptions {
                saves: true,
                mods: false,
                settings: true,
                bindings: true,
                launcher_options: true,
            },
        )
        .unwrap();

        assert_eq!(report.files_copied, 4); // 2 saves + settings.ini + bindings.ini
        assert_eq!(report.imported_sections.len(), 4);
        assert!(report.backup_path.is_dir());
        assert!(report.backup_path.join("launcher-config.json").is_file());
        assert!(
            report
                .backup_path
                .join("data")
                .join(DEFAULT_TITLE)
                .join("settings.ini")
                .is_file()
        );
        assert!(
            report
                .backup_path
                .join("data")
                .join(DEFAULT_TITLE)
                .join("saves")
                .join("old.dat")
                .is_file()
        );

        // Verify TEQUILA identity was strictly preserved
        assert_eq!(report.config.paths.larp_exe, teq_exe);
        assert_eq!(report.config.paths.data_dir, teq_data);
        assert_eq!(report.config.paths.shader_replace, teq_shaders);
        assert_eq!(report.config.theme.preset, "sunset");

        // Verify VODKA paths & options were imported
        assert_eq!(report.config.paths.game_dir, vodka_game);
        assert_eq!(report.config.paths.cache_dir, teq_base.join("cache"));
        assert_eq!(report.config.launch.console, "series-x");
        assert!(report.config.launch.ultrawide);
        assert_eq!(report.config.launch.mip_bias, Some(-0.6));
        assert_eq!(report.config.paths.bindings, teq_base.join("bindings.ini"));

        // Verify copied data
        assert_eq!(
            fs::read(teq_data.join(DEFAULT_TITLE).join("settings.ini")).unwrap(),
            b"[picture]\nhdr = on\n"
        );
        assert_eq!(
            fs::read(
                teq_data
                    .join(DEFAULT_TITLE)
                    .join("storage")
                    .join("slot0")
                    .join("profile.bin")
            )
            .unwrap(),
            b"STORAGE_BYTES"
        );

        // Verify VODKA source files are completely untouched (copy-only!)
        assert_eq!(
            fs::read(save_slot.join("save.dat")).unwrap(),
            b"STORY_SAVE_BYTES"
        );
        assert_eq!(
            fs::read(vodka_root.join("bindings.ini")).unwrap(),
            b"[mouse]\nsensitivity = 1.5\n"
        );
        assert_eq!(
            fs::read(vodka_data.join(DEFAULT_TITLE).join("settings.ini")).unwrap(),
            b"[picture]\nhdr = on\n"
        );
    }

    #[test]
    fn import_refuses_cocaine_own_folder() {
        let tmp = tempfile::tempdir().unwrap();
        let teq_base = tmp.path().join("app.cocaine.v2");
        let teq_data = teq_base.join("data");
        fs::create_dir_all(&teq_data).unwrap();
        let teq_cfg = Config::initial(&teq_base);
        let err = import_from_vodka(
            &teq_base,
            teq_cfg,
            &teq_base,
            &VodkaImportOptions {
                saves: true,
                mods: false,
                settings: false,
                bindings: false,
                launcher_options: false,
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("already Cocaine's own"));
    }

    #[test]
    fn partial_import_only_copies_selected_sections() {
        let tmp = tempfile::tempdir().unwrap();
        let vodka_root = tmp.path().join("app.skuza.vodka");
        let vodka_data = vodka_root.join("data");
        fs::create_dir_all(vodka_data.join(DEFAULT_TITLE).join("saves")).unwrap();
        fs::write(vodka_data.join(DEFAULT_TITLE).join("saves").join("s1.bin"), b"S1").unwrap();
        fs::write(vodka_data.join(DEFAULT_TITLE).join("settings.ini"), b"[picture]\ngamma = 10\n").unwrap();

        let teq_base = tmp.path().join("app.cocaine.v2");
        let teq_data = teq_base.join("data");
        fs::create_dir_all(&teq_data).unwrap();
        let mut teq_cfg = Config::initial(&teq_base);
        teq_cfg.paths.data_dir = teq_data.clone();
        teq_cfg.save(&teq_base).unwrap();

        let report = import_from_vodka(
            &teq_base,
            teq_cfg,
            &vodka_root,
            &VodkaImportOptions {
                saves: false,
                mods: false,
                settings: true,
                bindings: false,
                launcher_options: false,
            },
        )
        .unwrap();

        assert_eq!(report.files_copied, 1);
        assert!(teq_data.join(DEFAULT_TITLE).join("settings.ini").is_file());
        assert!(!teq_data.join(DEFAULT_TITLE).join("saves").join("s1.bin").exists());
    }

    fn put(path: &Path, bytes: &[u8]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    const SLOT: &str = "7952987A/saves/0009000000000001/t/SARC0001~x";
    const ALL: VodkaImportOptions =
        VodkaImportOptions { saves: true, mods: true, settings: true, bindings: true, launcher_options: true };

    /// This version's own folder, with cocaine.exe.
    fn own_profile(root: &Path) -> (PathBuf, Config) {
        let base = root.join("Cocaine-2");
        put(&base.join("cocaine.exe"), b"exe");
        let mut config = Config::initial(&base);
        config.paths.larp_exe = base.join("cocaine.exe");
        config.paths.data_dir = base.join("data");
        (base, config)
    }

    #[test]
    fn a_cocaine_1_folder_brings_its_saves_and_mods() {
        let tmp = tempfile::tempdir().unwrap();
        let (base, config) = own_profile(tmp.path());
        // A few minutes played here have more versions of the save than the old one.
        put(&base.join("data").join(SLOT).join("v9/0"), b"new game");
        put(&base.join("data/7952987A/storage/new.bin"), b"new");

        let old = tmp.path().join("Cocaine");
        let elsewhere = tmp.path().join("OldData");
        put(&elsewhere.join(SLOT).join("v3/0"), b"long game");
        put(&elsewhere.join("7952987A/storage/old.bin"), b"old");
        put(&old.join("mods/worldsmit/worldsmit.dll"), b"MZ worldsmit");
        put(&old.join("mods/worldsmit/worldsmit.ini"), b"key=F7");
        put(&old.join("mods/Off.asi.off"), b"MZ off");
        put(&tmp.path().join("extra/Extra.dll"), b"MZ extra");
        // As Cocaine 1.1.0 writes it, with a value this version cannot read.
        let json = serde_json::json!({
            "paths": { "dataDir": elsewhere, "modsDir": tmp.path().join("extra"), "larpExe": old.join("cocaine.exe") },
            "launch": { "subrenderWorkers": 0, "console": "series-s", "dlssPreset": ["not", "text"], "dsInput": "auto" },
            "activeProfile": "Default", "language": "de", "prewarmLevel": "essential", "library": []
        });
        put(&old.join("launcher-config.json"), format!("\u{feff}{json}").as_bytes());

        let preview = inspect(&base, &config, Some(&old), &[]);
        assert!(preview.found && preview.has_launcher_config);
        assert_eq!((preview.save_slots, preview.save_files), (1, 2));
        assert_eq!(preview.mod_names, ["Extra.dll", "Off.asi", "worldsmit.dll"]);

        let report = import(&base, config.clone(), &old, &ALL, &[]).unwrap();
        let slot = base.join("data").join(SLOT);
        assert_eq!(fs::read(slot.join("v3/0")).unwrap(), b"long game");
        assert!(!slot.join("v9").exists(), "a newer version here would hide the old save");
        assert!(!base.join("data/7952987A/storage/new.bin").exists());
        let mods = base.join("mods");
        assert_eq!(fs::read(mods.join("worldsmit/worldsmit.dll")).unwrap(), b"MZ worldsmit");
        assert!(mods.join("worldsmit/worldsmit.ini").is_file() && mods.join("Extra.dll").is_file());
        let listed: Vec<_> = larp_modman::list(&mods).unwrap().into_iter().map(|m| (m.name, m.enabled)).collect();
        assert_eq!(
            listed,
            [("Extra.dll".into(), true), ("worldsmit.dll".into(), true), ("Off.asi".to_owned(), false)]
        );
        assert_eq!(report.config.launch.subrender_workers, 0);

        // What was replaced can be restored in the launcher, and the source is as it was.
        let backups = crate::saves::list_save_backups(&base.join("data")).unwrap();
        assert_eq!(backups.len(), 1);
        crate::saves::restore_save_backup(&base.join("data"), &backups[0].name).unwrap();
        assert_eq!(fs::read(slot.join("v9/0")).unwrap(), b"new game");
        assert!(elsewhere.join(SLOT).join("v3/0").is_file() && old.join("mods/Off.asi.off").is_file());

        // Again: nothing installed is overwritten.
        fs::write(mods.join("Extra.dll"), b"MZ newer").unwrap();
        let report = import(&base, config, &old, &ALL, &[]).unwrap();
        assert_eq!(fs::read(mods.join("Extra.dll")).unwrap(), b"MZ newer");
        assert!(report.notes.iter().any(|note| note.contains("was kept: Extra.dll")), "{:?}", report.notes);
        assert!(report.notes.iter().any(|note| note.contains("Already installed") && note.contains("worldsmit.dll")));
    }

    #[test]
    fn the_profile_with_the_saves_is_offered_not_the_one_with_the_name() {
        let tmp = tempfile::tempdir().unwrap();
        let (base, config) = own_profile(tmp.path());
        let named = tmp.path().join("Cocaine");
        put(&named.join("launcher-config.json"), b"{}");
        put(&named.join("mods/worldsmit.dll"), b"MZ");
        let vodka = tmp.path().join("app.skuza.vodka");
        put(&vodka.join("data").join(SLOT).join("v3/0"), b"long game");
        let roots = [named.clone(), vodka.clone(), base.clone()];

        let preview = inspect(&base, &config, None, &roots);
        assert!(preview.save_newest_unix > 0);
        assert_eq!((preview.source_dir, preview.save_files), (vodka, 1));
        assert_eq!(preview.mod_names, ["worldsmit.dll"]);

        // Picked by hand, the folder without saves still brings those of the other profile.
        let report = import(&base, config, &named, &ALL, &roots).unwrap();
        assert!(base.join("data").join(SLOT).join("v3/0").is_file());
        assert!(base.join("mods/worldsmit.dll").is_file(), "{:?}", report.notes);
    }

    #[test]
    fn without_saves_there_the_ones_here_stay() {
        let tmp = tempfile::tempdir().unwrap();
        let (base, config) = own_profile(tmp.path());
        put(&base.join("data").join(SLOT).join("v9/0"), b"new game");
        let old = tmp.path().join("Cocaine");
        fs::create_dir_all(old.join("data/7952987A/saves")).unwrap();
        put(&old.join("data/7952987A/storage/x"), b"x");
        put(&old.join("data/7952987A/settings.ini"), b"[picture]\n");
        let report = import(&base, config, &old, &ALL, &[]).unwrap();
        assert!(base.join("data").join(SLOT).join("v9/0").is_file());
        assert!(!base.join("data/7952987A/storage/x").exists());
        assert_eq!(report.notes.len(), 2, "{:?}", report.notes);
    }
}
