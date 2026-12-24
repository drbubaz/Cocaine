//! The Game Files page: where the game, its saves and what Cocaine keeps beside them are, how much
//! room they take, and the few things to be done with them there. Nothing in the game folder is ever
//! written, and only the shader cache is ever cleared.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use serde::Serialize;

use crate::{
    config::{Config, GAME_EXE, validate_path},
    process, saves,
};

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Folder {
    id: &'static str,
    path: PathBuf,
    exists: bool,
    files: u64,
    bytes: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Overview {
    game_found: bool,
    game_version: Option<String>,
    game_drive_free: Option<u64>,
    saves: Option<saves::Stats>,
    folders: Vec<Folder>,
}

/// Files and bytes below `root`. Links are not followed, and what cannot be read is left out: this
/// is a number to show, not one to rely on.
fn measure(root: &Path) -> (u64, u64) {
    let (mut files, mut bytes) = (0, 0);
    let mut pending = vec![root.to_owned()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            // On Windows this is the listing's own data: no file is opened.
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() && !linked(&meta) {
                pending.push(entry.path());
            } else if meta.is_file() {
                files += 1;
                bytes += meta.len();
            }
        }
    }
    (files, bytes)
}

fn linked(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    meta.file_type().is_symlink()
}

fn folder_path(base: &Path, config: &Config, id: &str) -> Result<PathBuf> {
    let paths = &config.paths;
    let path = match id {
        "game" => paths.game_dir.clone(),
        "data" => paths.data_dir.clone(),
        "cache" => paths.cache_dir.clone(),
        "mods" => process::runtime_dir(&paths.larp_exe)?.join("mods"),
        "logs" => base.join("logs"),
        _ => anyhow::bail!("Unknown folder"),
    };
    ensure!(!path.as_os_str().is_empty(), "This folder is not set yet");
    Ok(path)
}

pub fn overview(base: &Path, config: &Config) -> Overview {
    let game = &config.paths.game_dir;
    let folders = ["cache", "data", "mods", "logs"]
        .into_iter()
        .filter_map(|id| {
            let path = folder_path(base, config, id).ok()?;
            let (files, bytes) = measure(&path);
            Some(Folder { id, exists: path.is_dir(), path, files, bytes })
        })
        .collect();
    Overview {
        game_found: validate_path("gameDir", game).is_ok(),
        game_version: game_version(game),
        game_drive_free: free_bytes(game),
        saves: saves::active(&config.paths.data_dir),
        folders,
    }
}

/// The version in the game's own package description, where the copy has one.
fn game_version(game: &Path) -> Option<String> {
    let text = ["MicrosoftGame.config", "Content/MicrosoftGame.config"].iter().find_map(|name| {
        let path = game.join(name);
        (fs::metadata(&path).ok()?.len() < 1 << 20).then(|| fs::read_to_string(path).ok())?
    })?;
    let tag = text.split("<Identity").nth(1)?.split('>').next()?;
    let version = tag.split("Version=\"").nth(1)?.split('"').next()?;
    (version.split('.').count() == 4 && version.split('.').all(|p| p.parse::<u16>().is_ok()))
        .then(|| version.to_owned())
}

fn free_bytes(path: &Path) -> Option<u64> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        if !path.is_dir() {
            return None;
        }
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut free = 0;
        // SAFETY: a null-terminated path and a valid place for the answer.
        unsafe {
            windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
                windows::core::PCWSTR(wide.as_ptr()),
                Some(&mut free),
                None,
                None,
            )
        }
        .ok()?;
        Some(free)
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        None
    }
}

/// Folders holding the game: every drive's top two levels, and the user's own Desktop, Downloads
/// and Documents. Not a search of the whole disk.
pub fn find_game() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = (b'C'..=b'Z').map(|d| PathBuf::from(format!("{}:\\", d as char))).collect();
    if let Some(home) = std::env::var_os("USERPROFILE").map(PathBuf::from) {
        roots.extend(["Desktop", "Downloads", "Documents"].map(|name| home.join(name)));
    }
    find_game_in(&roots)
}

fn find_game_in(roots: &[PathBuf]) -> Vec<PathBuf> {
    fn children(dir: &Path) -> impl Iterator<Item = PathBuf> {
        fs::read_dir(dir).into_iter().flatten().flatten().filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            let skipped = name.starts_with(['$', '.'])
                || matches!(name.as_str(), "windows" | "programdata" | "users" | "recovery" | "system volume information");
            (!skipped && entry.metadata().is_ok_and(|m| m.is_dir() && !linked(&m))).then(|| entry.path())
        })
    }
    let mut found = Vec::new();
    for root in roots {
        for first in children(root) {
            let below: Vec<_> = children(&first).collect();
            for dir in std::iter::once(first).chain(below) {
                for dir in [dir.join("Content"), dir] {
                    if dir.join(GAME_EXE).is_file() && !found.contains(&dir) {
                        found.push(dir);
                    }
                }
            }
        }
    }
    found
}

pub fn open(base: &Path, config: &Config, id: &str) -> Result<()> {
    let path = folder_path(base, config, id)?;
    if id != "game" {
        fs::create_dir_all(&path)?;
    }
    ensure!(path.is_dir(), "The folder {} does not exist", path.display());
    let explorer = PathBuf::from(std::env::var_os("WINDIR").context("Windows folder not found")?).join("explorer.exe");
    process::command(explorer).arg(path).spawn().context("Opening the folder")?;
    Ok(())
}

/// What the shader preparation writes, and nothing else in the cache folder. The lists of what the
/// game asked for stay, so that preparing again builds the same set.
const CLEARED: [&str; 2] = ["shaders", "pipelines"];

fn kept(name: &str) -> bool {
    name == "created-pipelines.bin" || name.starts_with("warm-manifest-v2-")
}

/// Returns the bytes freed.
pub fn clear_cache(cache: &Path) -> Result<u64> {
    validate_path("cacheDir", cache)?;
    let mut freed = 0;
    for name in CLEARED {
        let dir = cache.join(name);
        match fs::symlink_metadata(&dir) {
            Ok(meta) if meta.is_dir() && !linked(&meta) => {}
            _ => continue,
        }
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            if kept(&entry.file_name().to_string_lossy()) {
                continue;
            }
            let (path, meta) = (entry.path(), entry.metadata()?);
            if linked(&meta) {
                continue;
            }
            if meta.is_dir() {
                freed += measure(&path).1;
                fs::remove_dir_all(&path)
            } else {
                freed += meta.len();
                fs::remove_file(&path)
            }
            .with_context(|| format!("Clearing {}", path.display()))?;
        }
    }
    Ok(freed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: PathBuf, bytes: &[u8]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn clearing_the_cache_keeps_the_lists_and_everything_else() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name);
        for name in ["shaders/a.bin", "shaders/sub/b.bin", "pipelines/c.bin"] {
            write(at(name), b"1234");
        }
        let kept = ["pipelines/created-pipelines.bin", "pipelines/warm-manifest-v2-1.bin", "notes.txt", "saves/slot"];
        for name in kept {
            write(at(name), b"keep");
        }
        assert_eq!(clear_cache(dir.path()).unwrap(), 12);
        assert!(!at("shaders/a.bin").exists() && !at("shaders/sub").exists() && !at("pipelines/c.bin").exists());
        assert!(kept.iter().all(|name| at(name).is_file()));
        assert_eq!(clear_cache(dir.path()).unwrap(), 0);
        assert!(clear_cache(Path::new("")).is_err());
    }

    #[test]
    fn the_game_is_found_two_levels_down_and_in_its_content_folder() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["GTA", "XboxGames/GTA VI/Content", "a/b/c", "Windows/x"] {
            write(dir.path().join(name).join(GAME_EXE), b"exe");
        }
        let mut found = find_game_in(&[dir.path().to_owned(), dir.path().join("missing")]);
        found.sort();
        assert_eq!(found, ["GTA", "XboxGames/GTA VI/Content"].map(|n| dir.path().join(n)).to_vec());
    }

    #[test]
    fn the_game_version_is_read_from_its_package_only() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(game_version(dir.path()), None);
        let file = dir.path().join("MicrosoftGame.config");
        write(file.clone(), br#"<Game><Identity Name="x" Version="1.0.2.1" Publisher="y"/></Game>"#);
        assert_eq!(game_version(dir.path()).as_deref(), Some("1.0.2.1"));
        write(file, br#"<Game><Identity Version="<b>"/></Game>"#);
        assert_eq!(game_version(dir.path()), None);
    }

    #[test]
    fn folders_that_are_not_set_are_left_out() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = Config::default();
        config.paths.larp_exe = PathBuf::new();
        config.paths.data_dir = dir.path().join("data");
        write(dir.path().join("data/a"), b"123");
        let all = overview(dir.path(), &config);
        assert!(!all.game_found);
        let data = all.folders.iter().find(|f| f.id == "data").unwrap();
        assert_eq!((data.files, data.bytes, data.exists), (1, 3, true));
        assert!(!all.folders.iter().any(|f| f.id == "cache"));
    }
}
