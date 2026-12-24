//! The Mods panel's commands. The work is done by `larp-modman`, which the
//! engine and `cocaine-mods` use too, on the `mods\` folder beside the chosen
//! cocaine.exe. The commands are synchronous, so two cannot run at once.

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use serde::Serialize;

use crate::{Reply, config::Config, process, reply};

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModList {
    dir: PathBuf,
    all_off: bool,
    /// `LARP_NO_MODS=1` is set, which the game inherits.
    env_off: bool,
    /// The game folder the mods folder is inside of, where nothing is changed.
    game_folder: Option<PathBuf>,
    mods: Vec<ModRow>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModRow {
    name: String,
    path: PathBuf,
    kind: &'static str,
    size: u64,
    enabled: bool,
    position: Option<usize>,
}

fn mods_dir(config: &Config) -> Result<PathBuf> {
    Ok(process::runtime_dir(&config.paths.larp_exe)?.join("mods"))
}

fn snapshot(dir: PathBuf) -> Result<ModList> {
    let mods = larp_modman::list(&dir)
        .with_context(|| format!("Reading {}", dir.display()))?
        .into_iter()
        .map(|entry| ModRow {
            kind: entry.kind.as_str(),
            name: entry.name,
            path: entry.path,
            size: entry.size,
            enabled: entry.enabled,
            position: entry.position,
        })
        .collect();
    Ok(ModList {
        all_off: larp_modman::is_all_off(&dir),
        env_off: larp_modman::env_off(),
        game_folder: larp_modman::game_folder_of(&dir),
        mods,
        dir,
    })
}

/// Runs one change and returns the folder as it then is.
fn change(config: &Config, operation: impl FnOnce(&Path) -> io::Result<()>) -> Result<ModList> {
    let dir = mods_dir(config)?;
    operation(&dir)?;
    snapshot(dir)
}

/// The mods folder, made if it is missing, unless that would write into the
/// game folder.
fn folder_to_open(config: &Config) -> Result<PathBuf> {
    let dir = mods_dir(config)?;
    if !dir.is_dir() {
        ensure!(
            larp_modman::game_folder_of(&dir).is_none(),
            "cocaine.exe is inside the game folder, where Cocaine never writes"
        );
        fs::create_dir_all(&dir).context("Creating the mods folder")?;
    }
    Ok(dir)
}

#[tauri::command]
pub fn list_mods(config: Config) -> Reply<ModList> {
    reply(mods_dir(&config).and_then(snapshot))
}

#[tauri::command]
pub fn set_mod_enabled(config: Config, name: String, enabled: bool) -> Reply<ModList> {
    reply(change(&config, |dir| {
        larp_modman::set_enabled(dir, &name, enabled)
    }))
}

#[tauri::command]
pub fn add_mod(config: Config, source: PathBuf, overwrite: bool) -> Reply<ModList> {
    reply(change(&config, |dir| {
        larp_modman::add(dir, &source, overwrite).map(drop)
    }))
}

#[tauri::command]
pub fn remove_mod(config: Config, name: String) -> Reply<ModList> {
    reply(change(&config, |dir| larp_modman::remove(dir, &name)))
}

#[tauri::command]
pub fn move_mod(config: Config, name: String, position: usize) -> Reply<ModList> {
    reply(change(&config, |dir| {
        larp_modman::set_position(dir, &name, position)
    }))
}

#[tauri::command]
pub fn set_mods_off(config: Config, off: bool) -> Reply<ModList> {
    reply(change(&config, |dir| larp_modman::set_all_off(dir, off)))
}

#[tauri::command]
pub fn open_mods_folder(config: Config) -> Reply<()> {
    reply((|| {
        let dir = folder_to_open(&config)?;
        let explorer = std::env::var_os("WINDIR")
            .map(PathBuf::from)
            .context("The Windows folder could not be located")?
            .join("explorer.exe");
        process::command(explorer)
            .arg(dir)
            .spawn()
            .context("Opening the mods folder")?;
        Ok(())
    })())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A config whose cocaine.exe is in `root`, and a mod file to add.
    fn setup(root: &Path) -> (Config, PathBuf) {
        let mut config = Config::default();
        config.paths.larp_exe = root.join("cocaine.exe");
        fs::write(&config.paths.larp_exe, b"exe").unwrap();
        let source = root.join("One.dll");
        fs::write(&source, b"mod").unwrap();
        (config, source)
    }

    fn names(list: &ModList) -> Vec<(&str, Option<usize>)> {
        list.mods
            .iter()
            .map(|row| (row.name.as_str(), row.position))
            .collect()
    }

    #[test]
    fn the_commands_work_on_the_folder_beside_cocaine_exe() {
        let root = tempfile::tempdir().unwrap();
        let (config, source) = setup(root.path());
        let dir = root.path().join("mods");

        let empty = list_mods(config.clone()).unwrap();
        assert_eq!(empty.dir, dir);
        assert!(empty.mods.is_empty());
        assert!(!dir.exists(), "listing must not create the folder");

        add_mod(config.clone(), source.clone(), false).unwrap();
        assert!(add_mod(config.clone(), source.clone(), false).is_err());
        add_mod(config.clone(), source, true).unwrap();
        let second = root.path().join("two.asi");
        fs::write(&second, b"mod").unwrap();
        add_mod(config.clone(), second, false).unwrap();

        let moved = move_mod(config.clone(), "two.asi".into(), 1).unwrap();
        assert_eq!(names(&moved), [("two.asi", Some(1)), ("One.dll", Some(2))]);

        let off = set_mod_enabled(config.clone(), "two.asi".into(), false).unwrap();
        assert_eq!(names(&off), [("One.dll", Some(1)), ("two.asi", None)]);

        assert!(set_mods_off(config.clone(), true).unwrap().all_off);
        assert!(!set_mods_off(config.clone(), false).unwrap().all_off);

        let left = remove_mod(config.clone(), "One.dll".into()).unwrap();
        assert_eq!(names(&left), [("two.asi", None)]);
        assert!(dir.join("removed").join("One.dll").is_file());

        assert!(remove_mod(config, r"..\cocaine.exe".into()).is_err());
        assert!(root.path().join("cocaine.exe").is_file());
    }

    #[test]
    fn nothing_works_until_cocaine_exe_is_chosen() {
        let config = Config::default();
        assert!(list_mods(config.clone()).is_err());
        assert!(set_mods_off(config.clone(), true).is_err());
        assert!(folder_to_open(&config).is_err());
    }

    #[test]
    fn nothing_is_written_when_cocaine_exe_is_in_the_game_folder() {
        let root = tempfile::tempdir().unwrap();
        let (config, source) = setup(root.path());
        fs::write(root.path().join(larp_modman::GAME_EXE), b"game").unwrap();

        assert!(list_mods(config.clone()).unwrap().game_folder.is_some());
        assert!(add_mod(config.clone(), source, false).is_err());
        assert!(set_mods_off(config.clone(), true).is_err());
        assert!(folder_to_open(&config).is_err());
        assert!(!root.path().join("mods").exists());
    }
}
