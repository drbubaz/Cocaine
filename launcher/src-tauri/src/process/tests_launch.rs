// Adapted from VODKA 94ca6b8 (GPL-3.0-or-later).
use super::*;
use std::ffi::OsStr;

#[test]
fn auto_ultrawide_leaves_the_native_display_size_to_the_game() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    fs::write(root.join(GAME_EXE), b"exe").unwrap();
    let mut cfg = Config::default();
    cfg.paths.game_dir = root.into();
    cfg.paths.larp_exe = root.join("cocaine.exe");
    cfg.paths.cache_dir = root.join("cache");
    cfg.paths.data_dir = root.join("data");
    cfg.launch.prepare_mode = "balanced".into();
    for console in ["series-s", "series-x"] {
        cfg.launch.console = console.into();
        for ultrawide in [true, false] {
            cfg.launch.ultrawide = ultrawide;
            for resolution in [DEFAULT, "3440x1440"] {
                cfg.launch.resolution = resolution.into();
                for kind in [Kind::Play, Kind::Shaders] {
                    let cmd = prepare_command(&cfg, root, kind).unwrap();
                    let env = |name: &str| {
                        cmd.get_envs()
                            .find(|(k, _)| *k == OsStr::new(name))
                            .and_then(|(_, v)| v)
                    };
                    assert_eq!(
                        env("LARP_RESOLUTION"),
                        (resolution != DEFAULT).then(|| OsStr::new(resolution))
                    );
                    assert_eq!(
                        env("LARP_ULTRAWIDE"),
                        Some(OsStr::new(if ultrawide { "1" } else { "0" }))
                    );
                }
            }
        }
    }
}
