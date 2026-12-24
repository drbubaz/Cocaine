//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), and compiles the replacement shaders.
//!
//! The replacement shaders (`shaders/replace/`, its `README.md`) are loaded
//! by the layer from `target/shader-replace/`, compiled. They are compiled
//! here so that no build of the program leaves them out or behind their
//! sources: each `<16 hex>.<stage>.hlsl` into `<16 hex>.<stage>.dxil` when
//! that is missing or older than the source or than any include (`*.hlsli`,
//! `*.h` under `shaders/`); and a `.views` or `.interface` file beside a
//! source is copied beside the output. The `.hlsl` files of
//! `shaders/replace/raw` (the raw versions of shadow programs for DLSS Ray
//! Reconstruction, `larp-gpu` `raw_shadows`) are compiled into `raw/` there
//! the same way. A file that fails, or is misnamed, fails the build.
//!
//! The compiler is dxc: the one `DXC` names, else on a Windows host the
//! newest of the Windows Kits, else `dxc` on the path. Flags: `-O3` (dxc's
//! default, stated), plus a separate -Od tiled-shadow variant for affected
//! Blackwell drivers. Validation is on and also writes the container's hash
//! (native D3D12 refuses a container without one outside developer mode);
//! `-Qstrip_reflect` drops the reflection part, which no runtime reads.
//!
//! The script runs again when anything under `shaders/` changes, and when
//! the output folder does: a compiled file taken out of it (to see a fault
//! go with a replacement) is put back by the next build. A build that
//! wrote into that folder is therefore followed by one more run of the
//! script, which writes nothing.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

#[path = "build_support/shader_output.rs"]
mod shader_output;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_support/shader_output.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
    }
    built_in_raw(&[]);
    replacements();
    build_id();
}

/// Embeds `COCAINE_BUILD_ID` (fallback `VODKA_BUILD_ID`, else `<CARGO_PKG_VERSION>-dev`)
/// as `BUILD_ID` in `main.rs`.
fn build_id() {
    println!("cargo:rerun-if-env-changed=COCAINE_BUILD_ID");
    println!("cargo:rerun-if-env-changed=VODKA_BUILD_ID");
    let id = std::env::var("COCAINE_BUILD_ID")
        .ok()
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var("VODKA_BUILD_ID").ok().filter(|v| !v.is_empty()));
    let fallback = concat!(env!("CARGO_PKG_VERSION"), "-dev");
    println!("cargo:rustc-env=COCAINE_BUILD_ID={}", id.as_deref().unwrap_or(fallback));
}

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 4] = [("compute", "cs_6_6"), ("pixel", "ps_6_6"), ("vertex", "vs_6_6"), ("mesh", "ms_6_6")];

/// The target profile of a file named `<16 hex>.<stage>` (without its
/// extension); `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The newest include under `dir`, by modification time.
fn newest_include(dir: &Path, newest: &mut Option<SystemTime>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            newest_include(&path, newest);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("hlsli" | "h")) {
            *newest = (*newest).max(modified(&path));
        }
    }
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
fn compile(dxc: &Path, from: &Path, to: &Path, profile: &str, opt: &str) -> Result<(), String> {
    let part = to.with_extension("dxil.part");
    let run = Command::new(dxc)
        .args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", opt, "-Qstrip_reflect"])
        .arg(from)
        .arg("-Fo")
        .arg(&part)
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()))?;
    if !run.status.success() {
        return Err(format!("{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr)));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

/// The loader checks beside the executable and two directories above it.
/// Only the usual `target/<triple>/<profile>` layout reaches the packager's
/// shader folder that way. Stage the same files beside other Cargo builds, and
/// the raw shadow programs (`raw`) in a folder `raw` there.
fn stage_replacements(out: &Path, built: &[PathBuf], raw: &[PathBuf]) {
    let cargo_out = PathBuf::from(std::env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    // <profile>/build/larp-<hash>/out
    let Some(bin) = cargo_out.ancestors().nth(2)
        .filter(|p| p.ends_with("build")).and_then(Path::parent) else {
        println!("cargo:warning=Cannot locate the profile folder from {}", cargo_out.display());
        return;
    };
    if bin.ancestors().nth(2) == out.parent() {
        return;
    }
    let dir = bin.join("shader-replace");
    println!("cargo:rerun-if-changed={}", dir.display());
    let stage = |dir: &Path, files: &[PathBuf]| {
        if !shader_output::stage(dir, files).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            println!("cargo:warning=Leaving custom shader folder intact: {}", dir.display());
            return false;
        }
        true
    };
    if stage(&dir, built) {
        let sidecar = out.join("nvidia-od").join("191ecaed66eea3b1.compute.dxil");
        if sidecar.is_file() {
            stage(&dir.join("nvidia-od"), &[sidecar]);
        }
        if !raw.is_empty() {
            let sub = dir.join("raw");
            println!("cargo:rerun-if-changed={}", sub.display());
            stage(&sub, raw);
        }
    }
}

// The output directory is locked across builds. Within a build every job
// owns a distinct destination (and staging file). Limit parallel DXC memory
// use even on large machines, and keep cargo -j1 serial.
fn compile_pending(jobs: Vec<(&Path, PathBuf, &str, &str)>, failed: &mut Vec<String>) {
    if jobs.is_empty() {
        return;
    }
    let compiler = dxc();
    let workers = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 4)
        .min(jobs.len());
    let queue = std::sync::Mutex::new(jobs.into_iter());
    let worker = || {
        std::iter::from_fn(|| queue.lock().unwrap().next())
            .filter_map(|(from, to, profile, opt)| compile(&compiler, from, &to, profile, opt).err())
            .collect::<Vec<_>>()
    };
    std::thread::scope(|scope| {
        let others: Vec<_> = (1..workers).map(|_| scope.spawn(worker)).collect();
        failed.extend(worker());
        for handle in others {
            failed.extend(handle.join().unwrap());
        }
    });
    failed.sort_unstable();
}

fn replacements() {
    // The tree this run builds, asked at run time: with one Cargo target folder for several
    // checkouts, Cargo runs a script it compiled in another of them again, and `env!` would
    // name that one (its shaders would be compiled, and embedded, in place of ours).
    let package = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("Cargo sets CARGO_MANIFEST_DIR"));
    let repo = package.ancestors().nth(2).unwrap();
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let out = repo.join("target").join("shader-replace");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    let Ok(entries) = std::fs::read_dir(&sources) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    files.sort();
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    // Debug, release and cross-target builds share this output, even with
    // separate Cargo target directories. Serialize the freshness check and
    // publication so another build cannot rename the same DXC staging file.
    let guard = std::fs::File::options().create(true).truncate(false).read(true).write(true)
        .open(repo.join("target").join("shader-replace.lock"))
        .expect("open shader replacement build lock");
    guard.lock().expect("lock shader replacement outputs");
    let mut include = None;
    newest_include(&shaders, &mut include);
    let raw_sources = raw_sources(&sources.join("raw"));
    let mut jobs = Vec::new();
    let mut failed: Vec<String> = Vec::new();
    let mut built = Vec::new();
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface" | "cbvs" | "srvs" | "tsrvs" | "tuavs") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        let from = modified(path);
        let extension = if kind == "hlsl" { "dxil" } else { kind };
        let to = out.join(format!("{name}.{extension}"));
        built.push(to.clone());
        if kind != "hlsl" {
            if modified(&to) < from
                && let Err(e) = std::fs::copy(path, &to)
            {
                failed.push(format!("{}: {e}", to.display()));
            }
            continue;
        }
        let fresh = |to: &Path| modified(to).is_some_and(|made| Some(made) >= from && Some(made) >= include);
        if !fresh(&to) {
            jobs.push((path.as_path(), to, profile, "-O3"));
        }
        if name == "191ecaed66eea3b1.compute" {
            let dir = out.join("nvidia-od");
            std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            println!("cargo:rerun-if-changed={}", dir.display());
            let od = dir.join(format!("{name}.dxil"));
            if !fresh(&od) {
                jobs.push((path.as_path(), od, profile, "-Od"));
            }
        }
    }
    // Wave 12B: the raw versions of the sun's and the lamps' shadow programs, which run in place of
    // those above while DLSS Ray Reconstruction upscales (`larp-gpu` `raw_shadows`; adapted from
    // NEAT v0.2.0, clemthohere/NEAT-Xbox-compatibility-layer, GPL-3.0-or-later): each
    // `shaders/replace/raw/<16 hex>.compute.hlsl` into `raw/<16 hex>.compute.dxil` beside the
    // others. Their includes are under `shaders/` (`include` above), so the same freshness holds.
    let raw = raw_set(&raw_sources, &out.join("raw"), include, &mut jobs, &mut failed);
    compile_pending(jobs, &mut failed);
    assert!(failed.is_empty(), "replacement shaders:\n{}", failed.join("\n"));
    // A raw source removed or reverted never leaves its output in `raw/` (the folder above is
    // left as it was).
    prune(&out.join("raw"), &raw);
    stage_replacements(&out, &built, &raw);
    built_in_raw(&raw);
}

/// 0.5.1: the raw shadow programs built into the executable
/// (`larp_gpu::shader_replace::set_built_in_raw`), so the release ZIP carries no
/// `shader-replace/raw/`, which the 0.4.3 updater refuses.
fn built_in_raw(raw: &[PathBuf]) {
    let cargo_out = PathBuf::from(std::env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let mut code = String::from("pub(crate) static RAW_SHADOW_PROGRAMS: &[(&str, &[u8])] = &[\n");
    for path in raw {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        println!("cargo:rerun-if-changed={}", path.display());
        code.push_str(&format!("    ({name:?}, include_bytes!({:?})),\n", path.display().to_string()));
    }
    code.push_str("];\n");
    let dest = cargo_out.join("raw_shadow_programs.rs");
    if std::fs::read_to_string(&dest).ok().as_deref() != Some(code.as_str()) {
        std::fs::write(&dest, code).unwrap_or_else(|e| panic!("{}: {e}", dest.display()));
    }
}

/// Compiled files in `dir` (not in its folders) that no source made: a source removed or reverted
/// never leaves its output loaded. Used for `raw/` only.
fn prune(dir: &Path, built: &[PathBuf]) {
    let expected: std::collections::HashSet<&std::ffi::OsStr> = built.iter().filter_map(|p| p.file_name()).collect();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = entry.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e, "dxil" | "views" | "interface" | "cbvs" | "srvs" | "tsrvs" | "tuavs"))
            && p.file_name().is_some_and(|n| !expected.contains(n))
        {
            let _ = std::fs::remove_file(&p);
        }
    }
}

/// The `.hlsl` sources of the raw shadow programs (`shaders/replace/raw`, `dir`), sorted; none
/// when the folder is not there.
fn raw_sources(dir: &Path) -> Vec<PathBuf> {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut sources: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "hlsl"))
        .collect();
    sources.sort();
    sources
}

/// The raw shadow programs (`sources`, [`raw_sources`]): a job into `to` for each stale one, and
/// the outputs they make. Only `<16 hex>.compute.hlsl` compiles there; the `.hlsli` beside them
/// (NEAT's bodies and headers, kept apart from the replacements above) are included.
fn raw_set<'a>(
    sources: &'a [PathBuf],
    to: &Path,
    include: Option<SystemTime>,
    jobs: &mut Vec<(&'a Path, PathBuf, &'static str, &'static str)>,
    failed: &mut Vec<String>,
) -> Vec<PathBuf> {
    if sources.is_empty() {
        return Vec::new();
    }
    std::fs::create_dir_all(to).unwrap_or_else(|e| panic!("{}: {e}", to.display()));
    println!("cargo:rerun-if-changed={}", to.display());
    let mut made = Vec::new();
    for path in sources {
        let Some(name) = path.file_stem().and_then(|s| s.to_str()) else { continue };
        if profile(name) != Some("cs_6_6") {
            failed.push(format!("{}: not named <16 hex digits>.compute.hlsl", path.display()));
            continue;
        }
        let out = to.join(format!("{name}.dxil"));
        let from = modified(path);
        let fresh = modified(&out).is_some_and(|made| Some(made) >= from && Some(made) >= include);
        if !fresh {
            jobs.push((path.as_path(), out.clone(), "cs_6_6", "-O3"));
        }
        made.push(out);
    }
    made
}
