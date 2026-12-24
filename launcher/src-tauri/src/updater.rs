use std::{
    cmp::Ordering,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Component, Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use reqwest::{
    StatusCode, Url,
    blocking::{Client, Response},
    redirect::Policy,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter};
use tempfile::NamedTempFile;
use zip::ZipArchive;

use crate::{config::Config, process};

pub const REPO: &str = match option_env!("COCAINE_UPDATE_REPO") {
    Some(r) => r,
    // Cocaine's own releases. The upstream project's must never replace this build.
    None => "Bddha0/Cocaine",
};

/// Where releases are published when `COCAINE_UPDATE_REPO` is configured at build time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    GitHub,
}

impl Source {
    fn name(self) -> &'static str {
        match self {
            Source::GitHub => "GitHub",
        }
    }

    /// The list, not `/latest`: that one leaves out releases marked as pre-release.
    fn releases_api(self) -> String {
        match self {
            Source::GitHub => format!("https://api.github.com/repos/{REPO}/releases?per_page=30"),
        }
    }

    fn latest_page(self) -> String {
        match self {
            Source::GitHub => format!("https://github.com/{REPO}/releases/latest"),
        }
    }
}
pub const ASSET_NAME: &str = "cocaine-win64.zip";
pub const CHECKSUMS_NAME: &str = "SHA256SUMS.txt";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

const MAX_RELEASE_ZIP: u64 = 256 * 1024 * 1024;
const MAX_RELEASE_MEMBER: u64 = 128 * 1024 * 1024;

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateInfo {
    pub current_version: String,
    pub latest_version: String,
    pub update_available: bool,
    pub release_name: String,
    pub release_url: String,
    pub notes: String,
    pub asset_url: Option<String>,
    pub asset_size: Option<u64>,
    pub checksums_url: Option<String>,
    /// Which release host this came from ("GitHub" or "git.gtahub.st").
    pub source: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateProgress {
    pub stage: String,
    pub message: String,
    pub bytes: u64,
    pub total: Option<u64>,
}

#[derive(Deserialize)]
struct GitHubRelease {
    tag_name: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    body: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    assets: Vec<GitHubAsset>,
}

#[derive(Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct SemVer {
    major: u64,
    minor: u64,
    patch: u64,
    pre: String,
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => self.pre.cmp(&other.pre),
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn parse_semver(raw: &str) -> Option<SemVer> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let (core, pre) = match stripped.split_once('-') {
        Some((c, p)) => (c, p.to_owned()),
        None => (stripped, String::new()),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().unwrap_or("0").parse().ok()?;
    let patch = parts.next().unwrap_or("0").parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(SemVer {
        major,
        minor,
        patch,
        pre,
    })
}

pub fn is_newer(current: &str, latest: &str) -> bool {
    match (parse_semver(current), parse_semver(latest)) {
        (Some(cur), Some(lat)) => lat > cur,
        _ => false,
    }
}

// Read the stamp without running the configured executable. Development
// builds have no unique release ID and must not authorize an automatic repair.
pub(crate) fn installed_build_id(path: &Path) -> Option<String> {
    let file = File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > MAX_RELEASE_MEMBER {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(MAX_RELEASE_MEMBER + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 != meta.len() || !bytes.starts_with(b"MZ") {
        return None;
    }
    let mut stamp = None;
    for (offset, _) in bytes.iter().enumerate().filter(|(_, b)| **b == b'C') {
        let Some(id) = bytes[offset..]
            .strip_prefix(b"COCAINE-BUILD-ID:")
            .and_then(|t| t.get(..28))
        else {
            continue;
        };
        if id[..12].iter().all(u8::is_ascii_hexdigit)
            && id[12] == b'-'
            && id[13..27].iter().all(u8::is_ascii_digit)
            && id[27] == b';'
        {
            if stamp.is_some_and(|previous| previous != id) {
                return None;
            }
            stamp = Some(id);
        }
    }
    Some(std::str::from_utf8(&stamp?[..27]).ok()?.to_owned())
}

fn parse_checksum(contents: &str, filename: &str) -> Option<String> {
    for line in contents.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let hash = parts.next()?;
        let name = parts.next().unwrap_or("").trim_start_matches('*');
        if hash.len() == 64
            && hash.bytes().all(|b| b.is_ascii_hexdigit())
            && (name.eq_ignore_ascii_case(filename)
                || Path::new(name)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case(filename)))
        {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

fn allowed_update_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let host = rest.split('/').next().unwrap_or("");
    matches!(
        host,
        "api.github.com"
            | "github.com"
            | "objects.githubusercontent.com"
            | "release-assets.githubusercontent.com"
            | "uploads.github.com"
            | "git.gtahub.st"
    )
}

fn http_client(timeout: Duration) -> Result<Client> {
    Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(timeout)
        .redirect(Policy::custom(|attempt| {
            if attempt.previous().len() >= 10 || !allowed_update_url(attempt.url().as_str()) {
                attempt.error("Unexpected updater redirect")
            } else {
                attempt.follow()
            }
        }))
        .user_agent(format!("Cocaine-Launcher/{CURRENT_VERSION}"))
        .build()
        .context("Creating HTTP client for updater")
}

/// Remove any `.old` / `.new` launcher artifact left behind by a previous self-update.
pub fn cleanup_old_launcher() {
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let old = append_suffix(&exe, ".old");
    if old.is_file() {
        let _ = fs::remove_file(&old);
    }
    let staged = append_suffix(&exe, ".new");
    if staged.is_file() {
        let _ = fs::remove_file(&staged);
    }
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// The latest release, from GitHub when `COCAINE_UPDATE_REPO` is configured.
pub fn check() -> Result<UpdateInfo> {
    if REPO.is_empty() {
        return Ok(UpdateInfo {
            current_version: CURRENT_VERSION.to_owned(),
            latest_version: CURRENT_VERSION.to_owned(),
            update_available: false,
            release_name: format!("Cocaine v{CURRENT_VERSION}"),
            release_url: String::new(),
            notes: "Standalone Cocaine community build (auto-update repository not configured).".to_owned(),
            asset_url: None,
            asset_size: None,
            checksums_url: None,
            source: "Local".to_owned(),
        });
    }
    check_source(Source::GitHub)
}

fn check_source(source: Source) -> Result<UpdateInfo> {
    let client = http_client(Duration::from_secs(20))?;
    let response = client
        .get(source.releases_api())
        .header("Accept", "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28")
        .send()
        .with_context(|| format!("Checking {} for Cocaine updates", source.name()))?;
    // Follow /latest without fetching the release HTML or spending another API request.
    check_response(source, response, || {
        client.head(source.latest_page()).send()
    })
}

// Only accept one version segment from the configured repository. Never splice
// arbitrary redirect paths, credentials or query strings into download URLs.
fn github_release_tag<'a>(repo: &str, url: &'a Url) -> Option<&'a str> {
    if url.scheme() != "https"
        || url.host_str() != Some("github.com")
        || url.port().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return None;
    }
    let path = url.path().strip_suffix('/').unwrap_or(url.path());
    let (prefix, tag) = path.rsplit_once("/releases/tag/")?;
    if !prefix.strip_prefix('/')?.eq_ignore_ascii_case(repo)
        || !tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
        || tag.ends_with('-')
    {
        return None;
    }
    parse_semver(tag)?;
    Some(tag)
}

// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later.
// Pin both downloads to the same tag. The normal SHA-256 check is mandatory
// even when the REST API could not supply asset metadata.
fn github_page_info(page: Response) -> Result<UpdateInfo> {
    ensure!(
        page.status().is_success(),
        "GitHub releases page returned HTTP {}",
        page.status()
    );
    let tag = github_release_tag(REPO, page.url())
        .context("GitHub did not redirect to a valid release tag for this repository")?;
    let version = tag.trim_start_matches(['v', 'V']);
    let releases = format!("https://github.com/{REPO}/releases");
    Ok(UpdateInfo {
        current_version: CURRENT_VERSION.to_owned(),
        latest_version: version.to_owned(),
        update_available: is_newer(CURRENT_VERSION, version),
        release_name: tag.to_owned(),
        release_url: format!("{releases}/tag/{tag}"),
        notes: String::new(),
        asset_url: Some(format!("{releases}/download/{tag}/{ASSET_NAME}")),
        asset_size: None,
        checksums_url: Some(format!("{releases}/download/{tag}/{CHECKSUMS_NAME}")),
        source: Source::GitHub.name().to_owned(),
    })
}

/// The highest version with a package to install, pre-releases included. GitHub lists by date.
fn newest_release(releases: Vec<GitHubRelease>) -> Option<GitHubRelease> {
    releases
        .into_iter()
        .filter(|r| !r.draft && r.assets.iter().any(|a| a.name.eq_ignore_ascii_case(ASSET_NAME)))
        .filter_map(|r| Some((parse_semver(&r.tag_name)?, r)))
        .max_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, r)| r)
}

fn check_response(
    source: Source,
    response: Response,
    latest_page: impl FnOnce() -> reqwest::Result<Response>,
) -> Result<UpdateInfo> {
    let name = source.name();
    let status = response.status();
    if !status.is_success() {
        if matches!(
            status,
            StatusCode::FORBIDDEN | StatusCode::TOO_MANY_REQUESTS
        ) || response
            .headers()
            .get("x-ratelimit-remaining")
            .is_some_and(|v| v == "0")
        {
            return latest_page()
                .context("Resolving the latest GitHub release")
                .and_then(github_page_info)
                .map_err(|e| {
                    anyhow!("{name} API returned HTTP {status}. Release fallback failed: {e:#}")
                });
        }
        ensure!(
            status != StatusCode::NOT_FOUND,
            "No Cocaine release has been published on GitHub yet."
        );
        bail!("{name} returned HTTP {status}");
    }
    let body = response
        .text()
        .with_context(|| format!("Reading the {name} release response"))?;
    let releases: Vec<GitHubRelease> = serde_json::from_str(&body)
        .with_context(|| format!("Parsing the {name} release metadata"))?;
    let release = newest_release(releases).context("No Cocaine release has been published on GitHub yet.")?;
    let latest_version = release
        .tag_name
        .trim()
        .trim_start_matches(['v', 'V'])
        .to_owned();
    let asset = release
        .assets
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case(ASSET_NAME));
    let checksums = release
        .assets
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case(CHECKSUMS_NAME));
    let update_available = is_newer(CURRENT_VERSION, &latest_version) && asset.is_some();

    Ok(UpdateInfo {
        current_version: CURRENT_VERSION.to_owned(),
        latest_version,
        update_available,
        release_name: if release.name.trim().is_empty() {
            release.tag_name
        } else {
            release.name
        },
        release_url: if release.html_url.is_empty() {
            source.latest_page()
        } else {
            release.html_url
        },
        notes: release.body,
        asset_url: asset.map(|a| a.browser_download_url.clone()),
        asset_size: asset.map(|a| a.size),
        checksums_url: checksums.map(|a| a.browser_download_url.clone()),
        source: name.to_owned(),
    })
}

fn emit_progress(app: &AppHandle, stage: &str, message: impl Into<String>, bytes: u64, total: Option<u64>) {
    let _ = app.emit(
        "update-progress",
        UpdateProgress {
            stage: stage.to_owned(),
            message: message.into(),
            bytes,
            total,
        },
    );
}

fn download_verified_zip(
    app: &AppHandle,
    client: &Client,
    info: &UpdateInfo,
    dir: &Path,
) -> Result<NamedTempFile> {
    let asset_url = info
        .asset_url
        .as_deref()
        .context("Release is missing cocaine-win64.zip")?;
    ensure!(
        allowed_update_url(asset_url),
        "Refusing download from an unknown host"
    );

    let checksums_url = info
        .checksums_url
        .as_deref()
        .context("Release is missing SHA256SUMS.txt — cannot verify update integrity")?;
    ensure!(
        allowed_update_url(checksums_url),
        "Refusing checksums from an unknown host"
    );

    emit_progress(
        app,
        "checking",
        format!("Fetching checksums for v{}…", info.latest_version),
        0,
        info.asset_size,
    );
    let sums_resp = client
        .get(checksums_url)
        .send()
        .context("Downloading SHA256SUMS.txt")?;
    ensure!(
        sums_resp.status().is_success(),
        "SHA256SUMS.txt download returned HTTP {}",
        sums_resp.status()
    );
    let sums_text = sums_resp.text().context("Reading SHA256SUMS.txt")?;
    let expected_hash = parse_checksum(&sums_text, ASSET_NAME)
        .with_context(|| format!("SHA256SUMS.txt did not contain a SHA-256 entry for {ASSET_NAME}"))?;

    emit_progress(
        app,
        "downloading",
        format!("Downloading Cocaine v{}…", info.latest_version),
        0,
        info.asset_size,
    );
    let mut response = client
        .get(asset_url)
        .send()
        .context("Downloading cocaine-win64.zip")?;
    ensure!(
        response.status().is_success(),
        "Update download returned HTTP {}",
        response.status()
    );
    let total = response.content_length().or(info.asset_size);
    if let Some(len) = total {
        ensure!(len <= MAX_RELEASE_ZIP, "Update archive exceeds size limit");
    }

    let mut temp = NamedTempFile::new_in(dir)
        .or_else(|_| NamedTempFile::new())
        .context("Creating temporary download file")?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut downloaded = 0u64;
    let mut last_emit = Instant::now();
    loop {
        let n = response
            .read(&mut buffer)
            .context("Reading update archive")?;
        if n == 0 {
            break;
        }
        downloaded += n as u64;
        ensure!(
            downloaded <= MAX_RELEASE_ZIP,
            "Update archive exceeded size limit"
        );
        hasher.update(&buffer[..n]);
        temp.write_all(&buffer[..n])
            .context("Writing update archive")?;
        if last_emit.elapsed() >= Duration::from_millis(100) {
            emit_progress(
                app,
                "downloading",
                format!("Downloading Cocaine v{}…", info.latest_version),
                downloaded,
                total,
            );
            last_emit = Instant::now();
        }
    }
    temp.flush().context("Flushing update archive")?;
    temp.as_file_mut().seek(SeekFrom::Start(0))?;

    emit_progress(
        app,
        "verifying",
        "Verifying SHA-256 checksum…",
        downloaded,
        total,
    );
    let actual_hash = format!("{:x}", hasher.finalize());
    ensure!(
        actual_hash.eq_ignore_ascii_case(&expected_hash),
        "SHA-256 mismatch for {ASSET_NAME}: expected {expected_hash}, got {actual_hash}"
    );

    Ok(temp)
}

// Restrict shader-pack extraction to an explicit safe allowlist of current and
// planned plain-text declaration extensions (never a denylist that could miss
// shell-handled formats like .msc/.sct/.msix). apply_archive also requires
// a nonempty, matching DXIL in the same ZIP.
fn update_shader_name(name: &str) -> bool {
    let Some(ext) = crate::pcsetup::shader_extension(name) else {
        return false;
    };
    !name.bytes().any(|b| b.is_ascii_uppercase())
        && matches!(
            ext,
            "dxil"
                | "views"
                | "interface"
                | "cbvs"
                | "srvs"
                | "tsrvs"
                | "tuavs"
                | "uavs"
                | "samplers"
                | "roots"
                | "bindings"
                | "meta"
                | "manifest"
                | "json"
                | "toml"
                | "txt"
                | "cfg"
        )
}

/// Relative path allowed to be extracted from a TEQUILA release archive.
/// Never touches `data/`, `cache/`, runtime DLL folders, `launcher-config.json`, or game files.
fn allowed_release_entry(raw: &str) -> Option<PathBuf> {
    let normalized = raw.replace('\\', "/");
    let trimmed = normalized.trim_start_matches("./");
    if trimmed.is_empty() || trimmed.ends_with('/') {
        return None;
    }
    let path = Path::new(trimmed);
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(part) => clean.push(part),
            _ => return None,
        }
    }
    let mut iter = clean.components();
    let first = iter.next()?.as_os_str().to_str()?;
    let second = iter.next();
    match (first, second) {
        (
            "cocaine.exe" | "cocaine-launcher.exe" | "LICENSE" | "README.md"
            | "CHANGELOG.md",
            None,
        ) => Some(clean),
        ("shader-replace", Some(file)) => {
            let name = file.as_os_str().to_str()?;
            let name = if crate::pcsetup::SHADER_SUBDIRS.contains(&name) {
                iter.next()?.as_os_str().to_str()?
            } else {
                name
            };
            (iter.next().is_none() && update_shader_name(name)).then_some(clean)
        }
        ("scripts" | "licenses" | "docs", Some(_)) => Some(clean),
        _ => None,
    }
}

fn write_atomic_file(dest: &Path, bytes: &[u8]) -> Result<()> {
    let parent = dest
        .parent()
        .context("Missing destination parent directory")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("Creating folder {}", parent.display()))?;
    let mut temp = NamedTempFile::new_in(parent)
        .with_context(|| format!("Creating temp file in {}", parent.display()))?;
    temp.write_all(bytes)
        .with_context(|| format!("Writing {}", dest.display()))?;
    temp.flush()?;
    temp.as_file().sync_all()?;
    match temp.persist(dest) {
        Ok(_) => Ok(()),
        Err(err) => {
            // On Windows `persist` fails if destination is read-only or locked; try explicit replace.
            let file = err.file;
            if dest.exists() {
                fs::remove_file(dest).with_context(|| {
                    format!(
                        "Could not replace {} — close Cocaine / the game before updating",
                        dest.display()
                    )
                })?;
            }
            file.persist(dest)
                .map(|_| ())
                .map_err(|e| anyhow!("Replacing {}: {}", dest.display(), e.error))
        }
    }
}

// Keep the previous package until the new launcher actually starts.
// Publish the rollback directory with one rename, before the first live write.
const JOURNAL: &str = ".cocaine-rollback";
#[derive(Serialize, Deserialize)]
struct Journal {
    launcher_sha: String,
    // Backups use indices, never paths from the ZIP.
    files: Vec<(PathBuf, Option<String>)>,
}

fn install_lock(root: &Path) -> Result<File> {
    let file = File::options().read(true).write(true).create(true).truncate(false)
        .open(root.join(".cocaine-install.lock"))?;
    file.try_lock().context("Another Cocaine installation is running")?;
    Ok(file)
}

fn sha_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn plan_rollback(root: &Path, launcher_sha: &str, paths: &[PathBuf]) -> Result<()> {
    let temp = tempfile::Builder::new().prefix(".cocaine-backup-").tempdir_in(root)?;
    let mut files = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for path in paths {
        ensure!(seen.insert(path.as_os_str().to_ascii_lowercase()), "Duplicate update destination");
        let dest = root.join(path);
        let original = if dest.try_exists()? {
            let bytes = fs::read(&dest)?;
            let mut copy = File::create(temp.path().join(files.len().to_string()))?;
            copy.write_all(&bytes)?;
            copy.sync_all()?;
            Some(format!("{:x}", Sha256::digest(&bytes)))
        } else {
            None
        };
        files.push((path.clone(), original));
    }
    let journal = Journal { launcher_sha: launcher_sha.to_owned(), files };
    let mut manifest = File::create(temp.path().join("index.json"))?;
    serde_json::to_writer(&mut manifest, &journal)?;
    manifest.sync_all()?;
    drop(manifest);
    fs::rename(temp.path(), root.join(JOURNAL))?;
    Ok(())
}

fn recover(root: &Path, launched: Option<&Path>) -> Result<()> {
    let dir = root.join(JOURNAL);
    if !dir.try_exists()? { return Ok(()); }
    let info: Journal = serde_json::from_slice(&fs::read(dir.join("index.json"))?)?;
    let committed = match launched {
        Some(exe) => dir.join("complete").is_file() && format!("{:x}", Sha256::digest(fs::read(exe)?)) == info.launcher_sha,
        None => false,
    };
    if !committed {
        for (i, (path, old)) in info.files.iter().enumerate().rev() {
            let checked = allowed_release_entry(path.to_str().context("Invalid update path")?);
            // The journal also covers nested retired variants and pack markers.
            let retired = path.strip_prefix("shader-replace").is_ok_and(|inner| {
                inner
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)))
                    && inner
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|name| {
                            name == ".shader-pack-version"
                                || update_shader_name(&name.to_ascii_lowercase())
                        })
            });
            ensure!(
                (checked.as_ref() == Some(path) || retired)
                    && path != Path::new("cocaine-launcher.exe"),
                "Unexpected rollback destination"
            );
            let dest = root.join(path);
            if let Some(expected) = old {
                let bytes = fs::read(dir.join(i.to_string()))?;
                ensure!(&format!("{:x}", Sha256::digest(&bytes)) == expected, "Damaged update backup");
                if fs::read(&dest).ok().as_ref() != Some(&bytes) {
                    write_atomic_file(&dest, &bytes)?;
                }
            } else if dest.try_exists()? {
                fs::remove_file(dest)?;
            }
        }
    }
    // A second interruption during cleanup can only leave an inert temp dir.
    let retired = tempfile::Builder::new().prefix(".cocaine-done-").tempdir_in(root)?;
    fs::rename(dir, retired.path().join("completed"))?;
    Ok(())
}

pub fn recover_installation() -> Result<()> {
    let exe = std::env::current_exe()?;
    let root = exe.parent().context("Missing install directory")?;
    if root.join(JOURNAL).try_exists()? {
        let _lock = install_lock(root)?;
        recover(root, Some(&exe)).context("Restoring an interrupted Cocaine update")?;
    }
    Ok(())
}
fn self_replace_executable(current_exe: &Path, new_bytes: &[u8]) -> Result<()> {
    let parent = current_exe
        .parent()
        .context("Current launcher path has no parent directory")?;
    let staged = append_suffix(current_exe, ".new");
    let backup = append_suffix(current_exe, ".old");

    {
        let mut f = File::create(&staged)
            .with_context(|| format!("Staging {}", staged.display()))?;
        f.write_all(new_bytes)
            .with_context(|| format!("Writing {}", staged.display()))?;
        f.sync_all()?;
    }

    if backup.exists() {
        let _ = fs::remove_file(&backup);
    }

    // Windows allows renaming a running executable on the same volume.
    fs::rename(current_exe, &backup).with_context(|| {
        format!(
            "Backing up running launcher in {} before replacement",
            parent.display()
        )
    })?;

    if let Err(err) = fs::rename(&staged, current_exe) {
        let _ = fs::rename(&backup, current_exe);
        let _ = fs::remove_file(&staged);
        return Err(err).with_context(|| format!("Installing updated {}", current_exe.display()));
    }

    Ok(())
}

// Walk only the packaged trees. Retired shaders use the same rollback
// journal as overwritten files. Never follow a symlink or junction.
fn collect_retired_shaders(
    root: &Path,
    relative: &Path,
    incoming: &std::collections::HashSet<std::ffi::OsString>,
    destinations: &mut Vec<PathBuf>,
) -> Result<()> {
    let dir = root.join("shader-replace").join(relative);
    let metadata = match fs::symlink_metadata(&dir) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        result => result?,
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        ensure!(
            metadata.file_attributes() & 0x400 == 0,
            "Linked shader directory {}",
            dir.display()
        );
    }
    ensure!(
        metadata.is_dir(),
        "Invalid shader directory {}",
        dir.display()
    );
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let rel = relative.join(&name);
        let kind = entry.file_type()?;
        if (relative.as_os_str().is_empty()
            && crate::pcsetup::SHADER_SUBDIRS
                .iter()
                .any(|d| name.eq_ignore_ascii_case(d)))
            || (!relative.as_os_str().is_empty() && kind.is_dir())
        {
            collect_retired_shaders(root, &rel, incoming, destinations)?;
        } else if kind.is_file()
            && name.to_str().is_some_and(|n| {
                update_shader_name(&n.to_ascii_lowercase()) || n == ".shader-pack-version"
            })
            && !incoming.contains(&rel.as_os_str().to_ascii_lowercase())
        {
            destinations.push(Path::new("shader-replace").join(rel));
        }
    }
    Ok(())
}

/// Extract validated payload entries from `archive_file` into `install_dir`.
/// Returns any new `cocaine-launcher.exe` bytes separately so the caller can perform
/// self-replacement only after every non-launcher file (including `cocaine.exe`) succeeds.
fn apply_archive(archive_file: File, install_dir: &Path) -> Result<(Option<Vec<u8>>, bool)> {
    ensure!(!install_dir.join(JOURNAL).try_exists()?, "Restart Cocaine to recover the previous update");
    let mut archive = ZipArchive::new(archive_file).context("Opening downloaded ZIP archive")?;
    let mut entries: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    let mut launcher_bytes: Option<Vec<u8>> = None;
    let mut installed_vodka_exe = false;

    for i in 0..archive.len() {
        let mut member = archive.by_index(i).context("Reading ZIP entry")?;
        if member.is_dir() {
            continue;
        }
        let Some(rel) = allowed_release_entry(member.name()) else {
            // 0.5.1: a later release's new shader-replace/ folder is skipped, never the whole
            // update: 0.4.3 refused 0.5.0 that way for shader-replace/raw/. Nothing outside the
            // allow-list is written either way.
            if member.name().replace('\\', "/").trim_start_matches("./").starts_with("shader-replace/") {
                eprintln!("updater: skipping shader pack entry {} this launcher does not know", member.name());
            }
            continue;
        };
        ensure!(
            member.size() <= MAX_RELEASE_MEMBER,
            "Archive member {} exceeds size limit",
            rel.display()
        );
        let mut bytes = Vec::with_capacity(member.size().min(MAX_RELEASE_MEMBER) as usize);
        member
            .by_ref()
            .take(MAX_RELEASE_MEMBER + 1)
            .read_to_end(&mut bytes)
            .with_context(|| format!("Extracting {}", rel.display()))?;
        ensure!(
            bytes.len() as u64 <= MAX_RELEASE_MEMBER,
            "Archive member {} exceeded size limit",
            rel.display()
        );
        if rel == Path::new("cocaine-launcher.exe") {
            launcher_bytes = Some(bytes);
        } else {
            if rel == Path::new("cocaine.exe") {
                installed_vodka_exe = true;
            }
            entries.push((rel, bytes));
        }
    }

    ensure!(
        !entries.is_empty() || launcher_bytes.is_some(),
        "Downloaded release archive contained no Cocaine files"
    );

    // Replace cocaine.exe first so if an external game process holds a lock we abort cleanly
    // before touching shader-replace/ or the launcher executable.
    entries.sort_by_key(|(rel, _)| if rel == Path::new("cocaine.exe") { 0 } else { 1 });

    // Track shipped shader-replace/ files so retired .dxil/.views files left over from
    // older releases are pruned once the new release is written.
    let mut new_shader_files = std::collections::HashSet::new();
    let mut destinations = Vec::new();
    for (rel, bytes) in &entries {
        destinations.push(rel.clone());
        if let Ok(inner) = rel.strip_prefix("shader-replace") {
            ensure!(!bytes.is_empty(), "Empty shader file {}", inner.display());
            new_shader_files.insert(inner.as_os_str().to_ascii_lowercase());
        }
    }
    let retained = destinations.len();
    if !new_shader_files.is_empty() {
        for name in &new_shader_files {
            let dxil = Path::new(name).file_name().context("Missing shader name")?;
            ensure!(
                new_shader_files.contains(Path::new(dxil).with_extension("dxil").as_os_str()),
                "Orphaned shader file {}",
                Path::new(name).display()
            );
        }
        collect_retired_shaders(
            install_dir,
            Path::new(""),
            &new_shader_files,
            &mut destinations,
        )?;
    }

    // The journal names the launcher that must start for the update to count: the new
    // one, or the running one when the archive carries none.
    let launcher_sha = match &launcher_bytes {
        Some(bytes) => sha_hex(bytes),
        None => sha_hex(&fs::read(std::env::current_exe()?)?),
    };
    plan_rollback(install_dir, &launcher_sha, &destinations)?;
    for (rel, bytes) in entries {
        write_atomic_file(&install_dir.join(rel), &bytes)?;
    }
    for rel in &destinations[retained..] {
        fs::remove_file(install_dir.join(rel))?;
    }
    File::create(install_dir.join(JOURNAL).join("complete"))?.sync_all()?;
    Ok((launcher_bytes, installed_vodka_exe))
}

/// Download, SHA-256 verify, extract, self-replace, and relaunch VODKA from the latest GitHub Release.
pub fn install_and_restart(app: &AppHandle, base: &Path, core_exe: &Path) -> Result<UpdateInfo> {
    let info = check()?;
    if !info.update_available {
        bail!("Cocaine v{} is already up to date", info.current_version);
    }

    let current_exe = std::env::current_exe().context("Locating current launcher executable")?;
    let own_dir = current_exe.parent().context("Could not determine Cocaine install directory")?;
    let install_dir = if own_dir.join("cocaine.exe").is_file() {
        // The package this launcher belongs to. A path set to another copy, such as Cocaine 1,
        // must not have that copy replaced.
        own_dir.to_owned()
    } else if !core_exe.as_os_str().is_empty() {
        core_exe
            .parent()
            .map(Path::to_owned)
            .or_else(|| current_exe.parent().map(Path::to_owned))
            .context("Could not determine Cocaine install directory")?
    } else {
        current_exe
            .parent()
            .map(Path::to_owned)
            .context("Could not determine Cocaine install directory")?
    };

    let client = http_client(Duration::from_secs(300))?;
    let temp = download_verified_zip(app, &client, &info, &install_dir)?;

    emit_progress(
        app,
        "installing",
        format!("Installing Cocaine v{}…", info.latest_version),
        0,
        None,
    );
    let archive_file = temp.reopen().context("Reopening downloaded update archive")?;
    let lock = install_lock(&install_dir)?;
    ensure!(!install_dir.join(JOURNAL).try_exists()?, "Restart to finish the previous update");
    let applied = apply_archive(archive_file, &install_dir).and_then(|(launcher_bytes, installed)| {
        if let Some(new_launcher) = &launcher_bytes {
            self_replace_executable(&current_exe, new_launcher)?;
        }
        Ok((launcher_bytes, installed))
    });
    let (launcher_bytes, installed_cocaine_exe) = match applied {
        Ok(done) => done,
        Err(error) => {
            recover(&install_dir, None).context("Update failed and recovery needs a restart")?;
            return Err(error);
        }
    };
    drop(temp);
    drop(lock);

    if installed_cocaine_exe {
        if let Ok(mut cfg) = Config::load(base) {
            if crate::config::migrate_core_exe(&mut cfg.paths, Some(&install_dir)) {
                let _ = cfg.save(base);
            }
        }
    }

    let mut relaunch_target = current_exe.clone();
    if let Some(new_launcher) = launcher_bytes {
        let canonical_launcher = install_dir.join("cocaine-launcher.exe");
        if canonical_launcher != current_exe {
            let _ = write_atomic_file(&canonical_launcher, &new_launcher);
            relaunch_target = canonical_launcher;
        }
    }

    emit_progress(
        app,
        "restarting",
        format!("Updated to v{} — restarting Cocaine…", info.latest_version),
        0,
        None,
    );

    process::command(&relaunch_target)
        .spawn()
        .with_context(|| format!("Relaunching {}", relaunch_target.display()))?;
    app.exit(0);
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::ResponseBuilderExt;
    use tauri::http;
    use zip::write::SimpleFileOptions;


    #[test]
    fn shader_variant_folders_are_allowed() {
        for sub in ["nvidia-od", "raw"] {
            let entry = format!("shader-replace/{sub}/0123456789abcdef.compute.dxil");
            assert!(allowed_release_entry(&entry).is_some(), "{entry}");
        }
        assert!(allowed_release_entry("shader-replace/other/0123456789abcdef.compute.dxil").is_none());
        assert!(allowed_release_entry("shader-replace/raw/x/0123456789abcdef.compute.dxil").is_none());
    }
    #[test]
    fn updates_come_from_cocaines_own_releases() {
        assert_eq!(REPO, "Bddha0/Cocaine");
        let missing: Response = http::Response::builder().status(404).body("").unwrap().into();
        let error = check_response(Source::GitHub, missing, || panic!("no fallback")).unwrap_err();
        assert!(error.to_string().contains("No Cocaine release"), "{error:#}");
    }

    #[test]
    fn the_highest_version_with_a_package_wins() {
        let release = |tag: &str, draft: bool, asset: &str| {
            format!(r#"{{"tag_name":"{tag}","draft":{draft},"prerelease":true,"assets":[{{"name":"{asset}","browser_download_url":"https://github.com/z"}}]}}"#)
        };
        let list = [
            release("v2.0.9", false, ASSET_NAME),
            release("v2.0.10", false, ASSET_NAME),
            release("v2.0.11", false, "other.zip"),
            release("v2.0.12", true, ASSET_NAME),
            release("test", false, ASSET_NAME),
        ];
        let parse = |body: &str| serde_json::from_str::<Vec<GitHubRelease>>(body).unwrap();
        assert_eq!(newest_release(parse(&format!("[{}]", list.join(",")))).unwrap().tag_name, "v2.0.10");
        assert!(newest_release(parse("[]")).is_none());
    }

    #[test]
    fn an_update_package_leaves_runtimes_saves_and_settings_alone() {
        let dir = tempfile::tempdir().unwrap();
        let kept = ["dlss/nvngx_dlss.dll", "D3D12/D3D12Core.dll", "SDL3.dll", "cocaine-portable.txt",
            "data/save.bin", "mods/worldsmit.dll", "launcher-config.json"];
        for name in kept {
            let path = dir.path().join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"mine").unwrap();
        }
        let mut file = tempfile::tempfile().unwrap();
        let mut zip = zip::ZipWriter::new(&mut file);
        for name in kept.iter().chain(&["cocaine.exe", "cocaine-launcher.exe"]) {
            zip.start_file(*name, SimpleFileOptions::default()).unwrap();
            zip.write_all(b"new").unwrap();
        }
        zip.finish().unwrap();
        let (launcher, core) = apply_archive(file, dir.path()).unwrap();
        assert!(core && launcher.as_deref() == Some(b"new"));
        assert_eq!(fs::read(dir.path().join("cocaine.exe")).unwrap(), b"new");
        for name in kept {
            assert_eq!(fs::read(dir.path().join(name)).unwrap(), b"mine", "{name}");
        }
    }

    #[test]
    fn latest_redirect_extracts_the_original_version_segment() {
        for (suffix, tag) in [
            ("v0.4.4", "v0.4.4"),
            ("V1.2.3-rc.1/", "V1.2.3-rc.1"),
            ("1.2.3?ref=latest#notes", "1.2.3"),
        ] {
            let url = Url::parse(&format!(
                "https://github.com/Owner/Port/releases/tag/{suffix}"
            ))
            .unwrap();
            assert_eq!(github_release_tag("owner/port", &url), Some(tag));
        }
    }

    #[test]
    fn latest_redirect_rejects_wrong_origin_repo_and_unsafe_tags() {
        for raw in [
            "http://github.com/o/p/releases/tag/v1",
            "https://github.com.evil.example/o/p/releases/tag/v1",
            "https://evil@github.com/o/p/releases/tag/v1",
            "https://github.com:8443/o/p/releases/tag/v1",
            "https://github.com/other/p/releases/tag/v1",
            "https://github.com/o/p2/releases/tag/v1",
            "https://github.com/o/p/releases/latest",
            "https://github.com/o/p/releases/tag/",
            "https://github.com/o/p/releases/tag/nightly",
            "https://github.com/o/p/releases/tag/v1.2.3-/file",
            "https://github.com/o/p/releases/tag/v1.2.3-rc%2Ffile",
            "https://github.com/o/p/releases/tag/v1.2.3-rc%5Cfile",
            "https://github.com/o/p/releases/tag/v1.2.3-",
        ] {
            assert_eq!(
                github_release_tag("o/p", &Url::parse(raw).unwrap()),
                None,
                "{raw}"
            );
        }
    }

    fn page_response(status: u16, path: &str) -> Response {
        http::Response::builder()
            .status(status)
            .url(Url::parse(&format!("https://github.com/{REPO}/releases/{path}")).unwrap())
            .body("")
            .unwrap()
            .into()
    }

    #[test]
    fn github_rate_limit_pins_both_downloads_to_the_redirect_tag() {
        for status in [403, 429, 503] {
            let mut api = http::Response::builder().status(status);
            if status == 503 {
                api = api.header("x-ratelimit-remaining", "0");
            }
            let info = check_response(Source::GitHub, api.body("limited").unwrap().into(), || {
                Ok(page_response(200, "tag/v99.1.2?ref=latest"))
            })
            .unwrap();
            let base = format!("https://github.com/{REPO}/releases");
            assert!(info.update_available);
            assert_eq!(info.latest_version, "99.1.2");
            assert_eq!(info.release_name, "v99.1.2");
            assert_eq!(info.release_url, format!("{base}/tag/v99.1.2"));
            assert_eq!(
                info.asset_url.unwrap(),
                format!("{base}/download/v99.1.2/cocaine-win64.zip")
            );
            assert_eq!(
                info.checksums_url.unwrap(),
                format!("{base}/download/v99.1.2/SHA256SUMS.txt")
            );
            assert_eq!(info.asset_size, None);
            assert_eq!(info.source, Source::GitHub.name());
        }
        for version in ["0.0.0", CURRENT_VERSION] {
            let page = page_response(200, &format!("tag/v{version}"));
            assert!(!github_page_info(page).unwrap().update_available);
        }
    }

    #[test]
    fn github_fallback_reports_both_failures() {
        for (page, expected) in [
            (page_response(404, "tag/v1"), "404"),
            (page_response(200, "latest"), "valid release tag"),
        ] {
            let api = http::Response::builder().status(403).body("").unwrap();
            let err = check_response(Source::GitHub, api.into(), || Ok(page)).unwrap_err();
            let message = err.to_string();
            assert!(
                message.contains("403") && message.contains(expected),
                "{message}"
            );
        }
    }

    #[test]
    fn github_preserves_successful_metadata_and_unrelated_errors() {
        let no_page = || panic!("unexpected release fallback");
        let body = r#"[{"tag_name":"v99.1.2","body":"notes","prerelease":true,"assets":[
            {"name":"cocaine-win64.zip","browser_download_url":"https://github.com/zip","size":42}
        ]}]"#;
        // The final request in the quota is still a successful API response.
        let api = http::Response::builder()
            .header("x-ratelimit-remaining", "0")
            .body(body)
            .unwrap();
        let info = check_response(Source::GitHub, api.into(), no_page).unwrap();
        assert_eq!(info.notes, "notes");
        assert_eq!(info.asset_size, Some(42));
        assert_eq!(info.asset_url.as_deref(), Some("https://github.com/zip"));
        assert!(info.checksums_url.is_none());
        for status in [200, 401, 404, 500, 503] {
            let api = http::Response::builder()
                .status(status)
                .body("invalid")
                .unwrap();
            assert!(check_response(Source::GitHub, api.into(), no_page).is_err());
        }
    }

    #[test]
    fn semver_ordering_handles_v_prefix_and_prereleases() {
        assert!(is_newer("0.1.1", "0.2.0"));
        assert!(is_newer("0.1.1", "v0.2.0"));
        assert!(is_newer("0.2.9", "0.2.10"));
        assert!(is_newer("0.2.0-beta.1", "0.2.0"));
        assert!(!is_newer("0.2.0", "0.2.0"));
        assert!(!is_newer("0.2.0", "0.1.9"));
        assert!(!is_newer("0.2.0", "0.2.0-rc.1"));
        assert!(!is_newer("0.2.0", "not-a-version"));
    }

    // Run the exact updater replacement/launch path in a disposable directory.
    // A child running from the installed name replaces its own mapped image,
    // then launches the new one to process the committed journal.
    #[test]
    #[cfg(windows)]
    fn live_self_replace_and_relaunch() {
        const NAME: &str = "updater::tests::live_self_replace_and_relaunch";
        let exe = std::env::current_exe().unwrap();
        if exe.file_name().is_some_and(|n| n == "cocaine-launcher.exe")
            && exe.parent().unwrap().file_name().is_some_and(|n| n.to_string_lossy().starts_with("cocaine-test-"))
        {
            let root = exe.parent().unwrap();
            if root.join(JOURNAL).exists() {
                recover_installation().unwrap();
                assert!(!root.join(JOURNAL).exists());
                assert_eq!(fs::read(root.join("cocaine.exe")).unwrap(), b"new core");
                fs::write(root.join("restarted"), b"ok").unwrap();
                return;
            }
            let mut bytes = fs::read(&exe).unwrap();
            // Harmless PE overlay distinguishes the two process images.
            bytes.extend_from_slice(b"Cocaine test fixture");
            let lock = install_lock(root).unwrap();
            plan_rollback(root, &sha_hex(&bytes), &[PathBuf::from("cocaine.exe")]).unwrap();
            write_atomic_file(&root.join("cocaine.exe"), b"new core").unwrap();
            fs::write(root.join(JOURNAL).join("complete"), b"").unwrap();
            self_replace_executable(&exe, &bytes).unwrap();
            drop(lock);
            assert!(process::command(&exe).args(["--exact", NAME]).status().unwrap().success());
            return;
        }
        let temp = tempfile::Builder::new().prefix("cocaine-test-").tempdir().unwrap();
        let target = temp.path().join("cocaine-launcher.exe");
        fs::copy(exe, &target).unwrap();
        fs::write(temp.path().join("cocaine.exe"), b"old core").unwrap();
        assert!(process::command(&target).args(["--exact", NAME]).status().unwrap().success());
        assert_eq!(fs::read(temp.path().join("restarted")).unwrap(), b"ok");
        assert!(append_suffix(&target, ".old").is_file());
    }

    #[test]
    fn recovery_is_repeatable_and_keeps_the_active_release_coherent() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let core = root.join("cocaine.exe");
        let launcher = root.join("cocaine-launcher.exe");
        let added = root.join("README.md");
        fs::write(&core, b"original").unwrap();
        fs::write(&launcher, b"old launcher").unwrap();
        let paths = vec![PathBuf::from("cocaine.exe"), PathBuf::from("README.md")];
        plan_rollback(root, &sha_hex(b"next"), &paths).unwrap();
        fs::write(&core, b"incomplete").unwrap();
        fs::write(&added, b"partial").unwrap();
        recover(root, Some(&launcher)).unwrap();
        recover(root, Some(&launcher)).unwrap();
        assert_eq!(fs::read(&core).unwrap(), b"original");
        assert!(!added.exists());
        plan_rollback(root, &sha_hex(b"next"), &paths).unwrap();
        fs::write(&core, b"complete").unwrap();
        fs::write(root.join(JOURNAL).join("complete"), b"").unwrap();
        fs::write(&launcher, b"next").unwrap();
        recover(root, Some(&launcher)).unwrap();
        assert_eq!(fs::read(&core).unwrap(), b"complete");
        assert!(!root.join(JOURNAL).exists());
        let _lock = install_lock(root).unwrap();
        assert!(install_lock(root).is_err());
    }

    #[test]
    fn parses_sha256sums_lines() {
        let hash = "6d8e088e9e26c112fccf49f4655b974637f537947412da59fe8942ec71a720ae";
        let text = format!("# release sums\n{hash}  cocaine-win64.zip\n");
        assert_eq!(parse_checksum(&text, ASSET_NAME).as_deref(), Some(hash));
        let star = format!("{} *dist/cocaine-win64.zip\n", hash.to_uppercase());
        assert_eq!(parse_checksum(&star, ASSET_NAME).as_deref(), Some(hash));
        assert_eq!(parse_checksum("badhash  cocaine-win64.zip", ASSET_NAME), None);
    }

    #[test]
    fn release_stamps_reject_mixed_or_development_binaries() {
        let temp = tempfile::tempdir().unwrap();
        let exe = temp.path().join("cocaine.exe");
        let id = "123456abcdef-20261216000000";
        fs::write(&exe, format!("MZ...COCAINE-BUILD-ID:{id};")).unwrap();
        assert_eq!(installed_build_id(&exe).as_deref(), Some(id));
        fs::write(
            &exe,
            format!("MZ...COCAINE-BUILD-ID:{id};COCAINE-BUILD-ID:000000abcdef-20261216000000;"),
        )
        .unwrap();
        assert_eq!(installed_build_id(&exe), None);
        fs::write(&exe, "MZ...COCAINE-BUILD-ID:0.2.0-dev;").unwrap();
        assert_eq!(installed_build_id(&exe), None);
    }

    #[test]
    fn orphaned_sidecars_abort_before_the_update_is_published() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        fs::write(root.join("cocaine.exe"), b"original").unwrap();
        let zip = root.join("partial.zip");
        let mut archive = zip::ZipWriter::new(File::create(&zip).unwrap());
        archive
            .start_file("cocaine.exe", SimpleFileOptions::default())
            .unwrap();
        archive.write_all(b"replacement").unwrap();
        archive
            .start_file(
                "shader-replace/0123456789abcdef.compute.tuavs",
                SimpleFileOptions::default(),
            )
            .unwrap();
        archive.write_all(b"declaration").unwrap();
        drop(archive.finish().unwrap());
        let error = apply_archive(File::open(zip).unwrap(), root).unwrap_err();
        assert!(error.to_string().contains("Orphaned shader file"));
        assert_eq!(fs::read(root.join("cocaine.exe")).unwrap(), b"original");
        assert!(!root.join(JOURNAL).exists());
    }

    #[test]
    fn shader_update_prunes_retired_variants_and_rolls_back_all_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let dir = root.join("shader-replace");
        fs::create_dir_all(dir.join("nvidia-od/old")).unwrap();
        let stale = [
            "123456789abcdef0.compute.cbvs",
            "nvidia-od/123456789abcdef0.compute.dxil",
            "nvidia-od/old/123456789abcdef0.compute.views",
            ".shader-pack-version",
        ];
        for name in stale {
            fs::write(dir.join(name), b"old").unwrap();
        }
        fs::write(dir.join("notes.txt"), b"keep").unwrap();
        let zip = root.join("release.zip");
        let mut archive = zip::ZipWriter::new(File::create(&zip).unwrap());
        let stem = "191ecaed66eea3b1.compute";
        for ext in [
            "dxil",
            "cbvs",
            "srvs",
            "tsrvs",
            "tuavs",
            "views",
            "interface",
        ] {
            archive
                .start_file(
                    format!("shader-replace/{stem}.{ext}"),
                    SimpleFileOptions::default(),
                )
                .unwrap();
            archive.write_all(b"new").unwrap();
        }
        archive
            .start_file(
                format!("shader-replace/nvidia-od/{stem}.dxil"),
                SimpleFileOptions::default(),
            )
            .unwrap();
        archive.write_all(b"variant").unwrap();
        drop(archive.finish().unwrap());
        apply_archive(File::open(zip).unwrap(), root).unwrap();
        for name in stale {
            assert!(!dir.join(name).exists());
        }
        assert_eq!(fs::read(dir.join("notes.txt")).unwrap(), b"keep");
        assert_eq!(
            fs::read(dir.join(format!("nvidia-od/{stem}.dxil"))).unwrap(),
            b"variant"
        );
        recover(root, None).unwrap();
        for name in stale {
            assert_eq!(fs::read(dir.join(name)).unwrap(), b"old");
        }
        assert!(!dir.join(format!("nvidia-od/{stem}.dxil")).exists());
    }

    #[test]
    fn archive_extraction_updates_release_files_and_preserves_user_data() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        fs::create_dir_all(&data_dir).unwrap();
        let save_file = data_dir.join("settings.ini");
        fs::write(&save_file, b"heat_haze=off\n").unwrap();

        let zip_path = dir.path().join("release.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = SimpleFileOptions::default();
            zw.start_file("cocaine.exe", opts).unwrap();
            zw.write_all(b"NEW-COCAINE-CORE").unwrap();
            zw.start_file("cocaine-launcher.exe", opts).unwrap();
            zw.write_all(b"NEW-LAUNCHER").unwrap();
            zw.start_file("shader-replace/0123456789abcdef.pixel.dxil", opts)
                .unwrap();
            zw.write_all(b"SHADER").unwrap();
            // Disallowed entries (traversal and user data) must be ignored.
            zw.start_file("../escape.txt", opts).unwrap();
            zw.write_all(b"NOPE").unwrap();
            zw.start_file("data/settings.ini", opts).unwrap();
            zw.write_all(b"OVERWRITE").unwrap();
            zw.finish().unwrap();
        }

        let (launcher, installed_cocaine) =
            apply_archive(File::open(&zip_path).unwrap(), dir.path()).unwrap();
        assert!(installed_cocaine);
        assert_eq!(launcher.as_deref(), Some(b"NEW-LAUNCHER".as_slice()));
        assert_eq!(fs::read(dir.path().join("cocaine.exe")).unwrap(), b"NEW-COCAINE-CORE");
        assert_eq!(
            fs::read(dir.path().join("shader-replace/0123456789abcdef.pixel.dxil")).unwrap(),
            b"SHADER"
        );
        // User data untouched!
        assert_eq!(fs::read(&save_file).unwrap(), b"heat_haze=off\n");
        assert!(!dir.path().parent().unwrap().join("escape.txt").exists());
    }

    #[test]
    fn allowed_github_hosts_rejects_untrusted_urls() {
        assert!(allowed_update_url(
            "https://github.com/skuza-oss/vodka/releases/download/v0.2.0/vodka-win64.zip"
        ));
        assert!(allowed_update_url(
            "https://objects.githubusercontent.com/abc/vodka-win64.zip"
        ));
        assert!(!allowed_update_url("http://github.com/skuza-oss/vodka"));
        assert!(allowed_update_url(
            "https://git.gtahub.st/attachments/0b5a598c-ceb8-453a-b96b-795148bcf850"
        ));
        assert!(!allowed_update_url("https://git.gtahub.st.evil.example/x.zip"));
        assert!(!allowed_update_url("https://evil.example.com/vodka-win64.zip"));
    }

    /// Network: `cargo test -- --ignored github_release_is_usable`.
    #[test]
    #[ignore]
    fn github_release_is_usable() {
        let source = Source::GitHub;
        let client = http_client(Duration::from_secs(20)).unwrap();
        let limited = http::Response::builder().status(403).body("").unwrap();
        let fallback = check_response(source, limited.into(), || {
            client.head(source.latest_page()).send()
        })
        .expect("GitHub release redirect");
        for url in [&fallback.asset_url, &fallback.checksums_url] {
            let response = client.head(url.as_deref().unwrap()).send().unwrap();
            assert!(response.status().is_success(), "{}", response.status());
        }
        for info in [
            fallback,
            check_source(source).expect("GitHub release check"),
        ] {
            assert_eq!(info.source, source.name());
            assert!(info.asset_url.as_deref().is_some_and(allowed_update_url));
            assert!(
                info.checksums_url
                    .as_deref()
                    .is_some_and(allowed_update_url)
            );
            println!(
                "github latest v{} {:?}",
                info.latest_version, info.asset_url
            );
        }
    }
}
