// Adapted from VODKA v0.7.7 (f87f5a6), GPL-3.0-or-later.
//! Local, opt-in model discovery and ownership for both Feature 18 backends.
mod caller;
mod digest;
mod direct;

use super::{Host, Map, OnceLock, succeeded};
use crate::dlss::{CreateFeature, DestroyParams, EvaluateFeature, Ngx, ReleaseFeature};
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::os::windows::ffi::OsStringExt;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, RawHandle};
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList;
use windows::core::Interface;

const RUNTIME: &str = "nvngx_dlssnr.dll";
const SIGNER: &str = "NVIDIA Corporation";
const INVALID: &str = "Invalid NVIDIA signature on nvngx_dlssnr.dll";
const MISSING: &str = "Install DLSS 5 NR via Get Runtimes";
const NO_NGX: &str = "The NVIDIA NGX core is unavailable";
const NOT_LOCAL: &str = "Use absolute local NGX model folders without redirects";
const UNVERIFIED: &str = "Cannot verify all local copies of nvngx_dlssnr.dll";

const BAD_HASH: &str = "Invalid openNR DLL. Reinstall via Get Runtimes";
pub(super) const UPDATE: &str = "Update the NVIDIA driver to 610.88 or newer";
pub(super) const OUT_OF_DATE: u32 = 0xBAD0_000C;
// The Windows driver gate in OptiScaler-NR-PreSR-MFG #60. Forcing direct
// mode on drivers without Feature 18 support can hang the GPU.
const MIN_DRIVER: u32 = 61088;

#[path = "../../vendor.rs"]
mod vendor;
use vendor::Card;

/// Capacity-qualified PRO 5000 adapters retain the regular workstation
/// branding and suffix checks, including the vendor and Wine gates.
fn card(vendor: u32, wine: bool, name: &str) -> Option<Card> {
    vendor::card(vendor, wine, name).or_else(|| {
        let name = name.trim_end_matches('\0').to_ascii_uppercase();
        let mut parts: Vec<_> = name.split_ascii_whitespace().collect();
        let start = usize::from(parts.first() == Some(&"NVIDIA"));
        if !matches!(&parts[start..], ["RTX", "PRO", "5000", "48GB" | "72GB", "BLACKWELL", ..]) {
            return None;
        }
        parts.remove(start + 3);
        vendor::card(vendor, wine, &parts.join(" "))
    })
}

fn drive_letter(path: &Path) -> Option<u8> {
    let Some(Component::Prefix(prefix)) = path.components().next() else {
        return None;
    };
    match prefix.kind() {
        Prefix::Disk(drive) | Prefix::VerbatimDisk(drive) => Some(drive),
        _ => None,
    }
}

// Reject UNC, network drives, SUBST aliases and ambiguous relative locations
// before walking any directories. NGX's global search policy is unchanged.
fn local(path: &Path) -> bool {
    let Some(drive) = drive_letter(path) else {
        return false;
    };
    if !path.has_root()
        || !path.components().skip(2).all(
            |c| matches!(c, Component::Normal(name) if !name.as_encoded_bytes().contains(&b':')),
        )
    {
        return false;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryDosDeviceW(name: *const u16, target: *mut u16, len: u32) -> u32;
        fn GetDriveTypeW(root: *const u16) -> u32;
    }
    let name = [u16::from(drive), b':' as u16, 0];
    let mut target = [0u16; 1024];
    // SAFETY: terminated drive name and writable buffer. The first string
    // is the current mapping. Require a direct device, never a path alias.
    let n = unsafe { QueryDosDeviceW(name.as_ptr(), target.as_mut_ptr(), target.len() as u32) };
    let first = target[..n as usize]
        .split(|&c| c == 0)
        .next()
        .unwrap_or_default();
    let device = String::from_utf16_lossy(first);
    if !device
        .strip_prefix(r"\Device\")
        .is_some_and(|s| !s.is_empty() && !s.contains('\\'))
    {
        return false;
    }
    let root = [u16::from(drive), b':' as u16, b'\\' as u16, 0];
    // SAFETY: a terminated drive root. Only removable, fixed or RAM disks.
    matches!(unsafe { GetDriveTypeW(root.as_ptr()) }, 2 | 3 | 6)
}

// Keep the checked path pinned against rename for delayed NGX loads.
// Only directory handles share writes. The model stays read-only.
struct LocalCopy {
    _parents: Vec<File>,
    model: File,
}

fn check_component(
    attributes: u32,
    is_directory: bool,
    directory: bool,
) -> Result<(), &'static str> {
    const REPARSE_POINT: u32 = 0x400;
    if attributes & REPARSE_POINT != 0 || is_directory != directory {
        return Err(NOT_LOCAL);
    }
    Ok(())
}

fn check_handle(file: &File, directory: bool) -> Result<(), &'static str> {
    let metadata = file.metadata().map_err(|_| UNVERIFIED)?;
    check_component(metadata.file_attributes(), metadata.is_dir(), directory)
}

fn open_component(path: &Path, directory: bool) -> Result<Option<File>, &'static str> {
    use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, FILE_SHARE_WRITE};

    const OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const BACKUP_SEMANTICS: u32 = 0x0200_0000;
    let mut options = OpenOptions::new();
    options
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(OPEN_REPARSE_POINT | BACKUP_SEMANTICS);
    if directory {
        // Replacing a sibling such as bindings.ini needs FILE_ADD_FILE on its
        // parent. Keep FILE_LIST_DIRECTORY and deny delete sharing on the path.
        options
            .access_mode(0x81) // FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE);
    }
    let file = match options.open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(UNVERIFIED),
    };
    check_handle(&file, directory)?;
    Ok(Some(file))
}

fn resolved_path(file: &File) -> Result<PathBuf, &'static str> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFinalPathNameByHandleW(file: RawHandle, path: *mut u16, len: u32, flags: u32) -> u32;
    }
    let mut path = vec![0u16; 32768];
    // SAFETY: live handle and writable UTF-16 buffer. Zero flags request
    // the normalized DOS path of the open file.
    let n = unsafe {
        GetFinalPathNameByHandleW(
            file.as_raw_handle(),
            path.as_mut_ptr(),
            path.len() as u32,
            0,
        )
    } as usize;
    if n == 0 || n >= path.len() {
        return Err(UNVERIFIED);
    }
    Ok(std::ffi::OsString::from_wide(&path[..n]).into())
}

fn file_id(file: &File) -> Result<[u64; 3], &'static str> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandleEx(
            file: RawHandle,
            class: i32,
            data: *mut u8,
            size: u32,
        ) -> i32;
    }
    // FILE_ID_INFO contains a volume serial and a 128-bit file ID.
    let mut id = [0u64; 3];
    // SAFETY: FileIdInfo (18), live handle, aligned output of the exact size.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            18,
            id.as_mut_ptr().cast(),
            size_of_val(&id) as u32,
        )
    };
    (ok != 0).then_some(id).ok_or(UNVERIFIED)
}

fn same_location(path: &Path, resolved: &Path) -> bool {
    // The handle uses a verbatim drive prefix even for an ordinary DOS
    // path. Compare the drive and each component, preserving non-UTF8 names.
    let name = |c: Component<'_>| c.as_os_str().to_ascii_lowercase();
    local(resolved)
        && drive_letter(resolved) == drive_letter(path)
        && resolved
            .components()
            .skip(2)
            .map(name)
            .eq(path.components().skip(2).map(name))
}

fn local_copy(dir: &Path) -> Result<Option<LocalCopy>, &'static str> {
    if !local(dir) {
        return Err(NOT_LOCAL);
    }
    // OPEN_REPARSE_POINT protects only the last component of an open.
    // Walk outwards from the drive root, never opening a child of a link.
    let mut parents = Vec::new();
    for parent in dir.ancestors().collect::<Vec<_>>().into_iter().rev() {
        let Some(handle) = open_component(parent, true)? else {
            return Ok(None);
        };
        parents.push(handle);
    }
    let path = dir.join(RUNTIME);
    let Some(model) = open_pinned_model(&path, &parents)? else {
        return Ok(None);
    };
    if !same_location(&path, &resolved_path(&model)?) {
        return Err(NOT_LOCAL);
    }
    Ok(Some(LocalCopy {
        _parents: parents,
        model,
    }))
}

fn open_pinned_model(path: &Path, parents: &[File]) -> Result<Option<File>, &'static str> {
    let Some(model) = open_component(path, false)? else {
        return Ok(None);
    };
    // Recheck the held directories for reparse points now that the open
    // model keeps the path nonempty.
    for parent in parents {
        check_handle(parent, true)?;
    }
    Ok(Some(model))
}

fn verify_copy(dir: &Path) -> Result<Option<LocalCopy>, &'static str> {
    let Some(copy) = local_copy(dir)? else {
        return Ok(None);
    };
    let path = dir.join(RUNTIME);
    // Do not expose paths or certificate details in diagnostics.
    crate::streamline::verify_signed_by(&path, SIGNER).map_err(|_| INVALID)?;
    copy.recheck(&path)?;
    Ok(Some(copy))
}

impl LocalCopy {
    fn recheck(&self, path: &Path) -> Result<(), &'static str> {
        let verified = open_component(path, false)?.ok_or(UNVERIFIED)?;
        if file_id(&verified)? != file_id(&self.model)? {
            return Err(UNVERIFIED);
        }
        Ok(())
    }
}

struct Compatibility {
    copy: LocalCopy,
    path: PathBuf,
}

fn compatibility(program: &Path) -> Result<Compatibility, &'static str> {
    // NGX search overrides never select an unsigned runtime.
    let dir = program.join("dlss-nr-compat");
    let copy = local_copy(&dir)?.ok_or(MISSING)?;
    // Hash the pinned file itself. Never reopen by name to read the bytes.
    let hash = digest::sha256(&copy.model).ok_or(UNVERIFIED)?;
    if !digest::allowed(&hash) {
        return Err(BAD_HASH);
    }
    let path = dir.join(RUNTIME);
    copy.recheck(&path)?;
    Ok(Compatibility { copy, path })
}

#[derive(Default, Clone, Copy)]
struct Capabilities {
    available: Option<i32>,
    needs_driver: Option<i32>,
    init_result: Option<u32>,
}

impl Capabilities {
    fn needs_update(self) -> bool {
        self.needs_driver.is_some_and(|v| v != 0) || self.init_result == Some(OUT_OF_DATE)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Route {
    SignedNgx,
    OpenNrDirect,
}

fn select(
    card: Card,
    signed: bool,
    driver: Option<u32>,
    caps: Capabilities,
) -> Result<Route, &'static str> {
    if driver.is_some_and(|v| v < MIN_DRIVER) || caps.needs_update() {
        return Err(UPDATE);
    }
    if signed && caps.available == Some(1) {
        return Ok(Route::SignedNgx);
    }
    if card == Card::Legacy {
        // A missing driver version cannot establish that direct mode is safe.
        driver.ok_or("Cannot verify NVIDIA driver version for openNR")?;
        return Ok(Route::OpenNrDirect);
    }
    Err(if !signed {
        MISSING
    } else {
        "NGX did not offer DLSS 5. Check driver and runtime"
    })
}

// NGX owns all parameter maps, including those passed to openNR. Never
// destroy one through a feature DLL. Each map has a single owner.
struct Parameters {
    map: Map,
    destroy: DestroyParams,
}

// SAFETY: private maps accessed only under the NGX lock.
unsafe impl Send for Parameters {}
// SAFETY: all map reads, writes and destruction are serialized by that lock.
unsafe impl Sync for Parameters {}

impl Parameters {
    fn new(ngx: &Ngx) -> Result<Self, &'static str> {
        let _held = crate::dlss::lock();
        let mut params = std::ptr::null_mut();
        // SAFETY: the core writes a private capability map.
        let result = unsafe { (ngx.capability)(&mut params) };
        if result == OUT_OF_DATE {
            return Err(UPDATE);
        }
        if !succeeded(result) || params.is_null() {
            return Err("NGX capability query failed");
        }
        Ok(Self {
            map: Map {
                params,
                layout: ngx.layout,
            },
            destroy: ngx.destroy,
        })
    }

    fn probe(&self) -> Capabilities {
        let _held = crate::dlss::lock();
        Capabilities {
            available: self.map.get_i32(c"DLSSNR.Available"),
            needs_driver: self.map.get_i32(c"DLSSNR.NeedsUpdatedDriver"),
            init_result: self
                .map
                .get_i32(c"DLSSNR.FeatureInitResult")
                .map(|v| v as u32),
        }
    }
}

impl Drop for Parameters {
    fn drop(&mut self) {
        let _held = crate::dlss::lock();
        // SAFETY: unique map, destroyed by its allocating core.
        unsafe { (self.destroy)(self.map.params) };
    }
}

#[derive(Debug)]
pub(super) struct Evidence {
    model: String,
    card: Card,
    driver: Option<u32>,
    route: Route,
}

impl Evidence {
    pub(super) fn describe(&self) -> String {
        format!(
            "model={:?} card={:?} driver={:?} route={:?}",
            self.model, self.card, self.driver, self.route
        )
    }

    pub(super) fn blocked(&self) -> bool {
        super::guardrails() && self.conflict(
            super::DIRECT_LEGACY.load(std::sync::atomic::Ordering::Relaxed),
            // The MFG Unlocker, or the INT8 package's DLSS-G hook: either
            // drives DLSS-G past what the card does natively.
            crate::streamline::dlss_fg_unlocker_active(),
            || {
                dlss_fg_count(
                    crate::dlssfg::dlss_wanted_count(),
                    crate::dlssfg::running(),
                    crate::dlssfg::generated_each(),
                )
            },
        )
    }

    fn conflict(&self, allow: bool, resident: bool, generated: impl FnOnce() -> u32) -> bool {
        if self.route != Route::OpenNrDirect || allow || !resident {
            return false;
        }
        // Adapted from VODKA v0.8.0 PR #3790 (@HombaGay420), GPL-3.0-or-later:
        // Ada generates one frame natively even with the MFG Unlocker
        // resident. Only higher counts (3x/4x) go through the unlocker, which
        // hangs the GPU with openNR (#2435/#3756).
        match self.card {
            Card::Legacy if ada(&self.model) => generated() > 1,
            Card::Legacy => generated() > 0,
            Card::Blackwell => false,
        }
    }
}

/// Whether an NR-eligible NVIDIA adapter is an RTX 40 (Ada) one, which
/// `vendor::card` counts with RTX 20/30 as [`Card::Legacy`]: a GeForce
/// RTX 40x0 or a workstation card of the Ada family.
fn ada(model: &str) -> bool {
    let model = model.to_ascii_uppercase();
    let words: Vec<&str> = model.trim_end_matches('\0').split_ascii_whitespace().collect();
    if words.contains(&"ADA") {
        return true;
    }
    words.windows(2).any(|pair| {
        let digits = pair[1].strip_suffix("TI").or_else(|| pair[1].strip_suffix('D')).unwrap_or(pair[1]);
        pair[0] == "RTX" && matches!(digits.as_bytes(), [b'4', b'0', b'1'..=b'9', b'0'..=b'9'])
    })
}

// NR runs before the presenter applies a switch. Cover both sides of it.
fn dlss_fg_count(wanted: u32, running: Option<crate::dlssfg::Generator>, active: u32) -> u32 {
    if running == Some(crate::dlssfg::Generator::Dlss) {
        wanted.max(active)
    } else {
        wanted
    }
}

struct Selection {
    evidence: Evidence,
    _signed: Vec<LocalCopy>,
    compat: Option<Compatibility>,
    ngx: &'static Ngx,
}

// Mirror dlss::prepare: NGX searches the program folder first, then the
// configured model and extra paths. Pin every copy, even after a match.
fn signed_copies<T>(
    program: &Path,
    model: Option<&str>,
    extra_dirs: &[String],
    mut verify: impl FnMut(&Path) -> Result<Option<T>, &'static str>,
) -> Result<Vec<T>, &'static str> {
    let mut copies = Vec::new();
    for dir in std::iter::once(program)
        .chain(model.map(Path::new))
        .chain(extra_dirs.iter().map(Path::new))
    {
        if let Some(copy) = verify(dir)? {
            copies.push(copy);
        }
    }
    Ok(copies)
}

fn discover(host: &Host) -> Result<Selection, &'static str> {
    let desc = host
        .nr_adapter()
        .ok_or("Cannot identify the selected GPU")?;
    let model = String::from_utf16_lossy(&desc.Description)
        .trim_end_matches('\0')
        .to_owned();
    let card = card(desc.VendorId, crate::host::on_wine(), &model)
        .ok_or("Requires an eligible NVIDIA RTX GPU on native Windows")?;
    let ngx = crate::dlss::ngx().ok_or(NO_NGX)?;
    let exe = std::env::current_exe().map_err(|_| "Cannot locate the program folder")?;
    let program = exe.parent().ok_or("Cannot locate the program folder")?;
    // An absent signed model can permit compatibility. An invalid signature
    // or redirect anywhere NGX can search always stops both paths.
    let copies = signed_copies(
        program,
        ngx.model_dir.as_deref(),
        &ngx.extra_dirs,
        verify_copy,
    )?;
    let driver = crate::dlss::driver_version();
    if driver.is_some_and(|v| v < MIN_DRIVER) {
        return Err(UPDATE);
    }
    let caps = Parameters::new(ngx)?.probe();
    let route = select(card, !copies.is_empty(), driver, caps)?;
    let compat = match route {
        Route::SignedNgx => None,
        Route::OpenNrDirect => Some(compatibility(program)?),
    };
    tracing::info!(?route, ?driver, "DLSS neural rendering: selected runtime");
    Ok(Selection {
        evidence: Evidence {
            model,
            card,
            driver,
            route,
        },
        _signed: copies,
        compat,
        ngx,
    })
}

fn selection(host: &Host) -> Result<&'static Selection, &'static str> {
    // Keep the checked paths pinned for delayed loads and subsequent toggles.
    // The direct device session, in contrast, lives only until fence retirement.
    static CHECK: OnceLock<Result<Selection, &'static str>> = OnceLock::new();
    CHECK
        .get_or_init(|| discover(host))
        .as_ref()
        .map_err(|e| *e)
}

pub(super) fn check(host: &Host) -> Result<&'static Evidence, &'static str> {
    selection(host).map(|s| &s.evidence)
}

pub(super) struct Calls {
    create: CreateFeature,
    evaluate: EvaluateFeature,
    release: ReleaseFeature,
}

// Keep the owner inside the direct variant. A test can exercise the same
// retirement path with a drop recorder in place of the loaded module.
pub(super) enum Backend<Owner = direct::Session> {
    SignedNgx(Calls),
    OpenNrDirect(Calls, Owner),
}

impl<Owner> Backend<Owner> {
    fn call<T>(&self, call: impl FnOnce(&Calls) -> T) -> T {
        match self {
            Self::SignedNgx(calls) => call(calls),
            Self::OpenNrDirect(calls, _) => caller::scoped(|| call(calls)),
        }
    }
}

impl Backend {
    // A change of FG while arming the marker is a reversible pause.
    pub(super) fn open(host: &Host) -> Result<Option<Self>, String> {
        let selection = selection(host)?;
        let ngx = selection.ngx;
        match &selection.compat {
            None => Ok(Some(Self::SignedNgx(Calls {
                create: ngx.create,
                evaluate: ngx.evaluate,
                release: ngx.release,
            }))),
            Some(compat) => {
                if selection.evidence.blocked() {
                    return Ok(None);
                }
                let (calls, session) = direct::Session::open(compat, &host.device, ngx)?;
                Ok(Some(Self::OpenNrDirect(calls, session)))
            }
        }
    }
}

/// A private map and handle always travel with their creator, including
/// creation failures and resizes when old and new lists overlap.
pub(super) struct Feature<Owner = direct::Session> {
    params: Parameters,
    session: Arc<Backend<Owner>>,
    handle: usize,
}

impl Feature {
    pub(super) fn prepare(
        session: &Arc<Backend>,
        configure: impl FnOnce(&Map),
    ) -> Result<Self, &'static str> {
        let params = Parameters::new(crate::dlss::ngx().ok_or(NO_NGX)?)?;
        if params.probe().needs_update() {
            return Err(UPDATE);
        }
        let _held = crate::dlss::lock();
        configure(&params.map);
        Ok(Self {
            params,
            session: session.clone(),
            handle: 0,
        })
    }

    pub(super) fn create(&mut self, list: &ID3D12GraphicsCommandList) -> u32 {
        let _held = crate::dlss::lock();
        let mut handle = std::ptr::null_mut();
        // SAFETY: open list, live map, feature 18 and writable out pointer.
        let result = self.session.call(|calls| unsafe {
            (calls.create)(
                list.as_raw(),
                super::NGX_FEATURE_NEURAL_RENDERING,
                self.params.map.params,
                &mut handle,
            )
        });
        self.handle = handle as usize;
        result
    }

    pub(super) fn created(&self) -> bool {
        self.handle != 0
    }

    pub(super) fn evaluate(
        &self,
        list: &ID3D12GraphicsCommandList,
        configure: impl FnOnce(&Map),
    ) -> u32 {
        let _held = crate::dlss::lock();
        configure(&self.params.map);
        // SAFETY: feature and map from this session, open list, inputs held
        // through submission and fence retirement by the presenter.
        self.session.call(|calls| unsafe {
            (calls.evaluate)(
                list.as_raw(),
                self.handle as *const c_void,
                self.params.map.params,
                std::ptr::null(),
            )
        })
    }
}

impl<Owner> Drop for Feature<Owner> {
    fn drop(&mut self) {
        if self.handle == 0 {
            return;
        }
        let _held = crate::dlss::lock();
        // SAFETY: our fence has passed the last list naming this feature.
        let result = self
            .session
            .call(|calls| unsafe { (calls.release)(self.handle as _) });
        if !succeeded(result) {
            tracing::warn!(result, "DLSS neural rendering: feature release failed");
        }
        // Lock drops before the map and finally the session reference.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retired_handles_release_through_their_creator_before_shutdown() {
        use crate::dlss::{LAYOUTS, Params};
        use std::cell::RefCell;
        thread_local! { static EVENTS: RefCell<Vec<(&'static str, usize)>> = const { RefCell::new(Vec::new()) }; }
        fn event(name: &'static str, id: usize) {
            EVENTS.with_borrow_mut(|v| v.push((name, id)));
        }
        struct Owner;
        impl Drop for Owner {
            fn drop(&mut self) {
                event("shutdown", 0);
            }
        }
        unsafe extern "C" fn create(
            _: *mut c_void,
            _: i32,
            _: *mut Params,
            _: *mut *mut c_void,
        ) -> u32 {
            1
        }
        unsafe extern "C" fn eval(
            _: *mut c_void,
            _: *const c_void,
            _: *const Params,
            _: *const c_void,
        ) -> u32 {
            1
        }
        unsafe extern "C" fn signed(handle: *mut c_void) -> u32 {
            event("signed", handle as usize);
            1
        }
        unsafe extern "C" fn direct(handle: *mut c_void) -> u32 {
            event("direct", handle as usize);
            1
        }
        unsafe extern "C" fn destroy(map: *mut Params) -> u32 {
            event("destroy", map as usize);
            1
        }
        let calls = |release| Calls {
            create,
            evaluate: eval,
            release,
        };
        let ngx = Arc::new(Backend::<Owner>::SignedNgx(calls(signed)));
        let compat = Arc::new(Backend::OpenNrDirect(calls(direct), Owner));
        // Opaque IDs, never dereferenced. The retirement queue owns the
        // last reference to both sessions after the presenter lets go.
        let feature = |session: &Arc<Backend<Owner>>, id: usize| Feature {
            session: session.clone(),
            handle: id,
            params: Parameters {
                map: Map {
                    params: (100 + id) as _,
                    layout: LAYOUTS[0],
                },
                destroy,
            },
        };
        let mut retiring = vec![
            (1, feature(&compat, 1)),
            (2, feature(&ngx, 2)),
            (3, feature(&compat, 3)),
        ];
        drop((ngx, compat));
        EVENTS.with_borrow(|v| assert!(v.is_empty()));
        retiring.retain(|(fence, _)| *fence > 2);
        EVENTS.with_borrow(|v| {
            assert_eq!(
                v,
                &[
                    ("direct", 1),
                    ("destroy", 101),
                    ("signed", 2),
                    ("destroy", 102)
                ]
            )
        });
        drop(retiring);
        EVENTS.with_borrow(|v| {
            assert_eq!(&v[4..], &[("direct", 3), ("destroy", 103), ("shutdown", 0)])
        });
    }

    #[test]
    fn compatibility_rejects_redirected_directory_and_dll() {
        // Exercise both kinds of final component without requiring permission
        // to create reparse points. The system junction test walks a real link.
        assert_eq!(check_component(0x410, true, true), Err(NOT_LOCAL));
        assert_eq!(check_component(0x420, false, false), Err(NOT_LOCAL));
        assert_eq!(check_component(0x10, true, false), Err(NOT_LOCAL));
        assert_eq!(check_component(0x20, false, true), Err(NOT_LOCAL));
        assert_eq!(check_component(0x10, true, true), Ok(()));
        assert_eq!(check_component(0x20, false, false), Ok(()));
    }

    #[test]
    fn direct_conflict_tracks_live_dlss_fg_and_residency_only() {
        use crate::dlssfg::Generator::{Dlss, Fsr};
        let mut evidence = Evidence {
            model: "RTX A4500".into(),
            card: Card::Legacy,
            driver: Some(MIN_DRIVER),
            route: Route::OpenNrDirect,
        };
        for (wanted, running, active, blocked) in [
            (0, None, 0, false), // FG off or XeSS
            (1, None, 0, true),
            (0, Some(Dlss), 1, true),
            (1, Some(Fsr), 1, true),
            (0, Some(Fsr), 1, false),
            (0, None, 3, false), // A stale count of a stopped generator.
        ] {
            let fg = || dlss_fg_count(wanted, running, active);
            assert_eq!(evidence.conflict(false, true, fg), blocked);
            assert!(!evidence.conflict(false, false, fg));
            assert!(!evidence.conflict(true, true, fg));
        }
        let description = evidence.describe();
        for field in ["RTX A4500", "Legacy", "61088", "OpenNrDirect"] {
            assert!(description.contains(field));
        }
        evidence.route = Route::SignedNgx;
        assert!(!evidence.conflict(false, true, || 3));
        evidence.route = Route::OpenNrDirect;
        evidence.card = Card::Blackwell;
        assert!(!evidence.conflict(false, true, || 3));
    }

    #[test]
    fn ada_is_told_from_rtx_20_and_30_by_its_name() {
        for name in [
            "NVIDIA GeForce RTX 4070 Ti",
            "NVIDIA GeForce RTX 4090D",
            "NVIDIA GeForce RTX 4060 Laptop GPU",
            "GeForce RTX 4080 SUPER\0",
            "NVIDIA RTX 5000 Ada Generation",
            "NVIDIA RTX 4000 SFF Ada Generation",
        ] {
            assert_eq!(card(0x10de, false, name).map(|_| ada(name)), Some(true), "{name}");
        }
        for name in ["NVIDIA GeForce RTX 3080", "NVIDIA GeForce RTX 2080 Ti", "NVIDIA RTX A4500", "NVIDIA GeForce RTX 5090"] {
            assert!(!ada(name), "{name}");
        }
    }

    #[test]
    fn ada_keeps_native_2x_dlss_fg_with_open_nr_and_pauses_unlocked_3x_4x() {
        use crate::dlssfg::Generator::Dlss;
        let mut evidence = Evidence {
            model: "NVIDIA GeForce RTX 4070 Ti".into(),
            card: Card::Legacy,
            driver: Some(MIN_DRIVER),
            route: Route::OpenNrDirect,
        };
        // Native 2x (one generated frame) runs with openNR, unlocker or not.
        assert!(!evidence.conflict(false, true, || dlss_fg_count(1, Some(Dlss), 1)));
        assert!(!evidence.conflict(false, false, || dlss_fg_count(3, Some(Dlss), 3)));
        // 3x/4x through the unlocker pause openNR, also while switching up.
        assert!(evidence.conflict(false, true, || dlss_fg_count(2, Some(Dlss), 2)));
        assert!(evidence.conflict(false, true, || dlss_fg_count(3, Some(Dlss), 1)));
        assert!(evidence.conflict(false, true, || dlss_fg_count(1, Some(Dlss), 3)));
        // LARP_NR_DIRECT_LEGACY=1 forces it at the player's risk.
        assert!(!evidence.conflict(true, true, || 3));
        // RTX 20/30 have no native DLSS FG: any unlocked count pauses.
        evidence.model = "NVIDIA GeForce RTX 3080".into();
        assert!(evidence.conflict(false, true, || dlss_fg_count(1, Some(Dlss), 1)));
    }

    #[test]
    fn only_native_rtx_candidates_reach_the_ngx_probe() {
        for name in [
            "NVIDIA GeForce RTX 2050 Laptop GPU",
            "GeForce RTX 2080Ti",
            "nvidia geforce rtx 3060",
            "GeForce RTX 3070 Ti Laptop GPU",
            "NVIDIA GeForce RTX 4080 SUPER",
            "NVIDIA GeForce RTX 4090D",
            "NVIDIA GeForce RTX 5090 Laptop GPU",
            "GeForce RTX 5070 Ti",
            "NVIDIA GeForce RTX 5080\0",
        ] {
            assert!(card(0x10de, false, name).is_some());
            assert!(card(0x10de, true, name).is_none());
            assert!(card(0x1002, false, name).is_none());
            assert!(card(0x8086, false, name).is_none());
        }
        for name in [
            "NVIDIA GeForce GTX 1080 Ti",
            "GeForce GTX 1660 SUPER",
            "GeForce GTX 2080",
            "GeForce RTX 1090",
            "GeForce RTX 2000",
            "GeForce RTX 6090",
            "GeForce RTX 4090fake",
            "GeForce RTX 5000",
            "GeForce RTX 50900",
            "RTX 5000",
            "RTX 4000 SFF",
            "GeForce RTX 5000 Ada",
            "NVIDIA Quadro RTX 5000",
            "NVIDIA XRTX A4500",
            "RTX A4500fake",
            "RTX A45000",
            "RTX A9999",
            "RTX A4500 Laptop GPU extra",
            "RTX A4500 Blackwell",
            "RTX 5000 SFF Ada Generation",
            "RTX 5000 AdaFake",
            "RTX 5000 Ada GenerationX",
            "RTX 9000 Ada Generation",
            "RTX PRO 6000",
            "RTX PRO 6000 Ada Generation",
            "RTX PRO 6000 BlackwellFake",
            "RTX PRO 6000 Blackwell Server Edition",
            "RTX PRO 6000 Blackwell Workstation Edition Laptop GPU",
            "RTX PRO 60000 Blackwell",
            "RTX PRO 7000 Blackwell",
            "RTX 5000 Blackwell",
            "RTX PRO 5000 72 GB Blackwell",
            "RTX PRO 5000 96GB Blackwell",
            "RTX PRO 4000 72GB Blackwell",
            "",
        ] {
            assert_eq!(card(0x10de, false, name), None, "{name}");
        }
    }

    #[test]
    fn workstation_models_require_native_nvidia_and_identify_the_architecture() {
        let legacy = [
            "RTX A400",
            "RTX A500 Laptop GPU",
            "RTX A1000 6GB Laptop GPU",
            "RTX A2000",
            "RTX A2000 8GB Laptop GPU",
            "RTX A2000 12GB",
            "RTX A3000 12GB Laptop GPU",
            "RTX A4000 Mobile",
            "NVIDIA RTX A4500",
            "  nViDia  rTx\ta4500 Laptop GPU\0\0",
            "RTX A5000",
            "RTX A5500 Mobile GPU",
            "RTX A6000",
            "RTX 2000 Ada Generation",
            "RTX 3000 Ada Generation Laptop GPU",
            "RTX 3500 Ada Laptop GPU",
            "NVIDIA RTX 4000 Ada Generation",
            "RTX 4000 SFF Ada Generation",
            "RTX 5000 Ada",
            "RTX 6000 ADA GENERATION",
        ];
        let blackwell = [
            "RTX PRO 500 Blackwell Generation Laptop GPU",
            "RTX PRO 1000 Blackwell Mobile",
            "RTX PRO 2000 Blackwell",
            "RTX PRO 3000 Blackwell Laptop GPU",
            "RTX PRO 4000 Blackwell SFF Edition",
            "RTX PRO 4500 Blackwell",
            " nvidia RTX pro  5000 Blackwell Generation Laptop GPU ",
            "NVIDIA RTX PRO 5000 48GB Blackwell",
            "NVIDIA RTX PRO 5000 72GB Blackwell",
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            "RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        ];
        for (names, expected) in [
            (&legacy[..], Card::Legacy),
            (&blackwell[..], Card::Blackwell),
        ] {
            for name in names {
                assert_eq!(card(0x10de, false, name), Some(expected), "{name}");
                assert_eq!(card(0x10de, true, name), None, "{name}");
                assert_eq!(card(0x1002, false, name), None, "{name}");
                assert_eq!(card(0x8086, false, name), None, "{name}");
            }
        }
    }

    #[test]
    fn signed_discovery_uses_only_ngx_search_paths_and_checks_every_copy() {
        let program = Path::new(r"F:\program");
        let model = r"F:\custom\models";
        let extra = [String::from(r"F:\latewarp"), String::from(r"F:\streamline")];
        let mut searched = Vec::new();
        let copies = signed_copies(program, None, &[], |dir| {
            searched.push(dir.to_owned());
            Ok((dir == program).then_some(()))
        })
        .unwrap();
        assert_eq!(searched, [program]);
        assert_eq!(copies.len(), 1);
        let ready = Capabilities {
            available: Some(1),
            ..Default::default()
        };
        assert_eq!(
            select(Card::Blackwell, !copies.is_empty(), Some(MIN_DRIVER), ready),
            Ok(Route::SignedNgx)
        );

        let copies =
            signed_copies(program, Some(model), &extra, |dir| Ok(Some(dir.to_owned()))).unwrap();
        assert_eq!(
            copies,
            [
                program,
                Path::new(model),
                Path::new(&extra[0]),
                Path::new(&extra[1])
            ]
        );
        assert_eq!(
            signed_copies(program, Some(model), &extra, |dir| {
                if dir == Path::new(&extra[1]) {
                    Err(INVALID)
                } else {
                    Ok(Some(()))
                }
            }),
            Err(INVALID)
        );
    }

    #[test]
    fn signed_ngx_wins_and_compatibility_is_limited_to_eligible_cards() {
        const UNSUPPORTED: u32 = 0xBAD0_0001;
        let ready = Capabilities {
            available: Some(1),
            ..Default::default()
        };
        for (name, expected) in [
            ("GeForce RTX 2080", Card::Legacy),
            ("GeForce RTX 3070", Card::Legacy),
            ("GeForce RTX 4090", Card::Legacy),
            ("GeForce RTX 5090", Card::Blackwell),
            ("NVIDIA RTX A4500", Card::Legacy),
            ("RTX 5000 Ada Generation", Card::Legacy),
            (
                "RTX PRO 6000 Blackwell Workstation Edition",
                Card::Blackwell,
            ),
            (
                "RTX PRO 5000 Blackwell Generation Laptop GPU",
                Card::Blackwell,
            ),
        ] {
            let adapter = card(0x10de, false, name).unwrap();
            assert_eq!(adapter, expected, "{name}");
            assert_eq!(
                select(adapter, false, Some(MIN_DRIVER), ready),
                match expected {
                    Card::Blackwell => Err(MISSING),
                    Card::Legacy => Ok(Route::OpenNrDirect),
                },
                "{name}"
            );
            assert!(select(adapter, false, None, ready).is_err(), "{name}");
            assert_eq!(
                select(adapter, true, Some(61664), ready),
                Ok(Route::SignedNgx)
            );
            let unsupported = Capabilities {
                available: Some(0),
                init_result: Some(UNSUPPORTED),
                ..Default::default()
            };
            for signed in [false, true] {
                for caps in [Capabilities::default(), unsupported] {
                    let fallback = select(adapter, signed, Some(61088), caps);
                    if expected == Card::Blackwell {
                        assert!(fallback.is_err(), "{name} must stay signed-NGX-only");
                    } else {
                        assert_eq!(fallback, Ok(Route::OpenNrDirect));
                    }
                }
            }
        }
    }

    #[test]
    fn old_drivers_never_reach_either_backend() {
        for adapter in [Card::Legacy, Card::Blackwell] {
            for signed in [false, true] {
                for available in [Some(1), Some(0), None] {
                    let caps = Capabilities {
                        available,
                        ..Default::default()
                    };
                    for version in [57688, 61087] {
                        assert_eq!(select(adapter, signed, Some(version), caps), Err(UPDATE));
                    }
                    for driver in [None, Some(62147)] {
                        assert_eq!(
                            select(
                                adapter,
                                signed,
                                driver,
                                Capabilities {
                                    needs_driver: Some(1),
                                    ..caps
                                }
                            ),
                            Err(UPDATE)
                        );
                        assert_eq!(
                            select(
                                adapter,
                                signed,
                                driver,
                                Capabilities {
                                    init_result: Some(OUT_OF_DATE),
                                    ..caps
                                }
                            ),
                            Err(UPDATE)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn missing_or_tampered_compatibility_gives_f10_guidance() {
        let root = std::env::temp_dir().join(format!("larp-nr-compat-{}", std::process::id()));
        let compat = root.join("dlss-nr-compat");
        std::fs::create_dir_all(&compat).unwrap();
        assert!(matches!(compatibility(&root), Err(MISSING)));
        let dll = compat.join(RUNTIME);
        std::fs::write(&dll, b"not an allowlisted runtime").unwrap();
        // A compatibility copy next to a relocated model is never a
        // candidate for a program installed in a different directory.
        let program = root.join("bin");
        std::fs::create_dir(&program).unwrap();
        assert!(matches!(compatibility(&program), Err(MISSING)));
        std::fs::remove_dir(program).unwrap();
        assert!(matches!(compatibility(&root), Err(BAD_HASH)));
        for why in [MISSING, BAD_HASH] {
            let status = super::super::failure_status(why);
            assert!(status.contains("Get Runtimes") && status.len() <= 74);
        }
        std::fs::remove_file(dll).unwrap();
        std::fs::remove_dir(compat).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn reject_nonlocal_folders() {
        assert!(!local(Path::new(r"\\server\share")));
        assert!(!local(Path::new("relative")));
        assert!(!local(Path::new(r"F:\models\..\other")));
    }

    #[test]
    fn model_walk_rejects_redirected_paths() {
        let exe = std::env::current_exe().unwrap();
        let opened = open_component(&exe, false).unwrap().unwrap();
        let resolved = resolved_path(&opened).unwrap();
        assert!(same_location(&exe, &resolved));
        assert!(!same_location(&exe.with_file_name(RUNTIME), &resolved));
        assert!(!same_location(
            &exe,
            Path::new(r"\\?\UNC\server\share\nvngx_dlssnr.dll")
        ));
        // Windows normally supplies this compatibility junction. Exercise
        // it read-only, including systems denying directory listing on it.
        if let Some(drive) = std::env::var_os("SystemDrive") {
            let link = PathBuf::from(drive).join(r"\Users\All Users");
            if std::fs::symlink_metadata(&link).is_ok_and(|m| m.file_attributes() & 0x400 != 0) {
                assert!(local_copy(&link.join("missing-nr-child")).is_err());
                assert!(compatibility(&link).is_err());
            }
        }
    }

    #[test]
    fn model_pins_reject_a_file_as_a_directory_at_open_and_recheck() {
        let exe = std::env::current_exe().unwrap();
        assert!(matches!(open_component(&exe, true), Err(NOT_LOCAL)));

        // Supply a wrong-type handle after a valid one to exercise the second
        // check without racing a filesystem change or requiring symlink rights.
        let parent = open_component(exe.parent().unwrap(), true)
            .unwrap()
            .unwrap();
        let wrong = File::open(&exe).unwrap();
        assert!(matches!(
            open_pinned_model(&exe, &[parent, wrong]),
            Err(NOT_LOCAL)
        ));
    }

    #[test]
    fn pinned_directory_allows_bindings_replacement_but_keeps_the_model_read_only() {
        let root = std::env::temp_dir().join(format!("larp-nr-bindings-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let model = root.join(RUNTIME);
        let bindings = root.join("bindings.ini");
        let tmp = root.join("bindings.ini.new");
        std::fs::write(&model, b"test model").unwrap();
        std::fs::write(&bindings, b"old").unwrap();

        let parent = open_component(&root, true).unwrap().unwrap();
        let file = open_pinned_model(&model, std::slice::from_ref(&parent))
            .unwrap()
            .unwrap();
        // Match the F10 save path: replace the old file while NR still holds both handles.
        std::fs::write(&tmp, b"new").unwrap();
        std::fs::rename(&tmp, &bindings).unwrap();
        assert_eq!(std::fs::read(&bindings).unwrap(), b"new");
        assert!(OpenOptions::new().write(true).open(&model).is_err());
        assert!(std::fs::rename(&model, root.join("moved.dll")).is_err());
        drop(file);
        assert!(std::fs::rename(&root, root.with_extension("moved")).is_err());

        drop(parent);
        std::fs::remove_file(bindings).unwrap();
        std::fs::remove_file(model).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn ordinary_local_model_is_pinned_and_still_requires_a_signature() {
        let root = std::env::temp_dir().join(format!("larp-nr-path-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let path = root.join(RUNTIME);
        std::fs::write(&path, b"unsigned model").unwrap();
        let direct = local_copy(&root).unwrap().unwrap();
        assert_eq!(
            file_id(&direct.model).unwrap(),
            file_id(&File::open(&path).unwrap()).unwrap()
        );
        let other = root.join("other.dll");
        std::fs::write(&other, b"unsigned model").unwrap();
        assert_eq!(direct.recheck(&other), Err(UNVERIFIED));
        std::fs::remove_file(other).unwrap();
        assert!(std::fs::rename(&root, root.with_extension("moved")).is_err());
        assert!(matches!(verify_copy(&root), Err(INVALID)));
        drop(direct);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn unsigned_executable_is_rejected_offline() {
        let unsigned = std::env::current_exe().unwrap();
        assert!(crate::streamline::verify_signed_by(&unsigned, SIGNER).is_err());
    }
}
