//! The colour of a presented frame without the title's interface, for
//! frame generation's UI exclusion (DLSS-G's `DLSSG.HUDLess`, FSR's
//! `hudless`, Reflex 2 Frame Warp's `Latewarp.HudlessColor`): where the
//! interface is drawn into the texture the title presents by one triangle
//! of the interface composite, the texture as it is before that draw is
//! copied into one of our textures in front of it, and the present after
//! the list's submission tags the frame with the copy. Mirrors Streamline
//! hudless capture. Without it the crosshair, minimap and HUD are warped
//! and ghosted by the generated frames.
//!
//! Ported from `larp-more-better v0.6.3` (GPL-3.0-or-later), adapted to
//! this tree: the copy a list recorded is kept here by the list's recording
//! ([`recorded`]) instead of on `crate::host::HostList`.
//!
//! A copy is recorded by [`before_target_draw`], called from
//! `crate::draw` before a draw into a single colour target with no
//! depth, while frame generation is on ([`wanted`]): the
//! target is one the title presents ([`SHOWN`]) and the draw is the title's
//! interface composite ([`INTERFACE_COMPOSITE`]; `triangle`: one triangle,
//! one instance). One copy a list. A list that recorded one has it taken at
//! its submission ([`list_submitted`] / [`submitted`], from `crate::host`),
//! and the present of its target ([`take_for_frame`] / [`presented`], from
//! `crate::dlssfg`, `crate::fsrfg`, `crate::framewarp`) takes the first copy
//! submitted for it since the target's last present.
//!
//! Under HDR10 the composite's target is not the texture presented: the
//! title's output pass ([`HDR_OUTPUT`]) draws that one from it. The scene is
//! kept in front of the composite there, and the pass drawn twice: from the
//! scene without the interface for the copy, then as the title means it
//! ([`WithoutInterface`]).
//!
//! The copies go to a ring of four textures (six with Frame Warp, which
//! holds one more frame in flight); a texture is free again once no
//! recording, submission or present holds its `Arc`. Where no copy is taken
//! any more they are all let go ([`let_go`]).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATES, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM,
    DXGI_FORMAT_R16G16B16A16_FLOAT,
};
use windows::core::Interface;

use crate::barriers::{LAYOUT_RENDER_TARGET, LAYOUT_UNDEFINED, WHOLE};
use crate::host::{HostList, transition};
use crate::object::This;
use crate::pipeline::host::HostPipeline;
use crate::resource::HostTexture;

/// The title's interface composite where the interface is no plane of the
/// present: one triangle that blends the interface target over the
/// frame's colour, the frame's last draw into the texture it presents.
/// The hashes are the shaders' content hashes (`pipeline.rs` `Shader::hash`,
/// blake3's first 16 hex digits).
pub(crate) const INTERFACE_COMPOSITE: [&str; 2] = ["0602c2384acbb3b2", "a78d088fa55aa495"];

/// Its interface composite under HDR10: it blends the interface over the
/// scene in linear light, in a texture that is not presented.
const HDR_COMPOSITE: [&str; 2] = ["88f437208de70cbf", "6cf64d35bc433830"];
/// The output pass behind it: one triangle that draws the scene, encoded
/// for the display, into the texture presented. A pixel follows from the
/// same pixel of the scene alone and replaces what was there, so the pass
/// drawn a second time leaves nothing of the first.
const HDR_OUTPUT: [&str; 2] = ["8652ce3974dde3c4", "76cf21306691cd0c"];

/// Ring sizes: four copies in flight, six when Frame Warp also reads one.
const RING: usize = 4;
const RING_FRAME_WARP: usize = 6;

static WANTED: AtomicBool = AtomicBool::new(false);

/// The draw path only reads the cached capture state ([`update_wanted`]).
#[inline]
pub(crate) fn wanted() -> bool {
    WANTED.load(Ordering::Relaxed)
}

/// `LARP_FG_HUDLESS=0`: no interface capture at all.
fn switched_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let off = std::env::var("LARP_FG_HUDLESS")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if off {
            tracing::info!("hudless: LARP_FG_HUDLESS=0, interface capture off");
        }
        off
    })
}

/// `LARP_WARP_HUDLESS` (default off): copies are taken for Frame Warp
/// without a frame generator too. It warps the picture presented and reads
/// none of them (up to 191 MB, and a copy of the picture a frame, at 4K).
fn for_warp() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_default_off(&ON, "LARP_WARP_HUDLESS", "interface capture for Frame Warp alone")
}

/// Recomputes [`wanted`] from the live frame-generation state: DLSS-G /
/// MFG generating, any frame generation the presenters reported
/// (`crate::perf_flags::fg_active`) or XeFG, not Frame Warp alone
/// ([`for_warp`]). Called at every present ([`presented`]) and wherever
/// frame generation is switched.
pub(crate) fn update_wanted() {
    // Only these infrequent updates take a lock. Read live inputs under it so
    // an older update cannot publish a stale snapshot over a newer one.
    static UPDATE: Mutex<()> = Mutex::new(());
    let _update = lock(&UPDATE);
    let needed = hudless_needed(
        switched_off(),
        crate::dlssfg::generated_each(),
        crate::perf_flags::fg_active() || crate::xefg::on(),
        crate::framewarp::active() && for_warp(),
    );
    if WANTED.swap(needed, Ordering::Relaxed) != needed {
        tracing::info!(on = needed, "hudless: interface capture for frame generation / Frame Warp");
    }
    if textures_idle(needed, output_twice(), lock(&SCENES).is_some()) {
        let_go();
    }
}

/// Whether nothing fills the capture textures any more: no copy is taken
/// (`needed`), or HDR10's output pass filled them (there is a `pair` of
/// [`Scenes`]) and is not drawn `twice` now. A pause of frame generation
/// changes neither.
fn textures_idle(needed: bool, twice: bool, pair: bool) -> bool {
    !needed || (pair && !twice)
}

/// Lets the capture textures go, up to 265 MB at 4K under HDR10, once what
/// is submitted now has run. Whoever still records or presents with one
/// holds it on its own.
fn let_go() {
    let textures = lock(&HUD_TEXTURES).take();
    let submitted = std::mem::take(&mut *lock(&HUD_SUBMITTED));
    let scenes = lock(&SCENES).take();
    let kept = std::mem::take(&mut *lock(&KEPT_SCENES));
    if textures.is_some() || scenes.is_some() {
        crate::host::retire((textures, submitted, scenes, kept));
    }
}

/// So many presents in a row without a copy of their frame, and the capture
/// textures go; the next copy makes them again. More than a map or a menu
/// mostly stays open. In play the title records HDR10's interface composite
/// and its output pass where no copy comes of them ([`not_twice`]), and the
/// textures its start screens filled would be held to the end of the run.
const PRESENTS_WITHOUT: u32 = 3600;

/// Whether a present, its frame `copied` or not, is the one of a row without
/// (`row`: how many before it) at which the textures go.
fn unused_now(row: &AtomicU32, copied: bool) -> bool {
    if copied {
        row.store(0, Ordering::Relaxed);
        return false;
    }
    row.fetch_add(1, Ordering::Relaxed) + 1 == PRESENTS_WITHOUT
}

/// `LARP_FG_HUDLESS_KEEP=1`: the capture textures stay, used or not.
fn kept_unused() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::renderopt::enabled("LARP_FG_HUDLESS_KEEP"))
}

/// The host textures of the last presents (their addresses): the textures
/// the title presents (it has two, in turn).
static SHOWN: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static SHOWN_NEXT: AtomicU32 = AtomicU32::new(0);

/// A copy of a presented texture taken in front of the interface composite.
struct Copied {
    id: u64,
    /// The host texture copied (its address).
    target: usize,
    texture: Arc<ID3D12Resource>,
}

/// The copies recorded in lists not submitted yet, and those submitted and
/// not presented yet, in submission order.
static HUD_PENDING: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_SUBMITTED: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// Per list recording (the `HostList`'s address and [`HostList::id`]): the
/// copy it recorded. One copy a list; bounded like [`HUD_PENDING`].
static LIST_COPIES: Mutex<Vec<(usize, u64, u64)>> = Mutex::new(Vec::new());

/// The textures the copies go to in turn (a present reads one while later
/// lists may already be recorded), with their size and format.
struct HudlessTextures {
    size: [u32; 2],
    format: i32,
    textures: Vec<Arc<ID3D12Resource>>,
}

static HUD_TEXTURES: Mutex<Option<HudlessTextures>> = Mutex::new(None);

// Since the last line about it (every ten seconds): copies recorded,
// presents tagged with one, presents with frame generation on that had
// none, composite draws, those after a copy in their list, draws of other
// pipelines into a presented texture, copies with no free texture.
static HUD_COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const HUD_COPIES: usize = 0;
const HUD_TAGGED: usize = 1;
const HUD_MISSING: usize = 2;
const HUD_COMPOSITES: usize = 3;
const HUD_AGAIN: usize = 4;
const HUD_OTHERS: usize = 5;
const HUD_BUSY: usize = 6;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// A list's recording, as [`LIST_COPIES`] keys it.
fn recording(list: &HostList) -> (usize, u64) {
    (std::ptr::from_ref(list) as usize, list.id())
}

/// The copy `list` recorded in this recording (0: none).
pub(crate) fn recorded(list: &HostList) -> u64 {
    let key = recording(list);
    lock(&LIST_COPIES).iter().find(|e| (e.0, e.1) == key).map_or(0, |e| e.2)
}

fn mark_recorded(list: &HostList, id: u64) {
    let (at, list_id) = recording(list);
    let mut copies = lock(&LIST_COPIES);
    // A list reset without submission or discard leaves its entry behind;
    // keep the newest few only.
    copies.retain(|e| e.0 != at && id.saturating_sub(e.2) < 16);
    copies.push((at, list_id, id));
}

fn take_recorded(list: &HostList) -> u64 {
    let key = recording(list);
    let mut copies = lock(&LIST_COPIES);
    copies.iter().position(|e| (e.0, e.1) == key).map_or(0, |i| copies.swap_remove(i).2)
}

/// `list` is submitted: its copy, if it recorded one, goes to the presents
/// ([`submitted`]). From `crate::host` at submission, in submission order.
pub(crate) fn list_submitted(list: &HostList) {
    submitted(take_recorded(list));
}

/// `list` is reset or dropped without submission: its copy is dropped
/// ([`discarded`]).
pub(crate) fn list_discarded(list: &HostList) {
    discarded(take_recorded(list));
}

/// What the card's time in the copy [`before_target_draw`] records goes
/// under (`crate::cardzones`): the draw behind it takes a mark of its own.
pub(crate) const CARD_COPY: &str = "layer: frame generation's copy of the colour without the interface";

/// Before a draw of `pipeline` into `target` alone (no depth), with frame
/// generation: if `target` is a texture the title presents and the draw is
/// the title's interface composite ([`INTERFACE_COMPOSITE`]; `triangle`:
/// one triangle, one instance), the target as it is now, the frame
/// without the interface, is copied into a texture of ours, recorded into
/// `list` in front of the draw; the present after the list's submission
/// takes it as the colour without the interface. One copy a list. Other
/// pipelines that draw into a presented texture are named in the log once
/// each with their shader hashes: the interface is in the copy if one of
/// them draws it before the composite, and the hashes say whether the
/// composite's are [`INTERFACE_COMPOSITE`]'s.
///
/// Some: the draw is HDR10's output pass, about to draw the frame without
/// the interface. [`WithoutInterface::copied`] and the same draw once more
/// are to follow it.
pub(crate) fn before_target_draw(
    list: &HostList,
    target: This,
    pipeline: &HostPipeline,
    triangle: bool,
) -> Option<WithoutInterface> {
    if !wanted() {
        return None;
    }
    let texture = crate::resource::host_resource(target)?;
    let shown = texture.as_raw() as usize;
    let hashes = || pipeline.stages.iter().map(|s| s.shader.hash.as_str());
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown) {
        if output_twice() && names(hashes(), &HDR_COMPOSITE) {
            keep_scene(list, target);
        }
        return None;
    }
    let composite = triangle && is_composite(hashes());
    if !composite {
        if triangle
            && output_twice()
            && names(hashes(), &HDR_OUTPUT)
            && let Some(without) = without_interface(list, target)
        {
            return Some(without);
        }
        HUD_COUNTS[HUD_OTHERS].fetch_add(1, Ordering::Relaxed);
        name_other_pipeline(list, pipeline, triangle);
        return None;
    }
    HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Ordering::Relaxed);
    if recorded(list) != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // The target's host copy and the layout it is in at this point of the
    // list's recording: the copy's barriers bracket from and back to it.
    let host_texture = crate::resource::host_copy(target)?;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    let layout = (desc.MipLevels == 1 && desc.DepthOrArraySize == 1)
        .then(|| list.layout_of_now(&host_texture, 0))
        .flatten();
    let Some(layout) = layout else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "frame generation: the presented texture has more than one subresource or no known layout; no \
                 colour without the interface is copied for it (said once)"
            );
        }
        return None;
    };
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    let copy = hudless_texture(texture, id)?;
    crate::cardzones::own(list, CARD_COPY);
    // To a layout that holds the copy's read, the copy, back to the layout
    // the draw's own preparation finds it in.
    let [to, back] =
        crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
    // SAFETY: an open list; the source is in a copy-source layout in it,
    // ours is a copy's destination; same size, one level, formats of one
    // family.
    unsafe { list.list.CopyResource(copy.as_ref(), texture) };
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
    keep_copy(list, id, copy, host_texture);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            pipeline = %pipeline.name,
            state = %pipeline.state,
            "frame generation: the colour without the interface is copied in front of the title's \
             interface composite (first time)"
        );
    }
    None
}

/// `list` has recorded copy `id`, `copy`, of `presented`: it goes to the
/// present behind the list's submission.
fn keep_copy(list: &HostList, id: u64, copy: Arc<ID3D12Resource>, presented: Arc<HostTexture>) {
    let target = presented.texture.as_raw() as usize;
    list.hold(Box::new(copy.clone()));
    // The host copy outlives the title's release of its resource until the
    // list has run.
    list.hold(Box::new(presented));
    let mut pending = lock(&HUD_PENDING);
    pending.retain(|c| id.saturating_sub(c.id) < 16);
    pending.push(Copied { id, target, texture: copy });
    drop(pending);
    mark_recorded(list, id);
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
}

/// Whether HDR10's output pass is drawn twice: only for a frame generator
/// that takes the copy (Frame Warp has no use for it without one). Not with
/// neural rendering: what is shown then is the model's picture of the frame
/// with the interface, and the one without it would be unlike it all over.
fn output_twice() -> bool {
    crate::hdr::hdr_active() && crate::dlssfg::generated_each() != 0 && !crate::dlss::nr::asked()
}

/// Two textures like the scene HDR10's output pass draws: as it is without
/// the interface, and with it while the pass draws it without. One pair for
/// all lists: each writes them before it reads them, on the one graphics
/// queue, and leaves them in the state a copy writes in.
struct Scenes {
    size: [u32; 2],
    format: i32,
    without: ID3D12Resource,
    with: ID3D12Resource,
}

static SCENES: Mutex<Option<Arc<Scenes>>> = Mutex::new(None);

fn scenes(scene: &ID3D12Resource) -> Option<Arc<Scenes>> {
    // SAFETY: a live texture.
    let desc = unsafe { scene.GetDesc() };
    if !plain(&desc) {
        return None;
    }
    let (size, format) = ([desc.Width as u32, desc.Height], desc.Format.0);
    let mut slot = lock(&SCENES);
    if let Some(made) = slot.as_ref().filter(|s| (s.size, s.format) == (size, format)) {
        return Some(made.clone());
    }
    let mut ours = desc;
    ours.Flags = D3D12_RESOURCE_FLAG_NONE;
    ours.Alignment = 0;
    let make = || make_texture(&ours, D3D12_RESOURCE_STATE_COPY_DEST);
    // (The pair before lives on with the lists that hold it.)
    let made = Arc::new(Scenes { size, format, without: make()?, with: make()? });
    *slot = Some(made.clone());
    Some(made)
}

/// The scene a list kept in front of the interface composite
/// ([`keep_scene`]), for the output pass behind it in the same list.
struct KeptScene {
    list: (usize, u64),
    scene: Arc<HostTexture>,
    scenes: Arc<Scenes>,
}

static KEPT_SCENES: Mutex<Vec<KeptScene>> = Mutex::new(Vec::new());

/// Before HDR10's interface composite draws into `target`: the scene in it
/// is copied.
fn keep_scene(list: &HostList, target: This) {
    let Some(scene) = crate::resource::host_copy(target) else { return };
    let at = recording(list);
    // Drawn in pieces, the first of them finds the scene without any.
    if lock(&KEPT_SCENES).iter().any(|k| k.list == at && Arc::ptr_eq(&k.scene, &scene)) {
        return;
    }
    let layout = list.layout_of_now(&scene, 0);
    if layout != Some(LAYOUT_RENDER_TARGET) {
        return not_twice("the interface composite's target", layout);
    }
    let Some(scenes) = scenes(&scene.texture) else { return };
    crate::cardzones::own(list, CARD_COPY);
    copy_out(list, &scene.texture, LAYOUT_RENDER_TARGET, &scenes.without);
    list.hold(Box::new(scenes.clone()));
    list.hold(Box::new(scene.clone()));
    let mut kept = lock(&KEPT_SCENES);
    kept.retain(|k| k.list != at);
    if kept.len() >= 4 {
        kept.remove(0);
    }
    kept.push(KeptScene { list: at, scene, scenes });
}

/// HDR10's output pass, drawn without the interface for the copy.
pub(crate) struct WithoutInterface {
    id: u64,
    copy: Arc<ID3D12Resource>,
    presented: Arc<HostTexture>,
    scene: Arc<HostTexture>,
    /// The layout the pass reads the scene in.
    layout: u32,
    scenes: Arc<Scenes>,
}

/// Before HDR10's output pass draws into `target`, the texture presented:
/// where its list kept the scene, the scene is put back to how it was
/// without the interface.
fn without_interface(list: &HostList, target: This) -> Option<WithoutInterface> {
    let at = recording(list);
    let KeptScene { scene, scenes, .. } = {
        let mut kept = lock(&KEPT_SCENES);
        let i = kept.iter().position(|k| k.list == at)?;
        kept.swap_remove(i)
    };
    if recorded(list) != 0 {
        return None;
    }
    let presented = crate::resource::host_copy(target)?;
    let drawn = list.layout_of_now(&presented, 0);
    if drawn != Some(LAYOUT_RENDER_TARGET) {
        not_twice("the texture presented", drawn);
        return None;
    }
    // The list took it out of the layout it was drawn in to be read here.
    let read = list.layout_of_now(&scene, 0);
    let Some(layout) = read.filter(|&l| l != LAYOUT_RENDER_TARGET && l != LAYOUT_UNDEFINED) else {
        not_twice("the scene the output pass reads", read);
        return None;
    };
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    let copy = hudless_texture(&presented.texture, id)?;
    crate::cardzones::own(list, CARD_COPY);
    copy_out(list, &scene.texture, layout, &scenes.with);
    copy_in(list, &scene.texture, layout, &scenes.without);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::info!(
            "frame generation: HDR10: the title's output pass is drawn without the interface for a copy, then as \
             it is (first time)"
        );
    }
    Some(WithoutInterface { id, copy, presented, scene, layout, scenes })
}

impl WithoutInterface {
    /// Behind the draw without the interface: what it drew is copied, and
    /// the scene has the interface again for the same draw once more.
    pub(crate) fn copied(self, list: &HostList) {
        copy_out(list, &self.presented.texture, LAYOUT_RENDER_TARGET, &self.copy);
        copy_in(list, &self.scene.texture, self.layout, &self.scenes.with);
        keep_copy(list, self.id, self.copy, self.presented);
    }
}

/// Says once why the output pass is not drawn twice: a texture of its is in
/// no layout that fits its use, so its barriers are not all known here.
fn not_twice(what: &str, layout: Option<u32>) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            ?layout,
            "frame generation: HDR10: {what} is in no layout that fits its use; no colour without the interface \
             (said once)"
        );
    }
}

/// Copies `texture`, in `layout` at this point of `list`, to `ours`, in the
/// state a copy writes in.
fn copy_out(list: &HostList, texture: &ID3D12Resource, layout: u32, ours: &ID3D12Resource) {
    let [to, back] = crate::barriers::around(texture, WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
    // SAFETY: an open list; both in a copy's layouts in it; same size, one
    // level, formats of one family.
    unsafe { list.list.CopyResource(ours, texture) };
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
}

/// Copies `ours`, in the state a copy writes in and left in it, over
/// `texture`, in `layout` at this point of `list`.
fn copy_in(list: &HostList, texture: &ID3D12Resource, layout: u32, ours: &ID3D12Resource) {
    let [to, back] = crate::barriers::around(texture, WHOLE, layout, crate::barriers::ACCESS_COPY_DEST);
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
    // SAFETY: as in `copy_out`.
    unsafe {
        list.list.ResourceBarrier(&[transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.list.CopyResource(texture, ours);
        list.list.ResourceBarrier(&[transition(ours, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
    }
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
}

/// Whether the shader hashes of a pipeline name both of `pair`'s.
fn names<'a>(hashes: impl Iterator<Item = &'a str> + Clone, pair: &[&str; 2]) -> bool {
    pair.iter().all(|want| hashes.clone().any(|h| h == *want))
}

/// Whether the shader hashes of a pipeline name both of
/// [`INTERFACE_COMPOSITE`]'s.
fn is_composite<'a>(hashes: impl Iterator<Item = &'a str> + Clone) -> bool {
    names(hashes, &INTERFACE_COMPOSITE)
}

/// Names a pipeline other than the composite that draws into a presented
/// texture, once each, up to 24 of them.
fn name_other_pipeline(list: &HostList, pipeline: &HostPipeline, triangle: bool) {
    static SEEN_FULL: AtomicBool = AtomicBool::new(false);
    if SEEN_FULL.load(Ordering::Relaxed) {
        return;
    }
    static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    let key = std::ptr::from_ref(pipeline) as usize;
    let mut seen = lock(&SEEN);
    if seen.len() >= 24 {
        SEEN_FULL.store(true, Ordering::Relaxed);
        return;
    }
    if !seen.contains(&key) {
        seen.push(key);
        let hashes: Vec<&str> = pipeline.stages.iter().map(|s| s.shader.hash.as_str()).collect();
        tracing::info!(
            pipeline = %pipeline.name,
            state = %pipeline.state,
            triangle,
            hashes = ?hashes,
            after_the_copy_in_its_list = recorded(list) != 0,
            "frame generation: this pipeline draws into the texture the title presents (the scene's \
             composite does; an interface drawn here before the interface composite would be in the \
             colour without the interface)"
        );
    }
    if seen.len() >= 24 {
        SEEN_FULL.store(true, Ordering::Relaxed);
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's (`crate::host` `swap_format`).
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

/// A texture of ours like `desc`, in `state`, counted as frame generation's.
fn make_texture(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) } {
        Ok(()) => made.inspect(|t| crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t)),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    error = %e,
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "frame generation: a texture for the colour without the interface could not be made (said once)"
                );
            }
            None
        }
    }
}

/// How many capture textures the ring holds at most.
fn ring_len() -> usize {
    if crate::framewarp::active() { RING_FRAME_WARP } else { RING }
}

/// `LARP_HUDLESS_RING_GROWS` (default on): a capture texture is made only
/// where all before it are in use, so that there are as many as frames in
/// flight need (32 MB each at 4K). Off: the whole ring at its first copy.
fn ring_grows() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_HUDLESS_RING_GROWS", "frame generation's capture textures made as needed")
}

/// How many textures to make where none of the `made` ones is free and the
/// ring holds `most`.
const fn to_make(made: usize, most: usize, grows: bool) -> usize {
    let left = most.saturating_sub(made);
    if grows && left != 0 { 1 } else { left }
}

/// The first of `textures`, from `id` on, that no recording, submission or
/// present holds (its `Arc` is ours alone).
fn free_slot<T>(textures: &[Arc<T>], id: u64) -> Option<usize> {
    let n = textures.len();
    (0..n).map(|i| (id as usize).wrapping_add(i) % n).find(|&pick| Arc::strong_count(&textures[pick]) == 1)
}

/// A 2D texture of one level, slice and sample.
fn plain(desc: &D3D12_RESOURCE_DESC) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1
}

/// One of the capture textures the colour without the interface is copied to
/// (the first of them, from `id` on, that no pending or submitted copy
/// still names), made like `target` in the swap chain's format; `None` if
/// `target` is no plain 2D texture of a format that is shown, or all are in
/// use.
fn hudless_texture(target: &ID3D12Resource, id: u64) -> Option<Arc<ID3D12Resource>> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let Some(format) = swap_format(desc.Format).filter(|_| plain(&desc)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                levels = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                "frame generation: the presented texture cannot be copied for the colour without the \
                 interface; none is tagged (said once)"
            );
        }
        return None;
    };
    let size = [desc.Width as u32, desc.Height];
    let mut slot = lock(&HUD_TEXTURES);
    if slot.as_ref().is_none_or(|t| t.size != size || t.format != format.0) {
        // Textures of the old ring still leased stay alive through their Arcs.
        *slot = Some(HudlessTextures { size, format: format.0, textures: Vec::new() });
    }
    let textures = &mut slot.as_mut()?.textures;
    // Recording, GPU submission, and tagging each keep a lease on the slot.
    let mut free = free_slot(textures, id);
    if free.is_none() {
        let mut ours = desc;
        ours.Format = format;
        ours.Flags = D3D12_RESOURCE_FLAG_NONE;
        ours.Alignment = 0;
        for _ in 0..to_make(textures.len(), ring_len(), ring_grows()) {
            textures.push(Arc::new(make_texture(&ours, D3D12_RESOURCE_STATE_COPY_DEST)?));
        }
        free = free_slot(textures, id);
    }
    if let Some(pick) = free {
        return Some(textures[pick].clone());
    }
    HUD_COUNTS[HUD_BUSY].fetch_add(1, Ordering::Relaxed);
    None
}

/// A list that recorded copy `id` was reset without submission.
pub(crate) fn discarded(id: u64) {
    if id != 0 {
        lock(&HUD_PENDING).retain(|copy| copy.id != id);
    }
}

/// A host list that recorded copy `id` of the colour without the interface
/// is submitted (in submission order, before the present that follows it).
pub(crate) fn submitted(id: u64) {
    if id == 0 {
        return;
    }
    let copied = {
        let mut pending = lock(&HUD_PENDING);
        let at = pending.iter().position(|c| c.id == id);
        at.map(|i| pending.swap_remove(i))
    };
    if let Some(copied) = copied {
        let mut submitted = lock(&HUD_SUBMITTED);
        if submitted.len() >= 8 {
            submitted.remove(0);
        }
        submitted.push(copied);
    }
}

/// The newest copy submitted and not yet presented, whichever texture it
/// is of, without taking it: for a consumer that only peeks (an overlay,
/// diagnostics). The lease lasts as long as the returned `Arc`.
pub(crate) fn latest() -> Option<Arc<ID3D12Resource>> {
    lock(&HUD_SUBMITTED).last().map(|c| c.texture.clone())
}

/// Whether frame generation took the copy of the frame being presented.
static TAKEN: AtomicBool = AtomicBool::new(false);

/// The colour without the interface of the frame about to be presented from
/// `shown`, a picture of `size` and `format`, taken by frame generation in
/// front of that present ([`presented`] comes behind it). It is in the state
/// a copy writes in, and is to be left in it.
pub(crate) fn take_for_frame(shown: &ID3D12Resource, size: [u32; 2], format: DXGI_FORMAT) -> Option<Arc<ID3D12Resource>> {
    let shown = shown.as_raw() as usize;
    let mut submitted = lock(&HUD_SUBMITTED);
    let at = submitted.iter().position(|c| c.target == shown)?;
    // SAFETY: a live texture of ours.
    let desc = unsafe { submitted[at].texture.GetDesc() };
    if (desc.Width, desc.Height, desc.Format) != (u64::from(size[0]), size[1], format) {
        return None;
    }
    TAKEN.store(true, Ordering::Relaxed);
    Some(submitted.remove(at).texture)
}

/// At a present of host texture `shown`: it is one the title presents
/// ([`SHOWN`]), and the first copy of it submitted since its last present,
/// if any, is the frame's colour without the interface. Called for every
/// present, frame generation or not: a copy is never left for a later
/// frame's present to take.
pub(crate) fn presented(shown: &ID3D12Resource) -> Option<Arc<ID3D12Resource>> {
    update_wanted();
    if !wanted() {
        // Leases of copies no one will take go back to the ring.
        lock(&HUD_SUBMITTED).clear();
        return None;
    }
    let shown_addr = shown.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown_addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()].store(shown_addr, Ordering::Relaxed);
    }
    let first = {
        let mut submitted = lock(&HUD_SUBMITTED);
        let first = submitted.iter().position(|c| c.target == shown_addr).map(|i| submitted.remove(i));
        submitted.retain(|c| c.target != shown_addr);
        first
    };
    let copied = TAKEN.swap(false, Ordering::Relaxed) || first.is_some();
    HUD_COUNTS[if copied { HUD_TAGGED } else { HUD_MISSING }].fetch_add(1, Ordering::Relaxed);
    static WITHOUT: AtomicU32 = AtomicU32::new(0);
    let made = || lock(&HUD_TEXTURES).is_some() || lock(&SCENES).is_some();
    if unused_now(&WITHOUT, copied) && !kept_unused() && made() {
        tracing::info!(
            presents = PRESENTS_WITHOUT,
            "frame generation: no colour without the interface was copied for so many presents; its textures are let go"
        );
        let_go();
    }
    report();
    first.map(|c| c.texture)
}

/// Every ten seconds: where the copies stand.
fn report() {
    static REPORT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = lock(&REPORT);
    let now = std::time::Instant::now();
    if last.is_some_and(|last| now.duration_since(last) < std::time::Duration::from_secs(10)) {
        return;
    }
    *last = Some(now);
    drop(last);
    let take = |n: usize| HUD_COUNTS[n].swap(0, Ordering::Relaxed);
    let (copies, tagged, missing) = (take(HUD_COPIES), take(HUD_TAGGED), take(HUD_MISSING));
    let (composites, again, others, busy) = (take(HUD_COMPOSITES), take(HUD_AGAIN), take(HUD_OTHERS), take(HUD_BUSY));
    tracing::debug!(
        copies,
        tagged,
        missing,
        composites,
        again,
        others,
        busy,
        "frame generation: hudless copies, last ten seconds"
    );
}

/// Whether interface capture runs: not switched off, and frame generation
/// generates (`generated_each`), runs by another path (`fg_on`), or Frame
/// Warp is to have it (`framewarp`).
#[inline]
fn hudless_needed(off: bool, generated_each: u32, fg_on: bool, framewarp: bool) -> bool {
    !off && (generated_each != 0 || fg_on || framewarp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hudless_needed_follows_fg_and_frame_warp_and_respects_off() {
        assert!(!hudless_needed(false, 0, false, false), "native without FG captures nothing");
        assert!(hudless_needed(false, 1, false, false));
        assert!(hudless_needed(false, 0, true, false));
        assert!(hudless_needed(false, 0, false, true), "LARP_WARP_HUDLESS=1: Frame Warp alone captures");
        assert!(!hudless_needed(true, 2, true, true), "LARP_FG_HUDLESS=0 always wins");
    }

    #[test]
    fn interface_composite_needs_both_hashes() {
        let [a, b] = INTERFACE_COMPOSITE;
        assert!(is_composite([a, b].into_iter()));
        assert!(is_composite(["ffff000011112222", b, a].into_iter()));
        assert!(!is_composite([a].into_iter()));
        assert!(!is_composite([b, "0602c2384acbb3b3"].into_iter()));
        assert!(!is_composite(std::iter::empty()));
    }

    #[test]
    fn the_hdr10_passes_are_told_apart_by_both_their_shaders() {
        assert!(names(HDR_COMPOSITE.into_iter(), &HDR_COMPOSITE));
        assert!(names(HDR_OUTPUT.into_iter().rev(), &HDR_OUTPUT));
        assert!(!names([HDR_COMPOSITE[0], HDR_OUTPUT[1]].into_iter(), &HDR_COMPOSITE));
        assert!(!names(HDR_OUTPUT.into_iter(), &HDR_COMPOSITE));
        assert!(!is_composite(HDR_COMPOSITE.into_iter()), "its target is not the texture presented");
    }

    #[test]
    fn capture_textures_go_only_where_nothing_fills_them() {
        for (twice, pair) in [(false, false), (false, true), (true, false), (true, true)] {
            assert!(textures_idle(false, twice, pair), "no copy is wanted");
        }
        assert!(textures_idle(true, false, true), "HDR10 alone filled them, and does no more");
        assert!(!textures_idle(true, false, false), "the interface composite fills them");
        assert!(!textures_idle(true, true, true));
        assert!(!textures_idle(true, true, false), "HDR10 is about to");
    }

    #[test]
    fn unused_capture_textures_go_once_a_row_of_presents_had_no_copy() {
        let row = AtomicU32::new(0);
        let goes = |copied| unused_now(&row, copied);
        assert!((1..PRESENTS_WITHOUT).all(|_| !goes(false)));
        assert!(!goes(true), "a copy starts the row again");
        assert!((1..PRESENTS_WITHOUT).all(|_| !goes(false)));
        assert!(goes(false));
        assert!((0..2 * PRESENTS_WITHOUT).all(|_| !goes(false)), "once a row");
    }

    #[test]
    fn swap_formats_map_to_their_family() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        assert_eq!(swap_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), Some(DXGI_FORMAT_R8G8B8A8_UNORM));
        assert_eq!(swap_format(DXGI_FORMAT_B8G8R8A8_TYPELESS), Some(DXGI_FORMAT_B8G8R8A8_UNORM));
        assert_eq!(swap_format(DXGI_FORMAT_R10G10B10A2_TYPELESS), Some(DXGI_FORMAT_R10G10B10A2_UNORM));
        assert_eq!(swap_format(DXGI_FORMAT_R16G16B16A16_FLOAT), Some(DXGI_FORMAT_R16G16B16A16_FLOAT));
        assert_eq!(swap_format(DXGI_FORMAT_D32_FLOAT), None);
    }

    #[test]
    fn the_ring_grows_by_one_only_when_all_of_it_is_leased() {
        let mut ring: Vec<Arc<u8>> = Vec::new();
        let mut leases = Vec::new();
        for id in 0..10 {
            if free_slot(&ring, id).is_none() {
                assert_eq!(to_make(ring.len(), RING, true), 1);
                ring.push(Arc::new(id as u8));
            }
            leases.push(ring[free_slot(&ring, id).unwrap()].clone());
            // Two frames in flight behind the one recorded.
            if leases.len() == 3 {
                leases.remove(0);
            }
        }
        assert_eq!(ring.len(), 3);
        assert_eq!(to_make(RING, RING, true), 0, "never more than the ring holds");
        assert_eq!(to_make(RING_FRAME_WARP, RING, true), 0, "Frame Warp went off");
        assert_eq!(to_make(0, RING_FRAME_WARP, false), RING_FRAME_WARP, "off: all at once");
    }

    #[test]
    fn ring_slots_are_leased_by_arc_and_rotate_from_the_id() {
        let ring: Vec<Arc<u8>> = (0..RING as u8).map(Arc::new).collect();
        assert_eq!(free_slot(&ring, 0), Some(0));
        assert_eq!(free_slot(&ring, 5), Some(1));
        let held: Vec<_> = ring.iter().take(3).cloned().collect();
        assert_eq!(free_slot(&ring, 0), Some(3), "leased slots are skipped");
        let last = ring[3].clone();
        assert_eq!(free_slot(&ring, 0), None, "all leased: busy");
        drop(held);
        drop(last);
        assert_eq!(free_slot(&ring, 2), Some(2));
        assert_eq!(RING_FRAME_WARP, 6);
    }
}
