// Adapted from WaterFB/PadLights (https://github.com/WaterFB/Padlights), with the author's permission
//! Sends the title's light-bar color to connected third-party RGB controllers
//! (GameSir Super Nova, Tarantula Pro, Cyclone 2, G7 Pro 8K PC, Nova 2 Lite,
//! plus optional `[pad.*]` custom HID profiles in `PadLights.ini`).
//!
//! Sony controllers (DualSense, DualSense Edge, DualShock 4) are driven by
//! `playstation.rs` and are never touched here. Activation is gated by
//! `xbox_led::other_active()` / `xbox_led::padlights_color()`, which default to
//! `auto` (enabled when no PlayStation controller is detected).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use super::xbox_led::{self, Rgb};

const GAMESIR_VID: u16 = 0x3537;
const GAMESIR_JOYUNI_PAGE: u16 = 0xFFA0; // Super Nova / Tarantula Pro
const GAMESIR_REG_PAGE: u16 = 0xFFF0; // Cyclone 2 / G7 Pro 8K
const GAMESIR_NOVA2LITE_PAGE: u16 = 0xFF7A; // Nova 2 Lite

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Item {
    Lit(u8),
    R,
    G,
    B,
    H,
    S,
    V,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CustomPad {
    name: String,
    vid: Option<u16>,
    pid: Option<u16>,
    usage_page: Option<u16>,
    length: Option<usize>,
    gap_ms: u64,
    init: Vec<Vec<Item>>,
    update: Vec<Vec<Item>>,
}

impl CustomPad {
    fn valid(&self) -> bool {
        self.vid.is_some() && self.pid.is_some() && !self.update.is_empty()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Config {
    pin: Option<(u16, u16)>,
    colour: Option<Rgb>,
    custom: Vec<CustomPad>,
}

fn parse_hex_u16(text: &str) -> Option<u16> {
    let t = text.trim();
    let t = t
        .strip_prefix("0x")
        .or_else(|| t.strip_prefix("0X"))
        .unwrap_or(t);
    u16::from_str_radix(t, 16).ok()
}

fn parse_colour_hex(text: &str) -> Option<Rgb> {
    let t = text.trim().trim_start_matches('#');
    if t.len() != 6 || !t.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let v = u32::from_str_radix(t, 16).ok()?;
    Some([((v >> 16) & 0xFF) as u8, ((v >> 8) & 0xFF) as u8, (v & 0xFF) as u8])
}

fn parse_template(text: &str) -> Option<Vec<Item>> {
    let mut out = Vec::new();
    for token in text.split(|c: char| c.is_whitespace() || c == ',') {
        if token.is_empty() {
            continue;
        }
        let lower = token.to_ascii_lowercase();
        match lower.as_str() {
            "{r}" => out.push(Item::R),
            "{g}" => out.push(Item::G),
            "{b}" => out.push(Item::B),
            "{h}" => out.push(Item::H),
            "{s}" => out.push(Item::S),
            "{v}" => out.push(Item::V),
            _ => {
                let t = lower.strip_prefix("0x").unwrap_or(&lower);
                let t = t.strip_prefix('$').unwrap_or(t);
                out.push(Item::Lit(u8::from_str_radix(t, 16).ok()?));
            }
        }
    }
    Some(out)
}

impl Config {
    fn parse(text: &str) -> Self {
        let mut cfg = Self::default();
        let mut in_settings = false;
        let mut pad: Option<CustomPad> = None;
        let finish = |pad: &mut Option<CustomPad>, cfg: &mut Config| {
            if let Some(p) = pad.take()
                && p.valid()
            {
                cfg.custom.push(p);
            }
        };
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                finish(&mut pad, &mut cfg);
                let name = line[1..line.len() - 1].trim().to_ascii_lowercase();
                if name == "settings" {
                    in_settings = true;
                } else if name.starts_with("pad.") || name.starts_with("pad ") {
                    in_settings = false;
                    let label = name[4..].trim();
                    pad = Some(CustomPad {
                        name: if label.is_empty() {
                            "Custom pad".into()
                        } else {
                            label.to_owned()
                        },
                        ..Default::default()
                    });
                } else {
                    in_settings = false;
                }
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let key = key.trim().to_ascii_lowercase();
            let value = value.trim();
            if in_settings {
                match key.as_str() {
                    "device" => {
                        if !value.eq_ignore_ascii_case("auto")
                            && !value.is_empty()
                            && let Some((a, b)) = value.split_once(':')
                            && let (Some(vid), Some(pid)) = (parse_hex_u16(a), parse_hex_u16(b))
                        {
                            cfg.pin = Some((vid, pid));
                        }
                    }
                    "colour" | "color" => {
                        if let Some(c) = parse_colour_hex(value) {
                            cfg.colour = Some(c);
                        }
                    }
                    _ => {}
                }
            } else if let Some(p) = pad.as_mut() {
                match key.as_str() {
                    "name" => p.name = value.to_owned(),
                    "vid" => p.vid = parse_hex_u16(value),
                    "pid" => p.pid = parse_hex_u16(value),
                    "usage_page" | "usage" => p.usage_page = parse_hex_u16(value),
                    "length" | "output_len" => p.length = value.parse::<usize>().ok(),
                    "gap_ms" | "delay_ms" => p.gap_ms = value.parse::<u64>().unwrap_or(0),
                    "init" => {
                        if let Some(t) = parse_template(value) {
                            p.init.push(t);
                        }
                    }
                    "update" | "frame" => {
                        if let Some(t) = parse_template(value) {
                            p.update.push(t);
                        }
                    }
                    _ => {}
                }
            }
        }
        finish(&mut pad, &mut cfg);
        cfg
    }

    fn load() -> Self {
        let candidates: Vec<PathBuf> = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf))
            .map(|dir| vec![dir.join("PadLights.ini"), dir.join("mods").join("PadLights.ini")])
            .unwrap_or_default();
        for path in candidates {
            if let Ok(text) = std::fs::read_to_string(&path) {
                tracing::info!(path = %path.display(), "PadLights: loaded configuration");
                return Self::parse(&text);
            }
        }
        Self::default()
    }
}

/// Hue in degrees `0..360`, saturation `0..=1`, value `0..=1`.
fn rgb_to_hsv([r8, g8, b8]: Rgb) -> (f32, f32, f32) {
    let r = f32::from(r8) / 255.0;
    let g = f32::from(g8) / 255.0;
    let b = f32::from(b8) / 255.0;
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let mut hue = 0.0f32;
    if delta > 0.0 {
        if max == r {
            hue = ((g - b) / delta) % 6.0;
        } else if max == g {
            hue = (b - r) / delta + 2.0;
        } else {
            hue = (r - g) / delta + 4.0;
        }
        hue *= 60.0;
        if hue < 0.0 {
            hue += 360.0;
        }
    }
    let sat = if max > 0.0 { delta / max } else { 0.0 };
    (hue, sat, max)
}

/// GameSir 8-bit hue, saturation `0..=100`, value `0..=100`. Non-black colors
/// keep a minimum brightness of 28 so the LEDs stay visible.
fn hsv8(colour: Rgb) -> (u8, u8, u8) {
    let (hue, sat, val) = rgb_to_hsv(colour);
    let h8 = ((hue / 360.0) * 255.0).round() as u8;
    let s8 = (sat * 100.0).round().clamp(0.0, 100.0) as u8;
    let mut v8 = (val * 100.0).round().clamp(0.0, 100.0) as u8;
    if colour != [0, 0, 0] && v8 < 28 {
        v8 = 28;
    }
    (h8, s8, v8)
}

/// Hue in degrees `0..=359`, saturation `0..=100`, value `0..=100`.
fn hsv_deg(colour: Rgb) -> (u16, u8, u8) {
    let (hue, sat, val) = rgb_to_hsv(colour);
    let deg = (hue.round() as i32).clamp(0, 359) as u16;
    let s8 = (sat * 100.0).round().clamp(0.0, 100.0) as u8;
    let mut v8 = (val * 100.0).round().clamp(0.0, 100.0) as u8;
    if colour != [0, 0, 0] && v8 < 28 {
        v8 = 28;
    }
    (deg, s8, v8)
}

fn resolve_template(items: &[Item], colour: Rgb) -> Vec<u8> {
    let (h, s, v) = hsv8(colour);
    let [r, g, b] = colour;
    items
        .iter()
        .map(|item| match item {
            Item::Lit(byte) => *byte,
            Item::R => r,
            Item::G => g,
            Item::B => b,
            Item::H => h,
            Item::S => s,
            Item::V => v,
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    /// Super Nova / Tarantula Pro: 32-byte report `0x07` on vendor page `0xFFA0`.
    JoyUni,
    /// Cyclone 2: bare register write on report `0x0F` (64 bytes), LED bank `0x20`.
    Cyclone,
    /// G7 Pro 8K PC: same register write, static mode + 4-quadrant ring.
    G7Pro8k,
    /// Nova 2 Lite: unnumbered 64-byte report on vendor page `0xFF7A`.
    Nova2Lite,
    /// User-defined pad from `PadLights.ini`.
    Custom(usize),
}

struct Builtin {
    vid: u16,
    pid: u16,
    usage_page: u16,
    out_len: u16,
    family: Family,
    name: &'static str,
}

const BUILTIN: &[Builtin] = &[
    // Super Nova / Tarantula Pro (shared JoyUni protocol)
    Builtin { vid: GAMESIR_VID, pid: 0x100E, usage_page: GAMESIR_JOYUNI_PAGE, out_len: 0, family: Family::JoyUni, name: "GameSir Super Nova" },
    Builtin { vid: GAMESIR_VID, pid: 0x103E, usage_page: GAMESIR_JOYUNI_PAGE, out_len: 0, family: Family::JoyUni, name: "GameSir Super Nova / Tarantula Pro (dongle)" },
    // Cyclone 2
    Builtin { vid: GAMESIR_VID, pid: 0x0575, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::Cyclone, name: "GameSir Cyclone 2" },
    Builtin { vid: GAMESIR_VID, pid: 0x100B, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::Cyclone, name: "GameSir Cyclone 2" },
    Builtin { vid: GAMESIR_VID, pid: 0x1053, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::Cyclone, name: "GameSir Cyclone 2" },
    Builtin { vid: GAMESIR_VID, pid: 0x101D, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::Cyclone, name: "GameSir Cyclone 2" },
    Builtin { vid: GAMESIR_VID, pid: 0x102A, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::Cyclone, name: "GameSir Cyclone 2" },
    // G7 Pro 8K PC
    Builtin { vid: GAMESIR_VID, pid: 0x10C7, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::G7Pro8k, name: "GameSir G7 Pro 8K PC" },
    Builtin { vid: GAMESIR_VID, pid: 0x10C8, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::G7Pro8k, name: "GameSir G7 Pro 8K PC" },
    Builtin { vid: GAMESIR_VID, pid: 0x10C5, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::G7Pro8k, name: "GameSir G7 Pro 8K PC" },
    Builtin { vid: GAMESIR_VID, pid: 0x10C6, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::G7Pro8k, name: "GameSir G7 Pro 8K PC" },
    Builtin { vid: GAMESIR_VID, pid: 0x1032, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::G7Pro8k, name: "GameSir G7 Pro 8K PC" },
    Builtin { vid: GAMESIR_VID, pid: 0x1033, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::G7Pro8k, name: "GameSir G7 Pro 8K PC" },
    Builtin { vid: GAMESIR_VID, pid: 0x10B7, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::G7Pro8k, name: "GameSir G7 Pro 8K PC" },
    Builtin { vid: GAMESIR_VID, pid: 0x10B9, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::G7Pro8k, name: "GameSir G7 Pro 8K PC" },
    Builtin { vid: GAMESIR_VID, pid: 0x1034, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::G7Pro8k, name: "GameSir G7 Pro 8K PC" },
    Builtin { vid: GAMESIR_VID, pid: 0x1035, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::G7Pro8k, name: "GameSir G7 Pro 8K PC" },
    Builtin { vid: GAMESIR_VID, pid: 0x0913, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::G7Pro8k, name: "GameSir G7 Pro 8K PC" },
    Builtin { vid: GAMESIR_VID, pid: 0x0914, usage_page: GAMESIR_REG_PAGE, out_len: 64, family: Family::G7Pro8k, name: "GameSir G7 Pro 8K PC" },
    // Nova 2 Lite
    Builtin { vid: GAMESIR_VID, pid: 0x100F, usage_page: GAMESIR_NOVA2LITE_PAGE, out_len: 0, family: Family::Nova2Lite, name: "GameSir Nova 2 Lite" },
    Builtin { vid: GAMESIR_VID, pid: 0x1098, usage_page: GAMESIR_NOVA2LITE_PAGE, out_len: 0, family: Family::Nova2Lite, name: "GameSir Nova 2 Lite (dongle)" },
];

fn match_pad(
    cfg: &Config,
    vid: u16,
    pid: u16,
    usage_page: u16,
    out_len: usize,
) -> Option<(Family, String)> {
    // Never touch Sony controllers — `playstation.rs` owns them.
    if vid == 0x054C {
        return None;
    }
    for (i, c) in cfg.custom.iter().enumerate() {
        if c.vid == Some(vid) && c.pid == Some(pid) {
            if let Some(page) = c.usage_page
                && page != usage_page
            {
                continue;
            }
            return Some((Family::Custom(i), format!("{} ({vid:04X}:{pid:04X})", c.name)));
        }
    }
    for b in BUILTIN {
        if b.vid == vid && b.pid == pid && b.usage_page == usage_page
            && (b.out_len == 0 || b.out_len as usize == out_len)
        {
            return Some((b.family, format!("{} ({vid:04X}:{pid:04X})", b.name)));
        }
    }
    None
}

/// Whether a HID device's path names a maker whose pads are lit here:
/// `vid_3537&pid_100e` over USB, `vid&0002054c_pid&0ce6` over Bluetooth.
fn wanted_maker(cfg: &Config, path: &str) -> bool {
    let path = path.to_ascii_lowercase();
    let names = |vid: u16| path.contains(&format!("vid_{vid:04x}")) || path.contains(&format!("{vid:04x}_pid&"));
    match cfg.pin {
        Some((vid, _)) => names(vid),
        None => names(GAMESIR_VID) || cfg.custom.iter().filter_map(|pad| pad.vid).any(names),
    }
}

/// When to look for a pad to light: a few times after the devices changed,
/// as one can take a moment to answer once it is listed, then not again
/// until they change. Every look lists all of the PC's HID devices, for
/// nothing with most pads.
struct Looks {
    /// The devices' changes at the last look.
    seen: Option<u32>,
    left: u32,
    next: Instant,
}

impl Looks {
    const AFTER_A_CHANGE: u32 = 3;
    const APART: Duration = Duration::from_secs(2);
    /// Between looks when nobody tells of changes.
    const UNTOLD: Duration = Duration::from_secs(10);

    fn new(now: Instant) -> Self {
        Self { seen: None, left: 0, next: now }
    }

    fn due(&mut self, changes: u32, told: bool, now: Instant) -> bool {
        if self.seen != Some(changes) {
            self.seen = Some(changes);
            self.left = Self::AFTER_A_CHANGE;
            self.next = now;
        }
        if now < self.next || self.left == 0 && told {
            return false;
        }
        self.left = self.left.saturating_sub(1);
        self.next = now + if self.left == 0 { Self::UNTOLD } else { Self::APART };
        true
    }
}

fn padded(mut bytes: Vec<u8>, len: usize) -> Vec<u8> {
    if bytes.len() < len {
        bytes.resize(len, 0);
    }
    bytes
}

static WORKER: OnceLock<thread::Thread> = OnceLock::new();
static STOP: AtomicBool = AtomicBool::new(false);
static FINISHED: OnceLock<Mutex<std::sync::mpsc::Receiver<()>>> = OnceLock::new();

pub(super) fn wake() {
    if let Some(worker) = WORKER.get() {
        worker.unpark();
    }
}

pub(super) fn start() {
    #[cfg(windows)]
    {
        if FINISHED.get().is_some() {
            return;
        }
        let (done, rx) = std::sync::mpsc::channel();
        if FINISHED.set(Mutex::new(rx)).is_err() {
            return;
        }
        if let Err(error) = thread::Builder::new()
            .name("PadLights".into())
            .spawn(move || {
                let _ = WORKER.set(thread::current());
                native::run();
                let _ = done.send(());
            })
        {
            tracing::debug!(%error, "PadLights: could not start worker");
        }
    }
}

pub(super) fn shutdown() {
    if let Some(done) = FINISHED.get()
        && !STOP.swap(true, Relaxed)
    {
        wake();
        let _ = super::lock(done).recv_timeout(Duration::from_millis(300));
    }
}

#[cfg(windows)]
mod native {
    use std::ptr::{null, null_mut};

    use windows_sys::Win32::Devices::HumanInterfaceDevice::{
        HIDD_ATTRIBUTES, HIDP_CAPS, HIDP_STATUS_SUCCESS, HidD_FreePreparsedData,
        HidD_GetAttributes, HidD_GetPreparsedData, HidP_GetCaps,
    };
    use windows_sys::Win32::Foundation::{
        CloseHandle, GENERIC_READ, GENERIC_WRITE, HANDLE, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, WriteFile,
    };

    use super::*;

    fn write_bytes(handle: HANDLE, bytes: &[u8]) -> bool {
        let mut written = 0u32;
        // SAFETY: `handle` is open for write and `bytes` is valid for `bytes.len()`.
        let ok = unsafe {
            WriteFile(
                handle,
                bytes.as_ptr(),
                bytes.len() as u32,
                &mut written,
                null_mut(),
            )
        };
        ok != 0 && written == bytes.len() as u32
    }

    struct Device {
        handle: HANDLE,
        family: Family,
        out_len: usize,
        name: String,
    }

    impl Drop for Device {
        fn drop(&mut self) {
            // SAFETY: owned exclusively by this struct.
            unsafe { CloseHandle(self.handle) };
        }
    }

    impl Device {
        fn write_report(&self, frame: &[u8]) -> bool {
            let len = self.out_len.max(frame.len()).max(8);
            write_bytes(self.handle, &padded(frame.to_vec(), len))
        }

        fn write_reg(&self, addr: u16, data: &[u8]) -> bool {
            let mut frame = Vec::with_capacity(6 + data.len());
            frame.extend_from_slice(&[
                0x0F,
                0x03,
                0x20,
                (addr >> 8) as u8,
                addr as u8,
                data.len() as u8,
            ]);
            frame.extend_from_slice(data);
            self.write_report(&frame)
        }

        fn init(&mut self, cfg: &Config, initial: Rgb) -> bool {
            match self.family {
                Family::JoyUni => {
                    let ok = self.write_report(&[0x07, 0x06, 0x07, 0x01, 100, 0, 1]);
                    thread::sleep(Duration::from_millis(5));
                    ok
                }
                Family::Cyclone => {
                    let ok = self.write_reg(0x0004, &[100]);
                    thread::sleep(Duration::from_millis(60));
                    ok
                }
                Family::G7Pro8k => {
                    let mut ok = self.write_reg(0x0000, &[0x01]);
                    thread::sleep(Duration::from_millis(40));
                    if ok {
                        ok = self.write_reg(0x0001, &[100]);
                        thread::sleep(Duration::from_millis(40));
                    }
                    ok
                }
                Family::Nova2Lite => true,
                Family::Custom(index) => {
                    let Some(custom) = cfg.custom.get(index) else {
                        return false;
                    };
                    let count = custom.init.len();
                    for (i, tmpl) in custom.init.iter().enumerate() {
                        let bytes = resolve_template(tmpl, initial);
                        let target = custom
                            .length
                            .unwrap_or(self.out_len.max(bytes.len()))
                            .max(bytes.len());
                        if !write_bytes(self.handle, &padded(bytes, target)) {
                            return false;
                        }
                        if i + 1 < count && custom.gap_ms > 0 {
                            thread::sleep(Duration::from_millis(custom.gap_ms));
                        }
                    }
                    true
                }
            }
        }

        fn set_colour(&mut self, cfg: &Config, colour: Rgb) -> bool {
            match self.family {
                Family::JoyUni => {
                    let (h, s, v) = hsv8(colour);
                    for name in [0u8, 2, 3, 4, 5, 6] {
                        let frame = [
                            0x07, 0x10, 0x07, 0x03, name, h, s, v, h, s, v, h, s, v, h, s, v,
                        ];
                        if !self.write_report(&frame) {
                            return false;
                        }
                        thread::sleep(Duration::from_millis(3));
                    }
                    true
                }
                Family::Cyclone => {
                    let [r, g, b] = colour;
                    let mut payload = vec![0x01, 0x05, 0x0A, 0x32];
                    for _ in 0..7 {
                        payload.extend_from_slice(&[r, g, b]);
                    }
                    payload.resize(0x3A, 0);
                    if !self.write_reg(0x0001, &payload) {
                        return false;
                    }
                    thread::sleep(Duration::from_millis(60));
                    for reg in [0x0005u16, 0x0008, 0x000E, 0x0011] {
                        if !self.write_reg(reg, &[r, g, b]) {
                            return false;
                        }
                        thread::sleep(Duration::from_millis(60));
                    }
                    true
                }
                Family::G7Pro8k => {
                    let (hue, s, v) = hsv_deg(colour);
                    let block = [(hue >> 8) as u8, (hue & 0xFF) as u8, s, v];
                    for addr in [0x000Cu16, 0x0010, 0x0014, 0x0018] {
                        if !self.write_reg(addr, &block) {
                            return false;
                        }
                        thread::sleep(Duration::from_millis(40));
                    }
                    true
                }
                Family::Nova2Lite => {
                    let [r, g, b] = colour;
                    let mut payload = [0u8; 64];
                    payload[0..9].copy_from_slice(&[0x05, 0x08, 0x0A, 0x01, 0x03, r, g, b, 0x00]);
                    payload[9] = payload[0..9]
                        .iter()
                        .fold(0u8, |acc, &x| acc.wrapping_add(x));
                    let mut buf = [0u8; 65];
                    buf[1..65].copy_from_slice(&payload);
                    write_bytes(self.handle, &buf)
                }
                Family::Custom(index) => {
                    let Some(custom) = cfg.custom.get(index) else {
                        return false;
                    };
                    let count = custom.update.len();
                    for (i, tmpl) in custom.update.iter().enumerate() {
                        let bytes = resolve_template(tmpl, colour);
                        let target = custom
                            .length
                            .unwrap_or(self.out_len.max(bytes.len()))
                            .max(bytes.len());
                        if !write_bytes(self.handle, &padded(bytes, target)) {
                            return false;
                        }
                        if i + 1 < count && custom.gap_ms > 0 {
                            thread::sleep(Duration::from_millis(custom.gap_ms));
                        }
                    }
                    true
                }
            }
        }
    }

    fn read_caps(handle: HANDLE, caps: &mut HIDP_CAPS) -> bool {
        // SAFETY: `handle` is an open HID handle; preparsed data is freed before returning.
        unsafe {
            let mut preparsed = 0isize;
            if !HidD_GetPreparsedData(handle, &mut preparsed) {
                return false;
            }
            let status = HidP_GetCaps(preparsed, caps);
            HidD_FreePreparsedData(preparsed);
            status == HIDP_STATUS_SUCCESS
        }
    }

    fn open_matching(cfg: &Config) -> Option<Device> {
        for mut path in super::super::playstation::hid_paths() {
            // By name first: opening a device to ask what it is holds up
            // some of them, and none but a few makers' are ours to open.
            if !wanted_maker(cfg, &String::from_utf16_lossy(&path)) {
                continue;
            }
            path.push(0);
            let open = |access: u32| {
                // SAFETY: a NUL-terminated path, no security attributes.
                unsafe {
                    CreateFileW(
                        path.as_ptr(),
                        access,
                        FILE_SHARE_READ | FILE_SHARE_WRITE,
                        null(),
                        OPEN_EXISTING,
                        0,
                        null_mut(),
                    )
                }
            };
            let probe = open(0);
            if probe == INVALID_HANDLE_VALUE {
                continue;
            }
            let mut attrs = HIDD_ATTRIBUTES {
                Size: size_of::<HIDD_ATTRIBUTES>() as u32,
                ..Default::default()
            };
            // SAFETY: plain data.
            let mut caps: HIDP_CAPS = unsafe { std::mem::zeroed() };
            // SAFETY: the handle just opened, closed right after.
            let ok = unsafe { HidD_GetAttributes(probe, &mut attrs) } && read_caps(probe, &mut caps);
            // SAFETY: as above.
            unsafe { CloseHandle(probe) };
            if !ok {
                continue;
            }
            if let Some((pin_vid, pin_pid)) = cfg.pin
                && (attrs.VendorID != pin_vid || attrs.ProductID != pin_pid)
            {
                continue;
            }
            let out_len = caps.OutputReportByteLength as usize;
            let Some((family, name)) =
                match_pad(cfg, attrs.VendorID, attrs.ProductID, caps.UsagePage, out_len)
            else {
                continue;
            };
            let mut handle = open(GENERIC_READ | GENERIC_WRITE);
            if handle == INVALID_HANDLE_VALUE {
                handle = open(GENERIC_WRITE);
            }
            if handle == INVALID_HANDLE_VALUE {
                continue;
            }
            return Some(Device {
                handle,
                family,
                out_len,
                name,
            });
        }
        None
    }

    pub(super) fn run() {
        let cfg = Config::load();
        let fixed_colour = std::env::var("PAD_LIGHTS_TEST_COLOR")
            .ok()
            .and_then(|t| parse_colour_hex(&t))
            .or_else(|| {
                std::env::var("GAMESIR_LIGHTS_TEST_COLOR")
                    .ok()
                    .and_then(|t| parse_colour_hex(&t))
            })
            .or(cfg.colour);

        let mut pad: Option<Device> = None;
        let mut last_colour: Option<Rgb> = None;
        let mut looks = Looks::new(Instant::now());
        let mut focus_resync = xbox_led::FocusResync::new();

        while !STOP.load(Relaxed) {
            if !xbox_led::other_active() {
                if pad.take().is_some() {
                    last_colour = None;
                }
                thread::park_timeout(Duration::from_secs(2));
                continue;
            }
            if focus_resync.take_due(xbox_led::focus_resync_gen(), Instant::now()) {
                last_colour = None;
            }
            let wanted = fixed_colour.or_else(xbox_led::padlights_color);
            let Some(colour) = wanted else {
                if let Some(deadline) = focus_resync.next_deadline() {
                    thread::park_timeout(deadline.saturating_duration_since(Instant::now()));
                } else {
                    thread::park_timeout(Duration::from_secs(1));
                }
                continue;
            };
            if pad.is_none() {
                let (changes, told) = xbox_led::hid_changes();
                if looks.due(changes, told, Instant::now())
                    && let Some(mut device) = open_matching(&cfg)
                {
                    if device.init(&cfg, colour) {
                        tracing::info!(pad = %device.name, "PadLights: connected");
                        pad = Some(device);
                        last_colour = None;
                    } else {
                        tracing::debug!(pad = %device.name, "PadLights: init write failed");
                    }
                }
            }
            if let Some(device) = pad.as_mut()
                && last_colour != Some(colour)
            {
                if device.set_colour(&cfg, colour) {
                    last_colour = Some(colour);
                } else {
                    tracing::info!(pad = %device.name, "PadLights: write failed, rescanning");
                    pad = None;
                    last_colour = None;
                    looks = Looks::new(Instant::now());
                }
            }
            // A new colour or device wakes this sooner.
            let most = Duration::from_millis(if pad.is_some() { 250 } else { 1000 });
            let wait = focus_resync
                .next_deadline()
                .map_or(most, |d| d.saturating_duration_since(Instant::now()));
            thread::park_timeout(wait.min(most));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_to_hsv_and_gamesir_scaling_match_reference() {
        assert_eq!(hsv8([255, 0, 0]), (0, 100, 100));
        assert_eq!(hsv8([0, 255, 0]), (85, 100, 100));
        assert_eq!(hsv8([0, 0, 10]), (170, 100, 28)); // minimum visible floor for non-black
        assert_eq!(hsv8([0, 0, 0]), (0, 0, 0));
        assert_eq!(hsv_deg([0, 0, 255]), (240, 100, 100));
    }

    #[test]
    fn parses_ini_and_resolves_custom_pad_templates() {
        let ini = r#"
            [settings]
            device = 1234:5678
            colour = #FF8000

            [pad.mycontroller]
            name = My Pad
            vid = 1234
            pid = 5678
            usage_page = FF00
            length = 8
            gap_ms = 20
            init = 02 FF 00 00
            update = 02 05 {r} {g} {b} {h} {s} {v}
        "#;
        let cfg = Config::parse(ini);
        assert_eq!(cfg.pin, Some((0x1234, 0x5678)));
        assert_eq!(cfg.colour, Some([0xFF, 0x80, 0x00]));
        assert_eq!(cfg.custom.len(), 1);
        let resolved = resolve_template(&cfg.custom[0].update[0], [255, 0, 0]);
        assert_eq!(resolved, vec![0x02, 0x05, 255, 0, 0, 0, 100, 100]);
        let matched = match_pad(&cfg, 0x1234, 0x5678, 0xFF00, 8);
        assert_eq!(matched.map(|(f, _)| f), Some(Family::Custom(0)));
    }

    #[test]
    fn pads_are_looked_for_after_a_change_and_not_again_until_the_next() {
        let start = Instant::now();
        let at = |s: u64| start + Duration::from_secs(s);
        let mut looks = Looks::new(start);
        assert!(looks.due(0, true, at(0)));
        assert!(!looks.due(0, true, at(1)));
        assert!(looks.due(0, true, at(2)));
        assert!(looks.due(0, true, at(4)));
        for s in 5..3600 {
            assert!(!looks.due(0, true, at(s)));
        }
        // A pad comes: at once, whatever was waited for.
        assert!(looks.due(1, true, at(3600)));
        assert!(!looks.due(1, true, at(3601)));
        // With nobody to tell of changes: now and then.
        let mut looks = Looks::new(start);
        assert_eq!((0..=24).filter(|&s| looks.due(0, false, at(s))).count(), 5);
    }

    #[test]
    fn only_known_makers_devices_are_opened() {
        let cfg = Config::default();
        let usb = r"\\?\HID#VID_3537&PID_100E&MI_02#8&1a2b3c&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let wireless = r"\\?\hid#{00001812-0000-1000-8000-00805f9b34fb}_dev_vid&023537_pid&100e_rev&0100#9#{4d1e55b2}";
        let keyboard = r"\\?\hid#vid_046d&pid_c339&mi_01&col02#8&3537abcd&0&0001#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        assert!(wanted_maker(&cfg, usb));
        assert!(wanted_maker(&cfg, wireless));
        assert!(!wanted_maker(&cfg, keyboard));
        let own = Config::parse("[pad.k]\nvid=046D\npid=C339\nupdate=02 {r} {g} {b}\n");
        assert!(wanted_maker(&own, keyboard) && wanted_maker(&own, usb));
        let pinned = Config::parse("[settings]\ndevice=3537:100E\n[pad.k]\nvid=046D\npid=C339\nupdate=02\n");
        assert!(wanted_maker(&pinned, usb) && !wanted_maker(&pinned, keyboard));
    }

    #[test]
    fn match_pad_recognizes_gamesir_and_excludes_sony() {
        let cfg = Config::default();
        assert_eq!(
            match_pad(&cfg, GAMESIR_VID, 0x100E, GAMESIR_JOYUNI_PAGE, 32).map(|(f, _)| f),
            Some(Family::JoyUni)
        );
        assert_eq!(
            match_pad(&cfg, GAMESIR_VID, 0x0575, GAMESIR_REG_PAGE, 64).map(|(f, _)| f),
            Some(Family::Cyclone)
        );
        assert_eq!(
            match_pad(&cfg, GAMESIR_VID, 0x10C7, GAMESIR_REG_PAGE, 64).map(|(f, _)| f),
            Some(Family::G7Pro8k)
        );
        assert_eq!(
            match_pad(&cfg, GAMESIR_VID, 0x100F, GAMESIR_NOVA2LITE_PAGE, 64).map(|(f, _)| f),
            Some(Family::Nova2Lite)
        );
        // Wrong output length for Cyclone 2 is rejected.
        assert!(match_pad(&cfg, GAMESIR_VID, 0x0575, GAMESIR_REG_PAGE, 32).is_none());
        // Sony DualSense is never touched even if listed in custom INI.
        let sony_ini = Config::parse("[pad.ds]\nvid=054C\npid=0CE6\nupdate=02 {r} {g} {b}\n");
        assert!(match_pad(&sony_ini, 0x054C, 0x0CE6, 0xFF00, 48).is_none());
    }
}
