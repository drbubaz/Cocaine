//! The hair's three small tables are read from title memory when the copy
//! that uploads them is recorded, not when its list is submitted.
//!
//! The title writes them anew every frame, each into a buffer that a copy
//! takes to a texture: two with the colours along a strand and one with its
//! width, in rows for the hair in sight. What draws a character's hair names
//! its rows by number (one word of the character's record holds all three),
//! and the numbers move as characters come and go.
//!
//! A copy's source is otherwise read at its list's submission
//! (`HostList::defer_fill`), and that can come a whole frame after the
//! recording: with a frame rate cap that the card holds, the title records a
//! frame while its submit thread still waits for the flip before the last
//! one's present, and goes on to the next as soon as that present is made
//! (`crate::framewaits`). A later frame's rows are then written while this
//! one's copy is submitted. This frame's numbers name other rows, or empty
//! ones, and hair turns grey for a frame (reported with a cap of 30).
//!
//! The textures are told by the compute programs that read them ([`views`]):
//! each names them in its descriptor table ([`note`]), and from then on a
//! copy into them is read at once ([`read_now`]).
// Adapted from VODKA v0.9.0 (31c12b6f7, 2d2073bad), GPL-3.0-or-later. There
// it is the two tables of colours; the widths' has the same fault.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// The tables: colours (64x128 and 64x150 texels) and widths (64x320).
const TABLES: usize = 3;

/// The tables the compute program `hash` reads, each with the place of its
/// view in the descriptor table at root parameter 0, in dwords.
#[inline]
pub(crate) fn views(hash: &str) -> &'static [(usize, u32)] {
    match hash {
        // The hair's resolve into the G-buffer (`CS_ResolveToGBufferTiled_0`
        // to `_7`).
        "1c8165626a581de4" | "0ccc14877cbec21e" | "a83a0864ccef9b67" | "738350c1a01b713a" | "d240837d597ce9d1"
        | "f7fecc64e2b98ed5" | "0c0380d9ec648626" | "54bcc8478432ba15" => &[(0, 248), (1, 256)],
        // Makes vertices of the strands, as wide as the table says.
        "72f552f4553fb5f9" => &[(2, 240)],
        _ => &[],
    }
}

/// The tables' texture objects, as the last program that read each named
/// them (0: none yet).
struct Textures([AtomicUsize; TABLES]);

static TEXTURES: Textures = Textures::new();

impl Textures {
    const fn new() -> Textures {
        Textures([const { AtomicUsize::new(0) }; TABLES])
    }

    fn note(&self, table: usize, texture: usize) {
        // (the same every frame: nothing to write)
        if self.0[table].load(Relaxed) != texture {
            self.0[table].store(texture, Relaxed);
        }
    }

    fn table(&self, texture: usize) -> Option<usize> {
        self.0.iter().position(|t| texture != 0 && t.load(Relaxed) == texture)
    }

    fn forget(&self, texture: usize) {
        for table in &self.0 {
            if table.load(Relaxed) == texture {
                table.store(0, Relaxed);
            }
        }
    }
}

/// What `LARP_HAIR_SNAPSHOT` says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// `0`, `off`, `false`, `no`: at the submission, as any other copy.
    Off,
    /// Unless said otherwise.
    On,
    /// `check`: on, and the source is read again at the submission and
    /// compared, to count the frames whose hair the late read would have
    /// changed ([`compare_later`]).
    Check,
}

fn parse(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => Mode::Off,
        Some("check") => Mode::Check,
        _ => Mode::On,
    }
}

fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("LARP_HAIR_SNAPSHOT").ok().as_deref());
        tracing::info!(
            ?mode,
            "hair tables: when a copy that uploads one reads its bytes (LARP_HAIR_SNAPSHOT; On: as it is recorded, \
             Off: at its submission, Check: at both, compared)"
        );
        mode
    })
}

/// A program that reads table `table` runs with the texture object `texture`
/// in its place. (A texture released since the list's recording began would
/// be a stale name here until the next such program runs. All it does is
/// have the copies into an object made at its address read early.)
pub(crate) fn note(table: usize, texture: usize) {
    if mode() != Mode::Off {
        TEXTURES.note(table, texture);
    }
}

/// The title released the object `resource`: what is made at its address
/// next is no table until a program names it.
pub(crate) fn forget(resource: usize) {
    TEXTURES.forget(resource);
}

/// The `len` bytes of title memory at `src` that a copy into the texture
/// object `texture` takes through the list's upload memory at `dst`: read
/// now if the texture is one of the tables. False for any other, whose read
/// is the submission's.
pub(crate) fn read_now(list: &crate::host::HostList, texture: usize, dst: *mut u8, src: *const u8, len: usize) -> bool {
    let Some(table) = TEXTURES.table(texture) else {
        return false;
    };
    read(dst, src, len);
    if mode() == Mode::Check {
        compare_later(list, table, src, len);
    }
    true
}

/// As a fill at the submission reads its source (`HostList::defer_fill`,
/// `Step::Fill`), at once.
fn read(dst: *mut u8, src: *const u8, len: usize) {
    let src = crate::pieces::readable(src as u64, len as u64, crate::pieces::Reader::Fill) as *const u8;
    let read = crate::safecopy::step();
    crate::host::copy_mapped(dst, src, len, false);
    #[cfg(feature = "diagnostics")]
    crate::safecopy::count_step(crate::host::StepFrom::FillFootprint, read.how(), len);
    drop(read);
}

/// `LARP_HAIR_SNAPSHOT=check`: the source as it is now against what it is
/// when the list's steps run, where the copy used to be read.
fn compare_later(list: &crate::host::HostList, table: usize, src: *const u8, len: usize) {
    let mut recorded = vec![0u8; len];
    read(recorded.as_mut_ptr(), src, len);
    let (at, since) = (src as usize, std::time::Instant::now());
    // (Its range declared, as a fill's: it waits for what a fill waits for.)
    list.defer_host_read(src, len, move || {
        let mut submitted = vec![0u8; len];
        read(submitted.as_mut_ptr(), at as *const u8, len);
        compared(table, recorded != submitted, since.elapsed());
    });
}

/// Counts one comparison, and says the counts at every 300th (three tables a
/// frame: 100 frames).
fn compared(table: usize, differs: bool, after: std::time::Duration) {
    static COMPARED: AtomicU64 = AtomicU64::new(0);
    static DIFFERENT: [AtomicU64; TABLES] = [const { AtomicU64::new(0) }; TABLES];
    static LONGEST_US: AtomicU64 = AtomicU64::new(0);
    if differs {
        DIFFERENT[table].fetch_add(1, Relaxed);
    }
    LONGEST_US.fetch_max(after.as_micros() as u64, Relaxed);
    let n = COMPARED.fetch_add(1, Relaxed) + 1;
    if n.is_multiple_of(300) {
        let [a, b, widths] = DIFFERENT.each_ref().map(|d| d.load(Relaxed));
        tracing::info!(
            "hair tables: of {n} copies so far, title memory had other bytes at the submission than at the recording \
             for {a} and {b} of the colours' and {widths} of the widths' (the longest between the two: {:.1} ms)",
            LONGEST_US.swap(0, Relaxed) as f64 / 1000.0
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RESOLVE: [&str; 8] = [
        "1c8165626a581de4",
        "0ccc14877cbec21e",
        "a83a0864ccef9b67",
        "738350c1a01b713a",
        "d240837d597ce9d1",
        "f7fecc64e2b98ed5",
        "0c0380d9ec648626",
        "54bcc8478432ba15",
    ];

    #[test]
    fn the_programs_are_told_by_their_whole_hash_and_name_every_table() {
        for hash in RESOLVE {
            assert_eq!(views(hash), [(0, 248), (1, 256)], "{hash}");
        }
        assert_eq!(views("72f552f4553fb5f9"), [(2, 240)]);
        // Two others that read the colours, at other places of their tables,
        // and what is no program's hash.
        for other in ["9f1e01df5796c330", "bff3758517ad9142", "1c81", "1C8165626A581DE4", ""] {
            assert!(views(other).is_empty(), "{other}");
        }
    }

    #[test]
    fn only_the_textures_named_last_are_tables() {
        let textures = Textures::new();
        // Before the first program runs none is, and never the null object.
        assert_eq!((textures.table(0), textures.table(0x10)), (None, None));
        textures.note(0, 0x10);
        textures.note(1, 0x20);
        assert_eq!([0x10, 0x20, 0x30].map(|t| textures.table(t)), [Some(0), Some(1), None]);
        textures.note(2, 0x30);
        // Made again by the title: the new one, and no longer the old.
        textures.note(0, 0x40);
        assert_eq!([0x10, 0x20, 0x30, 0x40].map(|t| textures.table(t)), [None, Some(1), Some(2), Some(0)]);
    }

    #[test]
    fn a_released_table_is_forgotten_and_only_it() {
        let textures = Textures::new();
        textures.note(0, 0x10);
        textures.note(1, 0x20);
        textures.forget(0x10);
        textures.forget(0x30);
        assert_eq!([0, 0x10, 0x20].map(|t| textures.table(t)), [None, None, Some(1)]);
        // Named again by a later program: a table again.
        textures.note(0, 0x10);
        assert_eq!(textures.table(0x10), Some(0));
    }

    #[test]
    fn a_table_keeps_the_rows_it_had_when_the_copy_was_recorded() {
        // The title's buffer with this frame's rows, into the list's upload memory.
        let mut rows = vec![0x11u8; 256 * 150];
        let mut upload = vec![0u8; rows.len()];
        read(upload.as_mut_ptr(), rows.as_ptr(), rows.len());
        // The title writes the next frame's rows before the submission.
        rows.fill(0x22);
        assert!(upload.iter().all(|&b| b == 0x11), "the copy took the next frame's rows");
    }

    #[test]
    fn the_switch_is_on_unless_it_says_otherwise() {
        for (value, mode) in [
            (None, Mode::On),
            (Some(""), Mode::On),
            (Some("1"), Mode::On),
            (Some(" Off "), Mode::Off),
            (Some("0"), Mode::Off),
            (Some("no"), Mode::Off),
            (Some("false"), Mode::Off),
            (Some("Check"), Mode::Check),
        ] {
            assert_eq!(parse(value), mode, "{value:?}");
        }
    }
}
