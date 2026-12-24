//! How much longer the PC's page files can still become.
//!
//! Windows sizes its page file itself unless told otherwise: small at first,
//! and longer once programs have committed 90% of what it and the RAM hold,
//! up to three times the RAM. On such a PC little left under the commit limit
//! of the moment is no shortage, the limit is about to move. Asked only when
//! what is left looks low (`super::advisor`).
//!
//! The sizes are Microsoft's: "Introduction to the page file" and "How to
//! determine the appropriate page file size for 64-bit versions of Windows".

use std::sync::OnceLock;

const MB: u64 = 1 << 20;
const GB: u64 = 1 << 30;

/// A page file: the letter of its volume and its greatest size in bytes,
/// `None` where Windows sizes it.
type PageFile = (char, Option<u64>);

/// A volume's size and what is free on it, bytes.
#[derive(Debug, Clone, Copy)]
struct Volume {
    size: u64,
    free: u64,
}

/// The letter of the volume in `C:\pagefile.sys` or `\??\C:\pagefile.sys`.
fn letter(path: &str) -> Option<char> {
    let (before, _) = path.split_once(':')?;
    before.chars().next_back().filter(char::is_ascii_alphabetic)
}

/// The PC's page files, from Windows' two lists. `asked` holds one line for
/// each, `C:\pagefile.sys <least MB> <most MB>` with zeros where Windows sizes
/// it, or the single `?:\pagefile.sys` where Windows also picks the volume:
/// then `existing` names those there are.
fn page_files(asked: &[String], existing: &[String]) -> Vec<PageFile> {
    let own = asked.iter().filter_map(|line| {
        let most = line.split_whitespace().next_back().and_then(|word| word.parse::<u64>().ok());
        Some((letter(line)?, most.filter(|&mb| mb > 0).map(|mb| mb.saturating_mul(MB))))
    });
    let picked = asked.iter().any(|line| line.trim_start().starts_with('?'));
    let found = existing.iter().filter(|_| picked).filter_map(|path| Some((letter(path)?, None)));
    own.chain(found).collect()
}

/// What `files` can still grow by, all told: they hold `now` bytes on a PC
/// with `ram` bytes of memory.
fn room(files: &[PageFile], now: u64, ram: u64, volume: impl Fn(char) -> Option<Volume>) -> u64 {
    let (mut most, mut free) = (0u64, 0u64);
    for &(drive, asked) in files {
        let Some(v) = volume(drive) else { continue };
        let sized_by_windows = ram.saturating_mul(3).max(4 * GB).min(v.size / 8);
        most = most.saturating_add(asked.unwrap_or(sized_by_windows));
        // Windows leaves the last of a volume alone.
        free = free.saturating_add(v.free.saturating_sub(GB));
    }
    most.saturating_sub(now).min(free)
}

/// The texts of a list value under Windows' memory settings; none where it
/// cannot be read (Wine keeps no such list).
#[cfg(windows)]
fn list(value: &str) -> Vec<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_MULTI_SZ, RegGetValueW};
    let wide = |text: &str| text.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let key = wide(r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management");
    let value = wide(value);
    let mut buffer = vec![0u16; 2048];
    let mut bytes = (buffer.len() * 2) as u32;
    // SAFETY: terminated strings and a buffer of `bytes` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_MULTI_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if status != 0 {
        return Vec::new();
    }
    let filled = &buffer[..(bytes as usize / 2).min(buffer.len())];
    filled.split(|&c| c == 0).filter(|text| !text.is_empty()).map(String::from_utf16_lossy).collect()
}

#[cfg(windows)]
fn volume(drive: char) -> Option<Volume> {
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let root = [drive as u16, u16::from(b':'), u16::from(b'\\'), 0];
    let (mut size, mut free) = (0u64, 0u64);
    // SAFETY: a terminated path and two numbers the call fills in.
    let ok = unsafe { GetDiskFreeSpaceExW(root.as_ptr(), std::ptr::null_mut(), &mut size, &mut free) } != 0;
    ok.then_some(Volume { size, free })
}

/// How many bytes Windows can still add to the page files; 0 where their size
/// is fixed, there are none, or Windows does not say.
#[cfg(windows)]
pub(super) fn growth() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    static FILES: OnceLock<Vec<PageFile>> = OnceLock::new();
    let files = FILES.get_or_init(|| page_files(&list("PagingFiles"), &list("ExistingPageFiles")));
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    if files.is_empty() || unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return 0;
    }
    // The commit limit is the RAM and the page files as they are now.
    room(files, m.ullTotalPageFile.saturating_sub(m.ullTotalPhys), m.ullTotalPhys, volume)
}

#[cfg(not(windows))]
pub(super) fn growth() -> u64 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(of: &[&str]) -> Vec<String> {
        of.iter().map(|&s| s.to_owned()).collect()
    }

    #[test]
    fn page_files_are_read_as_windows_writes_them() {
        let existing = lines(&[r"\??\C:\pagefile.sys"]);
        // Windows picks the volume and the size (the default).
        assert_eq!(page_files(&lines(&[r"?:\pagefile.sys"]), &existing), [('C', None)]);
        // It sizes the one on C:.
        assert_eq!(page_files(&lines(&[r"C:\pagefile.sys 0 0"]), &existing), [('C', None)]);
        assert_eq!(page_files(&lines(&[r"C:\pagefile.sys"]), &existing), [('C', None)]);
        // Sizes someone set, on two volumes.
        let two = lines(&[r"c:\pagefile.sys 65536 65536", r"D:\pagefile.sys 1024 8192"]);
        assert_eq!(page_files(&two, &existing), [('c', Some(64 * GB)), ('D', Some(8 * GB))]);
        // None at all.
        assert_eq!(page_files(&[], &[]), []);
    }

    #[test]
    fn only_page_files_windows_can_make_longer_have_room() {
        let big = |_| Some(Volume { size: 1000 * GB, free: 200 * GB });
        // 16 GB of RAM and 2 GB of page file so far: up to 48 GB.
        assert_eq!(room(&[('C', None)], 2 * GB, 16 * GB, big), 46 * GB);
        // Never more than an eighth of the volume, nor than is free on it.
        let small = |_| Some(Volume { size: 240 * GB, free: 200 * GB });
        assert_eq!(room(&[('C', None)], 2 * GB, 16 * GB, small), 28 * GB);
        let full = |_| Some(Volume { size: 1000 * GB, free: 3 * GB });
        assert_eq!(room(&[('C', None)], 2 * GB, 16 * GB, full), 2 * GB);
        let none_left = |_| Some(Volume { size: 1000 * GB, free: GB / 2 });
        assert_eq!(room(&[('C', None)], 2 * GB, 16 * GB, none_left), 0);
        // At least 4 GB, on a PC with little RAM.
        assert_eq!(room(&[('C', None)], GB, GB, big), 3 * GB);
        // A fixed size has none left once it is reached; no page file, none.
        assert_eq!(room(&[('C', Some(64 * GB))], 64 * GB, 32 * GB, big), 0);
        assert_eq!(room(&[('C', Some(8 * GB))], 2 * GB, 32 * GB, big), 6 * GB);
        assert_eq!(room(&[], 0, 32 * GB, big), 0);
        // A volume Windows does not answer for counts for nothing.
        assert_eq!(room(&[('X', None)], 2 * GB, 16 * GB, |_| None), 0);
    }

    #[cfg(windows)]
    #[test]
    fn this_pc_answers() {
        // Whatever this PC's settings are, the lists and the system volume read.
        let files = page_files(&list("PagingFiles"), &list("ExistingPageFiles"));
        for &(drive, _) in &files {
            assert!(volume(drive).is_some_and(|v| v.size > 0 && v.free <= v.size), "{drive}");
        }
        assert!(list("no such list").is_empty());
        let _ = growth();
    }
}
