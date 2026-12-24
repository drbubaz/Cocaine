//! The ray-tile radix sorts (CS_SortRayTiles: `a1bf269d5b19f025`, `b1317a69b11072be`) and
//! their three siblings that scan after a lane loop (`1f1fbd86759b3da2`, `0f9382de73901605`,
//! `926c46bab3b86bd6`): the black/grey squares under native DLSS and around the sun and
//! horizon. With `LARP_F1_FAST_SCAN` on (the default) every host wave scan there stands
//! behind a group barrier of its own block (`call void @dx.op.barrier(i32 80, i32 9)`);
//! `with_f1_fast_scan(false)` restores the 0.6.3 LDS-scratch scan.
//!
//! Adapted from larp-more-better v0.7.0 (862f596) `tests/sort_ray_tiles.rs`,
//! GPL-3.0-or-later. Here, not in `src/`: a test there would change the key of every kept
//! translation (`larp_shader::sources`).
//!
//! The listing tests need the title's containers (`LARP_TEST_LDS_RACE_DIR`, `<hash>.dxbc`)
//! and `dxc` on `PATH`: `cargo test -p larp-shader --test sort_ray_tiles -- --ignored`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::emit;

static LISTINGS: AtomicUsize = AtomicUsize::new(0);

/// The two sorts: hash and the title's LDS dwords.
const SORTS: [(&str, u32); 2] = [("a1bf269d5b19f025", 640), ("b1317a69b11072be", 640)];

/// The three siblings that scan after a lane loop.
const SIBLINGS: [&str; 3] = ["1f1fbd86759b3da2", "0f9382de73901605", "926c46bab3b86bd6"];

/// Every program `LARP_F1_FAST_SCAN` reaches (`lower::FAST_SCAN_BARRIER_HASHES`).
fn all_five() -> impl Iterator<Item = &'static str> {
    SORTS.iter().map(|&(h, _)| h).chain(SIBLINGS)
}

fn on_an_nvidia_windows_wave32_host() {
    emit::set_host_max_wave(32);
    emit::set_host_native_16bit(true);
    emit::set_host_nvidia(true);
    emit::set_host_blackwell(false);
    emit::set_host_amd(false);
    emit::set_host_wine(false);
    emit::set_view_heap_limit(999_999);
    emit::set_view_title_limit(1_000_000 - (2 + (1 << 17) + (1 << 18)));
}

fn corpus() -> PathBuf {
    PathBuf::from(std::env::var_os("LARP_TEST_LDS_RACE_DIR").expect("LARP_TEST_LDS_RACE_DIR"))
}

fn translated(container: &Path, fast_scan: bool) -> Vec<u8> {
    let bytes = std::fs::read(container).expect("read container");
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            on_an_nvidia_windows_wave32_host();
            emit::with_f1_fast_scan(fast_scan, || emit::translate(&bytes).expect("translate").dxil)
        })
        .expect("spawn")
        .join()
        .expect("join")
}

fn listing(hash: &str) -> String {
    listing_with(hash, true)
}

fn listing_with(hash: &str, fast_scan: bool) -> String {
    disassembled(hash, translated(&corpus().join(format!("{hash}.dxbc")), fast_scan))
}

fn disassembled(hash: &str, dxil: Vec<u8>) -> String {
    let unique = LISTINGS.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("larp-sort-ray-tiles-{hash}-{}-{unique}.dxil", std::process::id()));
    std::fs::write(&path, dxil).expect("write emitted DXIL");
    let result = Command::new("dxc").arg("-dumpbin").arg(&path).output();
    std::fs::remove_file(&path).expect("remove emitted DXIL");
    let output = result.expect("run dxc from PATH");
    assert!(output.status.success(), "dxc -dumpbin: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8(output.stdout).expect("DXIL listing")
}

/// The dwords of the group's LDS array (`@lds = external addrspace(3) global [N x i32]`).
fn lds_dwords(text: &str) -> Option<u32> {
    let rest = text.split("@lds = external addrspace(3) global [").nth(1)?;
    rest.split(" x i32]").next()?.parse().ok()
}

fn definitions(text: &str) -> HashMap<&str, &str> {
    text.lines()
        .filter_map(|l| l.trim_start().split_once(" = "))
        .filter(|(name, _)| name.starts_with('%'))
        .map(|(name, rest)| (name, rest.split(" ; ").next().unwrap_or(rest)))
        .collect()
}

fn operands(rest: &str) -> Vec<&str> {
    rest.split(|c: char| !(c.is_ascii_alphanumeric() || c == '%' || c == '_' || c == '.'))
        .filter(|t| t.starts_with('%') && t.len() > 1)
        .collect()
}

fn clamped<'a>(defs: &HashMap<&'a str, &'a str>, rest: &str, title: u32) -> bool {
    let Some(args) = rest.strip_prefix("select i1 ") else { return false };
    let parts: Vec<&str> = args.split(", ").collect();
    let [cond, index, zero] = parts[..] else { return false };
    let (Some(index), true) = (index.strip_prefix("i32 "), zero == "i32 0") else { return false };
    defs.get(cond).is_some_and(|c| *c == format!("icmp ult i32 {index}, {title}"))
}

fn carried(rest: &str) -> Vec<&str> {
    match rest.strip_prefix("select i1 ") {
        Some(args) => args.split(", ").skip(1).filter_map(|a| a.strip_prefix("i32 ")).filter(|a| a.starts_with('%')).collect(),
        None => operands(rest),
    }
}

fn group_derived<'a>(defs: &HashMap<&'a str, &'a str>, title: u32) -> HashSet<&'a str> {
    let mut found: HashSet<&str> =
        defs.iter().filter(|(_, rest)| rest.contains("@dx.op.groupId")).map(|(name, _)| *name).collect();
    assert!(!found.is_empty(), "no group id");
    let mut before = 0;
    while found.len() != before {
        before = found.len();
        for (&name, &rest) in defs {
            let made = ["load ", "call ", "phi "].iter().all(|p| !rest.starts_with(p)) && !clamped(defs, rest, title);
            if made && carried(rest).iter().any(|o| found.contains(o)) {
                found.insert(name);
            }
        }
    }
    found
}

fn lds_index(rest: &str) -> Option<&str> {
    (rest.starts_with("getelementptr ") && rest.contains("@lds, i32 0, i32 %"))
        .then(|| rest.rsplit(", i32 ").next())
        .flatten()
}

/// The host wave scans of a listing, and those no group barrier of their own block stands
/// before.
fn host_scans(text: &str) -> (usize, usize) {
    let mut met = false;
    let (mut scans, mut unmet) = (0, 0);
    for line in text.lines() {
        if line.starts_with("; <label>:") {
            met = false;
        } else if line.contains("call void @dx.op.barrier(i32 80, i32 ") {
            met = true;
        } else if line.contains("call ")
            && ["@dx.op.wavePrefixOp", "@dx.op.waveActiveOp", "@dx.op.waveActiveBit"].iter().any(|op| line.contains(op))
        {
            scans += 1;
            unmet += usize::from(!met);
        }
    }
    (scans, unmet)
}

/// The switch and its off-switch reach the translator on this thread alone.
#[test]
fn the_fast_scan_switch_turns_off_and_back_on_for_one_translation() {
    let default = emit::f1_fast_scan_enabled();
    assert!(!emit::with_f1_fast_scan(false, emit::f1_fast_scan_enabled));
    assert!(emit::with_f1_fast_scan(true, emit::f1_fast_scan_enabled));
    assert!(emit::with_f1_fast_scan(false, || emit::with_f1_fast_scan(true, emit::f1_fast_scan_enabled)));
    assert_eq!(emit::f1_fast_scan_enabled(), default, "the override outlived its call");
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn the_sorts_scan_their_histograms_with_host_wave_operations_behind_a_meeting() {
    for (hash, title) in SORTS {
        let text = listing(hash);
        let (scans, unmet) = host_scans(&text);
        assert!(scans > 0, "{hash}: no host scan");
        assert_eq!(unmet, 0, "{hash}: a scan no meeting stands before");
        assert!(lds_dwords(&text).is_some_and(|n| n >= title), "{hash}: LDS size");
    }
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn the_sorts_scan_their_histograms_through_lds_when_asked() {
    for (hash, _) in SORTS {
        let (fast, through_lds) = (listing(hash), listing_with(hash, false));
        let calls: Vec<&str> = through_lds
            .lines()
            .filter(|l| l.contains("call ") && (l.contains("@dx.op.wavePrefixOp") || l.contains("@dx.op.waveActiveOp")))
            .collect();
        assert!(calls.is_empty(), "{hash}: {calls:?}");
        assert!(through_lds.contains("call void @dx.op.barrier(i32 80, i32 9)"), "{hash}: no meeting");
        // the LDS scratch of the 0.6.3 scan is the only difference in the array's size
        let (f, l) = (lds_dwords(&fast).expect("fast LDS"), lds_dwords(&through_lds).expect("LDS"));
        assert!(f < l, "{hash}: {f} dwords fast, {l} through LDS");
    }
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn a_host_scan_after_a_lane_loop_stands_behind_a_meeting_of_its_own_block() {
    for hash in SIBLINGS {
        let (through_lds, elsewhere) = host_scans(&listing_with(hash, false));
        let (scans, unmet) = host_scans(&listing(hash));
        assert!(scans > through_lds, "{hash}: no scan left LDS");
        assert_eq!(unmet, elsewhere, "{hash}: a scan after a lane loop without a meeting before it");
    }
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn every_one_of_the_five_translates_both_ways() {
    for hash in all_five() {
        for fast in [true, false] {
            let text = listing_with(hash, fast);
            assert!(text.contains("call void @dx.op.barrier(i32 80, i32 9)"), "{hash} (fast: {fast}): no meeting");
        }
    }
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn the_sorts_group_indexed_lds_stays_inside_the_titles_dwords() {
    for (hash, title) in SORTS {
        for fast in [true, false] {
            let text = listing_with(hash, fast);
            let defs = definitions(&text);
            let derived = group_derived(&defs, title);
            let outside: Vec<&str> =
                defs.values().filter_map(|rest| lds_index(rest)).filter(|index| derived.contains(index)).collect();
            assert!(outside.is_empty(), "{hash} (fast: {fast}): {outside:?}");
            let guarded = defs
                .values()
                .filter_map(|rest| lds_index(rest))
                .filter(|i| defs.get(i).is_some_and(|r| clamped(&defs, r, title)))
                .count();
            assert!(guarded > 0, "{hash} (fast: {fast}): no clamped title index");
        }
    }
}
