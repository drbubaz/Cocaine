//! Optional index for the INSTANCES pass. Each uint4 holds four tagged
//! one-based row numbers in the immutable, sorted BLAS table. Zero ends
//! a probe chain. A tag only filters loads, never establishes identity.
//! Keep the format, mix and probe limit in sync with lookup() in INSTANCES.

const ROW_BITS: u32 = 20;
const ROW_MASK: u32 = (1 << ROW_BITS) - 1;
const GROUPS: usize = 4;

fn hash(name: u64) -> u32 {
    let mut h = name as u32 ^ ((name >> 32) as u32).wrapping_mul(0x9e37_79b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^ (h >> 15)
}

pub(super) fn group_mask(index: &[u32]) -> u32 {
    (index.len() as u32 / 4).saturating_sub(1)
}

pub(super) fn build(table: &[u64]) -> Vec<u32> {
    let rows = table.len() / 2;
    if !(64..=ROW_MASK as usize).contains(&rows) {
        return Vec::new();
    }
    let mut slots = vec![0; (rows * 2).next_power_of_two()];
    let mask = group_mask(&slots);
    for (i, pair) in table.chunks_exact(2).enumerate() {
        let h = hash(pair[0]);
        // If all groups fill up, a shader exhausting these groups goes
        // through the original lower_bound. Never evict another row.
        for step in 0..GROUPS {
            let at = ((h as usize + step) & mask as usize) * 4;
            if let Some(slot) = slots[at..at + 4].iter_mut().find(|s| **s == 0) {
                *slot = (h & !ROW_MASK) | (i as u32 + 1);
                break;
            }
        }
    }
    slots
}

#[cfg(test)]
mod tests {
    use super::*;

    // Model the shader, counting vector loads from the index and table.
    // The final position offset read is common to both paths.
    fn lookup(table: &[u64], index: &[u32], name: u64) -> (Option<usize>, usize) {
        let mut loads = 0;
        if !index.is_empty() {
            let h = hash(name);
            for step in 0..GROUPS {
                let start = (h.wrapping_add(step as u32) & group_mask(index)) as usize * 4;
                let group = &index[start..start + 4];
                loads += 1;
                if let Some(&slot) = group.iter().find(|&&s| (s ^ h) & !ROW_MASK == 0)
                    && slot != 0
                {
                    loads += 1;
                    let row = (slot & ROW_MASK) as usize - 1;
                    if table[2 * row] == name {
                        return (Some(row), loads);
                    }
                    break;
                }
                if group[3] == 0 {
                    return (None, loads);
                }
            }
        }
        let (mut lo, mut hi) = (0, table.len() / 2);
        while lo < hi {
            let mid = (lo + hi) / 2;
            loads += 1;
            if table[mid * 2] < name {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        loads += usize::from(lo < table.len() / 2);
        ((table.get(2 * lo) == Some(&name)).then_some(lo), loads)
    }

    #[test]
    fn sorted_and_indexed_search_agree_for_hits_holes_and_high_bits() {
        for n in [0, 1, 63, 64, 65, 1024, 4096] {
            let table: Vec<u64> = (0..n).flat_map(|i| [0x1_0000_0000 + i * 256, i]).collect();
            let index = build(&table);
            assert_eq!(group_mask(&index) == 0, n < 64);
            let (mut old, mut new) = (0, 0);
            for (i, pair) in table.chunks_exact(2).enumerate() {
                let name = pair[0];
                let (hit, cost) = lookup(&table, &index, name);
                assert_eq!(hit, Some(i));
                old += lookup(&table, &[], name).1;
                new += cost;
                for miss in [name - 1, name + 1, name ^ (1 << 32), u64::MAX] {
                    assert_eq!(lookup(&table, &index, miss).0, None);
                }
            }
            if n == 4096 {
                eprintln!(
                    "{n} aligned BLAS hits: {old} -> {new} modeled loads, {} index bytes",
                    index.len() * 4
                );
                assert!(new < old / 4);
            }
        }
    }

    #[test]
    fn probe_overflow_wraps_and_falls_back_without_aliasing_names() {
        let seed = (0u32..).find(|&v| hash(v.into()) & 31 == 31).unwrap();
        let name = |i: u32| u64::from(i) << 32 | u64::from(seed ^ i.wrapping_mul(0x9e37_79b9));
        let table: Vec<_> = (1..=64).flat_map(|i| [name(i), u64::from(i)]).collect();
        let index = build(&table);
        assert_eq!(index.iter().filter(|&&v| v != 0).count(), 16);
        for i in 1..=64 {
            assert_eq!(lookup(&table, &index, name(i)).0, Some(i as usize - 1));
        }
        assert_eq!(lookup(&table, &index, name(65)).0, None);
    }
}

/// Synthetic descriptor remapping only. This is not a DXR build timer.
#[cfg(test)]
pub(super) fn benchmark(
    hz: u64,
    mut run: impl FnMut(&[u8], &[u32], usize, &[u64], &[u64]) -> (Vec<u8>, u64),
) {
    let rows = 4096u32;
    let count = 32768u32;
    let names = u64::from(count) * 64;
    let copies = names + u64::from(rows) * 16;
    let size = names as usize + 16 + count as usize * 4;
    let table: Vec<_> = (0..u64::from(rows))
        .flat_map(|i| [0x1_0000_0000 + i * 256, 0x2_0000_0000 + i * 512])
        .collect();
    let index = build(&table);
    let mut input = vec![0; names as usize];
    for (i, desc) in input.chunks_exact_mut(64).enumerate() {
        let row = (i * 2654435761 >> 20) % rows as usize;
        desc[51] = 0xff;
        desc[56..].copy_from_slice(&table[row * 2].to_le_bytes());
    }
    input.extend(table.into_iter().flat_map(u64::to_le_bytes));
    input.extend((0..rows).flat_map(u32::to_le_bytes));
    input.extend(index.iter().copied().flat_map(u32::to_le_bytes));
    let mut samples = [Vec::new(), Vec::new()];
    let mut reference = None;
    for trial in 0..24 {
        for mode in [trial % 2, 1 - trial % 2] {
            let mask = [0, group_mask(&index)][mode];
            let (out, elapsed) = run(
                &input,
                &[count, rows, 0, mask],
                size,
                &[0, names, copies],
                &[0, names, names + 16],
            );
            let expected = reference.get_or_insert_with(|| out.clone());
            assert!(
                out == *expected,
                "descriptor, miss count or position offset changed"
            );
            if trial >= 3 {
                samples[mode].push(elapsed);
            }
        }
    }
    let [sorted, indexed] = samples.map(|mut times| {
        times.sort_unstable();
        times[times.len() / 2] as f64 * 1e6 / hz as f64
    });
    eprintln!(
        "{count} instances, {rows} BLAS, median of 21 GPU dispatches: sorted {sorted:.3} us, indexed {indexed:.3} us"
    );
}

/// Exercise the actual shader with the same descriptor bytes on both paths.
/// The first 18 names have identical hashes, overflowing all four groups.
#[cfg(test)]
pub(super) fn check_dispatch(mut run: impl FnMut(&[u8], &[u32], usize, &[u64], &[u64]) -> Vec<u8>) {
    let mut table = Vec::new();
    let mut offsets = Vec::new();
    for i in 1..=65u32 {
        let hi = i * 256;
        let lo = if i <= 18 {
            hi.wrapping_mul(0x9e37_79b9)
        } else {
            0x8000
        };
        table.extend([
            (u64::from(hi) << 32) | u64::from(lo),
            0x2_0000_0000 + u64::from(i) * 256,
        ]);
        offsets.push(if i == 10 { u32::MAX } else { i * 4 });
    }
    let index = build(&table);
    assert_ne!(group_mask(&index), 0);
    let mut input = vec![0u8; 16 + 64 * 64];
    let mut expected = vec![0xee; 4096 + 16 + 256];
    for i in 0..63usize {
        let row = if i == 59 { 64 } else { i };
        let name = match i {
            60 => 0,
            61 => table[0] + 1,
            62 => u64::MAX,
            _ => table[row * 2],
        };
        let at = i * 64;
        let desc = &mut input[4 + at..4 + at + 64];
        desc.fill(i as u8);
        desc[51] = if i == 62 { 0 } else { 0xff };
        desc[55] = 0xff;
        desc[56..].copy_from_slice(&name.to_le_bytes());
        expected[at..at + 64].copy_from_slice(desc);
        expected[at + 55] = 0x0f;
        let offset = if i < 60 {
            expected[at + 56..at + 64].copy_from_slice(&table[row * 2 + 1].to_le_bytes());
            offsets[row]
        } else {
            if name != 0 {
                expected[at + 51] = 0;
                expected[at + 56..at + 64].fill(0);
            }
            u32::MAX
        };
        let copy = 4112 + i * 4;
        expected[copy..copy + 4].copy_from_slice(&offset.to_le_bytes());
    }
    // One masked and one visible miss, counters initially poisoned with EE.
    expected[4096] += 1;
    expected[4100] += 1;
    let names = input.len() as u64;
    input.extend(table.into_iter().flat_map(u64::to_le_bytes));
    let copies = input.len() as u64;
    input.extend(offsets.into_iter().flat_map(u32::to_le_bytes));
    for mask in [0, group_mask(&index)] {
        if mask != 0 {
            input.extend(index.iter().copied().flat_map(u32::to_le_bytes));
        }
        let out = run(
            &input,
            &[63, 65, 4, mask],
            expected.len(),
            &[0, names, copies],
            &[0, 4096, 4112],
        );
        assert_eq!(out, expected, "group mask {mask}");
    }
}
