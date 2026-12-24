//! Preserving startup workers, state keys and demand ordering, choose which
//! depth-tested G-buffer pipelines to retain across camera cuts. No variant
//! substitution, extrapolation of root signatures, or changes to draw waits.
use super::{Pending, PreloadNoDepthMode, TIER_NONE, TIER_RELATED};
use std::collections::HashSet;
use std::sync::{OnceLock, atomic::Ordering};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Mode {
    Off,
    Reported,
    Related,
    All,
}

impl Mode {
    fn parse(word: &str, policy: PreloadNoDepthMode) -> Self {
        if policy != PreloadNoDepthMode::Auto {
            return Self::Off;
        }
        match word.trim().to_ascii_lowercase().as_str() {
            "reported" => Self::Reported,
            "1" | "on" | "related" => Self::Related,
            "all" => Self::All,
            _ => Self::Off,
        }
    }

    fn limit(self) -> usize {
        match self {
            Self::Off | Self::Reported => 0,
            // Per PSO, counting quad and unmasked PSOs separately.
            Self::Related => 2048,
            Self::All => 16384,
        }
    }
}

fn mode() -> Mode {
    static POLICY: OnceLock<Mode> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let setting = std::env::var("LARP_PRELOAD_GBUFFER").unwrap_or_default();
        Mode::parse(&setting, super::preload_no_depth_mode())
    })
}

// On UHD pans eleven first-use six-RT pairs blocked draws for 69 to 2051 ms.
// Include both stage hashes. The mesh by itself is insufficient.
fn observed(a: (&str, &str), b: (&str, &str)) -> bool {
    let (mesh,pixel) = match (a,b) {
        (("mesh",m), ("pixel",p)) | (("pixel",p), ("mesh",m)) => (m,p),
        _ => return false,
    };
    matches!((mesh,pixel),
        ("01749fa6e39aa706","262dc9f257196338") |
        ("61ad81b7121d2e28","0b7a4f571528c6c0") |
        ("61ad81b7121d2e28","100ec32e2f80141e") |
        ("4f1f30b048242939","171f155a693d41b6") |
        ("0350926f50693570","62f49e0ba2863d43") |
        ("996da2b2bb09e1ba","0fcb9d142adfe9c7") |
        ("7ab6517ed13e643e","4f71600fec0731e8") |
        ("3912f0a836c85531","f6fa6a468cd4dc3e") |
        ("6b8abbc9300edf6f","0f27ee89a8bf32c8") |
        ("d204ccad31297203","0bbd357348957443") |
        ("9a6309e5480196b9","b4e49e455978cb28"))
}

// A first encounter has no drawn-history entry. Only exact base states
// observed on long, overlapping waits qualify. State keys include all
// stage hashes and complete graphics state, independent of driver blobs.
const FIRST_VISITS: &[(&str, u32)] = &[
    ("05637f4edfba90c85e00bcba2ef77986", 2), // 1.89 s in street foliage
    ("1b05c06d894f7293cf7b97063d2231af", 1), // 2.31 s during neighborhood traversal
    // Two consecutive waterfront frames, 161 and 567 ms. Overlapping
    // workers block on these exact states. Do not sum those waits.
    ("2e8139a89e067ecaff78c6577fd8be14", 3),
    ("23208ba8430de19ee6d47dfa5037a01b", 1),
    // At night on the shoreline and in town, 115 and 100 ms frames.
    ("d9878628780b2c80873c4b15069cb040", 3),
    ("2aff525ba273b71c469f19e313012cd1", 1),
    ("b8322d647fc72dc271f446958dc55c89", 1),
    ("b7e3179d6782b0806961d8aaeff9bdf7", 2), // 100 ms first bind in a residential area
    ("21903ea49d20f80dd0b96b10e4fa67c6", 3), // 108 ms first-use wait during traversal
    ("87dce10f256218132296953cf6968304", 3), // 98 ms first-use wait during traversal
    ("5679649fa87520da3d7a3d3e675219cb", 1), // 963 ms first-use wait during traversal
    ("5187801d6104959a8eca202e020a21c8", 1), // 377 ms first-use wait during traversal
];

fn first_visit_key(policy: Mode, key: &str, quad: bool, targets: u32) -> bool {
    policy != Mode::Off && !quad && FIRST_VISITS.contains(&(key, targets))
}

pub(super) fn first_visit(p: &Pending) -> bool {
    let policy = mode();
    policy != Mode::Off && p.graphics_state().is_some_and(|g| {
        first_visit_key(policy, p.key(), p.base.is_some(), g.targets.NumRenderTargets)
            && g.is_depth_tested_geometry()
    })
}

fn eligible(p: &Pending) -> bool {
    p.graphics_state().is_some_and(|g| g.targets.NumRenderTargets == 6 && g.is_depth_tested_geometry())
}

pub(super) fn reported(p: &Pending) -> bool {
    let [a,b] = p.shaders.as_slice() else { return false };
    mode() != Mode::Off && observed((a.stage, &a.hash), (b.stage, &b.hash)) && eligible(p)
}

/// Startup-only. We observe actual prior draws to find a neighborhood of
/// new materials and geometry likely to be exposed by rapid viewpoint changes.
pub(super) struct Plan {
    mode: Mode,
    stages: HashSet<(&'static str, String)>,
    kept: [usize;2],
}

impl Plan {
    pub(super) fn new(list: &[crate::pipeline::created::Listed], drawn: &HashSet<String>) -> Self {
        let mode = mode();
        let mut stages = HashSet::new();
        if mode == Mode::Related && !drawn.is_empty() {
            for rec in list {
                if !rec.shaders.iter().any(|s| s.0 == "mesh") { continue; }
                let key = rec.key();
                if !drawn.contains(&key) && !drawn.contains(&super::quad_key(&key)) { continue; }
                if !rec.graphics().is_some_and(|g| g.targets.NumRenderTargets == 6 && g.is_depth_tested_geometry()) {
                    continue;
                }
                stages.extend(rec.shaders.iter().map(|(stage,hash)| (*stage, hash.clone())));
            }
        }
        Self { mode, stages, kept:[0;2] }
    }

    pub(super) fn protect(&mut self, p: &Pending) {
        if self.kept.iter().sum::<usize>() >= self.mode.limit()
            || p.preload_tier() != TIER_NONE || !eligible(p) {
            return;
        }
        if self.mode == Mode::Related && !p.shaders.iter().any(|s|
            self.stages.contains(&(s.stage, s.hash.clone()))) {
            return;
        }
        // Use the existing unseen tier (4 GiB physical and commit floor).
        // Promotion to DRAWN by a concurrent first use always wins.
        if p.preload_tier.compare_exchange(TIER_NONE, TIER_RELATED, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            self.kept[usize::from(p.base.is_some())] += 1;
        }
    }

    pub(super) fn report(self) {
        if self.mode != Mode::Off {
            tracing::info!(mode=?self.mode, stages=self.stages.len(), base=self.kept[0], quad=self.kept[1],
                "pipelines: additional six-target geometry preloads requested");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_opted_in_auto_predicts_unseen_draws() {
        use PreloadNoDepthMode::*;
        for policy in [Off,Drawn,All,Force] {
            assert_eq!(Mode::parse("all",policy), Mode::Off);
        }
        for unknown in ["","0","off","bad"] {
            assert_eq!(Mode::parse(unknown,Auto),Mode::Off);
        }
        assert_eq!(Mode::parse("reported",Auto).limit(),0);
        assert_eq!(Mode::parse(" ON ",Auto).limit(),2048);
        assert_eq!(Mode::parse("all",Auto).limit(),16384);
    }

    #[test]
    fn first_visit_only_seeds_the_recorded_base_state() {
        for &(key, targets) in FIRST_VISITS {
            for policy in [Mode::Reported, Mode::Related, Mode::All] {
                assert!(first_visit_key(policy, key, false, targets));
                assert!(!first_visit_key(policy, key, true, targets));
                assert!(!first_visit_key(policy, key, false, targets + 1));
                assert!(!first_visit_key(policy, &super::super::quad_key(key), false, targets));
                assert!(!first_visit_key(policy, &key[..16], false, targets));
            }
            assert!(!first_visit_key(Mode::Off, key, false, targets));
        }
    }

    #[test]
    fn observed_pair_requires_both_stages() {
        let m = ("mesh","d204ccad31297203");
        let p = ("pixel","0bbd357348957443");
        assert!(observed(m,p));
        assert!(observed(p,m));
        assert!(!observed(m,("pixel","f6fa6a468cd4dc3e")));
        assert!(!observed(("vertex",m.1),p));
    }
}
