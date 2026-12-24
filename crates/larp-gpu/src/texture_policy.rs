//! `LARP_TEXTURE_POLICY`: how much card memory texture streaming may keep,
//! and how much is kept for quick reuse. Read once; default off.
//!
//! | value                | meaning                                                   |
//! |----------------------|-----------------------------------------------------------|
//! | unset, `off`, `0`, empty | Unchanged behaviour (the kept-mip cache stays at its fixed 128–512 MiB cap). |
//! | `vram`, `1`          | Size the kept-mip cache from the card's budget: it grows into memory the card has spare after explicit headroom for the driver, ray-tracing structures and the swap chain, up to [`kept_ceiling`]; when needed, the store shrinks it by evicting the oldest kept textures first. |
//! | `full`, `2`          | `vram`, plus the existing adaptive title upgrade allowance. When title frames are slower than their target and memory pressure is absent, near/visible mip requests can be admitted sooner. |
//!
//! Any other value is read as `off`, with a warning. `LARP_KEPT_MIPS_MB` and
//! `LARP_KEPT_MIPS_AUTO_GB` still win over the policy for the kept cap.
//!
//! Nothing here drops a mip that is in use: the kept-mip cache only holds
//! high mips of textures the title has already let go of, so shrinking it
//! costs a re-read, never a visible level.

use std::sync::OnceLock;

/// The policy, from `LARP_TEXTURE_POLICY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Off,
    Vram,
    Full,
}

impl Policy {
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Vram => "vram",
            Self::Full => "full",
        }
    }
}

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Parse a raw value; `None` for one that names no policy.
fn parse(value: Option<&str>) -> Option<Policy> {
    let Some(value) = value else {
        return Some(Policy::Off);
    };
    let v = value.trim();
    if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("off") {
        Some(Policy::Off)
    } else if v == "1" || v.eq_ignore_ascii_case("vram") {
        Some(Policy::Vram)
    } else if v == "2" || v.eq_ignore_ascii_case("full") {
        Some(Policy::Full)
    } else {
        None
    }
}

/// The policy in force, read once.
pub fn policy() -> Policy {
    static POLICY: OnceLock<Policy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let raw = std::env::var("LARP_TEXTURE_POLICY").ok();
        let policy = parse(raw.as_deref()).unwrap_or_else(|| {
            tracing::warn!("LARP_TEXTURE_POLICY: {raw:?} is none of off, vram, full; read as off");
            Policy::Off
        });
        if policy != Policy::Off {
            tracing::info!(policy = policy.name(), "texture policy");
        }
        policy
    })
}

/// Whether the kept-mip cache follows the card's budget.
pub fn vram() -> bool {
    matches!(policy(), Policy::Vram | Policy::Full)
}

/// Whether to enable the existing title-side adaptive per-frame allowance.
pub fn relax() -> bool {
    policy() == Policy::Full
}

/// Card memory left untouched for the driver, ray-tracing acceleration
/// structures and the swap chain, on top of the engine's own reserves:
/// 1/16 of the budget, between 512 MiB and 1.5 GiB (1 GiB on a 16 GB card).
pub fn headroom(budget: u64) -> u64 {
    (budget / 16).clamp(512 * MIB, 3 * GIB / 2)
}

/// The most the kept-mip cache may hold under the policy: 3/16 of the budget,
/// at most 4 GiB (3 GiB at a 16 GiB budget). Budgets under 10 GiB keep
/// `base`, the old cap.
pub fn kept_ceiling(budget: u64, base: u64) -> u64 {
    if budget < 10 * GIB {
        return base;
    }
    (budget / 16 * 3).min(4 * GIB).max(base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_reads_every_documented_word() {
        assert_eq!(parse(None), Some(Policy::Off));
        for off in ["", " ", "0", "off", "OFF", " off "] {
            assert_eq!(parse(Some(off)), Some(Policy::Off), "{off:?}");
        }
        for vram in ["1", "vram", "VRAM", "vram "] {
            assert_eq!(parse(Some(vram)), Some(Policy::Vram), "{vram:?}");
        }
        for full in ["2", "full", "Full", " full"] {
            assert_eq!(parse(Some(full)), Some(Policy::Full), "{full:?}");
        }
        for bad in ["yes", "on", "3", "max"] {
            assert_eq!(parse(Some(bad)), None, "{bad:?}");
        }
    }

    #[test]
    fn headroom_is_bounded() {
        assert_eq!(headroom(4 * GIB), 512 * MIB);
        assert_eq!(headroom(16 * GIB), GIB);
        assert_eq!(headroom(24 * GIB), 3 * GIB / 2);
        assert_eq!(headroom(48 * GIB), 3 * GIB / 2);
    }

    #[test]
    fn kept_ceiling_grows_only_on_large_cards() {
        let base = 512 * MIB;
        assert_eq!(kept_ceiling(8 * GIB, base), base);
        assert_eq!(kept_ceiling(16 * GIB, base), 3 * GIB);
        assert_eq!(kept_ceiling(24 * GIB, base), 4 * GIB);
        assert_eq!(kept_ceiling(12 * GIB, 4 * GIB), 4 * GIB);
    }
}
