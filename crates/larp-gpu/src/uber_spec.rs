//! Ported from larp-more-better v0.6.3 (uber_spec.rs, GPL-3.0-or-later).
//!
//! Read W11 JSON lines once. A profile nominates words for specialization,
//! never proof of their runtime values. Every selected word needs a guard.
//! The default profile is built in ([`BUILTIN_PROFILE`]).

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use crate::pipeline::host::Stage;
use crate::uber_guard::{ConstAssumption, ConstAssumptions, ConstKind};

pub(crate) const SPEC_ENV: &str = "LARP_UBER_CONSTS_SPEC";
pub(crate) const MIN_DRAWS_ENV: &str = "LARP_UBER_CONSTS_MIN_DRAWS";
pub(crate) const SINGLE_WORD_ONLY_ENV: &str = "LARP_UBER_SINGLE_WORD_ONLY";
pub(crate) const MAX_WORDS_PER_HASH_ENV: &str = "LARP_UBER_MAX_WORDS_PER_HASH";
pub(crate) const DEFAULT_MIN_DRAWS: u64 = 10;
pub(crate) const MAX_ASSUMPTIONS_PER_HASH: usize = 8;
const DOMINANT_PERCENT: u64 = 95;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Record {
    hash: String,
    stage: String,
    kind: ConstKind,
    slot: u8,
    ud_index: u8,
    entry_idx: u16,
    cbv_byte_off: u32,
    total_draws: u64,
    gpu_written_skipped: u64,
    unmapped_or_oob: u64,
    values: Vec<(u32, u64)>,
    overflow_draws: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Json {
    Str(String),
    Num(u64),
    List(Vec<Json>),
}

struct Cursor<'a> {
    s: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn skip_ws(&mut self) {
        while self.at < self.s.len() && self.s[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
    }

    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.skip_ws();
        if self.s.get(self.at) == Some(&c) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!("expected `{}` at byte {}", c as char, self.at))
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.s.get(self.at).copied()
    }

    fn string(&mut self) -> Result<String, String> {
        self.eat(b'"')?;
        let start = self.at;
        while self.at < self.s.len() && self.s[self.at] != b'"' {
            if self.s[self.at] == b'\\' || self.s[self.at] < 0x20 {
                return Err(format!("escape at byte {}", self.at));
            }
            self.at += 1;
        }
        let text = std::str::from_utf8(&self.s[start..self.at])
            .map_err(|e| e.to_string())?
            .to_owned();
        self.eat(b'"')?;
        Ok(text)
    }

    fn value(&mut self, depth: u8) -> Result<Json, String> {
        match self.peek() {
            Some(b'"') => self.string().map(Json::Str),
            Some(b'[') if depth < 2 => {
                self.at += 1;
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.at += 1;
                    return Ok(Json::List(items));
                }
                loop {
                    if items.len() >= 8 {
                        return Err("too many values".to_owned());
                    }
                    items.push(self.value(depth + 1)?);
                    match self.peek() {
                        Some(b',') => self.at += 1,
                        Some(b']') => {
                            self.at += 1;
                            return Ok(Json::List(items));
                        }
                        _ => return Err(format!("expected `,` or `]` at byte {}", self.at)),
                    }
                }
            }
            Some(c) if c.is_ascii_digit() => {
                let start = self.at;
                while self.at < self.s.len() && self.s[self.at].is_ascii_digit() {
                    self.at += 1;
                }
                if self.at - start > 1 && c == b'0' {
                    return Err(format!("leading zero at byte {start}"));
                }
                std::str::from_utf8(&self.s[start..self.at])
                    .ok()
                    .and_then(|t| t.parse().ok())
                    .map(Json::Num)
                    .ok_or_else(|| format!("number out of range at byte {start}"))
            }
            _ => Err(format!("unexpected value at byte {}", self.at)),
        }
    }

    fn object(&mut self) -> Result<BTreeMap<String, Json>, String> {
        self.eat(b'{')?;
        let mut fields = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.at += 1;
            return Ok(fields);
        }
        loop {
            let key = self.string()?;
            self.eat(b':')?;
            let value = self.value(0)?;
            if fields.insert(key.clone(), value).is_some() {
                return Err(format!("duplicate key `{key}`"));
            }
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b'}') => {
                    self.at += 1;
                    break;
                }
                _ => return Err(format!("expected `,` or `}}` at byte {}", self.at)),
            }
        }
        self.skip_ws();
        if self.at != self.s.len() {
            return Err(format!("trailing bytes at {}", self.at));
        }
        Ok(fields)
    }
}

fn num<T: TryFrom<u64>>(fields: &BTreeMap<String, Json>, key: &str) -> Result<T, String> {
    match fields.get(key) {
        Some(Json::Num(n)) => T::try_from(*n).map_err(|_| format!("`{key}` out of range")),
        Some(_) => Err(format!("`{key}` is not a number")),
        None => Err(format!("missing `{key}`")),
    }
}

fn text(fields: &BTreeMap<String, Json>, key: &str) -> Result<String, String> {
    match fields.get(key) {
        Some(Json::Str(s)) => Ok(s.clone()),
        Some(_) => Err(format!("`{key}` is not a string")),
        None => Err(format!("missing `{key}`")),
    }
}

fn parse_line(line: &str) -> Result<Record, String> {
    let fields = Cursor {
        s: line.trim().as_bytes(),
        at: 0,
    }
    .object()?;
    if fields.contains_key("schema") && text(&fields, "schema")? != "larp-w11-v1" {
        return Err("unsupported W11 profile schema".to_owned());
    }
    let hash = text(&fields, "hash")?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("`hash` `{hash}` is not 16 hex digits"));
    }
    let kind = match text(&fields, "source_kind")?.as_str() {
        "cbv" => ConstKind::Cbv,
        "ud" => ConstKind::Ud,
        other => return Err(format!("`source_kind` `{other}` is neither cbv nor ud")),
    };
    let values = match fields.get("unique_values_capped_8") {
        Some(Json::List(pairs)) => pairs
            .iter()
            .map(|pair| match pair {
                Json::List(p) => match p.as_slice() {
                    [Json::Num(v), Json::Num(c)] => Ok((
                        u32::try_from(*v).map_err(|_| "value out of range".to_owned())?,
                        *c,
                    )),
                    _ => Err("a value pair is not [value,count]".to_owned()),
                },
                _ => Err("a value pair is not a list".to_owned()),
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err("missing `unique_values_capped_8`".to_owned()),
    };
    Ok(Record {
        hash: hash.to_ascii_lowercase(),
        stage: text(&fields, "stage")?,
        kind,
        slot: num(&fields, "slot")?,
        ud_index: num(&fields, "ud_index")?,
        entry_idx: num(&fields, "entry_idx")?,
        cbv_byte_off: num(&fields, "cbv_byte_off")?,
        total_draws: num(&fields, "total_draws")?,
        gpu_written_skipped: num(&fields, "gpu_written_skipped")?,
        unmapped_or_oob: num(&fields, "unmapped_or_oob")?,
        values,
        overflow_draws: num(&fields, "overflow_draws")?,
    })
}

fn admitted_with_count(r: &Record, min_draws: u64) -> Option<(u32, u64)> {
    if !matches!(
        r.stage.to_ascii_lowercase().as_str(),
        "cs" | "compute" | "ps" | "pixel"
    ) || r.gpu_written_skipped != 0
        || r.unmapped_or_oob != 0
        || r.total_draws < min_draws
        || r.total_draws == 0
    {
        return None;
    }
    if (r.kind == ConstKind::Ud && r.entry_idx != 0)
        || (r.kind == ConstKind::Cbv
            && (!r.cbv_byte_off.is_multiple_of(4) || r.cbv_byte_off.checked_add(4).is_none()))
        || r.values
            .iter()
            .enumerate()
            .any(|(i, (v, _))| r.values[..i].iter().any(|p| p.0 == *v))
    {
        return None;
    }
    let &(value, count) = r
        .values
        .iter()
        .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))?;
    let seen = r
        .values
        .iter()
        .try_fold(r.overflow_draws, |n, v| n.checked_add(v.1))?;
    if seen > r.total_draws {
        return None;
    }
    (u128::from(count) * 100 >= u128::from(r.total_draws) * u128::from(DOMINANT_PERCENT))
        .then_some((value, count))
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct UberProfile {
    pub(crate) by_hash: HashMap<String, ConstAssumptions>,
    pub(crate) records: usize,
    pub(crate) rejected: usize,
}

impl UberProfile {
    /// Look up the lower-case 16-digit guest hash before translating a twin.
    pub(crate) fn assumptions(&self, hash: &str) -> Option<&ConstAssumptions> {
        self.by_hash.get(hash)
    }
}

pub(crate) fn profile_of_capped(
    text: &str,
    min_draws: u64,
    max_words_per_hash: usize,
) -> Result<UberProfile, String> {
    let cap = max_words_per_hash.clamp(1, MAX_ASSUMPTIONS_PER_HASH);
    let mut by_location: BTreeMap<(String, ConstKind, u8, u16, u32), (Option<u32>, u64, u8, u64)> =
        BTreeMap::new();
    let mut records = 0;
    let mut rejected = 0;
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let r = parse_line(line).map_err(|e| format!("{SPEC_ENV}: line {}: {e}", n + 1))?;
        records += 1;
        let admitted_val = admitted_with_count(&r, min_draws);
        let value = admitted_val.map(|(v, _)| v);
        let count = admitted_val.map_or(0, |(_, c)| c);
        if value.is_none() {
            rejected += 1;
        }
        let key = (r.hash.clone(), r.kind, r.slot, r.entry_idx, r.cbv_byte_off);
        match by_location.get_mut(&key) {
            // Inconsistent observations must not let input order choose the guard.
            Some(seen) if *seen != (value, count, r.ud_index, r.total_draws) => {
                if value.is_some() {
                    rejected += 1;
                }
                if seen.0.take().is_some() {
                    rejected += 1;
                }
            }
            Some(_) => {}
            None => {
                by_location.insert(key, (value, count, r.ud_index, r.total_draws));
            }
        }
    }
    let mut grouped: BTreeMap<String, Vec<(u64, u64, ConstAssumption)>> = BTreeMap::new();
    for ((hash, kind, table_slot, entry_idx, byte_off), (value, count, ud_index, draws)) in
        by_location
    {
        let Some(value) = value else { continue };
        grouped.entry(hash).or_default().push((
            count,
            draws,
            ConstAssumption {
                kind,
                table_slot,
                ud_index,
                entry_idx,
                byte_off,
                value,
            },
        ));
    }
    let mut by_hash = HashMap::new();
    for (hash, mut list) in grouped {
        // Rank highest dominance ratio first (`count / draws`), then draw count DESC, then key ASC
        // so single-word caps always select the most stable (e.g. 100% invariant) guard per hash.
        list.sort_by(|a, b| {
            let lhs = u128::from(b.0) * u128::from(a.1);
            let rhs = u128::from(a.0) * u128::from(b.1);
            lhs.cmp(&rhs).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2))
        });
        list.truncate(cap);
        let a = ConstAssumptions::new(list.into_iter().map(|(_, _, a)| a).collect());
        if let Some(a) = a {
            by_hash.insert(hash, a);
        }
    }
    Ok(UberProfile {
        by_hash,
        records,
        rejected,
    })
}

fn min_draws_from(value: Option<&str>) -> Result<u64, String> {
    match value.map(str::trim) {
        None | Some("") => Ok(DEFAULT_MIN_DRAWS),
        Some(v) => v
            .parse()
            .map_err(|_| format!("{MIN_DRAWS_ENV}: `{v}` is not a draw count")),
    }
}

fn max_words_per_hash_from(
    single_only: Option<&str>,
    max_words: Option<&str>,
) -> Result<usize, String> {
    let parsed_max = match max_words.map(str::trim) {
        None | Some("") => None,
        Some(v) => {
            let n: usize = v
                .parse()
                .map_err(|_| format!("{MAX_WORDS_PER_HASH_ENV}: `{v}` is not a valid word cap"))?;
            if n == 0 || n > MAX_ASSUMPTIONS_PER_HASH {
                return Err(format!(
                    "{MAX_WORDS_PER_HASH_ENV}: `{v}` must be in 1..={MAX_ASSUMPTIONS_PER_HASH}"
                ));
            }
            Some(n)
        }
    };
    if crate::uber_guard::parse_predicate_cbv_env(single_only) {
        return Ok(1);
    }
    Ok(parsed_max.unwrap_or(MAX_ASSUMPTIONS_PER_HASH))
}

/// The curated W11 profile built into the binary: 100%-invariant,
/// CPU-written CBV words of the costliest native-4K compute and pixel
/// programs (RTX 4080 open-world capture `uber_openworld_v2`), kept only
/// where an offline audit showed the folded translation is accepted by
/// `ConstAssumptions::specialize` (same host ABI), passes the SDK
/// `dxil.dll` validator and is measurably smaller (fewer DXIL instructions,
/// branches or loads). Only integer, mask, exact small-float and exact
/// reciprocal values are admitted, never free camera/sun floats. It only
/// nominates words: `crate::uber_guard` still checks every word of every
/// command and runs the base PSO on any difference.
pub(crate) const BUILTIN_PROFILE: &str = include_str!("uber_builtin.jsonl");

/// Where the W11 profile comes from (`LARP_UBER_CONSTS_SPEC`).
#[derive(Clone, Debug, PartialEq, Eq)]
enum SpecSource {
    /// Unset, empty, `1`/`on`/`true`/`yes`, `builtin` or `default`: [`BUILTIN_PROFILE`].
    Builtin,
    /// `0`/`off`/`false`/`no`: no profile, no twins.
    Off,
    /// Anything else names a W11 JSON-lines file, as before.
    File(std::ffi::OsString),
}

fn spec_source(raw: Option<&std::ffi::OsStr>) -> SpecSource {
    let Some(raw) = raw else {
        return SpecSource::Builtin;
    };
    match raw
        .to_str()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("" | "1" | "on" | "true" | "yes" | "builtin" | "default") => SpecSource::Builtin,
        Some("0" | "off" | "false" | "no") => SpecSource::Off,
        _ => SpecSource::File(raw.to_owned()),
    }
}

static PROFILE: OnceLock<Result<Option<UberProfile>, String>> = OnceLock::new();

fn open() -> Result<Option<&'static UberProfile>, String> {
    PROFILE
        .get_or_init(|| {
            let source = spec_source(std::env::var_os(SPEC_ENV).as_deref());
            let min_draws = min_draws_from(std::env::var(MIN_DRAWS_ENV).ok().as_deref())?;
            let max_words_per_hash = max_words_per_hash_from(
                std::env::var(SINGLE_WORD_ONLY_ENV).ok().as_deref(),
                std::env::var(MAX_WORDS_PER_HASH_ENV).ok().as_deref(),
            )?;
            let file;
            let (text, from) = match &source {
                SpecSource::Off => return Ok(None),
                SpecSource::Builtin => (BUILTIN_PROFILE, "builtin".to_owned()),
                SpecSource::File(path) => {
                    let path = std::path::Path::new(path);
                    file = std::fs::read_to_string(path)
                        .map_err(|e| format!("{SPEC_ENV}: {}: {e}", path.display()))?;
                    (file.as_str(), path.display().to_string())
                }
            };
            let profile = profile_of_capped(text, min_draws, max_words_per_hash)?;
            tracing::info!(
                from,
                records = profile.records,
                rejected = profile.rejected,
                hashes = profile.by_hash.len(),
                min_draws,
                max_words_per_hash,
                "uber const fold: profile admitted"
            );
            Ok(Some(profile))
        })
        .as_ref()
        .map(Option::as_ref)
        .map_err(Clone::clone)
}

/// Runtime accessor, only while the W11 guard is on (`crate::uber_guard::enabled`).
/// Without `LARP_UBER_CONSTS_SPEC` (or with `1`/`builtin`) it is the built-in
/// curated profile; `0`/`off` disables it; a path overrides it. A missing or
/// malformed file leaves the base PSO active.
pub(crate) fn profile() -> Option<&'static UberProfile> {
    if !crate::uber_guard::enabled() {
        return None;
    }
    match open() {
        Ok(profile) => profile,
        Err(error) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(%error, "W11 profile refused"));
            None
        }
    }
}

/// The host keeps the original PSO and pairs the twin with these exact
/// assumptions. A failed translation or PSO creation leaves the base alone.
pub(crate) struct Candidate<'a> {
    pub(crate) code: Vec<u8>,
    pub(crate) assumptions: &'a ConstAssumptions,
}

impl Candidate<'_> {
    /// Supply the guest container and the actual selected DXIL for this stage.
    /// Linked variants are refused by the translator's exact bytecode check.
    pub(crate) fn for_stage(stage: &Stage, container: &[u8], bytecode: &[u8]) -> Option<Self> {
        let assumptions = profile()?.assumptions(&stage.shader.hash)?;
        if stage.quad || stage.lean || stage.fallback || stage.translated().replaced {
            return None;
        }
        let code = assumptions.specialize(&stage.translated().host, bytecode, container)?;
        Some(Self { code, assumptions })
    }

    /// The original blob name already identifies all base stages, root and
    /// fixed-function state. Preserve the host cache's 32-hex-digit format.
    pub(crate) fn pso_key(&self, base_name: &str) -> String {
        let mut hash = blake3::Hasher::new();
        hash.update(b"W11-UBER-PSO-v1 ");
        hash.update(&self.assumptions.cache_key());
        hash.update(blake3::hash(&self.code).as_bytes());
        hash.update(base_name.as_bytes());
        hash.finalize().to_hex()[..32].to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const HASH: &str = "0123456789abcdef";
    const ROW: &str = r#"{"schema":"larp-w11-v1","hash":"0123456789ABCDEF","stage":"cs","source_kind":"cbv","slot":2,"ud_index":7,"entry_idx":0,"cbv_byte_off":4,"total_draws":100,"gpu_written_skipped":0,"unmapped_or_oob":0,"unique_values_capped_8":[[7,95],[3,4]],"overflow_draws":1}"#;

    #[test]
    fn strict_profile_and_count_validation() {
        let r = parse_line(ROW).unwrap();
        assert_eq!(admitted_with_count(&r, 10), Some((7, 95)));
        assert_eq!(admitted_with_count(&r, 101), None);
        for bad in [
            ROW.replace("v1", "v2"),
            ROW.replace("cbv\"", "bad\""),
            ROW.replace(":2,", ":256,"),
            ROW.replace("[7,95]", "[[7,95]]"),
            ROW.replace("[7,95]", "[7,095]"),
            ROW.replace(":2,", ":2,\"slot\":2,"),
            format!("{ROW}x"),
        ] {
            assert!(profile_of_capped(&bad, 10, 8).is_err(), "{bad}");
        }
        for bad in [
            ROW.replace("7,95", "7,94"),
            ROW.replace("7,95", "7,18446744073709551615"),
            ROW.replace("3,4", "7,4"),
            ROW.replace("skipped\":0", "skipped\":1"),
            ROW.replace("oob\":0", "oob\":1"),
            ROW.replace("off\":4", "off\":1"),
        ] {
            let p = profile_of_capped(&bad, 10, 8).unwrap();
            assert_eq!(p.rejected, 1);
            assert!(p.assumptions(HASH).is_none());
        }
    }

    #[test]
    fn caps_choose_dominant_word_and_conflicts_are_order_independent() {
        let ud = ROW
            .replace("\"cbv\"", "\"ud\"")
            .replace("7,95", "7,99")
            .replace("3,4", "3,0");
        let rows = format!("{ROW}\n{ud}");
        let p = profile_of_capped(&rows, 10, 1).unwrap();
        let words = p.assumptions(HASH).unwrap().as_slice();
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].kind, ConstKind::Ud);
        let both = profile_of_capped(&rows, 10, 8).unwrap();
        assert_eq!(both.assumptions(HASH).unwrap().as_slice().len(), 2);
        assert_eq!(
            both,
            profile_of_capped(&format!("{ud}\n{ROW}"), 10, 8).unwrap()
        );
        let conflict = ROW.replace("7,95", "8,95");
        for pair in [format!("{conflict}\n{ROW}"), format!("{ROW}\n{conflict}")] {
            assert!(
                profile_of_capped(&pair, 10, 8)
                    .unwrap()
                    .assumptions(HASH)
                    .is_none()
            );
        }
    }

    #[test]
    fn variant_key_separates_base_code_and_guards() {
        let p = profile_of_capped(ROW, 10, 8).unwrap();
        let other = profile_of_capped(&ROW.replace("7,95", "8,95"), 10, 8).unwrap();
        let mut candidate = Candidate {
            code: vec![1],
            assumptions: p.assumptions(HASH).unwrap(),
        };
        let key = candidate.pso_key("base");
        assert_eq!(key.len(), 32);
        assert_ne!(key, candidate.pso_key("other"));
        candidate.code[0] = 2;
        assert_ne!(key, candidate.pso_key("base"));
        candidate.code[0] = 1;
        candidate.assumptions = other.assumptions(HASH).unwrap();
        assert_ne!(key, candidate.pso_key("base"));
    }

    #[test]
    fn builtin_profile_is_admitted_whole() {
        assert!(
            BUILTIN_PROFILE.len() < 64 * 1024,
            "keep the built-in profile compact"
        );
        let rows: Vec<Record> = BUILTIN_PROFILE
            .lines()
            .map(|l| parse_line(l).unwrap())
            .collect();
        let mut words: HashMap<&str, usize> = HashMap::new();
        for r in &rows {
            // Only CPU-written CBV words of compute/pixel programs, one value
            // on every observed draw, never a skipped or overflowing draw.
            assert_eq!(r.kind, ConstKind::Cbv, "{}", r.hash);
            assert!(matches!(r.stage.as_str(), "cs" | "ps"), "{}", r.hash);
            assert_eq!(r.values.len(), 1, "{}", r.hash);
            assert_eq!(r.values[0].1, r.total_draws, "{}", r.hash);
            assert_eq!(
                (r.gpu_written_skipped, r.unmapped_or_oob, r.overflow_draws),
                (0, 0, 0),
                "{}",
                r.hash
            );
            assert!(r.total_draws >= 50, "{}", r.hash);
            *words.entry(r.hash.as_str()).or_default() += 1;
        }
        // Every word survives the default admission and the per-hash cap, so
        // the runtime twin is exactly the audited one.
        let p = profile_of_capped(BUILTIN_PROFILE, DEFAULT_MIN_DRAWS, MAX_ASSUMPTIONS_PER_HASH)
            .unwrap();
        assert_eq!((p.records, p.rejected), (rows.len(), 0));
        assert_eq!(p.by_hash.len(), words.len());
        for (hash, n) in words {
            assert!(n <= MAX_ASSUMPTIONS_PER_HASH, "{hash}");
            let a = p.assumptions(hash).unwrap().as_slice();
            assert_eq!(a.len(), n, "{hash}");
            assert!(a.iter().all(|w| w.kind == ConstKind::Cbv), "{hash}");
        }
    }

    #[test]
    fn builtin_words_are_guarded_one_by_one() {
        use crate::uber_guard::{ConstAssumption, ConstAssumptions, Outcome, Predicate};
        let p = profile_of_capped(BUILTIN_PROFILE, DEFAULT_MIN_DRAWS, MAX_ASSUMPTIONS_PER_HASH)
            .unwrap();
        for (hash, a) in &p.by_hash {
            // No CBV view bound for a word: the base runs, never the twin.
            assert!(
                matches!(
                    Predicate::capture(a, |_| None, |_, _| None),
                    Err(Outcome::Unmapped)
                ),
                "{hash}"
            );
            // Any single word with another value is another twin.
            for i in 0..a.as_slice().len() {
                let mut words: Vec<ConstAssumption> = a.as_slice().to_vec();
                words[i].value ^= 1;
                let other = ConstAssumptions::new(words).unwrap();
                assert_ne!(other.cache_key(), a.cache_key(), "{hash}");
            }
        }
    }

    #[test]
    fn spec_switch_defaults_to_builtin() {
        use std::ffi::OsStr;
        assert_eq!(spec_source(None), SpecSource::Builtin);
        for on in ["", " ", "1", "ON", "true", "yes", "builtin", " Default "] {
            assert_eq!(
                spec_source(Some(OsStr::new(on))),
                SpecSource::Builtin,
                "{on:?}"
            );
        }
        for off in ["0", "off", " FALSE ", "no"] {
            assert_eq!(
                spec_source(Some(OsStr::new(off))),
                SpecSource::Off,
                "{off:?}"
            );
        }
        let path = OsStr::new(r"C:\profiles\uber.jsonl");
        assert_eq!(spec_source(Some(path)), SpecSource::File(path.to_owned()));
    }

    #[test]
    fn settings_are_bounded() {
        assert_eq!(min_draws_from(None), Ok(DEFAULT_MIN_DRAWS));
        assert_eq!(max_words_per_hash_from(Some(" YES "), Some("7")), Ok(1));
        assert_eq!(max_words_per_hash_from(None, None), Ok(8));
        for bad in ["0", "9", "x"] {
            assert!(max_words_per_hash_from(None, Some(bad)).is_err());
        }
    }
}
