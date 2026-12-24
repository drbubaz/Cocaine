//! Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later.
//! The clean-up pipeline's instrumentation and its resolved switches.
//!
//! Adapted from larp-more-better v0.6.3, GPL-3.0-or-later
//! (`crates/larp-shader/src/emit/bitcode/pass.rs`).
//!
//! [`Pipeline`] runs each pass of `Module::optimise` by name and, as the
//! environment asks (read once):
//! - `LARP_VERIFY=1`: [`Module::verify`] after every pass (always in unit
//!   tests), panicking with the pass that broke the module and the faulting
//!   instruction; a module that comes in malformed is reported once on
//!   stderr and its passes are not checked (the fault is the lowering's);
//! - `LARP_PRINT_AFTER=name,name|*`: the IR after the named passes, on stderr;
//! - `LARP_OPT_BISECT=N`: only the first `N` passes run (each later one is
//!   skipped and reported), to find the pass behind a bad translation;
//! - `LARP_PASS_STATS=path`: one JSON line per translation appended to
//!   `path`, each pass's runs, skips, reported and actual changes.
//!
//! With instrumentation disabled the driver calls each pass directly.
//!
//! [`PassConfig`] is the switch snapshot one `optimise` run reads (LMB's
//! `PassConfig::resolve`), over Tequila's own switches: Tequila's driver
//! keeps its `OptConfig`/profile/tune-table layering for everything else.

use std::fmt::Write as _;
use std::hash::Hasher as _;
use std::io::Write as _;

use super::Module;

// Coordinator hook: include the codegen switches and LARP_OPT_BISECT in larp_shader::SWITCHES.
// Coordinator hook: LARP_VERIFY, LARP_PRINT_AFTER and LARP_PASS_STATS are runtime-only diagnostics.
// Wave 13D switches use the parent emitter's parser. Only tests need
// overrides, kept thread-local so parallel translations stay independent.
macro_rules! compiler_switch {
    ($get:ident, $with:ident, $ovr:ident, $key:literal) => {
        #[cfg(test)]
        thread_local! {
            static $ovr: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        }

        pub(super) fn $get() -> bool {
            #[cfg(test)]
            if let Some(on) = $ovr.get() {
                return on;
            }
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| {
                crate::emit::wave4_switch_or(std::env::var($key).ok().as_deref(), true)
            })
        }

        #[cfg(test)]
        pub(super) fn $with<R>(on: bool, f: impl FnOnce() -> R) -> R {
            crate::with_translation_setting(&$ovr, Some(on), f)
        }
    };
}

compiler_switch!(
    fixed_lds_stores_enabled,
    with_fixed_lds_stores,
    FIXED_LDS_STORES,
    "LARP_FIXED_LDS_STORES"
);
compiler_switch!(
    unread_query_state_drop_enabled,
    with_unread_query_state_drop,
    UNREAD_QUERY_STATE_DROP,
    "LARP_UNREAD_QUERY_STATE_DROP"
);
compiler_switch!(
    wave_scalar_tests_enabled,
    with_wave_scalar_tests,
    WAVE_SCALAR_TESTS,
    "LARP_WAVE_SCALAR_TESTS"
);

/// What `LARP_VERIFY`, `LARP_PRINT_AFTER`, `LARP_OPT_BISECT` and
/// `LARP_PASS_STATS` ask of the pipeline.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Instrument {
    pub verify: bool,
    pub print_after: Vec<String>,
    pub bisect: Option<usize>,
    pub stats: Option<std::path::PathBuf>,
}

fn switch_on(value: Option<&str>) -> bool {
    value
        .map(str::trim)
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

impl Instrument {
    pub(crate) fn parse(
        verify: Option<&str>,
        print_after: Option<&str>,
        bisect: Option<&str>,
        stats: Option<&str>,
    ) -> Self {
        Self {
            verify: cfg!(test) || switch_on(verify),
            print_after: print_after
                .into_iter()
                .flat_map(|v| v.split(','))
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(str::to_owned)
                .collect(),
            bisect: bisect.and_then(|v| v.trim().parse().ok()),
            stats: stats
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(Into::into),
        }
    }

    pub(crate) fn from_env() -> &'static Self {
        static ENV: std::sync::OnceLock<Instrument> = std::sync::OnceLock::new();
        ENV.get_or_init(|| {
            let var = |name| std::env::var(name).ok();
            Self::parse(
                var("LARP_VERIFY").as_deref(),
                var("LARP_PRINT_AFTER").as_deref(),
                var("LARP_OPT_BISECT").as_deref(),
                var("LARP_PASS_STATS").as_deref(),
            )
        })
    }

    fn prints_after(&self, name: &str) -> bool {
        self.print_after.iter().any(|p| p == "*" || p == name)
    }

    fn counts(&self) -> bool {
        self.stats.is_some()
    }
}

/// `LARP_F16_SSA` as one run takes it: asked for, and only on a host with
/// native 16-bit shader operations (`host_native_16bit`).
pub(crate) fn f16_ssa_on(requested: bool, native_16bit: bool) -> bool {
    requested && native_16bit
}

/// The switches one `Module::optimise` run reads, resolved once at its start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PassConfig {
    /// `LARP_E3_FMAD_CONTRACT` (default on): explicit `FMad` contraction.
    pub fmad_contract: bool,
    /// `LARP_E3_UNIFORM_VIEWID` (opt-in): the late uniform round, u32 clamp
    /// stripping and read-lane elimination again after the float clean-ups.
    pub uniform_viewid: bool,
    /// `LARP_UNIFORM_ANALYSIS` (default on): the unified uniformity analysis.
    pub uniform_analysis: bool,
    /// `LARP_GUARDED_FACTS` (default on): guarded-demand select simplification.
    pub guarded_facts: bool,
    /// `LARP_E3_DEMAND_SINK` and the tune table: `Some` forces the exit-load
    /// sink on or off, `None` leaves it to the register peak.
    pub demand_sink: Option<bool>,
    /// `LARP_F16_SSA` (opt-in, native 16-bit hosts only, [`f16_ssa_on`]):
    /// packed `f16x2` joins split into per-lane SSA early, beside the guard
    /// clean-up, so the later passes see each half's register on its own.
    pub f16_ssa: bool,
    pub instrument: Instrument,
}

impl PassConfig {
    pub(crate) fn resolve() -> Self {
        Self {
            fmad_contract: super::opt::fmad_contract_enabled(),
            uniform_viewid: crate::emit::e3_uniform_viewid(),
            uniform_analysis: super::uniform_analysis::uniform_analysis_on(),
            guarded_facts: super::opt::guarded_facts::guarded_facts(),
            demand_sink: super::opt::demand_sink_setting(),
            f16_ssa: f16_ssa_on(
                crate::emit::f16_ssa_enabled(),
                crate::emit::host_native_16bit(),
            ),
            instrument: Instrument::from_env().clone(),
        }
    }
}

/// What a pass reports: whether it says it changed the module.
pub(crate) trait Outcome: Default {
    fn reported(&self) -> Option<bool>;
}

impl Outcome for bool {
    fn reported(&self) -> Option<bool> {
        Some(*self)
    }
}

impl Outcome for () {
    fn reported(&self) -> Option<bool> {
        None
    }
}

impl Outcome for usize {
    fn reported(&self) -> Option<bool> {
        Some(*self != 0)
    }
}

impl Outcome for u32 {
    fn reported(&self) -> Option<bool> {
        Some(*self != 0)
    }
}

impl<T: Default> Outcome for (bool, T) {
    fn reported(&self) -> Option<bool> {
        Some(self.0)
    }
}

/// One pass's counts in a translation (`LARP_PASS_STATS`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Counter {
    pub name: &'static str,
    pub runs: u32,
    pub skipped: u32,
    pub reported: u32,
    pub changed: u32,
}

/// Runs passes by name under an [`Instrument`].
pub(crate) struct Pipeline<'a> {
    instrument: &'a Instrument,
    shader: u64,
    index: usize,
    counters: Vec<Counter>,
    /// Whether each pass is verified: the instrument asks for it and the
    /// input verified (a module that came in malformed is the lowering's
    /// fault, reported once in [`Self::start`], not the first pass's).
    checking: bool,
}

impl<'a> Pipeline<'a> {
    pub(crate) fn start(instrument: &'a Instrument, m: &Module) -> Self {
        let shader = crate::emit::by_hash::current_hash();
        let mut checking = instrument.verify && !m.blocks.is_empty();
        if checking && let Err(fault) = m.verify() {
            eprintln!(
                "LARP_VERIFY {shader:016x}: module fails verification on input: {fault}: {}; its passes are not checked",
                m.describe_fault(&fault)
            );
            checking = false;
        }
        Self {
            instrument,
            shader,
            index: 0,
            counters: Vec::new(),
            checking,
        }
    }

    pub(crate) fn run<R: Outcome>(
        &mut self,
        m: &mut Module,
        name: &'static str,
        pass: impl FnOnce(&mut Module) -> R,
    ) -> R {
        // Skip counter lookups and IR scans on the normal compilation path.
        if !cfg!(test)
            && !self.checking
            && self.instrument.bisect.is_none()
            && !self.instrument.counts()
            && self.instrument.print_after.is_empty()
        {
            return pass(m);
        }
        self.index += 1;
        let at = match self.counters.iter().position(|c| c.name == name) {
            Some(at) => at,
            None => {
                self.counters.push(Counter {
                    name,
                    ..Counter::default()
                });
                self.counters.len() - 1
            }
        };
        if self
            .instrument
            .bisect
            .is_some_and(|limit| self.index > limit)
        {
            eprintln!(
                "BISECT: NOT running pass ({}) {name} on {:016x}",
                self.index, self.shader
            );
            self.counters[at].skipped += 1;
            return R::default();
        }
        if self.instrument.bisect.is_some() {
            eprintln!(
                "BISECT: running pass ({}) {name} on {:016x}",
                self.index, self.shader
            );
        }
        let before = self.instrument.counts().then(|| m.fingerprint());
        let outcome = pass(m);
        let counter = &mut self.counters[at];
        counter.runs += 1;
        counter.reported += u32::from(outcome.reported() == Some(true));
        if let Some(before) = before {
            counter.changed += u32::from(m.fingerprint() != before);
        }
        self.check(m, name);
        if self.instrument.prints_after(name) {
            eprintln!(
                "*** IR for {:016x} after pass ({}) {name} ***\n{}",
                self.shader,
                self.index,
                m.print_ir()
            );
        }
        outcome
    }

    fn check(&self, m: &Module, name: &str) {
        // An empty module (a test's, or a program with no body yet) has
        // nothing to check.
        if self.checking
            && !m.blocks.is_empty()
            && let Err(fault) = m.verify()
        {
            panic!(
                "{:016x}: module fails verification after {name} (pass {}): {fault}: {}",
                self.shader,
                self.index,
                m.describe_fault(&fault)
            );
        }
    }

    /// How many times the pass `name` ran (tests of the driver's wiring).
    #[cfg(test)]
    pub(crate) fn runs(&self, name: &str) -> u32 {
        self.counters
            .iter()
            .find(|c| c.name == name)
            .map_or(0, |c| c.runs)
    }

    pub(crate) fn finish(self) {
        let Some(path) = &self.instrument.stats else {
            return;
        };
        let line = stats_line(self.shader, &self.counters);
        static FILE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _held = FILE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut f| f.write_all(line.as_bytes()));
        if let Err(e) = written {
            eprintln!("LARP_PASS_STATS {}: {e}", path.display());
        }
    }
}

/// One translation's [`Counter`]s as a JSON line.
pub(crate) fn stats_line(shader: u64, counters: &[Counter]) -> String {
    let mut line = format!("{{\"shader\":\"{shader:016x}\",\"passes\":[");
    for (i, c) in counters.iter().enumerate() {
        let sep = if i == 0 { "" } else { "," };
        let _ = write!(
            line,
            "{sep}{{\"name\":\"{}\",\"runs\":{},\"skipped\":{},\"reported\":{},\"changed\":{}}}",
            c.name, c.runs, c.skipped, c.reported, c.changed
        );
    }
    line.push_str("]}\n");
    line
}

struct Feed(std::hash::DefaultHasher);

impl std::fmt::Write for Feed {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.write(s.as_bytes());
        Ok(())
    }
}

impl Module {
    /// A hash of the placed code: equal before and after a pass that changed
    /// nothing (`LARP_PASS_STATS`'s `changed`).
    pub(crate) fn fingerprint(&self) -> u64 {
        let mut feed = Feed(std::hash::DefaultHasher::new());
        for b in &self.blocks {
            let _ = write!(feed, "{:?}{:?}{:?}", b.phis, b.body, b.term);
            for &i in b.phis.iter().chain(&b.body) {
                let inst = &self.insts[i as usize];
                let _ = write!(feed, "{}{:?}", inst.ty.0, inst.op);
            }
        }
        feed.0.finish()
    }

    /// The module's types, constants and placed code as text
    /// (`LARP_PRINT_AFTER`).
    pub(crate) fn print_ir(&self) -> String {
        let mut out = String::new();
        for (i, t) in self.types.iter().enumerate() {
            let _ = writeln!(out, "t{i} = {t:?}");
        }
        for (i, (ty, c)) in self.consts.iter().enumerate() {
            let _ = writeln!(out, "c{i} = t{} {c:?}", ty.0);
        }
        for (b, block) in self.blocks.iter().enumerate() {
            let _ = writeln!(out, "b{b}:");
            for &i in block.phis.iter().chain(&block.body) {
                let inst = &self.insts[i as usize];
                let _ = writeln!(out, "  %{i} = t{} {:?}", inst.ty.0, inst.op);
            }
            let _ = writeln!(out, "  {:?}", block.term);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Bin, Term, V};
    use super::*;

    fn counted() -> Instrument {
        Instrument {
            stats: Some("unused".into()),
            ..Instrument::default()
        }
    }

    fn adder() -> (Module, V) {
        let mut m = Module::default();
        let void = m.void();
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        m.function("main", fty, None, true);
        let b = m.new_block();
        let one = m.i32(1);
        let sum = m.bin(b, Bin::Add, one, one);
        m.terminate(b, Term::Ret);
        (m, sum)
    }

    #[test]
    fn parses_every_switch() {
        let parsed = Instrument::parse(
            Some("1"),
            Some("licm, merge"),
            Some("12"),
            Some("/x/stats.jsonl"),
        );
        assert!(parsed.verify);
        assert_eq!(parsed.print_after, ["licm", "merge"]);
        assert_eq!(parsed.bisect, Some(12));
        assert_eq!(parsed.stats, Some("/x/stats.jsonl".into()));
        let unset = Instrument::parse(None, None, Some("x"), Some(" "));
        assert_eq!(
            (unset.print_after.len(), unset.bisect, unset.stats),
            (0, None, None)
        );
    }

    #[test]
    fn verifies_in_unit_tests_without_the_switch() {
        assert!(Instrument::parse(Some("0"), None, None, None).verify);
        assert!(Instrument::from_env().verify);
    }

    #[test]
    fn f16_ssa_needs_the_switch_and_a_native_16bit_host() {
        assert!(f16_ssa_on(true, true));
        assert!(
            !f16_ssa_on(true, false),
            "never without native 16-bit operations"
        );
        assert!(!f16_ssa_on(false, true), "opt-in");
        assert!(!f16_ssa_on(false, false));
    }

    #[test]
    fn counts_reported_against_actual_changes() {
        let instrument = counted();
        let (mut m, sum) = adder();
        let mut p = Pipeline::start(&instrument, &m);
        assert!(p.run(&mut m, "claims", |_| true));
        p.run(&mut m, "edits", |m| {
            let V::Inst(i) = sum else { unreachable!() };
            m.blocks[0].body.retain(|&x| x != i);
            false
        });
        p.run(&mut m, "claims", |_| false);
        p.run(&mut m, "silent", |_| ());
        assert_eq!(p.run(&mut m, "counted", |_| 2u32), 2);
        assert_eq!(
            p.counters,
            [
                Counter {
                    name: "claims",
                    runs: 2,
                    skipped: 0,
                    reported: 1,
                    changed: 0
                },
                Counter {
                    name: "edits",
                    runs: 1,
                    skipped: 0,
                    reported: 0,
                    changed: 1
                },
                Counter {
                    name: "silent",
                    runs: 1,
                    skipped: 0,
                    reported: 0,
                    changed: 0
                },
                Counter {
                    name: "counted",
                    runs: 1,
                    skipped: 0,
                    reported: 1,
                    changed: 0
                },
            ]
        );
    }

    #[test]
    fn bisect_runs_only_the_first_passes() {
        let instrument = Instrument {
            bisect: Some(2),
            ..counted()
        };
        let (mut m, _) = adder();
        let mut p = Pipeline::start(&instrument, &m);
        let mut ran = Vec::new();
        for name in ["a", "b", "c", "d"] {
            let reported = p.run(&mut m, name, |_| {
                ran.push(name);
                true
            });
            assert_eq!(reported, ran.last() == Some(&name));
        }
        assert_eq!(ran, ["a", "b"]);
        assert_eq!(
            p.counters
                .iter()
                .map(|c| (c.runs, c.skipped))
                .collect::<Vec<_>>(),
            [(1, 0), (1, 0), (0, 1), (0, 1)]
        );
    }

    #[test]
    #[should_panic(expected = "after breaks (pass 1)")]
    fn verification_names_the_pass_that_broke_the_module() {
        let instrument = Instrument {
            verify: true,
            ..Instrument::default()
        };
        let (mut m, _) = adder();
        let mut p = Pipeline::start(&instrument, &m);
        p.run(&mut m, "breaks", |m| m.blocks[0].term = None);
    }

    #[test]
    fn a_malformed_input_is_not_blamed_on_the_passes() {
        let instrument = Instrument {
            verify: true,
            ..Instrument::default()
        };
        let (mut m, _) = adder();
        m.blocks[0].term = None;
        let mut p = Pipeline::start(&instrument, &m);
        assert!(!p.checking);
        assert!(p.run(&mut m, "after", |_| true));
    }

    #[test]
    fn a_well_formed_input_is_checked() {
        let instrument = Instrument {
            verify: true,
            ..Instrument::default()
        };
        let (m, _) = adder();
        assert!(Pipeline::start(&instrument, &m).checking);
        let off = Instrument::default();
        assert!(!Pipeline::start(&off, &m).checking);
    }

    #[test]
    fn stats_are_one_json_line() {
        let line = stats_line(
            0xab,
            &[Counter {
                name: "licm",
                runs: 3,
                skipped: 1,
                reported: 2,
                changed: 1,
            }],
        );
        assert_eq!(
            line,
            "{\"shader\":\"00000000000000ab\",\"passes\":[{\"name\":\"licm\",\"runs\":3,\"skipped\":1,\"reported\":2,\"changed\":1}]}\n"
        );
    }

    #[test]
    fn prints_every_placed_instruction() {
        let (m, sum) = adder();
        let V::Inst(i) = sum else { unreachable!() };
        let text = m.print_ir();
        assert!(text.contains(&format!("  %{i} = t")), "{text}");
        assert!(text.contains("b0:\n"), "{text}");
        assert!(text.contains("Some(Ret)"), "{text}");
    }
}
