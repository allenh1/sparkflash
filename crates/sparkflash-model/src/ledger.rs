// Copyright (c) 2026 Hunter L. Allen
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! What each release's serve states of the runtime's strategies: the gap table.
//!
//! The runtime prints a ledger when an engine starts ([sparkflash_runtime::Ledger]) and refuses
//! a serve that leaves a strategy unstated. The declarations are files, `models/ledgers/*.toml`,
//! compiled in; a layout names its file (`ledger = "<stem>"`, doc 11 S2b) and a layout that names
//! none (a derived one) serves under [DEFAULT]. The boot path and `sparkflash arms --ledger` read
//! the same declaration, and a missing row is refused where the file is read rather than logged.
//!
//! Every ledger states every [Strategy]. A row says whether the serve runs the strategy natively,
//! has the runtime loop it, or has it off with the reason. The detail is the fixed statement; a
//! boot may refine a row with what it actually opened (lane counts, a drafter's depth), but it
//! cannot add or remove one.

use std::fmt;

/// One strategy the runtime offers an arm, in the order the ledger prints it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Strategy {
    /// Several requests' rows in one walk ([sparkflash_runtime::TickEngine]).
    Lanes,
    /// A long prompt a chunk at a time between the decoders' steps.
    PromptParts,
    /// Every GEMM-class prompt part on the tensor-core tile.
    TensorCorePrompt,
    /// The one-to-eight row step on the tensor-core tile.
    TensorCoreDecode,
    /// Speculative drafting and a verify walk.
    Drafting,
    /// Every drafting lane's round verified in one walk.
    JointRounds,
    /// A verify's accepted run handed to the request in one reply.
    Runs,
    /// A later prompt continuing what a slot holds.
    PrefixReuse,
    /// A changed turn going back to the last prompt's end.
    Rewind,
    /// Every stored format kept in its own arithmetic: nothing widens unseen.
    StoredArithmetic,
    /// Rank 0 decides and broadcasts, every other rank replays.
    Group,
}

impl Strategy {
    /// Every strategy, in the order the ledger prints them.
    pub const ALL: [Self; 11] = [
        Self::Lanes,
        Self::PromptParts,
        Self::TensorCorePrompt,
        Self::TensorCoreDecode,
        Self::Drafting,
        Self::JointRounds,
        Self::Runs,
        Self::PrefixReuse,
        Self::Rewind,
        Self::StoredArithmetic,
        Self::Group,
    ];

    /// The key a ledger file states the strategy under (`models/ledgers/*.toml`).
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Lanes => "lanes",
            Self::PromptParts => "prompt_parts",
            Self::TensorCorePrompt => "tensor_core_prompt",
            Self::TensorCoreDecode => "tensor_core_decode",
            Self::Drafting => "drafting",
            Self::JointRounds => "joint_rounds",
            Self::Runs => "runs",
            Self::PrefixReuse => "prefix_reuse",
            Self::Rewind => "rewind",
            Self::StoredArithmetic => "stored_arithmetic",
            Self::Group => "group",
        }
    }

    /// The name the ledger prints.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lanes => "lanes",
            Self::PromptParts => "chunked prefill",
            Self::TensorCorePrompt => "tensor-core prompt",
            Self::TensorCoreDecode => "tensor-core decode",
            Self::Drafting => "drafting",
            Self::JointRounds => "joint rounds",
            Self::Runs => "multi-token runs",
            Self::PrefixReuse => "prefix reuse",
            Self::Rewind => "rewind",
            Self::StoredArithmetic => "stored-format arithmetic",
            Self::Group => "group",
        }
    }
}

/// How an arm runs one strategy, as the fixed declaration states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    /// The arm's walk takes the strategy's shape; the detail says how.
    Native(&'static str),
    /// The runtime runs it as a loop over a shape the walk does take; the detail says which.
    Looped(&'static str),
    /// Not run; the detail says why.
    Off(&'static str),
}

impl State {
    /// Whether the strategy runs at all.
    #[must_use]
    pub const fn runs(self) -> bool {
        !matches!(self, Self::Off(_))
    }
}

impl fmt::Display for State {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (word, detail) = match self {
            Self::Native(detail) => ("native", detail),
            Self::Looped(detail) => ("looped", detail),
            Self::Off(detail) => ("off", detail),
        };
        if detail.is_empty() {
            f.write_str(word)
        } else {
            write!(f, "{word} ({detail})")
        }
    }
}

/// One ledger's complete statement, one row per [Strategy].
#[derive(Debug)]
pub struct ArmLedger {
    /// The name the ledger prints.
    pub arm: &'static str,
    /// Every strategy's mode. A [Strategy] missing here is refused where the file is read.
    pub rows: &'static [(Strategy, State)],
}

/// The ledger a layout names when it names none: a checkpoint no shipped layout describes.
pub const DEFAULT: &str = "dense";

/// The ledger files this build carries, by file stem.
const SOURCES: &[(&str, &str)] = &[
    (
        "deepseek",
        include_str!("../../../models/ledgers/deepseek.toml"),
    ),
    ("dense", include_str!("../../../models/ledgers/dense.toml")),
    ("dory", include_str!("../../../models/ledgers/dory.toml")),
    ("glm", include_str!("../../../models/ledgers/glm.toml")),
    (
        "inkling",
        include_str!("../../../models/ledgers/inkling.toml"),
    ),
    ("qwen", include_str!("../../../models/ledgers/qwen.toml")),
];

/// Every carried ledger file's stem.
pub fn stems() -> impl Iterator<Item = &'static str> {
    SOURCES.iter().map(|(stem, _)| *stem)
}

/// Whether this build carries the ledger file `stem`.
#[must_use]
pub fn carries(stem: &str) -> bool {
    SOURCES.iter().any(|(name, _)| *name == stem)
}

/// The carried ledgers, read once. A file that does not read is a build defect every reader
/// reports, by name.
fn carried() -> Result<&'static [(&'static str, &'static ArmLedger)], String> {
    static LEDGERS: std::sync::OnceLock<Result<Vec<(&'static str, &'static ArmLedger)>, String>> =
        std::sync::OnceLock::new();
    LEDGERS
        .get_or_init(|| {
            SOURCES
                .iter()
                .map(|(stem, text)| {
                    let ledger: &'static ArmLedger = Box::leak(Box::new(parse(stem, text)?));
                    Ok((*stem, ledger))
                })
                .collect()
        })
        .as_deref()
        .map_err(Clone::clone)
}

/// The ledger file `stem` (`models/ledgers/<stem>.toml`).
///
/// # Errors
/// No carried file has that stem, or a carried file does not read.
pub fn named(stem: &str) -> Result<&'static ArmLedger, String> {
    carried()?
        .iter()
        .find(|(name, _)| *name == stem)
        .map(|(_, ledger)| *ledger)
        .ok_or_else(|| {
            format!(
                "ledger {stem:?} names no carried ledger (models/ledgers/*.toml: {})",
                stems().collect::<Vec<_>>().join(", ")
            )
        })
}

/// The ledger `layout` names, or [DEFAULT] for none (no layout, or a derived one).
///
/// # Errors
/// As [named].
pub fn of_layout(layout: Option<&crate::Layout>) -> Result<&'static ArmLedger, String> {
    named(
        layout
            .and_then(|layout| layout.ledger.as_deref())
            .unwrap_or(DEFAULT),
    )
}

/// The ledger the shipped layouts describing the `model_type` `family` name, when they name one
/// (a family with two releases, Qwen3.8's, names the same file from both). None when no shipped
/// layout describes it, or its layouts name different ledgers or none.
#[must_use]
pub fn for_family(family: &str) -> Option<&'static ArmLedger> {
    let set = crate::layout::LayoutSet::shipped().ok()?;
    let mut stems = set
        .layouts()
        .iter()
        .filter(|layout| layout.model_types.iter().any(|name| name == family))
        .map(|layout| layout.ledger.as_deref());
    let first = stems.next()??;
    if stems.any(|stem| stem != Some(first)) {
        return None;
    }
    named(first).ok()
}

/// A ledger file as it is spelled: the name it prints and one row a strategy.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLedger {
    arm: String,
    rows: std::collections::BTreeMap<String, RawState>,
}

/// One row: exactly one of `native`, `looped` and `off`, with its detail.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RawState {
    native: Option<String>,
    looped: Option<String>,
    off: Option<String>,
}

/// Reads the ledger file `stem`: every [Strategy] stated once, under its [Strategy::key], each
/// row one mode; the strings are kept for the process's life, as the carried tables were.
fn parse(stem: &str, text: &str) -> Result<ArmLedger, String> {
    fn keep(text: String) -> &'static str {
        Box::leak(text.into_boxed_str())
    }
    let origin = format!("models/ledgers/{stem}.toml");
    let raw: RawLedger = toml::from_str(text).map_err(|error| format!("{origin}: {error}"))?;
    if let Some(key) = raw.rows.keys().find(|key| {
        !Strategy::ALL
            .iter()
            .any(|strategy| strategy.key() == key.as_str())
    }) {
        return Err(format!(
            "{origin}: {key:?} is no strategy ({})",
            Strategy::ALL.map(Strategy::key).join(", ")
        ));
    }
    let mut rows = Vec::with_capacity(Strategy::ALL.len());
    let mut raw_rows = raw.rows;
    for strategy in Strategy::ALL {
        let Some(row) = raw_rows.remove(strategy.key()) else {
            return Err(format!("{origin} leaves {} unstated", strategy.key()));
        };
        let state = match (row.native, row.looped, row.off) {
            (Some(detail), None, None) => State::Native(keep(detail)),
            (None, Some(detail), None) => State::Looped(keep(detail)),
            (None, None, Some(detail)) => State::Off(keep(detail)),
            _ => {
                return Err(format!(
                    "{origin}: {} states one of native, looped and off",
                    strategy.key()
                ));
            }
        };
        rows.push((strategy, state));
    }
    Ok(ArmLedger {
        arm: keep(raw.arm),
        rows: Box::leak(rows.into_boxed_slice()),
    })
}

impl ArmLedger {
    /// The state this arm declares for `strategy`, if it declares one.
    #[must_use]
    pub fn state(&self, strategy: Strategy) -> Option<State> {
        self.rows
            .iter()
            .find(|(stated, _)| *stated == strategy)
            .map(|(_, state)| *state)
    }

    /// Refuses a profile asking for what this ledger states off: `decode.tensor_cores = true`
    /// where the tensor-core decode row is off, in one message naming the row (doc 11 S2b). A
    /// ledger states what the serve does, so a switch it holds off is refused, never accepted and
    /// ignored.
    ///
    /// # Errors
    /// The profile turns on a strategy this ledger states off.
    pub fn refuse_profile(&self, profile: &crate::ModelProfile) -> Result<(), String> {
        match self.state(Strategy::TensorCoreDecode) {
            Some(State::Off(detail)) if profile.decode.tensor_cores == Some(true) => Err(format!(
                "the {} ledger states tensor-core decode off ({detail}): the tensor-core decode \
                 route is held back. Unset SPARKFLASH_DECODE_MMA, or set it to off, to run the \
                 arithmetic the reference describes",
                self.arm
            )),
            _ => Ok(()),
        }
    }

    /// Every strategy this arm leaves out, in ledger order.
    #[must_use]
    pub fn unstated(&self) -> Vec<Strategy> {
        Strategy::ALL
            .iter()
            .copied()
            .filter(|strategy| self.state(*strategy).is_none())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_carried_ledger_states_every_strategy_once() {
        for stem in stems() {
            let ledger = named(stem).unwrap_or_else(|error| panic!("{error}"));
            assert!(ledger.unstated().is_empty(), "{stem}");
            assert_eq!(ledger.rows.len(), Strategy::ALL.len(), "{stem}");
        }
    }

    /// Every shipped layout names a carried ledger, and the names each prints are the ones the
    /// arms table printed before the files (doc 11 S2b).
    #[test]
    fn every_shipped_layout_names_its_ledger() {
        let set = crate::layout::LayoutSet::shipped().expect("the shipped layouts");
        let named_by: Vec<(String, &str)> = set
            .layouts()
            .iter()
            .map(|layout| {
                (
                    layout.id.clone(),
                    of_layout(Some(layout)).expect("a carried ledger").arm,
                )
            })
            .collect();
        for (id, arm) in [
            ("deepseek-v41-flash", "DeepSeek"),
            ("glm5-next-fp8", "GLM"),
            ("inkling2-small", "Inkling"),
            ("dory1-4b-bf16", "Dory"),
        ] {
            assert!(
                named_by
                    .iter()
                    .any(|(layout, name)| layout == id && *name == arm),
                "{id} should print {arm}: {named_by:?}"
            );
        }
        for (layout, name) in &named_by {
            if layout.starts_with("qwen") {
                assert_eq!(*name, "Qwen", "{layout}");
            }
        }
        assert_eq!(of_layout(None).expect("the default").arm, "dense");
        assert_eq!(
            for_family("glm5_next").map(|ledger| ledger.arm),
            Some("GLM")
        );
        assert_eq!(
            for_family("deepseek_v41").map(|ledger| ledger.arm),
            Some("DeepSeek")
        );
        assert!(for_family("no_such_family").is_none());
    }

    #[test]
    fn a_dense_ledger_states_what_it_lacks() {
        let dense = named("dense").expect("the dense ledger");
        assert_eq!(
            dense.state(Strategy::TensorCoreDecode),
            Some(State::Off("row GEMV; decode.tensor_cores=true is refused"))
        );
        assert_eq!(
            dense.state(Strategy::Drafting),
            Some(State::Off("no drafter"))
        );
    }

    /// A ledger that states tensor-core decode off refuses the switch that turns it on, naming
    /// the row; one that states it native, or a profile that leaves it unset, serves.
    #[test]
    fn a_switch_the_ledger_holds_off_is_refused_by_name() {
        let mut on = crate::ModelProfile::default();
        on.decode.tensor_cores = Some(true);
        let refused = named("glm")
            .expect("the GLM ledger")
            .refuse_profile(&on)
            .expect_err("GLM's decode is the row GEMV");
        assert!(
            refused.contains("the GLM ledger states tensor-core decode off"),
            "{refused}"
        );
        assert!(refused.contains("SPARKFLASH_DECODE_MMA"), "{refused}");
        named("deepseek")
            .expect("the DeepSeek ledger")
            .refuse_profile(&on)
            .expect("DeepSeek decodes on the tensor cores");
        named("glm")
            .expect("the GLM ledger")
            .refuse_profile(&crate::ModelProfile::default())
            .expect("an unset switch serves");
    }

    #[test]
    fn a_ledger_file_that_misstates_a_row_is_refused_by_name() {
        let text = SOURCES[0].1;
        let missing = text.replace("\ngroup = ", "\n# group = ");
        assert!(
            parse("x", &missing)
                .expect_err("missing")
                .contains("leaves group unstated")
        );
        let unknown = format!("{text}speed = {{ native = \"fast\" }}\n");
        assert!(
            parse("x", &unknown)
                .expect_err("unknown")
                .contains("\"speed\" is no strategy")
        );
        let both = text.replace(
            "\ngroup = { native = ",
            "\ngroup = { off = \"no\", native = ",
        );
        assert!(
            parse("x", &both)
                .expect_err("both")
                .contains("group states one of")
        );
        assert!(
            named("nope")
                .expect_err("unknown stem")
                .contains("names no carried ledger")
        );
    }
}
