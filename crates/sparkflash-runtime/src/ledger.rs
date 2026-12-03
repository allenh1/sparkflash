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

//! Which of the runtime's strategies an arm runs, and how: the ledger printed when a fused engine
//! starts.
//!
//! Every strategy in this crate is a shape of walk ([docs/engine/03-runtime.md]'s segments). An
//! arm whose walk takes the shape runs the strategy natively; one that takes only a smaller shape
//! has the runtime loop it; one that cannot, or was told not to, has it off, with the reason. The
//! ledger says which for every strategy, so a deployment's log answers "is this arm drafting in
//! lanes?" without reading its code, and a strategy that silently fell back would show as one.
//!
//! The engine fills what it decides itself (how many lanes, whether prompts run in parts at all);
//! the runtime fills what it decides ([crate::Runtime::ledger]): whether it splits its prompts,
//! drafts, verifies its lanes' rounds in one walk, hands back multi-token runs or keeps prefixes.
//!
//! [docs/engine/03-runtime.md]: ../../../docs/engine/03-runtime.md

use std::fmt;

pub use sparkflash_model::ledger::Strategy;
use sparkflash_model::ledger::{ArmLedger, State};

/// How an arm runs one strategy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mode {
    /// The arm's walk takes the strategy's shape; the detail says how (`4 slots`, `DSpark, depth 7`).
    Native(String),
    /// The runtime runs it as a loop over a shape the walk does take; the detail says which.
    Looped(String),
    /// Not run; the detail says why (an opt-out, or what the arm lacks).
    Off(String),
}

impl From<State> for Mode {
    fn from(state: State) -> Self {
        match state {
            State::Native(detail) => Self::Native(detail.to_owned()),
            State::Looped(detail) => Self::Looped(detail.to_owned()),
            State::Off(detail) => Self::Off(detail.to_owned()),
        }
    }
}

impl Mode {
    /// Natively, with `detail` (which may be empty).
    #[must_use]
    pub fn native(detail: impl Into<String>) -> Self {
        Self::Native(detail.into())
    }

    /// Looped, as `detail` says.
    #[must_use]
    pub fn looped(detail: impl Into<String>) -> Self {
        Self::Looped(detail.into())
    }

    /// Off, because of `why`.
    #[must_use]
    pub fn off(why: impl Into<String>) -> Self {
        Self::Off(why.into())
    }

    /// Whether the strategy runs at all.
    #[must_use]
    pub const fn runs(&self) -> bool {
        !matches!(self, Self::Off(_))
    }
}

impl fmt::Display for Mode {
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

/// Every strategy's mode for one arm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ledger {
    arm: String,
    modes: Vec<(Strategy, Mode)>,
}

/// What an arm says of a strategy it never mentions.
const UNSTATED: &str = "the arm does not state it";

impl Ledger {
    /// A ledger for `arm` with nothing stated yet.
    #[must_use]
    pub fn new(arm: impl Into<String>) -> Self {
        Self {
            arm: arm.into(),
            modes: Vec::new(),
        }
    }

    /// The ledger an arm declares, as the model registry holds it.
    ///
    /// The declaration is the same fact `sparkflash arms --ledger` prints without a device, so a
    /// boot and the preview cannot disagree about what an arm states.
    #[must_use]
    pub fn from_declaration(declaration: &ArmLedger) -> Self {
        let mut ledger = Self::new(declaration.arm);
        for (strategy, state) in declaration.rows {
            ledger.set(*strategy, (*state).into());
        }
        ledger
    }

    /// The arm's name.
    #[must_use]
    pub fn arm(&self) -> &str {
        &self.arm
    }

    /// Every strategy this ledger leaves out, in ledger order.
    #[must_use]
    pub fn unstated(&self) -> Vec<Strategy> {
        Strategy::ALL
            .iter()
            .copied()
            .filter(|strategy| !self.states(*strategy))
            .collect()
    }

    /// Refuses a ledger with a strategy left out, naming every one.
    ///
    /// # Errors
    /// One or more [Strategy]s the arm never stated.
    pub fn require_complete(&self) -> Result<(), String> {
        let missing = self.unstated();
        if missing.is_empty() {
            return Ok(());
        }
        let names: Vec<&str> = missing.iter().map(|strategy| strategy.name()).collect();
        Err(format!(
            "ledger {}: the arm states no {}; every arm must state every strategy, and the \
             declaration is sparkflash-model's ARM_LEDGERS",
            self.arm,
            names.join(", ")
        ))
    }

    /// States `strategy`'s mode, replacing what was stated before.
    pub fn set(&mut self, strategy: Strategy, mode: Mode) -> &mut Self {
        match self
            .modes
            .iter_mut()
            .find(|(stated, _)| *stated == strategy)
        {
            Some((_, stated)) => *stated = mode,
            None => self.modes.push((strategy, mode)),
        }
        self
    }

    /// [Self::set], by value.
    #[must_use]
    pub fn with(mut self, strategy: Strategy, mode: Mode) -> Self {
        self.set(strategy, mode);
        self
    }

    /// `strategy`'s mode; a strategy nobody stated is off, and says so.
    #[must_use]
    pub fn mode(&self, strategy: Strategy) -> Mode {
        self.modes
            .iter()
            .find(|(stated, _)| *stated == strategy)
            .map_or_else(|| Mode::off(UNSTATED), |(_, mode)| mode.clone())
    }

    /// Whether `strategy` was stated.
    #[must_use]
    pub fn states(&self, strategy: Strategy) -> bool {
        self.modes.iter().any(|(stated, _)| *stated == strategy)
    }

    /// The drafting strategies a drafting arm states together: drafting itself, whether its
    /// lanes' rounds share one walk (`joint`, as [crate::joint_rounds] and the arm decided) and
    /// whether a round's run reaches the request in one reply (`runs`). `drafter` is `None` for
    /// an arm with no drafter configured, and some for one the arm compiled in, whose text is its
    /// own description. `drafts` is the arm's own answer (the runtime passes
    /// [`crate::Drafter::drafts`], Dory its `draft_lanes > 0`): when it is false the arm's draft
    /// switch is off and the three rows state that reason. `runs` is
    /// a separate question - a ring arm drafts while it hands back one token a lane - and is read
    /// only while `drafts` is true.
    pub fn drafting(
        &mut self,
        drafter: Option<String>,
        joint: bool,
        runs: bool,
        drafts: bool,
    ) -> &mut Self {
        let Some(drafter) = drafter else {
            let none = "no drafter configured";
            self.set(Strategy::Drafting, Mode::off(none));
            self.set(Strategy::JointRounds, Mode::off(none));
            return self.set(Strategy::Runs, Mode::off(none));
        };
        if !drafts {
            self.set(Strategy::Drafting, Mode::off(drafter.clone()));
            self.set(Strategy::JointRounds, Mode::off(drafter));
            return self.set(
                Strategy::Runs,
                Mode::off("the arm holds no answers past a step"),
            );
        }
        self.set(Strategy::Drafting, Mode::Native(drafter));
        self.set(
            Strategy::JointRounds,
            if joint {
                Mode::native("")
            } else {
                Mode::looped(format!(
                    "{}=off: each lane's round walks alone",
                    crate::JOINT_ROUNDS_ENV
                ))
            },
        );
        self.set(
            Strategy::Runs,
            if runs {
                Mode::native("")
            } else {
                Mode::off("the arm holds no answers past a step")
            },
        )
    }

    /// The ledger as one boot line: `ledger <arm>: lanes native (4 slots); prompt parts ...`.
    #[must_use]
    pub fn line(&self) -> String {
        let modes: Vec<String> = Strategy::ALL
            .iter()
            .map(|&strategy| format!("{} {}", strategy.name(), self.mode(strategy)))
            .collect();
        format!("ledger {}: {}", self.arm, modes.join("; "))
    }
}

impl fmt::Display for Ledger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.line())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_names_every_strategy_in_order_and_an_unstated_one_is_off() {
        let ledger = Ledger::new("toy")
            .with(Strategy::Lanes, Mode::native("4 slots"))
            .with(
                Strategy::PromptParts,
                Mode::off("the arm runs its prompts whole"),
            );
        assert_eq!(
            ledger.line(),
            "ledger toy: lanes native (4 slots); chunked prefill off (the arm runs its prompts \
             whole); tensor-core prompt off (the arm does not state it); tensor-core decode off \
             (the arm does not state it); drafting off (the arm does not state it); joint rounds \
             off (the arm does not state it); multi-token runs off (the arm does not state it); \
             prefix reuse off (the arm does not state it); rewind off (the arm does not state \
             it); stored-format arithmetic off (the arm does not state it); group off (the arm \
             does not state it)"
        );
    }

    #[test]
    fn a_later_statement_replaces_an_earlier_one() {
        let mut ledger = Ledger::new("toy");
        ledger.set(Strategy::PromptParts, Mode::native("4096-token chunks"));
        ledger.set(
            Strategy::PromptParts,
            Mode::off("SPARKFLASH_PROMPT_PARTS=off"),
        );
        assert_eq!(
            ledger.mode(Strategy::PromptParts),
            Mode::off("SPARKFLASH_PROMPT_PARTS=off")
        );
        assert!(!ledger.mode(Strategy::PromptParts).runs());
    }

    #[test]
    fn drafting_states_its_three_strategies_together() {
        let mut ledger = Ledger::new("toy");
        ledger.drafting(Some("MTP, depth 3".into()), false, true, true);
        assert_eq!(
            ledger.mode(Strategy::Drafting),
            Mode::native("MTP, depth 3")
        );
        assert!(matches!(
            ledger.mode(Strategy::JointRounds),
            Mode::Looped(_)
        ));
        assert_eq!(ledger.mode(Strategy::Runs), Mode::native(""));
        ledger.drafting(None, true, true, false);
        for strategy in [Strategy::Drafting, Strategy::JointRounds, Strategy::Runs] {
            assert_eq!(ledger.mode(strategy), Mode::off("no drafter configured"));
        }
        // A drafter compiled in but configured off: the type is present, the instance is not.
        ledger.drafting(
            Some("SPARKFLASH_INKLING_DRAFT is off".into()),
            true,
            false,
            false,
        );
        assert_eq!(
            ledger.mode(Strategy::Drafting),
            Mode::off("SPARKFLASH_INKLING_DRAFT is off")
        );
        assert_eq!(
            ledger.mode(Strategy::JointRounds),
            Mode::off("SPARKFLASH_INKLING_DRAFT is off")
        );
        assert_eq!(
            ledger.mode(Strategy::Runs),
            Mode::off("the arm holds no answers past a step")
        );
        // A ring arm drafts while it hands back one token a lane: `runs` false, `drafts` true.
        ledger.drafting(
            Some("loop-1 exit on the drafter rank".into()),
            true,
            false,
            true,
        );
        assert!(matches!(ledger.mode(Strategy::Drafting), Mode::Native(_)));
        assert!(matches!(
            ledger.mode(Strategy::JointRounds),
            Mode::Native(_)
        ));
        assert_eq!(
            ledger.mode(Strategy::Runs),
            Mode::off("the arm holds no answers past a step")
        );
    }

    #[test]
    fn a_declaration_states_every_strategy_and_a_new_ledger_states_none() {
        let declaration = sparkflash_model::ledger_for_arm("dense").expect("the dense declaration");
        let ledger = Ledger::from_declaration(declaration);
        assert_eq!(ledger.arm(), "dense");
        assert!(ledger.unstated().is_empty());
        assert!(ledger.require_complete().is_ok());
        assert_eq!(
            ledger.mode(Strategy::TensorCoreDecode),
            Mode::off("row GEMV; decode.tensor_cores=true is refused")
        );

        let toy = Ledger::new("toy");
        let missing = toy.unstated();
        assert_eq!(missing, Strategy::ALL);
        let error = toy.require_complete().unwrap_err();
        assert!(error.contains("chunked prefill"), "{error}");
        assert!(error.contains("tensor-core decode"), "{error}");
    }
}
