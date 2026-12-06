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

//! `sparkflash arms --list|--ledger|--crate ARM`: the serving arms, the strategies each states,
//! and the crate an arm's code lives in.
//!
//! `--list` reads `sparkflash_model::ARMS`, the one model table: the console id, the registry
//! weight selectors, the default context, the prompt and the conversion its layout states, and
//! the ledger pointer. `--ledger` reads the ledger files the binary carries
//! (`models/ledgers/*.toml`, `sparkflash_model::ledger`), the same declaration a serve prints and
//! holds itself to at boot, so the gap table is a preview of the boot line and not a second
//! hand-kept list. No device is opened: an arm with no checkpoint and
//! no cubin still prints.

use std::process::ExitCode;

use sparkflash_model::{ARMS, Arm, Strategy, ledger};

/// The prompt an arm's checkpoints read, as its layout states it (D173, doc 11 P6): the
/// checkpoint's own chat template, or the built-in format the layout names (in place of the
/// template, or when the checkpoint ships none). Dory renders its released template itself
/// (D172).
#[must_use]
pub fn prompt_of(arm: &dyn Arm) -> String {
    if arm.families().contains(&"dory") {
        return "Dory's own (D172)".to_owned();
    }
    let layouts = match sparkflash_model::layout::LayoutSet::load() {
        Ok(layouts) => layouts,
        Err(error) => return format!("layouts do not load: {error}"),
    };
    let prompt = layouts
        .layouts()
        .iter()
        .find(|layout| {
            layout
                .model_types
                .iter()
                .any(|family| arm.families().contains(&family.as_str()))
        })
        .and_then(|layout| layout.prompt.as_ref());
    match prompt.and_then(|prompt| prompt.dialect.as_deref().map(|name| (prompt, name))) {
        Some((prompt, name)) if prompt.ignore_template.is_some() => format!("the {name} format"),
        Some((_, name)) => format!("the checkpoint's template, else the {name} format"),
        None => "the checkpoint's template".to_owned(),
    }
}

/// How `sparkflash convert` takes the release `model_id`, from its layout: the release's world and
/// whether its weights are converted (every schedule but the recurrence, which reads its
/// safetensors directly). A model no layout releases converts as a derived registration at TP4.
#[must_use]
pub fn conversion_of(model_id: &str) -> String {
    match sparkflash_model::layout::of_release(model_id) {
        Some(layout) => format!(
            "TP{} {}",
            layout.release.as_ref().map_or(4, |release| release.world),
            if layout.schedule == sparkflash_model::Schedule::Recurrence {
                "direct"
            } else {
                "converted"
            }
        ),
        None => "TP4 converted".to_owned(),
    }
}

/// Render the arm table as Markdown: one row an entry in `sparkflash_model::ARMS`. A release's
/// tokenizer is its checkpoint's own `tokenizer.json`.
#[must_use]
pub fn render_arms() -> String {
    let mut out =
        String::from("| arm | model id | weights | context | prompt | conversion | ledger |\n");
    out.push_str("| :-- | :-- | :-- | :-- | :-- | :-- | :-- |\n");
    for arm in ARMS {
        let weights = if arm.weights().is_empty() {
            "the checkpoint".to_owned()
        } else {
            arm.weights().join(", ")
        };
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} |\n",
            arm.id(),
            arm.model_id(),
            weights.replace('|', "\\|"),
            if arm.default_context() == 0 {
                "the checkpoint's".to_owned()
            } else {
                arm.default_context().to_string()
            },
            prompt_of(*arm),
            conversion_of(arm.model_id()),
            arm.ledger().arm,
        ));
    }
    out
}

/// Render the gap table as Markdown: one row an arm, one column a strategy.
#[must_use]
pub fn render() -> String {
    let mut out = String::new();
    out.push_str("| arm | numerics |");
    for strategy in Strategy::ALL {
        out.push_str(&format!(" {} |", strategy.name()));
    }
    out.push('\n');
    out.push_str("| :-- | :-- |");
    for _ in Strategy::ALL {
        out.push_str(" :-- |");
    }
    out.push('\n');
    for stem in ledger::stems() {
        let declaration = match ledger::named(stem) {
            Ok(declaration) => declaration,
            Err(error) => {
                out.push_str(&format!("| {stem} | {} |\n", error.replace('|', "\\|")));
                continue;
            }
        };
        out.push_str(&format!("| {} | {} |", declaration.arm, numerics(stem)));
        for strategy in Strategy::ALL {
            let state = declaration
                .state(strategy)
                .map_or_else(|| "unstated".to_owned(), |state| state.to_string());
            out.push_str(&format!(" {} |", state.replace('|', "\\|")));
        }
        out.push('\n');
    }
    out
}

/// The weight selectors of the shipped layouts that name the ledger `stem` (a layout that names
/// none holds to [`ledger::DEFAULT`]); a ledger only derived layouts hold to has none.
fn weights_of(stem: &str) -> Vec<String> {
    let Ok(layouts) = sparkflash_model::layout::LayoutSet::load() else {
        return Vec::new();
    };
    layouts
        .layouts()
        .iter()
        .filter(|layout| layout.ledger.as_deref().unwrap_or(ledger::DEFAULT) == stem)
        .filter_map(|layout| {
            layout
                .release
                .as_ref()
                .map(|release| release.weights.clone())
        })
        .collect()
}

/// What the numerics registry holds for the releases that hold to the ledger `stem`
/// ([sparkflash_model::weights_numerics_status]).
fn numerics(stem: &str) -> &'static str {
    let weights = weights_of(stem);
    let weights: Vec<&str> = weights.iter().map(String::as_str).collect();
    sparkflash_model::weights_numerics_status(&weights)
}

/// Entry point called by `main.rs` with the arguments after `arms`.
pub fn run(mut args: impl Iterator<Item = String>) -> ExitCode {
    const USAGE: &str = "usage: sparkflash arms [--list] [--ledger] | --crate ARM";
    let mut list = false;
    let mut ledger = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--list" => list = true,
            "--ledger" => ledger = true,
            "--crate" => {
                let Some(name) = args.next() else {
                    eprintln!("sparkflash arms: --crate needs an arm; {USAGE}");
                    return ExitCode::FAILURE;
                };
                if list || ledger || args.next().is_some() {
                    eprintln!("sparkflash arms: --crate takes one arm and nothing else; {USAGE}");
                    return ExitCode::FAILURE;
                }
                let Some(krate) = sparkflash_model::crate_for(&name) else {
                    let known: Vec<&str> = ARMS.iter().map(|arm| arm.id()).collect();
                    eprintln!("sparkflash arms: no arm {name:?}; the arms are {known:?}");
                    return ExitCode::FAILURE;
                };
                println!("{krate}");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("sparkflash arms: unknown argument {other:?}; {USAGE}");
                return ExitCode::FAILURE;
            }
        }
    }
    if !list && !ledger {
        eprintln!("sparkflash arms: {USAGE}");
        return ExitCode::FAILURE;
    }
    if list {
        print!("{}", render_arms());
    }
    if ledger {
        print!("{}", render());
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_arm_table_names_every_entry_and_its_items() {
        let text = render_arms();
        for arm in ARMS {
            assert!(text.contains(arm.id()), "missing {}", arm.id());
            assert!(text.contains(arm.model_id()), "missing {}", arm.model_id());
            assert!(
                text.contains(&prompt_of(*arm)),
                "missing {}'s prompt",
                arm.id()
            );
            for weights in arm.weights() {
                assert!(text.contains(weights), "missing {weights}");
            }
            assert!(
                text.contains(arm.ledger().arm),
                "missing {}'s ledger",
                arm.id()
            );
        }
        assert!(text.starts_with("| arm | model id | weights |"));
    }

    #[test]
    fn the_table_names_every_arm_and_every_strategy() {
        let text = render();
        for stem in ledger::stems() {
            let declaration = ledger::named(stem).expect("every carried ledger parses");
            assert!(
                text.contains(declaration.arm),
                "missing {}",
                declaration.arm
            );
        }
        for strategy in Strategy::ALL {
            assert!(
                text.contains(strategy.name()),
                "missing {}",
                strategy.name()
            );
        }
        assert!(!text.contains("unstated"), "a declared arm left a row out");
    }

    #[test]
    fn an_arm_with_no_capture_has_a_registered_uncaptured_entry() {
        let registry = sparkflash_model::numerics::Registry::embedded()
            .expect("the embedded numerics registry parses");
        for stem in ledger::stems() {
            let weights = weights_of(stem);
            if weights.is_empty() {
                // A ledger only derived layouts hold to serves no registry model.
                continue;
            }
            if !numerics(stem).starts_with("none") {
                continue;
            }
            let uncaptured = registry.config.iter().any(|entry| {
                !entry.is_captured()
                    && sparkflash_model::find_model(&entry.model)
                        .is_some_and(|model| weights.contains(&model.weights_id))
            });
            assert!(
                uncaptured,
                "{stem} shows numerics: none but has no uncaptured entry"
            );
        }
    }
}
