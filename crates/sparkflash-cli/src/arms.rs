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

//! `sparkflash arms --list|--ledger|--crate RELEASE`: the releases the shipped layouts state, the
//! strategies each holds itself to, and the crate its code lives in.
//!
//! `--list` reads the releases (`sparkflash_model::layout::Serving`): the layout id, the served
//! id, the registry weight selector, the window, the prompt and the conversion its layout states,
//! and the ledger it names; a last row is a checkpoint no layout releases, whose layout the base
//! derives. `--ledger` reads the ledger files the binary carries (`models/ledgers/*.toml`,
//! `sparkflash_model::ledger`), the same declaration a serve prints and holds itself to at boot,
//! so the gap table is a preview of the boot line and not a second hand-kept list. No device is
//! opened: a release with no checkpoint and no cubin still prints.

use std::process::ExitCode;

use sparkflash_model::layout::{LayoutSet, Serving};
use sparkflash_model::{Schedule, Strategy, ledger};

/// The prompt a release's checkpoints read, as its layout states it (D173, doc 11 P6): the
/// checkpoint's own chat template, or the built-in format the layout names (in place of the
/// template, or when the checkpoint ships none). The recurrence renders its released template
/// itself (D172: Dory stays as it is).
#[must_use]
pub fn prompt_of(serving: &Serving) -> String {
    if serving.schedule == Schedule::Recurrence {
        return "the recurrence crate's own (D172: Dory stays as it is)".to_owned();
    }
    let layouts = match LayoutSet::shipped() {
        Ok(layouts) => layouts,
        Err(error) => return format!("layouts do not load: {error}"),
    };
    let prompt = layouts
        .layouts()
        .iter()
        .find(|layout| layout.id == serving.layout)
        .and_then(|layout| layout.prompt.as_ref());
    match prompt.and_then(|prompt| prompt.dialect.as_deref().map(|name| (prompt, name))) {
        Some((prompt, name)) if prompt.ignore_template.is_some() => format!("the {name} format"),
        Some((_, name)) => format!("the checkpoint's template, else the {name} format"),
        None => "the checkpoint's template".to_owned(),
    }
}

/// How `sparkflash convert` takes a release: its world, and whether its weights are converted
/// (every schedule but the recurrence, which reads its safetensors directly).
#[must_use]
pub fn conversion_of(serving: &Serving) -> String {
    format!(
        "TP{} {}",
        serving.world(),
        if serving.converts() {
            "converted"
        } else {
            "direct"
        }
    )
}

/// The `--list` row of a checkpoint no layout releases: the base derives its layout from its
/// headers (doc 11 C3), converts it at one Spark unless the operator names a world, and holds it
/// to the default ledger.
const DERIVED_ROW: &str = "| dense | the checkpoint | the checkpoint | the checkpoint's | the \
                           checkpoint's template | TP1 converted |";

/// Render the release table as Markdown: one row a release the shipped layouts state, then the
/// derived row. A release's tokenizer is its checkpoint's own `tokenizer.json`.
#[must_use]
pub fn render_arms() -> String {
    let mut out =
        String::from("| layout | model id | weights | context | prompt | conversion | ledger |\n");
    out.push_str("| :-- | :-- | :-- | :-- | :-- | :-- | :-- |\n");
    for serving in Serving::releases() {
        let ledger = serving
            .ledger()
            .map_or_else(|error| error, |ledger| ledger.arm.to_owned());
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} |\n",
            serving.layout,
            serving.release.id,
            serving.release.weights.replace('|', "\\|"),
            serving.release.context_tokens,
            prompt_of(&serving),
            conversion_of(&serving),
            ledger.replace('|', "\\|"),
        ));
    }
    let derived =
        ledger::named(ledger::DEFAULT).map_or_else(|error| error, |ledger| ledger.arm.to_owned());
    out.push_str(&format!(
        "{DERIVED_ROW} {} |\n",
        derived.replace('|', "\\|")
    ));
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

/// The weight selectors of the releases that name the ledger `stem` (a layout that names none
/// holds to [`ledger::DEFAULT`]); a ledger only derived layouts hold to has none.
fn weights_of(stem: &str) -> Vec<String> {
    Serving::releases()
        .into_iter()
        .filter(|serving| serving.ledger.as_deref().unwrap_or(ledger::DEFAULT) == stem)
        .map(|serving| serving.release.weights)
        .collect()
}

/// What the numerics registry holds for the releases that hold to the ledger `stem`
/// ([sparkflash_model::layout::numerics_status]).
fn numerics(stem: &str) -> &'static str {
    let weights = weights_of(stem);
    let weights: Vec<&str> = weights.iter().map(String::as_str).collect();
    sparkflash_model::layout::numerics_status(&weights)
}

/// Entry point called by `main.rs` with the arguments after `arms`.
pub fn run(mut args: impl Iterator<Item = String>) -> ExitCode {
    const USAGE: &str = "usage: sparkflash arms [--list] [--ledger] | --crate RELEASE";
    let mut list = false;
    let mut ledger = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--list" => list = true,
            "--ledger" => ledger = true,
            "--crate" => {
                let Some(name) = args.next() else {
                    eprintln!("sparkflash arms: --crate needs a release; {USAGE}");
                    return ExitCode::FAILURE;
                };
                if list || ledger || args.next().is_some() {
                    eprintln!(
                        "sparkflash arms: --crate takes one release and nothing else; {USAGE}"
                    );
                    return ExitCode::FAILURE;
                }
                let Some(krate) = sparkflash_model::layout::crate_for(&name) else {
                    let known: Vec<String> = Serving::releases()
                        .into_iter()
                        .map(|serving| serving.layout)
                        .chain(["dense".to_owned()])
                        .collect();
                    eprintln!("sparkflash arms: no release {name:?}; the releases are {known:?}");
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
    fn the_release_table_names_every_release_and_its_items() {
        let text = render_arms();
        for serving in Serving::releases() {
            for item in [
                &serving.layout,
                &serving.release.id,
                &serving.release.weights,
                &prompt_of(&serving),
                &conversion_of(&serving),
                &serving.release.context_tokens.to_string(),
            ] {
                assert!(text.contains(item.as_str()), "missing {item}");
            }
            let ledger = serving.ledger().expect("every release's ledger parses");
            assert!(
                text.contains(ledger.arm),
                "missing {}'s ledger",
                serving.layout
            );
        }
        assert!(text.starts_with("| layout | model id | weights |"));
        assert!(text.contains("| dense | the checkpoint |"), "{text}");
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
