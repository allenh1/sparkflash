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

//! The workspace checks that make the model registration the shipped layouts.
//!
//! These are CPU-only and read the tree, so they run in the same per-commit CI as the model
//! crate: a model crate missing from a CI shard, a direct environment read in a model crate, or
//! a release with no ledger row fails here rather than in review.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use sparkflash_model::Strategy;
use sparkflash_model::layout::{BASE_CRATE, Serving};

/// The model crates whose arms still read the environment at the point of use, with their
/// measured counts, asserted exactly so a new read cannot hide behind the exception. Empty since
/// the shared dense crate went (doc 11 C-del): every model crate's settings come through
/// `profile.rs`.
const ENV_READ_EXCEPTIONS: &[(&str, usize)] = &[];

/// The repository root, from this crate's manifest directory.
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("the model crate is under crates/")
        .to_path_buf()
}

/// Every `sparkflash-model-*` crate directory under `crates/`.
fn model_crates() -> Vec<PathBuf> {
    let mut crates = fs::read_dir(root().join("crates"))
        .expect("the workspace crates directory")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_dir()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("sparkflash-model-"))
        })
        .collect::<Vec<_>>();
    crates.sort();
    crates
}

/// Count `env::var` and `env::var_os` calls in every `.rs` file under `directory`.
fn count_env_reads(directory: &Path) -> usize {
    let mut total = 0;
    let Ok(entries) = fs::read_dir(directory) else {
        return total;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.is_dir() {
            total += count_env_reads(&path);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            let text = fs::read_to_string(&path).unwrap_or_default();
            total += text
                .lines()
                .filter(|line| line.contains("env::var") || line.contains("env::var_os"))
                .count();
        }
    }
    total
}

#[test]
fn every_release_has_all_eleven_ledger_rows_and_a_numerics_status() {
    for serving in Serving::releases() {
        let ledger = serving
            .ledger()
            .unwrap_or_else(|error| panic!("{}: {error}", serving.layout));
        assert_eq!(
            ledger.rows.len(),
            Strategy::ALL.len(),
            "{} states a strategy twice",
            serving.layout
        );
        assert!(
            ledger.unstated().is_empty(),
            "{} leaves a strategy out",
            serving.layout
        );
        let status = serving.numerics_status();
        assert!(
            status == "captured"
                || status == "none (registered, uncaptured)"
                || status == "none (no entry)",
            "{} has no numerics status: {status}",
            serving.layout
        );
    }
}

#[test]
fn every_model_crate_is_named_in_both_ci_files() {
    let gitlab = fs::read_to_string(root().join(".gitlab-ci.yml")).expect("the GitLab pipeline");
    let github = fs::read_to_string(root().join(".github/workflows/ci.yml"))
        .expect("the GitHub Actions workflow");
    let mut crates = BTreeSet::new();
    for path in model_crates() {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .expect("a crate name")
            .to_owned();
        assert!(
            gitlab.contains(&name),
            "{name} is not named in .gitlab-ci.yml"
        );
        assert!(
            github.contains(&name),
            "{name} is not named in .github/workflows/ci.yml"
        );
        crates.insert(name);
    }
    assert_eq!(
        crates.len(),
        model_crates().len(),
        "the crate list is unique"
    );
}

#[test]
fn a_model_crate_reads_no_environment_beyond_the_recorded_table() {
    let allowed = ENV_READ_EXCEPTIONS
        .iter()
        .copied()
        .collect::<std::collections::BTreeMap<_, _>>();
    for path in model_crates() {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .expect("a crate name");
        let measured = count_env_reads(&path);
        let expected = allowed.get(name).copied().unwrap_or(0);
        assert_eq!(
            measured, expected,
            "{name} has {measured} direct environment reads; {expected} are in the exception              table (move the rest through profile.rs, or record them here)"
        );
    }
}

/// The crates the registration serves from: each release's, and the base's, which serves a
/// checkpoint no layout releases.
fn release_crates() -> BTreeSet<&'static str> {
    Serving::releases()
        .iter()
        .map(Serving::crate_name)
        .chain([BASE_CRATE])
        .collect()
}

#[test]
fn every_model_crate_is_a_release_crate() {
    let named = release_crates();
    for name in &named {
        assert!(
            root()
                .join("crates")
                .join(name)
                .join("Cargo.toml")
                .is_file(),
            "a release serves from the crate {name}, which the workspace does not hold"
        );
    }
    for path in model_crates() {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .expect("a crate name");
        assert!(named.contains(name), "{name} is no release's crate");
    }
}

/// The onboarding gate reads a release's conformance crate from the registration
/// (`sparkflash arms --crate`), so it keeps no list of crates that could fall behind the layouts.
#[test]
fn the_onboard_gate_reads_a_releases_crate_from_the_registration() {
    let script =
        fs::read_to_string(root().join("scripts/onboard-gate.sh")).expect("the onboarding gate");
    assert!(
        script.contains("arms --crate"),
        "scripts/onboard-gate.sh reads the crate through `sparkflash arms --crate`"
    );
    for name in release_crates() {
        assert!(
            !script.contains(&format!("CRATE=\"{name}\"")),
            "scripts/onboard-gate.sh names {name} by hand; the layouts state it"
        );
    }
}

/// The four-node launcher's text.
fn launcher() -> String {
    fs::read_to_string(root().join("scripts/serve-four-node.sh")).expect("the four-node launcher")
}

/// The alternatives of the launcher's one forwarding pattern (`SPARKFLASH_` stripped).
fn forwarded(script: &str) -> Vec<&str> {
    script
        .lines()
        .find_map(|line| {
            line.split_once("grep -E '^SPARKFLASH_(")?
                .1
                .split_once(")'")
        })
        .map(|(alternatives, _)| alternatives.split('|').collect::<Vec<_>>())
        .expect("the launcher forwards SPARKFLASH_ knobs by one pattern")
}

/// The operator's switches between the base and the host reference (`SPARKFLASH_DENSE_DEVICE`):
/// every rank of a group must see the same value, so the group launcher forwards each; a switch
/// that reached rank 0 alone would make it a different program from its peers.
const GROUP_SWITCHES: &[&str] = &["SPARKFLASH_DENSE_DEVICE"];

#[test]
fn the_group_launcher_forwards_every_group_switch() {
    let script = launcher();
    let pattern = forwarded(&script);
    for switch in GROUP_SWITCHES {
        let name = switch
            .strip_prefix("SPARKFLASH_")
            .unwrap_or_else(|| panic!("the switch {switch} is not a SPARKFLASH_ name"));
        assert!(
            pattern.iter().any(|forwarded| name.starts_with(forwarded)),
            "scripts/serve-four-node.sh does not forward {switch}* to every rank"
        );
    }
}

/// No per-model name reaches a rank: every family serves on the base, whose settings have shared
/// names, and a name under a deleted crate's prefix is refused before launch (D229). A pattern
/// that forwarded one (or a shorter prefix that covers one) would carry a name no rank reads.
#[test]
fn the_group_launcher_forwards_no_per_model_prefix() {
    let script = launcher();
    for alternative in forwarded(&script) {
        let forwarded = format!("SPARKFLASH_{alternative}");
        for retired in sparkflash_model::profile::RETIRED_PREFIXES {
            assert!(
                !forwarded.starts_with(retired) && !retired.starts_with(&forwarded),
                "scripts/serve-four-node.sh forwards {forwarded}*, which covers the retired \
                 {retired}*"
            );
        }
        for (refused, _) in sparkflash_model::profile::REFUSED_ENV {
            assert!(
                !refused.starts_with(&forwarded),
                "scripts/serve-four-node.sh forwards {forwarded}*, which covers the refused \
                 {refused}"
            );
        }
    }
}

/// A refused environment stops the launch on the launch host, before any rank starts: a rank
/// that refused at boot while its peers did not left them waiting at the first collective.
#[test]
fn the_group_launcher_checks_the_environment_before_launch() {
    let script = launcher();
    let launch = script
        .split_once("\n    launch)\n")
        .expect("the launcher has a launch mode")
        .1;
    let check = launch
        .find("\"$BIN\" check-env || die")
        .expect("the launch mode runs `sparkflash check-env` and stops on a refusal");
    let first_start = launch
        .find("start_line")
        .expect("the launch mode starts the ranks");
    assert!(
        check < first_start,
        "scripts/serve-four-node.sh checks the environment after starting a rank"
    );
}
