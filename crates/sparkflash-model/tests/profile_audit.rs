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

//! Each carried profile against what the device serve installed before S3b (doc 11 S3a, D228: a profile states only what the serve applies).
//!
//! The device group serves every base model. Before S3b its epoch read
//! [ModelProfile::default] with the environment's overrides, except that Inkling, Qwen4 FP8
//! and Qwen3.8 NVFP4 took their carried `[prefill]` section (and identity), and the epoch turned
//! drafting on unless the launch said otherwise. S3b installs each layout's whole profile, so
//! every key a profile states beyond that changes what the model serves. This test lists those
//! keys as literals, so a departure is never taken unseen: each is dropped from the profile or
//! kept on a ruling that names it (D228: a profile states only what the serve applies).

use std::collections::BTreeMap;

use sparkflash_model::ModelProfile;

const PROFILES: &[(&str, &str, bool)] = &[
    (
        "deepseek_v41_flash",
        include_str!("../../../models/profiles/deepseek_v41_flash.toml"),
        false,
    ),
    (
        "glm53_flash",
        include_str!("../../../models/profiles/glm53_flash.toml"),
        false,
    ),
    (
        "inkling2_small",
        include_str!("../../../models/profiles/inkling2_small.toml"),
        true,
    ),
    (
        "qwen36_35b_a3b_fp8",
        include_str!("../../../models/profiles/qwen36_35b_a3b_fp8.toml"),
        false,
    ),
    (
        "qwen38_flash_next_fp8",
        include_str!("../../../models/profiles/qwen38_flash_next_fp8.toml"),
        false,
    ),
    (
        "qwen38_flash_next_nvfp4",
        include_str!("../../../models/profiles/qwen38_flash_next_nvfp4.toml"),
        true,
    ),
    (
        "qwen4_35b_a3b_fp8",
        include_str!("../../../models/profiles/qwen4_35b_a3b_fp8.toml"),
        true,
    ),
    (
        "laguna_s_2_1",
        include_str!("../../../models/profiles/laguna_s_2_1.toml"),
        true,
    ),
];

/// Every stated leaf of `profile`, as `section.key = value`.
fn leaves(profile: &ModelProfile) -> BTreeMap<String, String> {
    fn walk(prefix: &str, value: &toml::Value, out: &mut BTreeMap<String, String>) {
        match value {
            toml::Value::Table(table) => {
                for (key, value) in table {
                    let path = if prefix.is_empty() {
                        key.clone()
                    } else {
                        format!("{prefix}.{key}")
                    };
                    walk(&path, value, out);
                }
            }
            other => {
                out.insert(prefix.to_string(), other.to_string());
            }
        }
    }
    let value = toml::Value::try_from(profile).expect("a profile serializes");
    let mut out = BTreeMap::new();
    walk("", &value, &mut out);
    out
}

/// What the device serve installed for this release before S3b: the default, the carried
/// `[prefill]` where the release took it, drafting on (the epoch set `SPARKFLASH_DSPARK=1` when
/// the launch named neither switch), and `[sampling]`, which the serve read from the carried
/// profile on every path.
fn served_today(carried: &ModelProfile, takes_prefill: bool) -> ModelProfile {
    let mut served = ModelProfile {
        sampling: carried.sampling.clone(),
        ..ModelProfile::default()
    };
    served.speculation.enabled = Some(true);
    if takes_prefill {
        served.prefill = carried.prefill.clone();
    }
    served
}

/// The keys `toml` states that the device serve did not apply before S3b, with the stated value.
fn departures(toml: &str, takes_prefill: bool) -> Vec<String> {
    let carried = ModelProfile::from_toml(toml).expect("the profile parses");
    let served = leaves(&served_today(&carried, takes_prefill));
    leaves(&carried)
        .into_iter()
        .filter(|(key, value)| served.get(key) != Some(value))
        // Identity routes nothing, and the device epoch sets the context from the launch's
        // --max-model-len; [the_stated_context_is_the_releases_window] holds the value.
        .filter(|(key, _)| {
            !matches!(
                key.as_str(),
                "model" | "family" | "weights" | "runtime.context_tokens"
            )
        })
        .map(|(key, value)| format!("{key} = {value}"))
        .collect()
}

#[test]
fn each_profile_departs_from_the_served_defaults_only_where_listed() {
    let expected: &[(&str, &[&str])] = &[
        ("deepseek_v41_flash", &[]),
        ("glm53_flash", &[]),
        // The owner's 1M defaults (D153: Inkling's 1M default context), which the device serve had never applied; both are
        // neutral fields (numerics::NEUTRAL_FIELDS), so they move no served bit.
        (
            "inkling2_small",
            &[
                "runtime.lane_memory_mb = 10240",
                "speculation.draft_window = 65536",
            ],
        ),
        ("qwen36_35b_a3b_fp8", &[]),
        (
            "qwen38_flash_next_fp8",
            &["speculation.drafter = \"dflash2\""],
        ),
        (
            "qwen38_flash_next_nvfp4",
            &["speculation.drafter = \"dflash2\""],
        ),
        ("qwen4_35b_a3b_fp8", &[]),
        // Laguna is created after S3b, so its carried prefill was always installed; its DFlash
        // drafter is the profile's explicit pick.
        ("laguna_s_2_1", &["speculation.drafter = \"dflash\""]),
    ];
    let mut report = String::new();
    for (name, toml, takes_prefill) in PROFILES {
        let found = departures(toml, *takes_prefill);
        report.push_str(&format!("{name}: {found:#?}\n"));
    }
    let mut wrong = Vec::new();
    for ((name, toml, takes_prefill), (expected_name, listed)) in PROFILES.iter().zip(expected) {
        assert_eq!(name, expected_name);
        if departures(toml, *takes_prefill) != *listed {
            wrong.push(*name);
        }
    }
    assert!(
        wrong.is_empty(),
        "departures moved for {wrong:?}:\n{report}"
    );
}

/// A profile's window is its release's: the descriptor the weights select serves that context.
#[test]
fn the_stated_context_is_the_releases_window() {
    for (name, toml, _) in PROFILES {
        let profile = ModelProfile::from_toml(toml).expect("the profile parses");
        let weights = profile
            .weights
            .as_deref()
            .expect("a profile names its weights");
        assert_eq!(
            profile.runtime.context_tokens,
            sparkflash_model::descriptor::model_context_tokens(weights),
            "{name}"
        );
    }
}

/// Every departure this audit allows is a neutral field: a kept value never moves a served bit.
#[test]
fn a_kept_departure_moves_no_served_bit() {
    for (name, toml, takes_prefill) in PROFILES {
        for departure in departures(toml, *takes_prefill) {
            let key = departure.split(" = ").next().expect("a key");
            assert!(
                sparkflash_model::numerics::NEUTRAL_FIELDS.contains(&key),
                "{name} keeps {key}, which can change the served arithmetic"
            );
        }
    }
}
