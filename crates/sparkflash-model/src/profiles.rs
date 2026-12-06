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

//! The carried profiles a layout names, and the one way a serve installs one (doc 11 S3b).
//!
//! A layout states `profile = "<file stem>"`; the serve installs that profile whole, with the
//! process environment's overrides applied last. A layout that names none (a description derived
//! from a checkpoint's headers) serves [ModelProfile::default]. The files are compiled in, so a
//! binary serves the same profile with no repository on disk.

use crate::layout::Layout;
use crate::profile::{self, ModelProfile};

/// The profile of the DeepSeek V4.1 reference engine: what a checkpoint with no configuration and
/// the reference path's sampling serve.
pub const REFERENCE: &str = "deepseek_v41_flash";

/// Every carried profile, by file stem.
///
/// Dory's stays in its crate (D172); the table reads it from there.
const CARRIED: &[(&str, &str)] = &[
    (
        "deepseek_v41_flash",
        include_str!("../../../models/profiles/deepseek_v41_flash.toml"),
    ),
    (
        "glm53_flash",
        include_str!("../../../models/profiles/glm53_flash.toml"),
    ),
    (
        "inkling2_small",
        include_str!("../../../models/profiles/inkling2_small.toml"),
    ),
    (
        "qwen36_35b_a3b_fp8",
        include_str!("../../../models/profiles/qwen36_35b_a3b_fp8.toml"),
    ),
    (
        "qwen38_flash_next_fp8",
        include_str!("../../../models/profiles/qwen38_flash_next_fp8.toml"),
    ),
    (
        "qwen38_flash_next_nvfp4",
        include_str!("../../../models/profiles/qwen38_flash_next_nvfp4.toml"),
    ),
    (
        "qwen4_35b_a3b_fp8",
        include_str!("../../../models/profiles/qwen4_35b_a3b_fp8.toml"),
    ),
    (
        "dory1_0_4b_bf16",
        include_str!("../../sparkflash-model-dory/config/dory1_0_4b_bf16.toml"),
    ),
];

/// Every carried profile's stem, in table order.
pub fn stems() -> impl Iterator<Item = &'static str> {
    CARRIED.iter().map(|(stem, _)| *stem)
}

/// The text of the carried profile `stem`, or None when no profile has that name.
#[must_use]
pub fn text(stem: &str) -> Option<&'static str> {
    CARRIED
        .iter()
        .find(|(name, _)| *name == stem)
        .map(|(_, text)| *text)
}

/// The profile `layout` names, as its file states it (no environment applied); the default
/// when it names none.
///
/// # Errors
/// The layout names a profile no file carries, or the file does not parse.
pub fn of_layout(layout: Option<&Layout>) -> Result<ModelProfile, String> {
    let Some(stem) = layout.and_then(|layout| layout.profile.as_deref()) else {
        return Ok(ModelProfile::default());
    };
    named(stem)
}

/// The carried profile `stem`, parsed.
///
/// # Errors
/// No file carries that name, or it does not parse.
pub fn named(stem: &str) -> Result<ModelProfile, String> {
    let text = text(stem).ok_or_else(|| {
        format!(
            "profile {stem:?} names no carried profile (models/profiles/*.toml: {})",
            stems().collect::<Vec<_>>().join(", ")
        )
    })?;
    ModelProfile::from_toml(text).map_err(|error| format!("the {stem} profile: {error}"))
}

/// Installs `profile` as this process's profile, with the environment's overrides applied last,
/// and returns what was installed.
///
/// # Errors
/// An environment override the profile refuses, or a profile some code read before this boot
/// installed one (the first read froze the default, so this profile would not apply).
pub fn install(mut profile: ModelProfile, name: &str) -> Result<ModelProfile, String> {
    profile
        .apply_process_env()
        .map_err(|error| format!("the {name} profile: {error}"))?;
    profile::install_active(profile.clone());
    if profile::active() != &profile {
        return Err(format!(
            "the {name} profile was read before the boot installed it; its settings would not \
             apply"
        ));
    }
    Ok(profile)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_carried_profile_parses_and_names_its_model() {
        for stem in stems() {
            let profile = named(stem).unwrap_or_else(|error| panic!("{error}"));
            assert!(profile.model.is_some(), "{stem} names its registry model");
        }
    }

    #[test]
    fn an_unknown_stem_is_refused_by_name() {
        let error = named("no_such_profile").expect_err("an unknown stem");
        assert!(error.contains("no_such_profile"), "{error}");
        assert!(error.contains("glm53_flash"), "{error}");
    }
}
