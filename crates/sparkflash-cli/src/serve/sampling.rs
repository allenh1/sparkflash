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

//! The sampling a served model fills a request's unnamed members with (doc 11 G2/G3: request, then generation_config, then DeepSeek's, D174;
//! the thinking recipe is DeepSeek's profile data, D192): the checkpoint's `generation_config.json`, then the defaults every model shares, and the
//! thinking recipe only where the model's own profile states one.

use std::path::Path;
use std::sync::Arc;

use sparkflash_model::{
    GenerationConfig, SamplingPolicy, SamplingProfile, StatedSampling, ThinkingRecipe,
};

/// DeepSeek V4.1's `[sampling]` section with the environment applied, which the reference engine
/// serves (a synthetic serve installs no profile, so this reads the carried file itself).
pub(super) fn deepseek_section() -> Result<SamplingProfile, String> {
    let name = sparkflash_model::profiles::REFERENCE;
    let mut profile = sparkflash_model::profiles::named(name)?;
    profile
        .apply_process_env()
        .map_err(|error| format!("the {name} profile: {error}"))?;
    Ok(profile.sampling)
}

/// The DeepSeek reference engine's policy (the reference path and its host twin): DeepSeek's
/// section, and the checkpoint's own `generation_config.json` when one is served.
pub(super) fn reference(checkpoint: Option<&Path>) -> Result<Arc<SamplingPolicy>, String> {
    served(checkpoint, &deepseek_section()?)
}

/// Dory's sampling, unchanged by milestone 6 (D172: Dory stays as it is): no checkpoint defaults read, and the
/// thinking recipe every model took before the recipe became DeepSeek's profile data.
pub(super) fn todays() -> Result<Arc<SamplingPolicy>, String> {
    let policy = SamplingPolicy {
        stated: StatedSampling::default(),
        thinking: ThinkingRecipe::from_profile(&deepseek_section()?),
    };
    println!(
        "sparkflash serve: sampling defaults (D172: Dory stays as it is, as before): {}",
        policy.describe()
    );
    Ok(Arc::new(policy))
}

/// The policy of a model served from `checkpoint` with profile section `section`.
///
/// Refuses the boot, by name, for a `generation_config.json` key no reader applies, and for a
/// stated `repetition_penalty` no served engine applies as a default yet; the profile's
/// `sampling.ignore_generation_keys` serves without a named key instead. Refuses a
/// `sampling.thinking_greedy` on a model whose profile states no recipe for it to change. A
/// stated `min_p` is the engine's to apply: [`engine`] checks it once the engine is known.
pub(super) fn served(
    checkpoint: Option<&Path>,
    section: &SamplingProfile,
) -> Result<Arc<SamplingPolicy>, String> {
    let policy = policy(checkpoint, section)?;
    println!("sparkflash serve: sampling defaults: {}", policy.describe());
    Ok(Arc::new(policy))
}

fn policy(checkpoint: Option<&Path>, section: &SamplingProfile) -> Result<SamplingPolicy, String> {
    let thinking = ThinkingRecipe::from_profile(section);
    if thinking.is_none() && section.thinking_greedy.is_some() {
        return Err(
            "sampling.thinking_greedy (SPARKFLASH_THINKING_SAMPLING) is set, but this model's \
             profile states no thinking recipe for it to change; unset it"
                .to_owned(),
        );
    }
    let generation = match checkpoint {
        Some(directory) => GenerationConfig::read(directory).map_err(|error| error.to_string())?,
        None => None,
    };
    let ignored = section.ignore_generation_keys.clone().unwrap_or_default();
    let waived = |name: &str| ignored.iter().any(|key| key == name);
    let Some(generation) = generation else {
        return Ok(SamplingPolicy {
            stated: StatedSampling::default(),
            thinking,
        });
    };
    let mut stated = generation.sampling;
    let mut refusals = generation.refusals(&ignored);
    // min_p is checked against the engine's capability (engine), not here.
    for name in stated.departures() {
        if name != "min_p" && !waived(name) {
            refusals.push(format!(
                "generation_config.json {name}: no served engine applies a stated {name} as a \
                 default yet"
            ));
        }
    }
    if !refusals.is_empty() {
        return Err(format!(
            "{}: {}; name a key in the profile's sampling.ignore_generation_keys to serve without it",
            checkpoint.map_or_else(String::new, |path| path.display().to_string()),
            refusals.join("; ")
        ));
    }
    // A waived member is served without: the request's value or the shared default fills it.
    for (name, member) in [
        ("temperature", &mut stated.temperature),
        ("top_p", &mut stated.top_p),
        ("min_p", &mut stated.min_p),
        ("repetition_penalty", &mut stated.repetition_penalty),
    ] {
        if waived(name) {
            *member = None;
        }
    }
    if waived("top_k") {
        stated.top_k = None;
    }
    Ok(SamplingPolicy { stated, thinking })
}

/// Refuses `policy` on an engine that cannot apply it (a stated min_p the engine does not
/// declare), by name. Every builder that pairs an engine with a policy calls this before serving.
pub(super) fn engine(
    policy: &SamplingPolicy,
    engine: &dyn sparkflash_api::engine::InferenceEngine,
) -> Result<(), String> {
    policy
        .refusal_for(&engine.capabilities())
        .map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint(generation: &str) -> std::path::PathBuf {
        let directory = std::env::temp_dir().join(format!(
            "sparkflash-sampling-{}-{:?}-{}",
            std::process::id(),
            std::thread::current().id(),
            generation.len()
        ));
        std::fs::create_dir_all(&directory).expect("a temp directory");
        std::fs::write(directory.join("generation_config.json"), generation)
            .expect("generation_config.json");
        directory
    }

    #[test]
    fn served_reads_the_checkpoints_generation_config() {
        let directory = checkpoint(
            r#"{"eos_token_id": [248046, 248044], "do_sample": true, "temperature": 1.0,
                "top_k": 20, "top_p": 0.95}"#,
        );
        let policy = policy(Some(&directory), &SamplingProfile::default()).expect("a policy");
        assert_eq!(policy.stated.top_p, Some(0.95));
        assert_eq!(policy.stated.top_k, Some(20));
        assert!(policy.thinking.is_none());
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn the_deepseek_profile_keeps_the_recipe_and_equals_todays() {
        let directory = checkpoint(r#"{"temperature": 1.0, "top_p": 1.0, "eos_token_id": 1}"#);
        let section = deepseek_section().expect("DeepSeek's section");
        let served = policy(Some(&directory), &section).expect("a policy");
        let todays = todays().expect("today's policy");
        assert_eq!(served.thinking, todays.thinking);
        assert!(served.thinking.is_some());
        for thinking in [false, true] {
            for temperature in [None, Some(0.0), Some(0.6), Some(1.5)] {
                for top_p in [None, Some(0.5), Some(1.0)] {
                    let request = sparkflash_model::RequestSampling {
                        temperature,
                        top_p,
                        ..sparkflash_model::RequestSampling::default()
                    };
                    assert_eq!(
                        served.resolve(request, thinking),
                        todays.resolve(request, thinking)
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn an_unknown_generation_key_refuses_the_boot() {
        let directory = checkpoint(r#"{"max_new_tokens": 512}"#);
        let error = policy(Some(&directory), &SamplingProfile::default()).expect_err("refused");
        assert!(error.contains("max_new_tokens"), "{error}");
        assert!(error.contains("ignore_generation_keys"), "{error}");
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn the_profile_can_ignore_a_named_key() {
        let directory = checkpoint(r#"{"max_new_tokens": 512, "repetition_penalty": 1.1}"#);
        let section = SamplingProfile {
            ignore_generation_keys: Some(vec![
                "max_new_tokens".to_owned(),
                "repetition_penalty".to_owned(),
            ]),
            ..SamplingProfile::default()
        };
        let policy = policy(Some(&directory), &section).expect("served without the keys");
        assert_eq!(policy.stated.repetition_penalty, None);
        let _ = std::fs::remove_dir_all(&directory);
    }

    fn releases(root: &Path, found: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(root) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if path.join("config.json").is_file() {
                    found.push(path.clone());
                }
                releases(&path, found);
            }
        }
    }

    /// The serve's sampling boot check over every release in the text set whose layout names a
    /// profile, under that profile (window L5-2 of doc 12 spent a launch on Laguna's
    /// generation_config keys here).
    #[test]
    #[ignore = "needs SPARKFLASH_RELEASE_TEXTS"]
    fn every_profiled_release_in_the_text_set_passes_the_sampling_check() {
        let root = std::env::var_os("SPARKFLASH_RELEASE_TEXTS")
            .map(std::path::PathBuf::from)
            .expect("SPARKFLASH_RELEASE_TEXTS names the release text set");
        let mut found = Vec::new();
        releases(&root, &mut found);
        found.sort();
        let (mut failures, mut checked) = (Vec::new(), 0);
        for directory in &found {
            let name = directory.strip_prefix(&root).unwrap_or(directory).display();
            let Ok(architecture) = sparkflash_model::Architecture::from_checkpoint_dir(directory)
            else {
                continue;
            };
            let Some(stem) = sparkflash_model::layout::matching(&architecture)
                .expect("layouts load")
                .and_then(|layout| layout.profile)
            else {
                continue;
            };
            let profile = sparkflash_model::profiles::named(&stem).expect("the named profile");
            checked += 1;
            match policy(Some(directory), &profile.sampling) {
                Ok(served) => println!("{name} ({stem}): {}", served.describe()),
                Err(error) => {
                    println!("{name} ({stem}): REFUSED {error}");
                    failures.push(format!("{name}: {error}"));
                }
            }
        }
        assert!(checked > 0, "no profiled release under {}", root.display());
        assert!(failures.is_empty(), "{failures:#?}");
    }

    #[test]
    fn an_ignored_key_takes_its_members_and_no_namesake() {
        let directory = checkpoint(
            r#"{"speculative_config": {"method": "dflash", "num_speculative_tokens": 15}, "speculative_config_note": 1}"#,
        );
        let section = SamplingProfile {
            ignore_generation_keys: Some(vec!["speculative_config".to_owned()]),
            ..SamplingProfile::default()
        };
        let error = policy(Some(&directory), &section).expect_err("the namesake is no member");
        assert!(error.contains("speculative_config_note"), "{error}");
        assert!(!error.contains("speculative_config.method"), "{error}");
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn a_stated_penalty_refuses_the_boot() {
        let directory = checkpoint(r#"{"repetition_penalty": 1.05}"#);
        let error = policy(Some(&directory), &SamplingProfile::default()).expect_err("refused");
        assert!(error.contains("repetition_penalty"), "{error}");
        let _ = std::fs::remove_dir_all(&directory);
    }

    /// A stated min_p is the policy's; an engine without the capability refuses it.
    #[test]
    fn a_stated_min_p_refuses_an_engine_without_it() {
        let directory = checkpoint(r#"{"min_p": 0.05}"#);
        let served = policy(Some(&directory), &SamplingProfile::default()).expect("a policy");
        assert_eq!(served.stated.min_p, Some(0.05));
        let without = sparkflash_api::engine::MockEngine::new("m");
        let error = engine(&served, &without).expect_err("refused");
        assert!(error.contains("min_p"), "{error}");
        let with = sparkflash_api::engine::MockEngine::new("m").with_capabilities(
            sparkflash_model::Capabilities {
                min_p: true,
                ..sparkflash_model::Capabilities::ALL
            },
        );
        assert_eq!(engine(&served, &with), Ok(()));
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn a_greedy_switch_without_a_recipe_is_refused() {
        let section = SamplingProfile {
            thinking_greedy: Some(sparkflash_model::ThinkingGreedy::Recipe),
            ..SamplingProfile::default()
        };
        let error = policy(None, &section).expect_err("refused");
        assert!(error.contains("thinking_greedy"), "{error}");
    }
}
