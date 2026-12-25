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

//! The deployment: how one checkpoint is served, settled once (doc 11 S1b and S1c).
//!
//! [scan] reads the weights the operator named (`--checkpoint`, or a `--model` id through the hub
//! cache: both reach the same scan) and the group flags, and settles the [Walk]. Every flag
//! check after it and the one dispatch in `run` read the walk; nothing else routes a serve.
//!
//! The one release that leaves the base is the one whose layout states the recurrence schedule
//! ([recurrent]); its crate serves it unchanged (D172: Dory stays as it is). That check is here and nowhere else.

use std::path::{Path, PathBuf};

use sparkflash_model::{Architecture, Schedule, Target};
use sparkflash_ops::engine_plan::EnginePlan;

use super::{CHECKPOINT_CONFIG_NAME, ServeArgs, dynamic, no_weights_message};

/// Where a deployment's forward runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Walk {
    /// `--synthetic`: the V4.1 engine's tiny plan, with no checkpoint.
    Synthetic,
    /// The base's lanes: a `--tp4-rank` group, device or host twin. `host_reference` says whether
    /// one process may serve the description on the base's host reference instead; only a
    /// description that walk opens may (DeepSeek's), and any other is refused without the group's
    /// flags rather than served as DeepSeek (defect 5).
    Base {
        /// Whether the base's host reference opens this description.
        host_reference: bool,
    },
    /// The layout states the recurrence schedule: the release's own crate serves it (D172: Dory stays as it is).
    Recurrence,
    /// A checkpoint the base does not take, on the generic host backend, for the reason given.
    Host(String),
}

impl Walk {
    /// Whether this walk serves through the dynamic path (the release's own crate, or the
    /// generic host backend) rather than the base's engine.
    pub(crate) const fn is_dynamic(&self) -> bool {
        matches!(self, Self::Recurrence | Self::Host(_))
    }
}

/// How one checkpoint is served.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Deployment {
    /// The checkpoint directory, `None` for [Walk::Synthetic].
    pub(crate) directory: Option<PathBuf>,
    /// Where its forward runs.
    pub(crate) walk: Walk,
    /// The carried profile the serve installs whole, by file stem: the one the checkpoint's
    /// layout names (doc 11 S3b). None installs the default profile, and a synthetic serve
    /// installs none.
    pub(crate) profile: Option<String>,
    /// The id this serve answers as (doc 11 S4, D231): the operator's `--served-model-name`,
    /// else the checkpoint's hub id (the repository folder a cache snapshot sits in), else the
    /// checkpoint directory's name. A synthetic serve answers as the reference release.
    pub(crate) served_id: String,
    /// The fingerprint of the description its layout reads from `config.json` (doc 11 S4,
    /// a registry row is held to its description, D232), which the numerics registry holds the served id to. None for a synthetic serve, a
    /// checkpoint with no configuration, and one no layout describes.
    pub(crate) description: Option<String>,
    /// The window a group allocates when the operator names no `--context`: the release's, else
    /// the checkpoint's own `max_position_embeddings`. None for a synthetic serve and a
    /// checkpoint with no configuration, which serve the reference release's.
    pub(crate) window: Option<usize>,
}

impl Deployment {
    /// Installs this deployment's profile, with the environment's overrides applied last, and
    /// returns it; a synthetic serve installs none.
    ///
    /// # Errors
    /// As [sparkflash_model::profiles::install], or the named profile does not parse.
    pub(crate) fn install_profile(&self) -> Result<Option<sparkflash_model::ModelProfile>, String> {
        if self.walk == Walk::Synthetic {
            return Ok(None);
        }
        let name = self.profile.as_deref().unwrap_or("default");
        let carried = match self.profile.as_deref() {
            Some(stem) => sparkflash_model::profiles::named(stem)?,
            None => sparkflash_model::ModelProfile::default(),
        };
        let profile = sparkflash_model::profiles::install(carried, name)?;
        eprintln!(
            "sparkflash serve: profile {name} model={} family={} weights={}",
            profile.model.as_deref().unwrap_or("-"),
            profile.family.as_deref().unwrap_or("-"),
            profile.weights.as_deref().unwrap_or("-")
        );
        Ok(Some(profile))
    }
}

/// What a checkpoint's layout states for its deployment ([Deployment]).
#[derive(Debug, Default)]
struct LayoutFacts {
    profile: Option<String>,
    description: Option<String>,
    window: Option<usize>,
}

/// The profile the layout matching `architecture` names, the fingerprint of the description it
/// reads from `root` (D232: a registry row is held to its description), and the window its release states, else the description's own.
fn layout_facts(
    architecture: &Architecture,
    root: &serde_json::Value,
) -> Result<LayoutFacts, String> {
    let declared =
        (architecture.max_position_embeddings > 0).then_some(architecture.max_position_embeddings);
    let Some(layout) =
        sparkflash_model::layout::matching(architecture).map_err(|error| error.to_string())?
    else {
        return Ok(LayoutFacts {
            window: declared,
            ..LayoutFacts::default()
        });
    };
    let description = layout
        .description_fingerprint(root)
        .map_err(|error| error.to_string())?;
    Ok(LayoutFacts {
        window: layout
            .release
            .as_ref()
            .map(|release| release.context_tokens)
            .or(declared),
        profile: layout.profile,
        description: Some(description),
    })
}

/// Whether `architecture`'s layout states the recurrence schedule: the one check that hands a
/// release to its own crate (D172: Dory stays as it is). No family name is compared.
///
/// # Errors
/// The shipped or cached layouts do not load.
pub(crate) fn recurrent(architecture: &Architecture) -> Result<bool, String> {
    Ok(sparkflash_model::layout::matching(architecture)
        .map_err(|error| error.to_string())?
        .is_some_and(|layout| layout.schedule == Schedule::Recurrence))
}

/// The group a parse names: `(world, rank)` of a `--tp4-rank` group, if any.
fn group(cli: &ServeArgs) -> Option<(usize, usize)> {
    #[cfg(feature = "tp4-serve")]
    {
        cli.tp4_rank
            .map(|rank| (cli.tp4_world_size.unwrap_or(4), rank))
    }
    #[cfg(not(feature = "tp4-serve"))]
    {
        let _ = cli;
        None
    }
}

/// Whether a parse names a device group (`--tp4-device`), rather than the host twin.
fn device_group(cli: &ServeArgs) -> bool {
    #[cfg(feature = "tp4-serve")]
    {
        cli.tp4_device.is_some()
    }
    #[cfg(not(feature = "tp4-serve"))]
    {
        let _ = cli;
        false
    }
}

/// The parts a recurrent release's checkpoint names that this build cannot load for the device
/// arm its crate opens. Without that crate's kernels it opens its host reference, which needs
/// no image, so nothing is missing (D172: Dory stays as it is).
fn recurrent_missing_parts(architecture: &Architecture) -> Vec<sparkflash_model::Part> {
    if !sparkflash_model_dory::DoryDeviceBackend::available() {
        return Vec::new();
    }
    let served = sparkflash_ops::parts::serving(Target::Sm121);
    sparkflash_ops::parts::missing_loadable(architecture, Target::Sm121)
        .into_iter()
        .filter(|part| served.contains(*part))
        .collect()
}

/// The hub cache's answer for `id` through `hub`, or the refusal naming where it looked.
fn cached(hub: &dyn Fn(&str) -> Option<PathBuf>, id: &str) -> Result<PathBuf, String> {
    hub(id).ok_or_else(|| {
        match sparkflash_weights::hub::default_cache_dir() {
            Some(cache) => format!(
                "{id} is not in the Hugging Face cache at {}; run hf download {id} or pass --checkpoint DIR",
                cache.display()
            ),
            None => format!(
                "{id} is not in the Hugging Face cache (HF_HUB_CACHE is unset); run hf download {id} or pass --checkpoint DIR"
            ),
        }
    })
}

/// Settles how the parsed arguments are served.
///
/// The weights are `--checkpoint`, else `--model`'s id (or the default release's) through the hub
/// cache, which then stands as the checkpoint. A served id the walk needs is written to
/// `cli.model`: the release's id for its own crate, the directory's for the generic host backend;
/// a family the base serves under its own id clears it (the card is the checkpoint's).
///
/// # Errors
/// A `--model` the hub cache lacks, no weights at all, a checkpoint whose family has two releases
/// its layout does not tell apart, a configuration that is not an architecture, parts this
/// build does not carry, and a description the base serves asked for without the group's flags.
pub(super) fn scan(cli: &mut ServeArgs) -> Result<Deployment, String> {
    scan_with(cli, &sparkflash_weights::hub::cached_model_dir)
}

/// Checks the process environment's settings without loading anything: every override the
/// profile reads, every name it refuses (a per-model alias, a retired name, a name under a
/// deleted crate's prefix), and the packed-weights form. `sparkflash check-env` runs this on the
/// launch host before any rank starts, and every serve runs it first.
///
/// # Errors
/// The first setting refused, by name, with its replacement where it has one.
pub fn check_environment() -> Result<(), String> {
    sparkflash_model::ModelProfile::default()
        .apply_process_env()
        .map_err(|error| format!("the process environment's profile overrides: {error}"))?;
    sparkflash_ops::packed::Form::from_env()?;
    Ok(())
}

/// [scan], with the hub cache read through `hub`.
fn scan_with(
    cli: &mut ServeArgs,
    hub: &dyn Fn(&str) -> Option<PathBuf>,
) -> Result<Deployment, String> {
    // An environment override the profile refuses stops the boot here, by message, before any
    // read of the uninstalled profile would have to stop it.
    check_environment()?;
    if let Some(name) = cli.served_model_name.as_deref()
        && name.trim().is_empty()
    {
        return Err(
            "--served-model-name must not be empty: a client names the model by it".to_owned(),
        );
    }
    if let (Some(model), Some(checkpoint)) = (cli.model.as_deref(), cli.checkpoint.as_deref()) {
        return Err(format!(
            "--model {model} and --checkpoint {} both name the weights: give one, and \
             --served-model-name NAME for the id it serves as (doc 11 S4)",
            checkpoint.display()
        ));
    }
    if cli.synthetic {
        if let Some(model) = cli.model.as_deref()
            && !sparkflash_model::layout::of_release(model)
                .is_some_and(|layout| layout.host_reference)
        {
            return Err(format!(
                "--synthetic serves the V4.1 engine's tiny plan; --model {model} serves its own \
                 checkpoint (pass --checkpoint DIR, or download it into the Hugging Face cache)"
            ));
        }
        return Ok(Deployment {
            directory: None,
            walk: Walk::Synthetic,
            profile: None,
            served_id: cli
                .served_model_name
                .clone()
                .unwrap_or_else(|| sparkflash_model::default_model().id.clone()),
            description: None,
            window: None,
        });
    }
    let directory = match cli.checkpoint.as_deref() {
        Some(path) => sparkflash_serve::tp4::checkpoint_directory(path),
        None => {
            let directory = match cli.model.as_deref() {
                Some(model) => cached(hub, &dynamic::served_id_for(model))?,
                None => hub(&dynamic::served_id_for(
                    &sparkflash_model::default_model().id,
                ))
                .ok_or_else(no_weights_message)?,
            };
            cli.checkpoint = Some(directory.clone());
            directory
        }
    };
    let (walk, facts) = walk(cli, &directory)?;
    let served_id = cli
        .served_model_name
        .clone()
        .unwrap_or_else(|| dynamic::directory_id(&directory));
    Ok(Deployment {
        directory: Some(directory),
        walk,
        profile: facts.profile,
        served_id,
        description: facts.description,
        window: facts.window,
    })
}

/// The walk of the checkpoint at `directory`, read from its own documents, with its layout's
/// profile and description fingerprint.
fn walk(cli: &mut ServeArgs, directory: &Path) -> Result<(Walk, LayoutFacts), String> {
    let config = directory.join(CHECKPOINT_CONFIG_NAME);
    let Ok(text) = std::fs::read_to_string(&config) else {
        // No configuration: the base's own engine reads what it can and names what it lacks.
        return Ok((
            Walk::Base {
                host_reference: true,
            },
            LayoutFacts {
                profile: Some(sparkflash_model::profiles::REFERENCE.to_owned()),
                ..LayoutFacts::default()
            },
        ));
    };
    let architecture = Architecture::from_json(&text).map_err(|error| {
        format!(
            "--checkpoint {}: {} is not a usable architecture: {error}",
            directory.display(),
            config.display()
        )
    })?;
    let walk = route(cli, directory, &config, &text, &architecture)?;
    let root: serde_json::Value = serde_json::from_str(&text).map_err(|error| {
        format!(
            "--checkpoint {}: {}: {error}",
            directory.display(),
            config.display()
        )
    })?;
    // Read after the route: a checkpoint the base takes by a derived layout has registered it.
    Ok((walk, layout_facts(&architecture, &root)?))
}

/// How a checkpoint with a parsed `config.json` is served.
fn route(
    cli: &mut ServeArgs,
    directory: &Path,
    config: &Path,
    text: &str,
    architecture: &Architecture,
) -> Result<Walk, String> {
    let shown = directory.display();
    // A checkpoint whose family has two releases and whose layout names neither is refused
    // here, before anything serves it under the wrong one.
    let release = sparkflash_model::find_model_for(architecture)
        .map_err(|error| format!("--checkpoint {shown}: {error}"))?;
    let layout =
        sparkflash_model::layout::matching(architecture).map_err(|error| error.to_string())?;
    if layout
        .as_ref()
        .is_some_and(|layout| layout.schedule == Schedule::Recurrence)
    {
        let missing = recurrent_missing_parts(architecture);
        if !missing.is_empty() {
            let names: Vec<String> = missing.iter().map(ToString::to_string).collect();
            return Err(format!(
                "--checkpoint {shown} names parts this build does not carry for sm121: {}",
                names.join(", ")
            ));
        }
        if cli.model.is_none() {
            cli.model = Some(match release {
                Some(release) => release.id.clone(),
                None => dynamic::directory_id(directory),
            });
        }
        return Ok(Walk::Recurrence);
    }
    let group = group(cli);
    let host_reference = layout.as_ref().is_some_and(|layout| layout.host_reference);
    let walk = match release {
        // A description the base's host reference opens (its layout says so): a fine-tune keeps
        // the id it was asked for.
        Some(_) if host_reference => Walk::Base {
            host_reference: true,
        },
        Some(release) => {
            if group.is_none() {
                return Err(format!(
                    "--checkpoint {shown}: {} serves on the base as a device group; pass \
                     --tp4-rank and --tp4-world-size (--tp4-rank 0 --tp4-world-size 1 for one \
                     rank), or launch it with scripts/serve-four-node.sh",
                    release.id
                ));
            }
            cli.model = None;
            Walk::Base {
                host_reference: false,
            }
        }
        // No release names it: the base takes it when its layout opens there (doc
        // 11 C3a), else the generic host backend, which says why. Every rank parses these
        // arguments, so each registers the same derived layout before it reads a weight.
        None => match dynamic::novel_route(directory, text, architecture, group)? {
            dynamic::NovelRoute::Base => {
                cli.model = None;
                Walk::Base {
                    host_reference: false,
                }
            }
            dynamic::NovelRoute::Host(reason) => {
                dynamic::announce_host(&shown.to_string(), &reason);
                EnginePlan::from_path(config, Target::Sm121, 1, 0)
                    .map_err(|error| format!("--checkpoint {shown}: {error}"))?;
                let parts = crate::dynamic::unsupported_parts(architecture);
                if !parts.is_empty() {
                    let names: Vec<String> = parts.iter().map(ToString::to_string).collect();
                    return Err(format!(
                        "--checkpoint {shown} (model_type {:?}) names parts the dynamic host path \
                         does not execute: {}",
                        architecture.family,
                        names.join(", ")
                    ));
                }
                if cli.model.is_none() {
                    cli.model = Some(dynamic::directory_id(directory));
                }
                return Ok(Walk::Host(reason));
            }
        },
    };
    // A group without --tp4-device runs the base's host twin, which opens only a description
    // its layout says it opens: any other is refused by name, never served as the reference
    // release's arithmetic (doc 11 S2b, defect 5).
    if walk
        == (Walk::Base {
            host_reference: false,
        })
        && group.is_some()
        && !device_group(cli)
    {
        return Err(format!(
            "--checkpoint {shown}: the base's host reference does not open this description \
             (its layout states no host_reference); serve it as a device group with \
             --tp4-device DIR"
        ));
    }
    Ok(walk)
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    const GLM: &str = include_str!("../../../../models/configs/glm53_flash.hf.json");
    const DORY: &str = include_str!(
        "../../../sparkflash-model-dory/config/nvidia_nemotron_labs_dory1_0_4b_bf16.hf.json"
    );
    const DEEPSEEK: &str =
        include_str!("../../../sparkflash-engine/config/deepseek_v41_flash.released.json");

    fn args(extra: &[&str]) -> ServeArgs {
        ServeArgs::try_parse_from(std::iter::once("sparkflash serve").chain(extra.iter().copied()))
            .expect("the arguments parse")
    }

    /// A hub cache holding one snapshot of `config` under `org/name`.
    fn snapshot(config: &str) -> (tempfile::TempDir, PathBuf) {
        let cache = tempfile::tempdir().expect("a temporary cache");
        let directory = cache.path().join("models--org--name/snapshots/x");
        std::fs::create_dir_all(&directory).expect("the snapshot folder");
        std::fs::write(directory.join(CHECKPOINT_CONFIG_NAME), config).expect("write");
        (cache, directory)
    }

    /// A `--model` id and `--checkpoint` on its snapshot reach the same deployment (doc 11 S1c):
    /// the hub id only finds the folder, and the folder's own documents route it and name its
    /// profile.
    #[test]
    fn a_hub_id_and_its_snapshot_deploy_alike() {
        #[cfg(feature = "tp4-serve")]
        let group: &[&str] = &[
            "--tp4-rank",
            "0",
            "--tp4-world-size",
            "1",
            "--tp4-device",
            "/tmp/tp4-cubins",
        ];
        #[cfg(not(feature = "tp4-serve"))]
        let group: &[&str] = &[];
        for (name, config, flags, walk, profile) in [
            ("dory", DORY, &[][..], Walk::Recurrence, "dory1_0_4b_bf16"),
            (
                "deepseek",
                DEEPSEEK,
                &[][..],
                Walk::Base {
                    host_reference: true,
                },
                "deepseek_v41_flash",
            ),
            (
                "glm",
                GLM,
                group,
                Walk::Base {
                    host_reference: false,
                },
                "glm53_flash",
            ),
        ] {
            if flags.is_empty() && name == "glm" {
                continue;
            }
            let (_cache, directory) = snapshot(config);
            let hub = |id: &str| (id == "org/name").then(|| directory.clone());
            let mut by_id = args(&[&["--model", "org/name"], flags].concat());
            let shown = directory.display().to_string();
            let mut by_path = args(&[&["--checkpoint", shown.as_str()], flags].concat());
            let from_id =
                scan_with(&mut by_id, &hub).unwrap_or_else(|error| panic!("{name}: {error}"));
            let from_path =
                scan_with(&mut by_path, &hub).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(from_id, from_path, "{name}");
            assert_eq!(from_id.walk, walk, "{name}");
            // The layout names the profile the serve installs whole (doc 11 S3b).
            assert_eq!(from_id.profile.as_deref(), Some(profile), "{name}");
            assert_eq!(
                from_id.directory.as_deref(),
                Some(directory.as_path()),
                "{name}"
            );
            assert_eq!(
                by_id.checkpoint.as_deref(),
                Some(directory.as_path()),
                "{name}"
            );
        }
    }

    /// A description the base serves, asked for as one process, is refused with the group's
    /// flags named rather than served on DeepSeek's host reference (defect 5).
    #[test]
    fn a_base_release_without_the_group_flags_is_refused_by_name() {
        let (_cache, directory) = snapshot(GLM);
        let shown = directory.display().to_string();
        let error = scan_with(&mut args(&["--checkpoint", &shown]), &|_| None)
            .expect_err("one process does not serve GLM");
        assert!(
            error.contains("serves on the base as a device group"),
            "{error}"
        );
        assert!(error.contains("--tp4-rank"), "{error}");
    }

    /// A `--model` the cache lacks names the cache; no weights at all names both ways to give
    /// them.
    #[test]
    fn missing_weights_are_refused_by_name() {
        let error = scan_with(&mut args(&["--model", "org/absent"]), &|_| None)
            .expect_err("an uncached id is refused");
        assert!(
            error.contains("org/absent is not in the Hugging Face cache"),
            "{error}"
        );
        let error = scan_with(&mut args(&[]), &|_| None).expect_err("no weights at all is refused");
        assert_eq!(error, no_weights_message());
    }

    /// The served id is the operator's `--served-model-name`, else the checkpoint's hub id
    /// (doc 11 S4, D231); an empty name and a second name for the weights are refused by name.
    #[test]
    fn the_served_id_is_the_operators_name_else_the_hub_id() {
        let (_cache, directory) = snapshot(DORY);
        let shown = directory.display().to_string();
        let hub = |_: &str| None;
        let by_hub = scan_with(&mut args(&["--checkpoint", shown.as_str()]), &hub)
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(by_hub.served_id, "org/name");
        let named = scan_with(
            &mut args(&[
                "--checkpoint",
                shown.as_str(),
                "--served-model-name",
                "acme/tuned",
            ]),
            &hub,
        )
        .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(named.served_id, "acme/tuned");
        // The name changes the id, never the weights or how they are served.
        assert_eq!(named.walk, by_hub.walk);
        assert_eq!(named.profile, by_hub.profile);

        let error = scan_with(
            &mut args(&["--checkpoint", shown.as_str(), "--served-model-name", " "]),
            &hub,
        )
        .expect_err("an empty name is refused");
        assert!(error.contains("--served-model-name"), "{error}");
        let error = scan_with(
            &mut args(&["--checkpoint", shown.as_str(), "--model", "org/name"]),
            &hub,
        )
        .expect_err("two names for the weights are refused");
        assert!(error.contains("--served-model-name NAME"), "{error}");

        let synthetic =
            scan_with(&mut args(&["--synthetic"]), &hub).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(synthetic.served_id, "deepseek-ai/DeepSeek-V4.1-Flash");
    }

    const QWEN: &str = include_str!("../../../../models/configs/qwen38_flash_next_nvfp4.hf.json");
    const QWEN4: &str = include_str!("../../../../models/configs/qwen4_35b_a3b_fp8.hf.json");
    const QWEN36_FP8: &str =
        include_str!("../../../sparkflash-model/config/qwen36_flash_35b_a3b_fp8.hf.json");
    const INKLING: &str = include_str!("../../../../models/configs/inkling2_small.hf.json");

    /// The release a carried `config.json` names (a family's release is told apart by its matched layout, and that refusal is the error).
    fn release_of(config: &str) -> Option<&'static str> {
        let architecture = Architecture::from_json(config).expect("the released config");
        sparkflash_model::find_model_for(&architecture)
            .expect("one release")
            .map(|release| release.id.as_str())
    }

    #[test]
    fn every_carried_profile_parses_and_keeps_its_registry_identity() {
        for name in sparkflash_model::profiles::stems() {
            let toml = sparkflash_model::profiles::text(name).expect("a carried profile");
            let profile = sparkflash_model::ModelProfile::from_toml(toml)
                .unwrap_or_else(|error| panic!("{name} profile: {error}"));
            let weights = profile
                .weights
                .as_deref()
                .unwrap_or_else(|| panic!("{name} names no weights"));
            let descriptor = sparkflash_model::find_model_by_weights(weights)
                .unwrap_or_else(|| panic!("{name} weights {weights} are not in the registry"));
            assert_eq!(profile.model.as_deref(), Some(descriptor.id.as_str()));
            // The two spellings a family is named in differ by punctuation alone: the descriptor
            // carries the release's dotted name and a profile may carry the architecture's, so
            // the comparison folds punctuation out rather than forcing one spelling into a
            // profile - an edit there is a served setting the numerics gate judges.
            let fold = |name: &str| {
                name.chars()
                    .filter(char::is_ascii_alphanumeric)
                    .map(|c| c.to_ascii_lowercase())
                    .collect::<String>()
            };
            assert_eq!(
                profile.family.as_deref().map(fold),
                Some(fold(descriptor.family.as_str())),
                "{name} names a different family than its weights"
            );
        }
    }

    #[test]
    fn a_profile_environment_override_wins_over_the_carried_toml() {
        let toml =
            sparkflash_model::profiles::text("qwen38_flash_next_nvfp4").expect("the Qwen profile");
        let carried = sparkflash_model::ModelProfile::from_toml(toml).expect("the profile");
        assert_eq!(carried.prefill.chunk, Some(8192));
        // The profile states no depth (D228: a profile states only what the serve applies): the device serve never applied one.
        assert_eq!(carried.speculation.depth, None);
        let mut overridden = carried.clone();
        overridden
            .apply_env(|name| match name {
                "SPARKFLASH_PREFILL_CHUNK" => Some("2048".to_owned()),
                "SPARKFLASH_DRAFT_DEPTH" => Some("5".to_owned()),
                _ => None,
            })
            .expect("an environment override is valid");
        assert_eq!(overridden.prefill.chunk, Some(2048));
        assert_eq!(overridden.speculation.depth, Some(5));
    }

    #[test]
    fn glms_ledger_refuses_tensor_core_decode_where_its_profile_is_read() {
        // Version 3's token row is the tiled row GEMV: the switch that would run the FP8 body is
        // refused by the ledger's row, and =off (the served route) is accepted.
        let toml = sparkflash_model::profiles::text("glm53_flash").expect("the GLM profile");
        let ledger = sparkflash_model::ledger::named("glm").expect("the GLM ledger");
        let switched = |value: &str| {
            let mut profile = sparkflash_model::ModelProfile::from_toml(toml).expect("the profile");
            profile
                .apply_env(|name| (name == "SPARKFLASH_DECODE_MMA").then(|| value.to_owned()))
                .expect("the switch parses");
            profile
        };
        let error = ledger
            .refuse_profile(&switched("on"))
            .expect_err("version 3 does not run the tile's few-row body");
        assert!(error.contains("GLM"), "{error}");
        let carried = sparkflash_model::ModelProfile::from_toml(toml).expect("the profile");
        assert_eq!(carried.decode.tensor_cores, None);
        ledger
            .refuse_profile(&carried)
            .expect("the carried profile serves");
        ledger
            .refuse_profile(&switched("off"))
            .expect("off is the served route");
    }

    #[test]
    fn every_released_config_names_its_own_release() {
        for (config, expected) in [
            (DEEPSEEK, "deepseek-ai/DeepSeek-V4.1-Flash"),
            (QWEN, "nvidia/Qwen3.8-Flash-Next-NVFP4"),
            (GLM, "zai-org/GLM-5.3-Flash"),
            (DORY, "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"),
            (INKLING, "thinkingmachines/Inkling-2-Small"),
        ] {
            assert_eq!(release_of(config), Some(expected));
        }
    }

    #[test]
    fn a_flat_text_only_qwen_checkpoint_names_the_qwen_release() {
        // The released text-only Qwen writes the language configuration at the document root
        // and names itself `qwen4_exp_text`: the family folds to Qwen3.8's.
        let nested: serde_json::Value = serde_json::from_str(QWEN).expect("the Qwen config");
        let mut flat = nested["text_config"].clone();
        flat["model_type"] = serde_json::json!("qwen4_exp_text");
        flat["architectures"] = serde_json::json!(["Qwen4ExpTextForCausalLM"]);
        for key in [
            "tie_word_embeddings",
            "image_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
            // The quantizer is what tells Qwen3.8's two releases apart.
            "quantization_config",
        ] {
            flat[key] = nested[key].clone();
        }
        assert_eq!(
            release_of(&flat.to_string()),
            Some("nvidia/Qwen3.8-Flash-Next-NVFP4")
        );
        // The family names neither of its two releases (doc 11 defect 6).
        assert!(sparkflash_model::find_model("qwen4_exp_text").is_none());
    }

    #[test]
    fn only_the_deepseek_layout_states_the_host_reference() {
        for model in sparkflash_model::release_cards().iter() {
            for id in [model.id.as_str(), model.weights_id.as_str()] {
                let layout = sparkflash_model::layout::of_release(id)
                    .unwrap_or_else(|| panic!("the registry id {id} names no layout"));
                assert_eq!(
                    layout.host_reference,
                    model.id == "deepseek-ai/DeepSeek-V4.1-Flash",
                    "{id}"
                );
            }
        }
        assert!(sparkflash_model::layout::of_release("example/no-arm").is_none());
        let dory =
            sparkflash_model::layout::of_release("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16")
                .expect("Dory's layout");
        assert_eq!(dory.schedule, Schedule::Recurrence);
        // Without a Dory cubin the recurrence opens its CPU host reference, which needs no image.
        if !sparkflash_model_dory::DoryDeviceBackend::available() {
            let dory = Architecture::from_json(DORY).expect("the Dory config");
            assert!(recurrent_missing_parts(&dory).is_empty());
        }
    }

    #[cfg(feature = "tp4-serve")]
    #[test]
    fn a_host_twin_group_on_a_description_it_does_not_open_is_refused_by_name() {
        let directory = tempfile::tempdir().expect("a temporary checkpoint");
        std::fs::write(directory.path().join(CHECKPOINT_CONFIG_NAME), GLM).expect("write");
        let shown = directory.path().display().to_string();
        let mut cli = args(&[
            "--checkpoint",
            shown.as_str(),
            "--tp4-rank",
            "0",
            "--tp4-world-size",
            "4",
        ]);
        let error = walk(&mut cli, directory.path()).expect_err("the host twin does not open GLM");
        assert!(error.contains("--tp4-device DIR"), "{error}");
    }

    #[test]
    fn every_profiled_layout_opens_a_group_at_world_two() {
        for (config, stem) in [
            (DEEPSEEK, "deepseek_v41_flash"),
            (QWEN, "qwen38_flash_next_nvfp4"),
            (QWEN36_FP8, "qwen36"),
            (QWEN4, "qwen4"),
            (GLM, "glm53_flash"),
            (DORY, "dory"),
            (INKLING, "inkling"),
        ] {
            let architecture = Architecture::from_json(config).expect("the released config");
            let layout = sparkflash_model::layout::matching(&architecture)
                .expect("the layouts load")
                .unwrap_or_else(|| panic!("{stem} has no layout"));
            assert!(layout.profile.is_some(), "{stem} names no profile");
            // World 2 is a group the plan can lay out for every profiled layout.
            let plan = EnginePlan::for_architecture(architecture, Target::Sm121, 2, 0)
                .unwrap_or_else(|error| panic!("{stem} at TP2: {error}"));
            assert!(plan.boot_summary().contains("TP0/2"), "{stem}");
        }
    }

    #[test]
    fn missing_parts_needs_an_image_this_build_can_load() {
        let architecture = Architecture::from_json(DEEPSEEK).expect("the config");
        // The catalogue carries every part; a part only DeepSeek's run-time image implements is
        // not loadable unless its cubin directory is configured.
        assert!(sparkflash_ops::parts::missing(&architecture, Target::Sm121).is_empty());
        if std::env::var_os(sparkflash_ops::parts::CUBIN_DIR_ENV).is_none() {
            let missing = sparkflash_ops::parts::missing_loadable(&architecture, Target::Sm121);
            assert!(
                missing.contains(&sparkflash_model::Part::Csa2Compression),
                "{missing:?}"
            );
        }
    }

    /// Qwen3.6's released FP8 document plans at one rank on the base: the routed experts stay
    /// FP8 and the one rank holds the whole expert (doc 11 C2b serves it as a group of one).
    #[test]
    fn the_released_qwen36_fp8_plans_at_one_rank() {
        let architecture = Architecture::from_json(QWEN36_FP8).expect("the released config");
        let plan = EnginePlan::for_architecture(architecture, Target::Sm121, 1, 0)
            .unwrap_or_else(|error| panic!("Qwen3.6 FP8 TP1: {error}"));
        assert_eq!(
            plan.precision().experts,
            sparkflash_ops::plan::Precision::Fp8E4M3
        );
        let moe = plan
            .requirements()
            .find(|requirement| requirement.part == sparkflash_model::Part::Moe)
            .expect("a Qwen3.6 MoE requirement");
        assert_eq!(moe.geometry.intermediate, 512, "TP1 holds the whole expert");
    }
}
