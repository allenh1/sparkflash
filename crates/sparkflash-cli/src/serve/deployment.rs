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

//! The deployment: how one checkpoint is served, settled once (doc 11 S1b and S1c, D227).
//!
//! [scan] reads the weights the operator named (`--checkpoint`, or a `--model` id through the hub
//! cache: both reach the same scan) and the group flags, and settles the [Walk]. Every flag
//! check after it and the one dispatch in `run` read the walk; nothing else routes a serve.
//!
//! The one release that leaves the base is the one whose layout states the recurrence schedule
//! ([recurrent]); its crate serves it unchanged (D172). That check is here and nowhere else.

use std::path::{Path, PathBuf};

use sparkflash_model::{Architecture, Schedule, Target};
use sparkflash_ops::engine_plan::EnginePlan;

use super::{CHECKPOINT_CONFIG_NAME, ServeArgs, dynamic, no_weights_message, pack};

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
    /// The layout states the recurrence schedule: the release's own crate serves it (D172).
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
    /// D232), which the numerics registry holds the served id to. None for a synthetic serve, a
    /// checkpoint with no configuration, and one no layout describes.
    pub(crate) description: Option<String>,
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

/// The profile the layout matching `architecture` names, and the fingerprint of the
/// description it reads from `root` (D232).
fn layout_facts(
    architecture: &Architecture,
    root: &serde_json::Value,
) -> Result<(Option<String>, Option<String>), String> {
    let Some(layout) =
        sparkflash_model::layout::matching(architecture).map_err(|error| error.to_string())?
    else {
        return Ok((None, None));
    };
    let description = layout
        .description_fingerprint(root)
        .map_err(|error| error.to_string())?;
    Ok((layout.profile, Some(description)))
}

/// Whether `architecture`'s layout states the recurrence schedule: the one check that hands a
/// release to its own crate (D172, D227). No family name is compared.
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
/// its layout does not tell apart (D199), a configuration that is not an architecture, parts this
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
            && !pack::Pack::named(model).is_some_and(pack::Pack::is_reference)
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
                .unwrap_or_else(|| sparkflash_model::descriptor::DEFAULT_MODEL_ID.to_owned()),
            description: None,
        });
    }
    let directory = match cli.checkpoint.as_deref() {
        Some(path) => pack::checkpoint_directory(path),
        None => {
            let directory = match cli.model.as_deref() {
                Some(model) => cached(hub, &dynamic::served_id_for(model))?,
                None => hub(&dynamic::served_id_for(
                    sparkflash_model::descriptor::DEFAULT_MODEL_ID,
                ))
                .ok_or_else(no_weights_message)?,
            };
            cli.checkpoint = Some(directory.clone());
            directory
        }
    };
    let (walk, profile, description) = walk(cli, &directory)?;
    let served_id = cli
        .served_model_name
        .clone()
        .unwrap_or_else(|| dynamic::directory_id(&directory));
    Ok(Deployment {
        directory: Some(directory),
        walk,
        profile,
        served_id,
        description,
    })
}

/// The walk of the checkpoint at `directory`, read from its own documents, with its layout's
/// profile and description fingerprint.
fn walk(
    cli: &mut ServeArgs,
    directory: &Path,
) -> Result<(Walk, Option<String>, Option<String>), String> {
    let config = directory.join(CHECKPOINT_CONFIG_NAME);
    let Ok(text) = std::fs::read_to_string(&config) else {
        // No configuration: the base's own engine reads what it can and names what it lacks.
        return Ok((
            Walk::Base {
                host_reference: true,
            },
            Some(sparkflash_model::profiles::REFERENCE.to_owned()),
            None,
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
    let (profile, description) = layout_facts(&architecture, &root)?;
    Ok((walk, profile, description))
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
    // here, before anything serves it under the wrong one (D199).
    let release = pack::Pack::detect_checked(directory)
        .map_err(|error| format!("--checkpoint {shown}: {error}"))?;
    if recurrent(architecture)? {
        let missing = pack::Pack::missing_parts(directory);
        if !missing.is_empty() {
            let names: Vec<String> = missing.iter().map(ToString::to_string).collect();
            return Err(format!(
                "--checkpoint {shown} names parts this build does not carry for sm121: {}",
                names.join(", ")
            ));
        }
        if cli.model.is_none() {
            cli.model = Some(match release {
                Some(release) => release.model_id().to_owned(),
                None => dynamic::directory_id(directory),
            });
        }
        return Ok(Walk::Recurrence);
    }
    let group = group(cli);
    match release {
        // The base's own family: its host reference opens the description, and a fine-tune keeps
        // the id it was asked for.
        Some(release) if release.is_reference() => Ok(Walk::Base {
            host_reference: true,
        }),
        Some(release) => {
            if group.is_none() {
                return Err(format!(
                    "--checkpoint {shown}: {} serves on the base as a device group; pass \
                     --tp4-rank and --tp4-world-size (--tp4-rank 0 --tp4-world-size 1 for one \
                     rank), or launch it with scripts/serve-four-node.sh",
                    release.model_id()
                ));
            }
            cli.model = None;
            Ok(Walk::Base {
                host_reference: false,
            })
        }
        // No release names it: the base takes it when its layout opens there (doc 09 D139, doc
        // 11 C3a), else the generic host backend, which says why. Every rank parses these
        // arguments, so each registers the same derived layout before it reads a weight.
        None => match dynamic::novel_route(directory, text, architecture, group)? {
            dynamic::NovelRoute::Base => {
                cli.model = None;
                Ok(Walk::Base {
                    host_reference: false,
                })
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
                Ok(Walk::Host(reason))
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    const GLM: &str = include_str!("../../../../models/configs/glm53_flash.hf.json");
    const DORY: &str = include_str!(
        "../../../sparkflash-model-dory/config/nvidia_nemotron_labs_dory1_0_4b_bf16.hf.json"
    );
    const DEEPSEEK: &str = include_str!(
        "../../../sparkflash-model-deepseek-v41/config/deepseek_v41_flash.released.json"
    );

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
        let group: &[&str] = &["--tp4-rank", "0", "--tp4-world-size", "1"];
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
        assert_eq!(
            synthetic.served_id,
            sparkflash_model::descriptor::DEFAULT_MODEL_ID
        );
    }
}
