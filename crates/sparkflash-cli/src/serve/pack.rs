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

//! `sparkflash serve --model ID`: what a registry name or a checkpoint selects.
//!
//! A [`Pack`] is a registry descriptor and the route its [sparkflash_model::Arm] states: the V4.1
//! reference path, the base's engine (every released family but Dory, from its own description),
//! or the dynamic path. No release brings an arm crate of its own any more (doc 11 C2b), so this
//! module holds the lookups the serve options and the dynamic path share, the carried profiles,
//! and [`serve_backend`], the generic host driver every [`ModelBackend`] is served behind. A flag
//! the path would not apply is refused when the options are parsed ([`Pack::unapplied`]), not
//! accepted and ignored.

use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use sparkflash_api::engine::InferenceEngine as ApiInferenceEngine;
use sparkflash_api::reply::Reply;
use sparkflash_kernels::images::CUDA_ARCH;
use sparkflash_model::numerics::ConfigKey;
use sparkflash_model::{ModelBackend, ModelDescriptor, PromptCodec, SamplingPolicy};
#[cfg(test)]
use sparkflash_model::{ModelProfile, Target};

use super::{CHECKPOINT_CONFIG_NAME, ServeOptions, serve_with_seam};

/// The default DeepSeek arm's carried profile, which its boot reads as every release's is read.
pub(super) const DEEPSEEK_PROFILE_TOML: &str =
    include_str!("../../../sparkflash-model-deepseek-v41/config/deepseek_v41_flash.toml");

/// The carried profile of the Dory host-reference arm.
#[cfg(test)]
pub(super) const DORY_PROFILE_TOML: &str =
    include_str!("../../../sparkflash-model-dory/config/dory1_0_4b_bf16.toml");

/// The carried profile the release a checkpoint describes serves, when this build carries one.
///
/// A dynamic checkpoint whose `model_type` names a released family still reads that release's
/// typed profile; a novel family gets `ModelProfile::default()` plus the declared environment
/// overrides, which is the documented fallback (issue #17 step 2.2). A family with two releases (Qwen3.8's NVFP4 and FP8 checkpoints) names each by its layout
/// (D199), so a reader with the architecture in hand asks here rather than by family, which
/// would answer the family's first release for both.
///
/// # Errors
/// A family with releases whose layout matches none of them ([sparkflash_model::arm_for]).
pub(super) fn profile_toml_for(
    architecture: &sparkflash_model::Architecture,
) -> Result<Option<&'static str>, String> {
    Ok(sparkflash_model::arm_for(architecture)?.and_then(|arm| arm.profile_toml()))
}

/// How a pack's process is served: the route its [sparkflash_model::Arm] states in its
/// [sparkflash_model::Source].
pub(super) use sparkflash_model::Route;

/// The packs the model registry knows, including the default DeepSeek arm.
///
/// A pack is a registry descriptor and the [sparkflash_model::Arm] that answers for its weights;
/// every id, weights selector, model type, label, context and vocabulary is read from
/// [sparkflash_model::MODELS] and [sparkflash_model::ARMS], never from a second table. A new
/// family is an entry there, not a variant here.
#[derive(Clone, Copy)]
pub(super) struct Pack {
    descriptor: &'static ModelDescriptor,
    route: Route,
}

impl std::fmt::Debug for Pack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pack")
            .field("model", &self.model_id())
            .field("route", &self.route)
            .finish()
    }
}

impl PartialEq for Pack {
    fn eq(&self, other: &Self) -> bool {
        self.descriptor.weights_id == other.descriptor.weights_id
    }
}

impl Eq for Pack {}

impl Pack {
    /// This pack's descriptor in [sparkflash_model::MODELS].
    #[cfg(test)]
    pub(super) fn descriptor(self) -> &'static ModelDescriptor {
        self.descriptor
    }

    /// The [sparkflash_model::Arm] entry that answers for this pack's weights.
    #[cfg(test)]
    pub(super) fn arm(self) -> &'static dyn sparkflash_model::Arm {
        sparkflash_model::arm_for_weights(&self.descriptor.weights_id)
            .expect("a pack's weights name an ARMS entry")
    }

    /// The serving shape this pack's descriptor has.
    #[cfg(test)]
    pub(super) fn route(self) -> Route {
        self.route
    }

    /// The pack serving a registry descriptor, or `None` for a weights selector with no arm.
    fn from_descriptor(descriptor: &'static ModelDescriptor) -> Option<Self> {
        let route = sparkflash_model::arm_for_weights(&descriptor.weights_id)?
            .source()
            .route;
        Some(Self { descriptor, route })
    }

    /// The pack a checkpoint's own `config.json` names, if this build has its arm.
    ///
    /// This is what makes `--checkpoint DIR` enough: the released document names its family
    /// (`model_type`), and the registry maps that family to the identity and arm. This is not a
    /// substring scan over model names: the three carried released configs are recognized by
    /// the family their own architecture reports.
    pub(super) fn detect(directory: &Path) -> Option<Self> {
        Self::detect_checked(directory).ok().flatten()
    }

    /// [Self::detect], refusing a checkpoint whose family has more than one release when its
    /// layout does not name which one it is ([sparkflash_model::find_model_for], D199). The serve
    /// gate asks this; every later reader asks [Self::detect] of a checkpoint that passed it.
    ///
    /// # Errors
    /// As [sparkflash_model::find_model_for].
    pub(super) fn detect_checked(directory: &Path) -> Result<Option<Self>, String> {
        let path = directory.join(CHECKPOINT_CONFIG_NAME);
        let Ok(text) = std::fs::read_to_string(path) else {
            return Ok(None);
        };
        let Ok(architecture) = sparkflash_model::Architecture::from_json(&text) else {
            return Ok(None);
        };
        let Some(descriptor) = sparkflash_model::find_model_for(&architecture)? else {
            return Ok(None);
        };
        Ok(Self::from_descriptor(descriptor))
    }

    /// Whether this pack serves the registry selector `weights`.
    fn has_weights(self, weights: &str) -> bool {
        self.descriptor.weights_id == weights
    }

    /// The parts a checkpoint's own `config.json` names that this build cannot load.
    ///
    /// The model-side `Architecture` says what the checkpoint is; the ops catalogue says which
    /// image implements each part, and [sparkflash_ops::parts::missing_loadable] keeps only the
    /// parts with an image this build can actually load (an embedded image, or the DeepSeek arm's
    /// run-time cubin directory). An empty list is the whole bring-up condition.
    ///
    /// The question is about the *served* parts, not every part the document names. A family on
    /// the base opens its tower only when the catalogue builds it (D201), so a document whose only
    /// missing image is a tower's must still parse and boot. The DeepSeek pack keeps the full
    /// set, because its device arm runs the tower.
    /// A document that does not parse names no parts here; [Self::detect] already refused it.
    pub(super) fn missing_parts(directory: &Path) -> Vec<sparkflash_model::Part> {
        let path = directory.join(CHECKPOINT_CONFIG_NAME);
        let Ok(text) = std::fs::read_to_string(path) else {
            return Vec::new();
        };
        let Ok(architecture) = sparkflash_model::Architecture::from_json(&text) else {
            return Vec::new();
        };
        let served = match Self::detect(directory) {
            // Without a Dory cubin the dynamic route opens Dory's CPU host reference,
            // which needs no kernel image. With a device arm, the catalogue is the gate.
            Some(pack)
                if pack.has_weights(sparkflash_model::descriptor::DORY1_0_4B_BF16_WEIGHTS_ID)
                    && !sparkflash_model_dory::DoryDeviceBackend::available() =>
            {
                return Vec::new();
            }
            Some(pack) if pack.route == Route::Base => {
                sparkflash_ops::parts::serving_language(sparkflash_model::Target::Sm121)
            }
            Some(_) | None => sparkflash_ops::parts::serving(sparkflash_model::Target::Sm121),
        };
        sparkflash_ops::parts::missing_loadable(&architecture, sparkflash_model::Target::Sm121)
            .into_iter()
            .filter(|part| served.contains(*part))
            .collect()
    }

    /// Whether this pack is served by the V4.1 reference/TP4 engine.
    pub(super) const fn is_reference(self) -> bool {
        matches!(self.route, Route::Reference)
    }

    /// Whether this pack is another family served by that same engine from its own
    /// description, with no arm crate of its own.
    #[cfg(test)]
    pub(super) const fn is_base(self) -> bool {
        matches!(self.route, Route::Base)
    }

    /// Whether this pack is Dory1.0-4B, whose `--recurrence-rank` ring is its own path.
    #[cfg(test)]
    pub(super) fn is_dory(self) -> bool {
        self.has_weights(sparkflash_model::descriptor::DORY1_0_4B_BF16_WEIGHTS_ID)
    }

    /// The served id of this pack.
    pub(super) fn model_id(self) -> &'static str {
        self.descriptor.id.as_str()
    }

    /// The context one sequence of this arm allocates when the operator gave no `--context`.
    ///
    /// It is the arm's own default from the registry, not another model's: the `--tp4-rank`
    /// group used to take GLM's window whatever arm it served.
    pub(super) fn default_context(self) -> usize {
        self.descriptor.context_tokens
    }

    /// The pack `model` names: a registry model id, weights id, family or id leaf, in any case.
    pub(super) fn named(model: &str) -> Option<Self> {
        let descriptor = sparkflash_model::find_model(model)?;
        Self::from_descriptor(descriptor)
    }
}

/// The directory a checkpoint path names: the path itself, or the directory holding the file.
///
/// The rule is the rank seam's ([sparkflash_serve::tp4::checkpoint_directory]), because an arm's
/// rank opener resolves the same path the single-node arm does.
pub(super) use sparkflash_serve::tp4::checkpoint_directory;

/// Serves `backend` behind the generic host driver ([`sparkflash_serve::HostDriver`]): one
/// session a concurrent request, read as `reply` (its format's layer over the driver, or the
/// router's DSML parser), and the numerics key of a group of `world` ranks. Every route
/// that serves a [`ModelBackend`] serves it here, on one node or as rank 0 of a
/// group's fused lanes; `banner` announces what is served and `descriptor` is what `/v1/models`
/// names.
// One argument a piece of the boot line and its driver: keep the call sites shaped like the
// serving surface rather than packing them into a struct no caller reuses.
#[allow(clippy::too_many_arguments)]
pub(super) fn serve_backend(
    options: &ServeOptions,
    backend: Box<dyn ModelBackend>,
    descriptor: ModelDescriptor,
    seam: Arc<dyn PromptCodec>,
    max_tokens: usize,
    world: usize,
    reply: Reply,
    sampling: Arc<SamplingPolicy>,
    banner: &str,
    concurrency: usize,
) -> Result<ExitCode, String> {
    super::kv_pool::check_bound(options)?;
    let driver = sparkflash_serve::HostDriver::start(
        backend,
        Arc::clone(&seam),
        sparkflash_serve::HostOptions {
            max_tokens,
            concurrency,
            ..sparkflash_serve::HostOptions::default()
        }
        .with_env()?,
    )?;
    let metrics = driver.metrics();
    println!("{banner}");
    let driver: Arc<dyn ApiInferenceEngine> = Arc::new(driver);
    let numerics = ConfigKey::tp(descriptor.id.clone(), world, options.numerics, CUDA_ARCH);
    Ok(serve_with_seam(
        driver, metrics, seam, None, options, descriptor, numerics, reply, sampling,
    ))
}

#[cfg(test)]
mod tests {
    use sparkflash_model::{Glm, Qwen36, QwenFp8};
    use sparkflash_ops::engine_plan::EnginePlan;

    use super::*;

    /// The profile a release carries.
    /// GLM's carried profile. The arm's [Release] impl is gone (it serves on the base), so the
    /// tests that read its settings read the document the arm itself carries.
    const GLM_PROFILE_TOML: &str = include_str!("../../../../models/profiles/glm53_flash.toml");
    /// Inkling's carried profile, read from the document its arm carries for the same reason
    /// (its crate is gone; the family serves on the base).
    const INKLING_PROFILE_TOML: &str =
        include_str!("../../../../models/profiles/inkling2_small.toml");
    /// Inkling's released description and its quantization groups.
    const INKLING_CONFIG: &str = include_str!("../../../../models/configs/inkling2_small.hf.json");
    const INKLING_QUANT: &str =
        include_str!("../../../../models/configs/inkling2_small.hf_quant.json");

    /// Qwen3.6's carried profile, which its release serves on the base.
    fn qwen36_toml() -> &'static str {
        sparkflash_model::Arm::profile_toml(&Qwen36).expect("the Qwen3.6 profile")
    }

    /// Qwen3.8-Flash-Next's profile, which both of its releases serve on the base.
    fn qwen_toml() -> &'static str {
        sparkflash_model::Arm::profile_toml(&sparkflash_model::Qwen).expect("the Qwen profile")
    }

    const GLM_CONFIG: &str = include_str!("../../../../models/configs/glm53_flash.hf.json");
    const QWEN_CONFIG: &str =
        include_str!("../../../../models/configs/qwen38_flash_next_nvfp4.hf.json");
    const QWEN4_CONFIG: &str = include_str!("../../../../models/configs/qwen4_35b_a3b_fp8.hf.json");
    const DEEPSEEK_CONFIG: &str = include_str!(
        "../../../sparkflash-model-deepseek-v41/config/deepseek_v41_flash.released.json"
    );
    #[test]
    fn the_arms_table_carries_the_same_profile_as_the_pack() {
        // Every route reads the release the checkpoint's layout names (D199): each release of a family serves its own
        // registration's profile, and a family of one release reads that release's.
        let profile_of = |config: &str| {
            let architecture =
                sparkflash_model::Architecture::from_json(config).expect("the released config");
            profile_toml_for(&architecture).expect("the release is named")
        };
        assert_eq!(
            profile_of(QWEN_CONFIG),
            sparkflash_model::Arm::profile_toml(&sparkflash_model::Qwen)
        );
        assert_eq!(
            profile_of(include_str!(
                "../../../../models/configs/qwen38_flash_next_fp8.hf.json"
            )),
            sparkflash_model::Arm::profile_toml(&QwenFp8)
        );
        assert_eq!(profile_of(DEEPSEEK_CONFIG), Some(DEEPSEEK_PROFILE_TOML));
        assert_eq!(
            profile_of(include_str!(
                "../../../../models/configs/glm53_flash.hf.json"
            )),
            Some(GLM_PROFILE_TOML)
        );
        for (family, toml) in [
            ("qwen3_5_moe", qwen36_toml()),
            ("dory", DORY_PROFILE_TOML),
            ("inkling2", INKLING_PROFILE_TOML),
        ] {
            assert_eq!(
                sparkflash_model::arm_for_family(family).and_then(|arm| arm.profile_toml()),
                Some(toml),
                "{family} moved out of ARMS"
            );
        }
        assert!(sparkflash_model::arm_for_family("a_dynamic_family").is_none());
    }

    #[test]
    fn every_carried_profile_parses_and_keeps_its_registry_identity() {
        for (name, toml) in [
            ("DeepSeek-V4.1-Flash", DEEPSEEK_PROFILE_TOML),
            ("Qwen3.8-Flash-Next", qwen_toml()),
            ("GLM-5.3-Flash", GLM_PROFILE_TOML),
            ("Dory1.0-4B", DORY_PROFILE_TOML),
        ] {
            let profile = ModelProfile::from_toml(toml)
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
            // the comparison folds punctuation out rather than forcing one spelling into an arm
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
        let carried = ModelProfile::from_toml(qwen_toml()).expect("the carried profile");
        assert_eq!(carried.prefill.chunk, Some(8192));
        // The block drafter's whole width: seven drafts, with the adaptive policy choosing how
        // many of them a step verifies (the measured table is beside the setting).
        assert_eq!(carried.speculation.depth, Some(7));
        let mut overridden = carried.clone();
        overridden
            .apply_env(|name| match name {
                "SPARKFLASH_QWEN4_PREFILL_CHUNK" => Some("2048".to_owned()),
                "SPARKFLASH_DRAFT_DEPTH" => Some("5".to_owned()),
                _ => None,
            })
            .expect("an environment override is valid");
        assert_eq!(overridden.prefill.chunk, Some(2048));
        assert_eq!(overridden.speculation.depth, Some(5));
    }

    #[test]
    fn glm_refuses_tensor_core_decode_where_its_profile_is_read() {
        // Version 3's token row is the tiled row GEMV, so the switch that would run the FP8 body
        // is refused with that row's reason.
        let mut profile =
            sparkflash_model::ModelProfile::from_toml(GLM_PROFILE_TOML).expect("the profile");
        let error = profile
            .apply_env(|name| match name {
                "SPARKFLASH_DECODE_MMA" => Some("on".to_owned()),
                _ => None,
            })
            .map_err(|error| error.to_string())
            .and_then(|()| {
                sparkflash_model::arms::check_profile(&Glm, &profile)
                    .map_err(|error| error.to_string())
            })
            .expect_err("version 3 does not run the tile's few-row body");
        assert!(error.contains("row GEMV"), "{error}");
        // The carried profile leaves the field unset, and the code default is the GEMV; =off is
        // the same route and is accepted.
        let carried = sparkflash_model::ModelProfile::from_toml(GLM_PROFILE_TOML)
            .expect("the carried GLM profile boots");
        assert_eq!(carried.decode.tensor_cores, None);
        let mut off = sparkflash_model::ModelProfile::from_toml(GLM_PROFILE_TOML)
            .expect("the carried GLM profile");
        off.apply_env(|name| match name {
            "SPARKFLASH_DECODE_MMA" => Some("off".to_owned()),
            _ => None,
        })
        .expect("off is the served route");
        sparkflash_model::arms::check_profile(&Glm, &off).expect("off is the served route");
    }

    #[test]
    fn every_released_config_is_detected_by_its_own_family() {
        for (config, expected) in [
            (
                DEEPSEEK_CONFIG,
                sparkflash_model::descriptor::DEFAULT_MODEL_ID,
            ),
            (
                QWEN_CONFIG,
                sparkflash_model::descriptor::QWEN38_FLASH_NEXT_ID,
            ),
            (GLM_CONFIG, sparkflash_model::descriptor::GLM53_FLASH_ID),
        ] {
            let directory = tempfile::tempdir().expect("a temporary checkpoint");
            std::fs::write(directory.path().join(CHECKPOINT_CONFIG_NAME), config)
                .expect("the carried config is written");
            assert_eq!(
                Pack::detect(directory.path()).map(Pack::model_id),
                Some(expected)
            );
        }
    }

    #[test]
    fn a_flat_text_only_qwen_checkpoint_detects_as_the_qwen_pack() {
        // The released text-only Qwen writes the language configuration at the document root
        // and names itself `qwen4_exp_text`. Detection must fold that alias to the Qwen arm,
        // otherwise ServeOptions::parse gates it against the host part set and refuses it
        // before the Qwen dispatch can run.
        let nested: serde_json::Value = serde_json::from_str(QWEN_CONFIG).expect("the Qwen config");
        let mut flat = nested["text_config"].clone();
        flat["model_type"] = serde_json::json!("qwen4_exp_text");
        flat["architectures"] = serde_json::json!(["Qwen4ExpTextForCausalLM"]);
        flat["tie_word_embeddings"] = nested["tie_word_embeddings"].clone();
        flat["image_token_id"] = nested["image_token_id"].clone();
        flat["vision_start_token_id"] = nested["vision_start_token_id"].clone();
        flat["vision_end_token_id"] = nested["vision_end_token_id"].clone();
        // The quantizer is what tells Qwen3.8's two releases apart (D199): a text-only checkpoint
        // carries it at the root as the nested one does.
        flat["quantization_config"] = nested["quantization_config"].clone();
        let directory = tempfile::tempdir().expect("a temporary checkpoint");
        std::fs::write(
            directory.path().join(CHECKPOINT_CONFIG_NAME),
            flat.to_string(),
        )
        .expect("the text-only config is written");
        assert_eq!(
            Pack::detect_checked(directory.path())
                .expect("the text-only config names one release")
                .map(Pack::model_id),
            Some(sparkflash_model::descriptor::QWEN38_FLASH_NEXT_ID)
        );
        assert_eq!(
            Pack::named("qwen4_exp_text").map(Pack::model_id),
            Some(sparkflash_model::descriptor::QWEN38_FLASH_NEXT_ID)
        );
    }

    #[test]
    fn a_dory_checkpoint_detects_as_the_dynamic_host_pack() {
        const CONFIG: &str = include_str!(
            "../../../sparkflash-model-dory/config/nvidia_nemotron_labs_dory1_0_4b_bf16.hf.json"
        );
        let directory = tempfile::tempdir().expect("a temporary checkpoint");
        std::fs::write(directory.path().join(CHECKPOINT_CONFIG_NAME), CONFIG)
            .expect("the Dory config is written");
        assert_eq!(
            Pack::detect(directory.path()).map(Pack::model_id),
            Some(sparkflash_model::descriptor::DORY1_0_4B_BF16_ID)
        );
        assert_eq!(
            Pack::named(sparkflash_model::descriptor::DORY1_0_4B_BF16_ID)
                .expect("Dory is a pack")
                .route(),
            Route::Dynamic
        );
        assert!(Pack::missing_parts(directory.path()).is_empty());
    }

    /// An Inkling checkpoint detects as its family, which serves on the base, so `ServeOptions::parse` keeps `--model` unset and the run takes the base's path with the
    /// checkpoint's own description (the base's boot plan check gates its parts).
    #[test]
    fn an_inkling_checkpoint_detects_as_a_base_family() {
        let directory = tempfile::tempdir().expect("a temporary checkpoint");
        std::fs::write(
            directory.path().join(CHECKPOINT_CONFIG_NAME),
            INKLING_CONFIG,
        )
        .expect("the released config is written");
        std::fs::write(directory.path().join("hf_quant_config.json"), INKLING_QUANT)
            .expect("the quant groups are written");
        let pack = Pack::detect(directory.path()).expect("Inkling is detected");
        assert_eq!(
            pack.model_id(),
            sparkflash_model::descriptor::INKLING2_SMALL_ID
        );
        assert!(pack.is_base());
    }

    #[test]
    fn every_registry_id_names_its_pack_or_the_dynamic_host() {
        for model in sparkflash_model::MODELS.iter() {
            for id in [model.id.as_str(), model.weights_id.as_str()] {
                let pack =
                    Pack::named(id).unwrap_or_else(|| panic!("the registry id {id} names no pack"));
                assert_eq!(pack.model_id(), model.id);
                assert_eq!(pack.descriptor().weights_id, model.weights_id);
            }
        }
        // Qwen3.6-35B-A3B FP8 serves on the base over the Qwen3.5-MoE family (doc 11 C2b).
        assert_eq!(
            Pack::named(sparkflash_model::descriptor::QWEN36_FLASH_35B_A3B_FP8_ID)
                .map(Pack::model_id),
            Some(sparkflash_model::descriptor::QWEN36_FLASH_35B_A3B_FP8_ID)
        );
        assert_eq!(Pack::named("example/no-arm"), None);
    }

    #[test]
    fn every_carried_arm_opens_a_group_at_world_two() {
        const QWEN36_FP8: &str =
            include_str!("../../../sparkflash-model/config/qwen36_flash_35b_a3b_fp8.hf.json");
        const DORY: &str = include_str!(
            "../../../sparkflash-model-dory/config/nvidia_nemotron_labs_dory1_0_4b_bf16.hf.json"
        );
        for arm in sparkflash_model::ARMS
            .iter()
            .filter(|arm| arm.profile_toml().is_some())
        {
            let pack =
                Pack::named(arm.model_id()).unwrap_or_else(|| panic!("{} names no pack", arm.id()));
            assert_eq!(pack.model_id(), arm.model_id());
            let architecture = match arm.id() {
                "DeepSeek" => sparkflash_model::Architecture::from_json(DEEPSEEK_CONFIG),
                "Qwen" | "Qwen (FP8)" => sparkflash_model::Architecture::from_json(QWEN_CONFIG),
                "Qwen3.6 (FP8)" => sparkflash_model::Architecture::from_json(QWEN36_FP8),
                "Qwen4 (FP8)" => sparkflash_model::Architecture::from_json(QWEN4_CONFIG),
                "GLM" => sparkflash_model::Architecture::from_json(GLM_CONFIG),
                "Dory" => sparkflash_model::Architecture::from_json(DORY),
                "Inkling" => sparkflash_model::Architecture::from_json(INKLING_CONFIG),
                other => panic!("{other} has a carried profile but no config in this test"),
            }
            .unwrap_or_else(|error| panic!("{}: {error}", arm.id()));
            // World 2 is a group the plan can lay out for every carried arm. The device open is
            // the arm's own; this is the construction the group's lanes stand on.
            let plan = EnginePlan::for_architecture(architecture, Target::Sm121, 2, 0)
                .unwrap_or_else(|error| panic!("{} at TP2: {error}", arm.id()));
            assert!(
                plan.boot_summary().contains("TP0/2"),
                "{}: {}",
                arm.id(),
                plan.boot_summary()
            );
            match pack.route() {
                Route::Reference => assert!(pack.is_reference(), "{}", arm.id()),
                Route::Base => assert!(pack.is_base(), "{}", arm.id()),
                Route::Dynamic => assert!(pack.is_dory(), "{}", arm.id()),
            }
        }
    }

    #[test]
    fn missing_parts_needs_an_image_this_build_can_load() {
        let directory = tempfile::tempdir().expect("a temporary checkpoint");
        std::fs::write(
            directory.path().join(CHECKPOINT_CONFIG_NAME),
            DEEPSEEK_CONFIG,
        )
        .expect("the carried config is written");
        let missing = Pack::missing_parts(directory.path());
        // The DeepSeek image is loaded from SPARKFLASH_CUBINS at run time. Unless that directory
        // is configured, a part only DeepSeek implements cannot be loaded, and the catalogue's
        // answer (which accepts any catalogued image) must not hide it.
        let discovered = sparkflash_ops::parts::missing(
            &sparkflash_model::Architecture::from_json(DEEPSEEK_CONFIG).expect("the config"),
            sparkflash_model::Target::Sm121,
        );
        assert!(discovered.is_empty(), "the catalogue carries the parts");
        if std::env::var_os(sparkflash_ops::parts::CUBIN_DIR_ENV).is_none() {
            assert!(
                missing.contains(&sparkflash_model::Part::Csa2Compression),
                "a run-time-only image is not loadable without its cubin directory: {missing:?}"
            );
        }
    }

    /// Qwen3.6's released FP8 document plans at one rank on the base: the routed experts stay
    /// FP8 and the one rank holds the whole expert (doc 11 C2b serves it as a group of one).
    #[test]
    fn the_released_qwen36_fp8_plans_at_one_rank() {
        const QWEN36_FP8: &str =
            include_str!("../../../sparkflash-model/config/qwen36_flash_35b_a3b_fp8.hf.json");
        let architecture =
            sparkflash_model::Architecture::from_json(QWEN36_FP8).expect("the released config");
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
