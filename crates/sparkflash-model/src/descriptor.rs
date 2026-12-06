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

//! Model descriptors and the compile-time registry.

use std::sync::LazyLock;

use crate::capabilities::Capabilities;

/// The canonical id of the released V4.1-Flash checkpoint: the reference engine's release.
pub const DEFAULT_MODEL_ID: &str = "deepseek-ai/DeepSeek-V4.1-Flash";

/// The control-plane weight selector for the released V4.1-Flash checkpoint.
pub const DEFAULT_WEIGHTS_ID: &str = "deepseek-v4.1-flash";

// The release constants below are read by the control plane's tables and the arm ledger, which
// S2b and S5 delete (doc 11); each equals its shipped layout's `[release]` value
// (`every_release_constant_is_its_layouts_value`), and goes with its last reader.

/// The served id of the NVIDIA NVFP4 Qwen3.8-Flash-Next checkpoint.
pub const QWEN38_FLASH_NEXT_ID: &str = "nvidia/Qwen3.8-Flash-Next-NVFP4";

/// The control-plane weight selector for the Qwen3.8-Flash-Next checkpoint.
pub const QWEN38_FLASH_NEXT_WEIGHTS_ID: &str = "qwen3.8-flash-next-nvfp4";

/// The served id of the official Qwen3.8-Flash-Next FP8 checkpoint.
pub const QWEN38_FLASH_NEXT_FP8_ID: &str = "Qwen/Qwen3.8-Flash-Next-FP8";

/// The control-plane weight selector for the official FP8 checkpoint.
pub const QWEN38_FLASH_NEXT_FP8_WEIGHTS_ID: &str = "qwen3.8-flash-next-fp8";

/// The context window of the released Qwen3.8-Flash-Next checkpoint.
pub const QWEN38_CONTEXT_TOKENS: usize = 262_144;

/// The served id of the official Qwen3.6-35B-A3B FP8 checkpoint.
pub const QWEN36_FLASH_35B_A3B_FP8_ID: &str = "Qwen/Qwen3.6-35B-A3B-FP8";

/// The control-plane weight selector for Qwen3.6-35B-A3B (FP8).
pub const QWEN36_FLASH_35B_A3B_FP8_WEIGHTS_ID: &str = "qwen3.6-35b-a3b-fp8";

/// The context window of Qwen3.6-35B-A3B.
pub const QWEN36_CONTEXT_TOKENS: usize = 262_144;

/// The served id of the official Qwen4-35B-A3B FP8 checkpoint.
pub const QWEN4_35B_A3B_FP8_ID: &str = "Qwen/Qwen4-35B-A3B-FP8";

/// The control-plane weight selector for Qwen4-35B-A3B (FP8).
pub const QWEN4_35B_A3B_FP8_WEIGHTS_ID: &str = "qwen4-35b-a3b-fp8";

/// The context window of Qwen4-35B-A3B (its `max_position_embeddings`).
pub const QWEN4_35B_CONTEXT_TOKENS: usize = 1_048_576;

/// The served id of the Z.ai GLM-5.3-Flash checkpoint.
pub const GLM53_FLASH_ID: &str = "zai-org/GLM-5.3-Flash";

/// The control-plane weight selector for the GLM-5.3-Flash FP8 checkpoint.
pub const GLM53_FLASH_WEIGHTS_ID: &str = "glm5.3-flash-fp8";

/// The context window of the released GLM-5.3-Flash checkpoint.
pub const GLM53_CONTEXT_TOKENS: usize = 1_048_576;

/// The served id of the NVIDIA Nemotron Labs Dory1.0-4B checkpoint.
pub const DORY1_0_4B_BF16_ID: &str = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16";

/// The control-plane weight selector for Dory1.0-4B (BF16).
pub const DORY1_0_4B_BF16_WEIGHTS_ID: &str = "dory1.0-4b-bf16";

/// The context window of the released Dory1.0-4B checkpoint.
pub const DORY1_0_4B_CONTEXT_TOKENS: usize = 262_144;

/// The served id of the Inkling-2-Small NVFP4 checkpoint.
pub const INKLING2_SMALL_ID: &str = "thinkingmachines/Inkling-2-Small";

/// The control-plane weight selector for Inkling-2-Small (NVFP4).
pub const INKLING2_SMALL_WEIGHTS_ID: &str = "inkling2-small-nvfp4";

/// The context window of the released Inkling-2-Small checkpoint.
pub const INKLING2_CONTEXT_TOKENS: usize = 1_048_576;

/// The model ids this build knows how to serve, in selector order.
///
/// Kept as a separate slice so the web control plane can expose it without constructing the
/// registry; it lists every shipped layout's `[release] weights`
/// (`registry_has_the_released_model_and_unique_selectors`).
pub const WEIGHT_IDS: &[&str] = &[
    DEFAULT_WEIGHTS_ID,
    QWEN38_FLASH_NEXT_WEIGHTS_ID,
    QWEN38_FLASH_NEXT_FP8_WEIGHTS_ID,
    QWEN36_FLASH_35B_A3B_FP8_WEIGHTS_ID,
    QWEN4_35B_A3B_FP8_WEIGHTS_ID,
    GLM53_FLASH_WEIGHTS_ID,
    DORY1_0_4B_BF16_WEIGHTS_ID,
    INKLING2_SMALL_WEIGHTS_ID,
];

/// The maximum context window of the released model.
pub const V41_CONTEXT_TOKENS: usize = 1_048_576;

/// The protocol upper bound on one request's generated tokens for the released model.
pub const V41_MAX_OUTPUT_TOKENS: usize = 393_216;

/// What one model is and what it can serve.
///
/// This is data, not a trait: every field is the checkpoint's matched layout's `[release]`, the
/// checkpoint's own `config.json`, or the id the operator serves it under (doc 11 S4, D231). The
/// descriptor deliberately does not carry weights or paths; those belong to the deployment
/// configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescriptor {
    /// The served model id, e.g. `deepseek-ai/DeepSeek-V4.1-Flash`.
    pub id: String,
    /// The model family, e.g. `deepseek-v4.1`. Used for artifact compatibility checks.
    pub family: String,
    /// The released `config.json` `model_type`, e.g. `deepseek_v41`. The control plane matches a
    /// checkpoint document on this value, so the two spellings of a family cannot drift.
    pub model_type: String,
    /// The short family label a control surface shows beside the model.
    pub label: String,
    /// The control-plane weight selector, e.g. `deepseek-v4.1-flash`.
    pub weights_id: String,
    /// The largest context this model can serve.
    pub context_tokens: usize,
    /// The protocol upper bound on one request's generated tokens.
    pub max_output_tokens: usize,
    /// The vocabulary the model scores against, as the checkpoint's `config.json` states it; None
    /// on a release's catalogue entry, which reads no checkpoint.
    pub vocab_size: Option<usize>,
    /// What the model family can do when fully loaded. An engine may narrow this (for example,
    /// a reference build without the vision tower), so the model card still asks the engine.
    pub capabilities: Capabilities,
}

impl ModelDescriptor {
    /// The card of `release`, read from the layout that states it: `model_type` is the layout's
    /// matched type, and `vocab_size` the checkpoint's when one was read.
    #[must_use]
    pub fn of_release(
        release: &crate::layout::Release,
        model_type: &str,
        vocab_size: Option<usize>,
    ) -> Self {
        let mut capabilities = if release.vision {
            Capabilities::ALL_WITH_VISION
        } else {
            Capabilities::ALL
        };
        capabilities.reasoning_effort = release.reasoning_effort;
        Self {
            id: release.id.clone(),
            family: release.family.clone(),
            model_type: model_type.to_owned(),
            label: release.label.clone(),
            weights_id: release.weights.clone(),
            context_tokens: release.context_tokens,
            max_output_tokens: release.max_output_tokens,
            vocab_size,
            capabilities,
        }
    }

    /// The released DeepSeek-V4.1-Flash descriptor: the reference engine's release.
    #[must_use]
    pub fn v41_flash() -> Self {
        default_model().clone()
    }

    /// A descriptor for any checkpoint whose shared architecture parsed, under the id it is
    /// served as.
    ///
    /// This is the dynamic path's constructor: every identity field comes from the checkpoint's
    /// own document or its matched layout's `[release]`, so a fine-tune or a previously unknown
    /// hybrid advertises what it actually is on `/v1/models`. `context` is the window the run
    /// allocated, capped by the release's window and the checkpoint's own
    /// `max_position_embeddings`; zero means neither caps it and the allocated context stands.
    ///
    /// A descriptor built here carries the release's `weights_id` when its layout states a
    /// release, and otherwise the id itself, which is what keeps a novel model honestly
    /// `unregistered` in the numerics registry (D67).
    #[must_use]
    pub fn from_architecture(
        id: impl Into<String>,
        architecture: &crate::Architecture,
        context: usize,
        capabilities: Capabilities,
    ) -> Self {
        let id = id.into();
        let release = crate::layout::matching(architecture)
            .ok()
            .flatten()
            .and_then(|layout| layout.release);
        let declared = architecture.max_position_embeddings;
        let window = match (
            release.as_ref().map(|release| release.context_tokens),
            declared,
        ) {
            (None, declared) => declared,
            (Some(release), 0) => release,
            (Some(release), declared) => release.min(declared),
        };
        let context_tokens = match (context, window) {
            (0, window) => window,
            (context, 0) => context,
            (context, window) => context.min(window),
        };
        let family = architecture.family.clone();
        // A release's family spelling is the control plane's; a novel architecture's is its own
        // `model_type`. Both are data, never a match on a list in Rust.
        Self {
            id: id.clone(),
            family: release
                .as_ref()
                .map_or_else(|| family.clone(), |release| release.family.clone()),
            model_type: canonical_model_type(&family).to_owned(),
            label: release.as_ref().map_or_else(
                || {
                    id.rsplit('/')
                        .next()
                        .unwrap_or(&id)
                        .split(['-', '_'])
                        .next()
                        .unwrap_or(&id)
                        .to_owned()
                },
                |release| release.label.clone(),
            ),
            weights_id: release
                .as_ref()
                .map_or_else(|| id.clone(), |release| release.weights.clone()),
            context_tokens,
            max_output_tokens: release
                .as_ref()
                .map_or(V41_MAX_OUTPUT_TOKENS, |release| release.max_output_tokens),
            vocab_size: Some(architecture.vocab_size),
            capabilities,
        }
    }

    /// The V4.1-Flash shape under a caller-supplied id.
    ///
    /// This is what a weight-free test or a synthetic server uses when it names a model that is
    /// not necessarily the released checkpoint. It keeps the shape but makes the advertised id
    /// match the engine, so the HTTP surface cannot answer with two different ids.
    #[must_use]
    pub fn for_id(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            ..Self::v41_flash()
        }
    }

    /// Whether this descriptor is the released V4.1-Flash model.
    #[must_use]
    pub fn is_v41_flash(&self) -> bool {
        self.weights_id == DEFAULT_WEIGHTS_ID
    }
}

/// Every release a shipped layout states, as its catalogue card (no checkpoint read).
///
/// The reference engine's release is first; the rest are in layout-file order. S2b deletes the
/// catalogue with the arm tables that read it (doc 11).
pub static MODELS: LazyLock<Vec<ModelDescriptor>> = LazyLock::new(|| {
    let set = crate::layout::LayoutSet::shipped().expect("the shipped layouts parse");
    let mut models: Vec<ModelDescriptor> = set
        .layouts()
        .iter()
        .filter_map(|layout| {
            let release = layout.release.as_ref()?;
            let model_type = layout.model_types.first()?;
            Some(ModelDescriptor::of_release(release, model_type, None))
        })
        .collect();
    models.sort_by_key(|model| model.id != DEFAULT_MODEL_ID);
    models
});

/// The default descriptor: the released V4.1-Flash.
///
/// # Panics
/// Panics only if no shipped layout states the reference release, which a test refuses.
#[must_use]
pub fn default_model() -> &'static ModelDescriptor {
    MODELS
        .iter()
        .find(|model| model.id == DEFAULT_MODEL_ID)
        .expect("a shipped layout states the reference release")
}

/// The canonical family spelling of a checkpoint's `model_type`.
///
/// A text-only release of a multimodal family names itself `<family>_text` at the document root
/// while the arm and registry descriptor are the multimodal family. Normalize that one alias
/// here so every caller (the registry lookup, pack detection, the boot plan check and the typed
/// Qwen bridge) agrees about which family the checkpoint is.
#[must_use]
pub fn canonical_model_type(model_type: &str) -> &str {
    let model_type = model_type.trim();
    if model_type.eq_ignore_ascii_case("qwen4_exp_text") {
        "qwen4_exp"
    } else if model_type.eq_ignore_ascii_case("qwen3_5_moe_text") {
        "qwen3_5_moe"
    } else if model_type.eq_ignore_ascii_case("qwen4_moe_text") {
        "qwen4_moe"
    } else {
        model_type
    }
}

/// Look up a descriptor by served id, weight selector, or the leaf of a Hugging Face id; or by
/// family or `model_type` when exactly one release has it.
///
/// Ids are matched case-insensitively, mirroring the HTTP router's `model_matches`. A family
/// with two releases (Qwen3.8's NVFP4 and FP8) names neither: the checkpoint's layout tells them
/// apart ([find_model_for]), and the first release in a list is never a guess for the other's
/// weights (doc 11 defect 6).
#[must_use]
pub fn find_model(query: &str) -> Option<&'static ModelDescriptor> {
    let query = query.trim();
    if query.is_empty() {
        return None;
    }
    let query_leaf = query.rsplit('/').next().unwrap_or(query);
    let named = MODELS.iter().find(|model| {
        query.eq_ignore_ascii_case(&model.id)
            || query.eq_ignore_ascii_case(&model.weights_id)
            || query_leaf.eq_ignore_ascii_case(model.id.rsplit('/').next().unwrap_or(&model.id))
    });
    if named.is_some() {
        return named;
    }
    let canonical = canonical_model_type(query);
    let mut kin = MODELS.iter().filter(|model| {
        query.eq_ignore_ascii_case(&model.family)
            || canonical.eq_ignore_ascii_case(&model.model_type)
    });
    let first = kin.next()?;
    kin.next().is_none().then_some(first)
}

/// The descriptor a checkpoint serves as, from its own `config.json` (D199).
///
/// A family with one release is that release. A family with more than one (Qwen3.8's NVFP4 and
/// FP8 releases share an architecture and a `model_type`) is told apart by the layout the
/// checkpoint matches, which states the release it describes (`[release] id`); the first
/// descriptor of the family is never a guess for another release's weights.
///
/// # Errors
/// A family with more than one release whose checkpoint matches no layout, a layout that names
/// no release of the family, or a layout set that does not load; each names the candidates.
pub fn find_model_for(
    architecture: &crate::Architecture,
) -> Result<Option<&'static ModelDescriptor>, String> {
    let canonical = canonical_model_type(&architecture.family);
    let candidates: Vec<&'static ModelDescriptor> = MODELS
        .iter()
        .filter(|model| canonical.eq_ignore_ascii_case(&model.model_type))
        .collect();
    if candidates.len() < 2 {
        return Ok(candidates.first().copied());
    }
    let ids = || {
        candidates
            .iter()
            .map(|model| model.id.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let layout = crate::layout::matching(architecture)
        .map_err(|error| format!("{canonical}: {error}"))?
        .ok_or_else(|| {
            format!(
                "{canonical} has more than one release ({}) and this checkpoint matches no \
                 layout that names which it is",
                ids()
            )
        })?;
    let served = layout
        .release
        .as_ref()
        .map(|release| release.id.as_str())
        .ok_or_else(|| {
            format!(
                "{canonical} has more than one release ({}) and layout {} names none of them \
             ([release])",
                ids(),
                layout.id
            )
        })?;
    candidates
        .iter()
        .find(|model| model.id == served)
        .copied()
        .map(Some)
        .ok_or_else(|| {
            format!(
                "layout {} states release {served}, which is not a release of {canonical} ({})",
                layout.id,
                ids()
            )
        })
}

/// Look up a descriptor by the control plane's weight selector.
#[must_use]
pub fn find_model_by_weights(weights: &str) -> Option<&'static ModelDescriptor> {
    MODELS
        .iter()
        .find(|model| model.weights_id.eq_ignore_ascii_case(weights.trim()))
}

/// The context window of the model selected by `weights`, or `None` if unknown.
#[must_use]
pub fn model_context_tokens(weights: &str) -> Option<usize> {
    find_model_by_weights(weights).map(|model| model.context_tokens)
}

/// The output-token ceiling of the model selected by `weights`, or `None` if unknown.
#[must_use]
pub fn model_max_output_tokens(weights: &str) -> Option<usize> {
    find_model_by_weights(weights).map(|model| model.max_output_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_family_with_two_releases_is_told_apart_by_its_layout() {
        for (config, id) in [
            (
                include_str!("../../../models/configs/qwen38_flash_next_nvfp4.hf.json"),
                QWEN38_FLASH_NEXT_ID,
            ),
            (
                include_str!("../../../models/configs/qwen38_flash_next_fp8.hf.json"),
                QWEN38_FLASH_NEXT_FP8_ID,
            ),
            (
                include_str!("../../../models/configs/glm53_flash.hf.json"),
                GLM53_FLASH_ID,
            ),
        ] {
            let architecture = crate::Architecture::from_json(config).expect("a carried config");
            let found = find_model_for(&architecture)
                .expect("a release this build knows")
                .expect("a descriptor");
            assert_eq!(found.id, id);
        }
    }

    /// A text-only release writes its language configuration at the root and names its family
    /// `qwen4_exp_text`; its layout still matches, and its quantizer still names the release.
    #[test]
    fn a_flat_text_only_release_is_told_apart_as_the_nested_one_is() {
        for (config, id) in [
            (
                include_str!("../../../models/configs/qwen38_flash_next_nvfp4.hf.json"),
                QWEN38_FLASH_NEXT_ID,
            ),
            (
                include_str!("../../../models/configs/qwen38_flash_next_fp8.hf.json"),
                QWEN38_FLASH_NEXT_FP8_ID,
            ),
        ] {
            let nested: serde_json::Value = serde_json::from_str(config).expect("a carried config");
            let mut flat = nested["text_config"].clone();
            flat["model_type"] = serde_json::json!("qwen4_exp_text");
            flat["architectures"] = serde_json::json!(["Qwen4ExpTextForCausalLM"]);
            flat["tie_word_embeddings"] = nested["tie_word_embeddings"].clone();
            flat["quantization_config"] = nested["quantization_config"].clone();
            let architecture =
                crate::Architecture::from_json(&flat.to_string()).expect("the flat form parses");
            let found = find_model_for(&architecture)
                .expect("a release this build knows")
                .expect("a descriptor");
            assert_eq!(found.id, id);
        }
    }

    #[test]
    fn every_release_of_a_family_with_two_is_named_by_one_shipped_layout() {
        let set = crate::layout::LayoutSet::shipped().expect("the shipped layouts");
        for model in MODELS.iter() {
            let naming: Vec<&str> = set
                .layouts()
                .iter()
                .filter(|layout| {
                    layout.release.as_ref().map(|release| release.id.as_str())
                        == Some(model.id.as_str())
                })
                .map(|layout| layout.id.as_str())
                .collect();
            assert_eq!(naming.len(), 1, "{} is named by {naming:?}", model.id);
        }
    }

    /// The catalogue as the per-release constructors stated it before S4 moved the facts into
    /// the layouts (D231): each release's card, field for field.
    #[test]
    fn the_catalogue_states_each_releases_card() {
        let expected: &[(&str, &str, &str, &str, &str, usize, usize, bool, bool)] = &[
            (
                "deepseek-ai/DeepSeek-V4.1-Flash",
                "deepseek-v4.1-flash",
                "deepseek-v4.1",
                "deepseek_v41",
                "DeepSeek",
                1_048_576,
                393_216,
                true,
                true,
            ),
            (
                "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
                "dory1.0-4b-bf16",
                "dory",
                "dory",
                "Dory",
                262_144,
                262_144,
                false,
                false,
            ),
            (
                "zai-org/GLM-5.3-Flash",
                "glm5.3-flash-fp8",
                "glm5-next",
                "glm5_next",
                "GLM",
                1_048_576,
                32_768,
                false,
                true,
            ),
            (
                "thinkingmachines/Inkling-2-Small",
                "inkling2-small-nvfp4",
                "inkling2",
                "inkling2",
                "Inkling",
                1_048_576,
                1_048_576,
                true,
                true,
            ),
            (
                "Qwen/Qwen3.6-35B-A3B-FP8",
                "qwen3.6-35b-a3b-fp8",
                "qwen3.6",
                "qwen3_5_moe",
                "Qwen",
                262_144,
                32_768,
                false,
                true,
            ),
            (
                "Qwen/Qwen3.8-Flash-Next-FP8",
                "qwen3.8-flash-next-fp8",
                "qwen4-exp",
                "qwen4_exp",
                "Qwen",
                262_144,
                32_768,
                false,
                true,
            ),
            (
                "nvidia/Qwen3.8-Flash-Next-NVFP4",
                "qwen3.8-flash-next-nvfp4",
                "qwen4-exp",
                "qwen4_exp",
                "Qwen",
                262_144,
                32_768,
                false,
                true,
            ),
            (
                "Qwen/Qwen4-35B-A3B-FP8",
                "qwen4-35b-a3b-fp8",
                "qwen4-moe",
                "qwen4_moe",
                "Qwen",
                1_048_576,
                262_144 + 131_072,
                false,
                true,
            ),
        ];
        let found: Vec<_> = MODELS
            .iter()
            .map(|model| {
                (
                    model.id.as_str(),
                    model.weights_id.as_str(),
                    model.family.as_str(),
                    model.model_type.as_str(),
                    model.label.as_str(),
                    model.context_tokens,
                    model.max_output_tokens,
                    model.capabilities.vision,
                    model.capabilities.reasoning_effort,
                )
            })
            .collect();
        assert_eq!(found, expected);
        for model in MODELS.iter() {
            assert_eq!(
                model.vocab_size, None,
                "{}: a catalogue card reads no checkpoint",
                model.id
            );
        }
    }

    /// The constants the control plane and the arm ledger still read until S2b and S5 equal the
    /// layouts' values, so the two cannot drift while both exist.
    #[test]
    fn every_release_constant_is_its_layouts_value() {
        let card = |id: &str| {
            MODELS
                .iter()
                .find(|model| model.id == id)
                .unwrap_or_else(|| panic!("{id} is a shipped release"))
        };
        for (id, weights, context) in [
            (DEFAULT_MODEL_ID, DEFAULT_WEIGHTS_ID, V41_CONTEXT_TOKENS),
            (
                QWEN38_FLASH_NEXT_ID,
                QWEN38_FLASH_NEXT_WEIGHTS_ID,
                QWEN38_CONTEXT_TOKENS,
            ),
            (
                QWEN38_FLASH_NEXT_FP8_ID,
                QWEN38_FLASH_NEXT_FP8_WEIGHTS_ID,
                QWEN38_CONTEXT_TOKENS,
            ),
            (
                QWEN36_FLASH_35B_A3B_FP8_ID,
                QWEN36_FLASH_35B_A3B_FP8_WEIGHTS_ID,
                QWEN36_CONTEXT_TOKENS,
            ),
            (
                QWEN4_35B_A3B_FP8_ID,
                QWEN4_35B_A3B_FP8_WEIGHTS_ID,
                QWEN4_35B_CONTEXT_TOKENS,
            ),
            (GLM53_FLASH_ID, GLM53_FLASH_WEIGHTS_ID, GLM53_CONTEXT_TOKENS),
            (
                DORY1_0_4B_BF16_ID,
                DORY1_0_4B_BF16_WEIGHTS_ID,
                DORY1_0_4B_CONTEXT_TOKENS,
            ),
            (
                INKLING2_SMALL_ID,
                INKLING2_SMALL_WEIGHTS_ID,
                INKLING2_CONTEXT_TOKENS,
            ),
        ] {
            let model = card(id);
            assert_eq!(model.weights_id, weights, "{id}");
            assert_eq!(model.context_tokens, context, "{id}");
        }
        assert_eq!(
            card(DEFAULT_MODEL_ID).max_output_tokens,
            V41_MAX_OUTPUT_TOKENS
        );
    }

    #[test]
    fn registry_has_the_released_model_and_unique_selectors() {
        let models = &*MODELS;
        assert!(!models.is_empty());
        let mut ids: Vec<&str> = models
            .iter()
            .map(|model| model.weights_id.as_str())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), models.len(), "weight selectors must be unique");
        assert_eq!(default_model().weights_id, DEFAULT_WEIGHTS_ID);
        assert_eq!(default_model().id, DEFAULT_MODEL_ID);
        assert_eq!(
            WEIGHT_IDS.len(),
            models.len(),
            "WEIGHT_IDS and MODELS must describe the same registry"
        );
        for model in models {
            assert!(
                WEIGHT_IDS.contains(&model.weights_id.as_str()),
                "{} is missing from WEIGHT_IDS",
                model.weights_id
            );
        }
    }

    #[test]
    fn lookup_accepts_the_served_id_weight_selector_family_and_leaf() {
        for query in [
            DEFAULT_MODEL_ID,
            "deepseek-ai/deepseek-v4.1-flash",
            "DeepSeek-V4.1-Flash",
            DEFAULT_WEIGHTS_ID,
            "deepseek-v4.1",
            "deepseek_v41",
        ] {
            let found = find_model(query).unwrap_or_else(|| panic!("{query} should resolve"));
            assert_eq!(found.weights_id, DEFAULT_WEIGHTS_ID);
        }
        assert!(find_model("llama-3.2-1b").is_none());
        assert!(find_model("   ").is_none());
    }

    /// Qwen3.8's two releases share a family and a `model_type`; neither names one release.
    /// The text-only spelling folds to the same family (a checkpoint's text_config carries it).
    #[test]
    fn a_family_with_two_releases_names_neither_by_family() {
        assert_eq!(canonical_model_type("qwen4_exp_text"), "qwen4_exp");
        assert_eq!(canonical_model_type("QWEN4_EXP_TEXT"), "qwen4_exp");
        assert_eq!(canonical_model_type("glm5_next"), "glm5_next");
        for query in ["qwen4_exp", "qwen4_exp_text", "QWEN4_EXP_TEXT", "qwen4-exp"] {
            assert_eq!(find_model(query), None, "{query}");
        }
        for (query, id) in [
            (QWEN38_FLASH_NEXT_WEIGHTS_ID, QWEN38_FLASH_NEXT_ID),
            ("Qwen3.8-Flash-Next-FP8", QWEN38_FLASH_NEXT_FP8_ID),
        ] {
            assert_eq!(find_model(query).map(|model| model.id.as_str()), Some(id));
        }
    }

    #[test]
    fn a_family_with_one_release_is_found_by_its_model_type() {
        for (query, id) in [
            ("qwen3_5_moe", QWEN36_FLASH_35B_A3B_FP8_ID),
            ("qwen3_5_moe_text", QWEN36_FLASH_35B_A3B_FP8_ID),
            ("qwen4_moe", QWEN4_35B_A3B_FP8_ID),
            ("qwen4_moe_text", QWEN4_35B_A3B_FP8_ID),
            ("Qwen4-35B-A3B-FP8", QWEN4_35B_A3B_FP8_ID),
            ("dory", DORY1_0_4B_BF16_ID),
            ("dory1.0-4b-bf16", DORY1_0_4B_BF16_ID),
            ("glm5_next", GLM53_FLASH_ID),
            ("inkling2", INKLING2_SMALL_ID),
        ] {
            assert_eq!(
                find_model(query).map(|model| model.id.as_str()),
                Some(id),
                "{query}"
            );
        }
    }

    #[test]
    fn from_architecture_reads_the_checkpoint_instead_of_the_registry() {
        let architecture = crate::Architecture::from_json(
            r#"{"model_type":"acme_custom_flash","hidden_size":2560,"intermediate_size":16,"vocab_size":256,"max_position_embeddings":128,"num_hidden_layers":1,"num_attention_heads":1,"head_dim":16,"layer_types":["full_attention"]}"#,
        )
        .expect("a custom architecture");
        let descriptor = ModelDescriptor::from_architecture(
            "acme/Custom-Flash-Test",
            &architecture,
            64,
            Capabilities::ALL,
        );
        assert_eq!(descriptor.id, "acme/Custom-Flash-Test");
        assert_eq!(descriptor.family, "acme_custom_flash");
        assert_eq!(descriptor.model_type, "acme_custom_flash");
        assert_eq!(descriptor.weights_id, "acme/Custom-Flash-Test");
        assert_eq!(descriptor.context_tokens, 64);
        assert_eq!(descriptor.vocab_size, Some(256));
        // A novel id is not in the canonical registry, which is what keeps the numerics key
        // unregistered (D67) rather than borrowing a released model's claim.
        assert!(find_model(&descriptor.weights_id).is_none());
    }

    /// A checkpoint its layout states a release for takes the release's card under the id it is
    /// served as, with the window capped by the release, and the vocabulary its own.
    #[test]
    fn from_architecture_takes_the_matched_layouts_release() {
        let architecture = crate::Architecture::from_json(include_str!(
            "../../../models/configs/qwen38_flash_next_fp8.hf.json"
        ))
        .expect("a carried config");
        let descriptor = ModelDescriptor::from_architecture(
            "example/Qwen3.8-FineTune",
            &architecture,
            1_000_000,
            Capabilities::ALL,
        );
        assert_eq!(descriptor.id, "example/Qwen3.8-FineTune");
        assert_eq!(descriptor.weights_id, QWEN38_FLASH_NEXT_FP8_WEIGHTS_ID);
        assert_eq!(descriptor.family, "qwen4-exp");
        assert_eq!(descriptor.model_type, "qwen4_exp");
        assert_eq!(descriptor.context_tokens, QWEN38_CONTEXT_TOKENS);
        assert_eq!(descriptor.vocab_size, Some(architecture.vocab_size));
        assert!(find_model_by_weights(&descriptor.weights_id).is_some());
    }

    #[test]
    fn for_id_keeps_the_shape_and_changes_the_advertised_id() {
        let model = ModelDescriptor::for_id("test-model");
        assert_eq!(model.id, "test-model");
        assert_eq!(model.context_tokens, V41_CONTEXT_TOKENS);
        assert_eq!(model.weights_id, DEFAULT_WEIGHTS_ID);
    }
}
