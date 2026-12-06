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

//! The DFly2 block drafter's configuration.
//!
//! DFly2 is Tencent Hunyuan's block drafter for natively sparse targets, released through
//! AngelSpec ([AngelSlim/DS-V4.1-Flash-DFly2-B6]). It drafts a whole block at once, but unlike
//! DFlash 2 it keeps **no KV cache of its own**: each of its layers is paired with one of the
//! target's sparse (DSA) layers and reads the KV that layer has already cached, at the positions
//! that layer's indexer has already selected, plus the target's near window. The read set is
//! therefore a fixed row count at any context length, and the drafter needs no cache, no indexer
//! and no place of its own in a prefill/decode split.
//!
//! The release stores the drafter as a target-shaped checkpoint ('deepseek_v41', three layers
//! under 'model.layers.{0,1,2}', two correction blocks beside them) and describes the target it
//! drafts for in 'text_config', so this module reads both: the target geometry a drafter must
//! agree with, and the drafting facts 'dfly_config' states. A document this arm does not run is
//! refused by name here rather than drafting garbage.
//!
//! Two facts the release's 'config.json' does **not** state are reported by
//! [Dfly2Config::unsourced] instead of being guessed: the drafter's own routed-expert count
//! ('text_config.n_routed_experts' is the *target's* 384, while the checkpoint stores 128
//! experts a layer) and its routed top-k. A body that loads the release needs both from a
//! source, and the layout is where they belong.
//!
//! # Attribution
//!
//! * Block-parallel speculative drafting with a shared KV is the DFly/DFly2 method of Tencent
//!   Hunyuan's AngelSpec ([Tencent/AngelSpec](https://github.com/Tencent/AngelSpec), Apache-2.0),
//!   described in "DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's
//!   Sparsity" (arXiv:2611.34776).
//! * The released drafter weights are AngelSlim's
//!   ([AngelSlim/DS-V4.1-Flash-DFly2-B6](https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6),
//!   Apache-2.0). They are loaded from the user's copy, not redistributed.
//! * The target's sparse attention and its indexer are DeepSeek V4.1's
//!   ([01-csa2-attention.md](../../../docs/architecture/01-csa2-attention.md)).
//!
//! [AngelSlim/DS-V4.1-Flash-DFly2-B6]: https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6

use serde::Deserialize;

use crate::config::ConfigError;

/// The most rows a draft block may have. The verify takes the block's rows as one pass, and
/// every row of a step is a row of the target's forward, so a wider block buys nothing a
/// shorter one cannot.
pub const MAX_BLOCK_SIZE: usize = 8;

/// The narrowest block that drafts at least one token: the anchor and one draft.
pub const MIN_BLOCK_SIZE: usize = 2;

/// What a DFly2 drafter must agree with in the model it drafts for: the geometry its layers
/// share with the target's MLA, and the target's own sparse-attention wiring, which decides
/// which store and which selection each draft layer reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dfly2Target {
    /// The target's residual width, which the drafter's layers share.
    pub hidden_size: usize,
    /// The target's vocabulary: the shared head scores it and the mask token indexes it.
    pub vocab_size: usize,
    /// The target's decoder layer count; every paired layer must be below it.
    pub num_hidden_layers: usize,
    /// Query heads a layer, which a draft layer's own query path repeats.
    pub num_attention_heads: usize,
    /// The latent width every MLA layer speaks (the compressed store's row width).
    pub head_dim: usize,
    /// The query path's low rank (the wq_a output width).
    pub q_lora_rank: usize,
    /// The output path's group count.
    pub o_groups: usize,
    /// The output path's low rank a group.
    pub o_lora_rank: usize,
    /// The residual stream's hyper-connection multiplicity the draft layers share.
    pub hc_mult: usize,
    /// The near window the target attends.
    pub sliding_window: usize,
    /// Compressed positions the target's indexer selects.
    pub index_topk: usize,
    /// The layers that own a compressed KV store.
    pub kv_source_layers: Vec<usize>,
    /// The layers that run an indexer.
    pub index_source_layers: Vec<usize>,
    /// The compression ratio of every decoder layer.
    pub compress_ratios: Vec<usize>,
}

impl Dfly2Target {
    /// Parse the target's 'config.json', which nests its geometry under 'text_config'.
    ///
    /// # Errors
    /// [ConfigError::Json] for a malformed document and [ConfigError::Invalid] for a document
    /// whose layer lists do not agree with its layer count.
    pub fn from_json(text: &str) -> Result<Self, ConfigError> {
        let root: TargetRoot =
            serde_json::from_str(text).map_err(|error| ConfigError::Json(error.to_string()))?;
        Self::from_text(root.text_config)
    }

    fn from_text(text: TextSection) -> Result<Self, ConfigError> {
        let target = Self {
            hidden_size: text.hidden_size,
            vocab_size: text.vocab_size,
            num_hidden_layers: text.num_hidden_layers,
            num_attention_heads: text.num_attention_heads,
            head_dim: text.head_dim,
            q_lora_rank: text.q_lora_rank,
            o_groups: text.o_groups,
            o_lora_rank: text.o_lora_rank,
            hc_mult: text.hc_mult,
            sliding_window: text.sliding_window,
            index_topk: text.index_topk,
            kv_source_layers: text.kv_source_layer_ids,
            index_source_layers: text.index_source_layer_ids,
            compress_ratios: text.compress_ratios,
        };
        target.check()?;
        Ok(target)
    }

    fn check(&self) -> Result<(), ConfigError> {
        let invalid = |message: String| Err(ConfigError::Invalid(message));
        // The released list carries the MTP stages past the backbone (43 entries for 40
        // layers), so it is at least as long as the backbone, never shorter.
        if self.compress_ratios.len() < self.num_hidden_layers {
            return invalid(format!(
                "compress_ratios lists {} layers, the target has {}",
                self.compress_ratios.len(),
                self.num_hidden_layers
            ));
        }
        if let Some(layer) = self
            .kv_source_layers
            .iter()
            .chain(self.index_source_layers.iter())
            .find(|layer| **layer >= self.num_hidden_layers)
        {
            return invalid(format!(
                "layer {layer} is a source but the target has {} layers",
                self.num_hidden_layers
            ));
        }
        if self.index_topk == 0 || self.sliding_window == 0 {
            return invalid(format!(
                "index_topk {} and sliding_window {} must both be set",
                self.index_topk, self.sliding_window
            ));
        }
        if self.hc_mult == 0 {
            return invalid("hc_mult 0 leaves the residual stream no copies".to_owned());
        }
        Ok(())
    }

    /// The compressed store a layer reads: the newest KV-source layer at or below it, which the
    /// target publishes as shared attention state (01-csa2-attention.md, section 2).
    ///
    /// # Errors
    /// [ConfigError::Invalid] when no layer at or below 'layer' owns a store, which makes the
    /// layer's reads unsourceable.
    pub fn store_owner(&self, layer: usize) -> Result<usize, ConfigError> {
        self.kv_source_layers
            .iter()
            .copied()
            .filter(|owner| *owner <= layer)
            .max()
            .ok_or_else(|| {
                ConfigError::Invalid(format!(
                    "layer {layer} reads a compressed store no layer at or below it owns"
                ))
            })
    }

    /// The compression ratio of one layer.
    #[must_use]
    pub fn compress_ratio(&self, layer: usize) -> Option<usize> {
        self.compress_ratios.get(layer).copied()
    }
}

/// The rotary embedding a DFly2 drafter applies, from the 'rope' section of its config.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dfly2Rope {
    /// The rotary base, which is the target's compressed-space base.
    pub theta: f64,
    /// The window the scaling was trained past.
    pub original_seq_len: usize,
    /// The YaRN factor.
    pub factor: f64,
    /// YaRN's fast-boundary correction.
    pub beta_fast: f64,
    /// YaRN's slow-boundary correction.
    pub beta_slow: f64,
}

/// Name a document that is a DFly2 drafter rather than a model, for a reader's refusal.
///
/// A drafter checkpoint copies the target's 'model_type' (and, for DeepSeek, its 'text_config'),
/// so a reader that only looks at those describes a backbone that is not in the file. This reads
/// the facts that identify the document as one of the two releases' drafters and describes it,
/// with its document, or returns 'None' for anything else. It is a description for a message,
/// not a validation: [Dfly2Config::from_json] and [Dfly2GlmConfig::from_json] are the parses a
/// body uses.
#[must_use]
pub fn drafter_note(root: &serde_json::Value) -> Option<String> {
    let classes = root.get("architectures")?.as_array()?;
    let names = |class: &str| classes.iter().any(|name| name.as_str() == Some(class));
    if names(Dfly2GlmConfig::ARCHITECTURE) {
        let detailed = (
            root.get("num_hidden_layers")
                .and_then(serde_json::Value::as_u64),
            root.get("dflash_config")
                .and_then(|section| section.get("block_size"))
                .and_then(serde_json::Value::as_u64),
        );
        let what = match detailed {
            (Some(drafts), Some(block)) => format!(
                "{} is GLM-5.3-Flash's DFly2 drafter: {drafts} draft layers drafting blocks of \
                 {block} ({} drafts)",
                Dfly2GlmConfig::ARCHITECTURE,
                block.saturating_sub(1)
            ),
            _ => format!("{} is a DFly2 drafter", Dfly2GlmConfig::ARCHITECTURE),
        };
        return Some(format!("{what} (docs/models/glm53-dfly2-b6.md)"));
    }
    if !names(Dfly2Config::ARCHITECTURE) {
        return None;
    }
    let detailed = (
        root.get("text_config")
            .and_then(|text| text.get("num_nextn_predict_layers"))
            .and_then(serde_json::Value::as_u64),
        root.get("dfly_config")
            .and_then(|section| section.get("block_size"))
            .and_then(serde_json::Value::as_u64),
        root.get("text_config")
            .and_then(|text| text.get("num_hidden_layers"))
            .and_then(serde_json::Value::as_u64),
    );
    let what = match detailed {
        (Some(drafts), Some(block), Some(target)) => format!(
            "{} is a DFly2 drafter for a {target}-layer target: {drafts} draft layers drafting \
             blocks of {block} ({} drafts)",
            Dfly2Config::ARCHITECTURE,
            block.saturating_sub(1)
        ),
        _ => format!("{} is a DFly2 drafter", Dfly2Config::ARCHITECTURE),
    };
    Some(format!("{what} (docs/models/ds41-dfly2-b6.md)"))
}

/// A DFly2 drafter's shape and wiring, as the checkpoint's 'config.json' states them.
#[derive(Debug, Clone, PartialEq)]
pub struct Dfly2Config {
    /// The residual width, which must equal the target's.
    pub hidden_size: usize,
    /// The vocabulary the shared head scores, which must equal the target's.
    pub vocab_size: usize,
    /// The drafter's own layer count, one per paired target layer.
    pub num_hidden_layers: usize,
    /// The target's layer count, from the 'text_config' the release copied.
    pub target_layers: usize,
    /// Query heads a draft layer.
    pub num_attention_heads: usize,
    /// The latent (and compressed-store row) width.
    pub head_dim: usize,
    /// The query path's low rank.
    pub q_lora_rank: usize,
    /// The output path's group count.
    pub o_groups: usize,
    /// The output path's low rank a group.
    pub o_lora_rank: usize,
    /// The draft layers' expert intermediate width.
    pub moe_intermediate_size: usize,
    /// The RMSNorm epsilon of every norm in the drafter and the target.
    pub rms_norm_eps: f64,
    /// The released SwiGLU clamp limit.
    pub swiglu_limit: f64,
    /// The residual stream's hyper-connection multiplicity (4 in the released target).
    pub hc_mult: usize,
    /// The target's near window the drafter reads beside the selected positions.
    pub sliding_window: usize,
    /// The target layers whose cached KV the draft layers read, in draft-layer order.
    pub target_kv_layers: Vec<usize>,
    /// The target layers whose indexer selections the draft layers read, in draft-layer order.
    pub target_index_layers: Vec<usize>,
    /// Compressed positions a draft layer reads per step.
    pub index_topk: usize,
    /// The block's rows: the anchor and 'block_size - 1' drafts.
    pub block_size: usize,
    /// The token a block's draft positions start from.
    pub mask_token_id: u32,
    /// The rotary embedding every draft layer applies.
    pub rope: Dfly2Rope,
    /// Where the fused hidden state goes: the release runs 'slot0'.
    pub mtp_fusion: String,
    /// The hidden-correction block's intermediate width.
    pub hidden_correction: usize,
    /// How the block's own keys enter the correction attention.
    pub block_mode: String,
    /// What the block attention reads as its keys.
    pub block_kv_in: String,
    /// The most block slots the correction attention holds.
    pub max_block_slots: usize,
    /// The FP4 block width of a stored expert.
    pub expert_block: usize,
    /// The drafter's routed-expert count, when the document states it.
    pub routed_experts: Option<usize>,
    /// The drafter's routed top-k, when the document states it.
    pub experts_per_token: Option<usize>,
}

/// The target's own document: its geometry only (it states no 'dfly_config').
#[derive(Deserialize)]
struct TargetRoot {
    text_config: TextSection,
}

#[derive(Deserialize)]
struct RootConfig {
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    model_type: String,
    text_config: TextSection,
    dfly_config: DflySection,
    #[serde(default)]
    quantization_config: Option<QuantSection>,
}

#[derive(Deserialize)]
struct TextSection {
    #[serde(default)]
    model_type: String,
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    head_dim: usize,
    q_lora_rank: usize,
    o_groups: usize,
    o_lora_rank: usize,
    moe_intermediate_size: usize,
    rms_norm_eps: f64,
    swiglu_limit: f64,
    hc_mult: usize,
    sliding_window: usize,
    index_topk: usize,
    compress_rope_theta: f64,
    kv_source_layer_ids: Vec<usize>,
    index_source_layer_ids: Vec<usize>,
    compress_ratios: Vec<usize>,
    num_nextn_predict_layers: usize,
}

#[derive(Deserialize)]
struct DflySection {
    block_size: usize,
    causal_block: bool,
    target_kv_layers: Vec<usize>,
    target_index_layers: Vec<usize>,
    index_topk: usize,
    mask_token_id: u32,
    rope: RopeSection,
    mtp_fusion: String,
    hidden_correction: HiddenCorrectionSection,
    attentive_correction: AttentiveSection,
    dense_dtype: String,
    /// The drafter's own routed geometry, when a release states it. The shipped release does
    /// not: its 'text_config.n_routed_experts' is the target's.
    #[serde(default)]
    n_routed_experts: Option<usize>,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
}

#[derive(Deserialize)]
struct RopeSection {
    theta: f64,
    original_seq_len: usize,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
}

#[derive(Deserialize)]
struct HiddenCorrectionSection {
    intermediate_size: usize,
}

#[derive(Deserialize)]
struct AttentiveSection {
    #[serde(default)]
    source_layer: i64,
    block_keys: bool,
    block_mode: String,
    block_kv_in: String,
    max_block_slots: usize,
}

#[derive(Deserialize)]
struct QuantSection {
    #[serde(default)]
    expert_dtype: Option<String>,
    #[serde(default)]
    weight_block_size: Vec<usize>,
    #[serde(default)]
    scale_fmt: Option<String>,
}

impl Dfly2Config {
    /// The checkpoint class this module runs.
    pub const ARCHITECTURE: &'static str = "DFlyDeepseekV41DraftModel";

    /// Parse a DFly2 drafter's 'config.json'.
    ///
    /// # Errors
    /// [ConfigError::Json] for a malformed document and [ConfigError::Invalid] for a drafter
    /// this arm does not run: another class, a causal block, a correction mode whose arithmetic
    /// is not implemented, a layer list that disagrees with the drafter's layer count, or a
    /// shape past a limit.
    pub fn from_json(text: &str) -> Result<Self, ConfigError> {
        let root: RootConfig =
            serde_json::from_str(text).map_err(|error| ConfigError::Json(error.to_string()))?;
        let invalid = |message: String| Err(ConfigError::Invalid(message));
        if !root
            .architectures
            .iter()
            .any(|name| name == Self::ARCHITECTURE)
        {
            return invalid(format!(
                "architectures {:?} do not name {}",
                root.architectures,
                Self::ARCHITECTURE
            ));
        }
        if !root.model_type.is_empty() && root.model_type != "deepseek_v41" {
            return invalid(format!(
                "model_type {:?}; a DFly2 drafter is stored as deepseek_v41",
                root.model_type
            ));
        }
        let text = root.text_config;
        if !text.model_type.is_empty() && text.model_type != "deepseek_v41_text" {
            return invalid(format!(
                "text_config.model_type {:?}; the drafter reuses the target's MLA",
                text.model_type
            ));
        }
        let section = root.dfly_config;
        if section.causal_block {
            return invalid(
                "causal_block true; the block is drafted in one parallel pass".to_owned(),
            );
        }
        if section.dense_dtype != "bfloat16" {
            return invalid(format!(
                "dense_dtype {:?}; only bfloat16 is run",
                section.dense_dtype
            ));
        }
        if section.mtp_fusion != "slot0" {
            return invalid(format!(
                "mtp_fusion {:?}; only slot0 is run",
                section.mtp_fusion
            ));
        }
        let attentive = section.attentive_correction;
        if attentive.block_mode != "gated" || !attentive.block_keys {
            return invalid(format!(
                "attentive_correction {:?} / block_keys {}: only gated block keys are run",
                attentive.block_mode, attentive.block_keys
            ));
        }
        if attentive.source_layer != -1 {
            return invalid(format!(
                "attentive_correction.source_layer {}; the correction reads the last draft layer \
                 (-1, which is target layer 36 on this release)",
                attentive.source_layer
            ));
        }
        if attentive.block_kv_in != "hidden_embed" {
            return invalid(format!(
                "attentive_correction.block_kv_in {:?}; only hidden_embed is run",
                attentive.block_kv_in
            ));
        }
        let expert_block = match root.quantization_config {
            Some(quant) => {
                if let Some(dtype) = quant.expert_dtype.as_deref()
                    && dtype != "fp4"
                {
                    return invalid(format!(
                        "expert_dtype {dtype:?}; the released experts are fp4"
                    ));
                }
                if let Some(format) = quant.scale_fmt.as_deref()
                    && format != "ue8m0"
                {
                    return invalid(format!(
                        "scale_fmt {format:?}; the released scales are ue8m0"
                    ));
                }
                quant.weight_block_size.first().copied().unwrap_or(32)
            }
            None => 32,
        };
        let config = Self {
            hidden_size: text.hidden_size,
            vocab_size: text.vocab_size,
            num_hidden_layers: text.num_nextn_predict_layers,
            target_layers: text.num_hidden_layers,
            num_attention_heads: text.num_attention_heads,
            head_dim: text.head_dim,
            q_lora_rank: text.q_lora_rank,
            o_groups: text.o_groups,
            o_lora_rank: text.o_lora_rank,
            moe_intermediate_size: text.moe_intermediate_size,
            rms_norm_eps: text.rms_norm_eps,
            swiglu_limit: text.swiglu_limit,
            hc_mult: text.hc_mult,
            sliding_window: text.sliding_window,
            target_kv_layers: section.target_kv_layers,
            target_index_layers: section.target_index_layers,
            index_topk: section.index_topk,
            block_size: section.block_size,
            mask_token_id: section.mask_token_id,
            rope: Dfly2Rope {
                theta: section.rope.theta,
                original_seq_len: section.rope.original_seq_len,
                factor: section.rope.factor,
                beta_fast: section.rope.beta_fast,
                beta_slow: section.rope.beta_slow,
            },
            mtp_fusion: section.mtp_fusion,
            hidden_correction: section.hidden_correction.intermediate_size,
            block_mode: attentive.block_mode,
            block_kv_in: attentive.block_kv_in,
            max_block_slots: attentive.max_block_slots,
            expert_block,
            routed_experts: section.n_routed_experts,
            experts_per_token: section.num_experts_per_tok,
        };
        config.check_limits()?;
        config.check_sources(&text)?;
        if (config.rope.theta - text.compress_rope_theta).abs() > 1e-6 {
            return invalid(format!(
                "dfly_config rope theta {} is not the target's compress_rope_theta {}",
                config.rope.theta, text.compress_rope_theta
            ));
        }
        Ok(config)
    }

    fn check_limits(&self) -> Result<(), ConfigError> {
        let invalid = |message: String| Err(ConfigError::Invalid(message));
        if !(MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE).contains(&self.block_size) {
            return invalid(format!(
                "block_size {} is outside {MIN_BLOCK_SIZE}..={MAX_BLOCK_SIZE}",
                self.block_size
            ));
        }
        if self.num_hidden_layers == 0 || self.num_hidden_layers > MAX_BLOCK_SIZE {
            return invalid(format!(
                "{} draft layers; a block drafter has 1..={MAX_BLOCK_SIZE}",
                self.num_hidden_layers
            ));
        }
        if self.num_attention_heads == 0
            || self.head_dim == 0
            || self.q_lora_rank == 0
            || self.o_groups == 0
            || self.o_lora_rank == 0
            || self.hidden_size == 0
        {
            return invalid("a draft layer has a zero width".to_owned());
        }
        if self.index_topk == 0 || self.sliding_window == 0 {
            return invalid(format!(
                "index_topk {} and sliding_window {} must both be set",
                self.index_topk, self.sliding_window
            ));
        }
        if self.max_block_slots < self.block_size {
            return invalid(format!(
                "{} block slots hold fewer than the block's {} rows",
                self.max_block_slots, self.block_size
            ));
        }
        if self.hc_mult == 0 {
            return invalid("hc_mult 0 leaves the residual stream no copies".to_owned());
        }
        if self.hidden_correction == 0 || self.moe_intermediate_size == 0 {
            return invalid("a correction or expert width is zero".to_owned());
        }
        if self.expert_block == 0 {
            return invalid("the expert block width is zero".to_owned());
        }
        if self.mask_token_id as usize >= self.vocab_size {
            return invalid(format!(
                "mask token {} is out of the vocabulary",
                self.mask_token_id
            ));
        }
        if self.rope.theta <= 0.0 || self.rope.factor < 1.0 {
            return invalid(format!(
                "rope theta {} / factor {} is not a rotary scaling",
                self.rope.theta, self.rope.factor
            ));
        }
        Ok(())
    }

    /// The layer lists that pair the drafter with the target: one pair per draft layer, each
    /// pair an index-source layer of the target whose store is one row a position.
    fn check_sources(&self, text: &TextSection) -> Result<(), ConfigError> {
        let invalid = |message: String| Err(ConfigError::Invalid(message));
        if self.target_kv_layers.len() != self.num_hidden_layers {
            return invalid(format!(
                "target_kv_layers lists {} layers for {} draft layers",
                self.target_kv_layers.len(),
                self.num_hidden_layers
            ));
        }
        if self.target_kv_layers != self.target_index_layers {
            return invalid(format!(
                "target_kv_layers {:?} and target_index_layers {:?} differ; a draft layer reads \
                 one layer's store and that same layer's selection",
                self.target_kv_layers, self.target_index_layers
            ));
        }
        if self.index_topk != text.index_topk {
            return invalid(format!(
                "dfly_config index_topk {} is not the target's {}",
                self.index_topk, text.index_topk
            ));
        }
        for (draft, layer) in self.target_kv_layers.iter().enumerate() {
            if *layer >= text.num_hidden_layers {
                return invalid(format!(
                    "draft layer {draft} is paired with target layer {layer}, past the target's {}",
                    text.num_hidden_layers
                ));
            }
            if !text.index_source_layer_ids.contains(layer) {
                return invalid(format!(
                    "draft layer {draft} is paired with layer {layer}, which runs no indexer"
                ));
            }
            if text.compress_ratios.get(*layer).copied() != Some(1) {
                return invalid(format!(
                    "draft layer {draft} is paired with layer {layer}, whose compression ratio \
                     is {:?}; a read is one row a position only at ratio 1",
                    text.compress_ratios.get(*layer)
                ));
            }
        }
        Ok(())
    }

    /// The facts a body that loads the release still needs and the document does not state.
    ///
    /// The layout carries these; until it does, a loader that needs them must refuse rather than
    /// take the target's value.
    #[must_use]
    pub fn unsourced(&self) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if self.routed_experts.is_none() {
            missing.push(
                "the drafter's routed-expert count: text_config.n_routed_experts is the target's \
                 384 while the checkpoint stores 128 experts a layer, and the producer's training \
                 config (angelspec/config/dfly2_dsv41_flash_draft_config.json) states 128",
            );
        }
        if self.experts_per_token.is_none() {
            missing.push("the drafter's routed top-k: the same training config states 3");
        }
        missing
    }

    /// Check the drafter against the target it would draft for.
    ///
    /// # Errors
    /// [ConfigError::Invalid] when a width, the vocabulary, the layer count, the window, the
    /// selection size or a paired layer's role differs from the target's.
    pub fn check_target(&self, target: &Dfly2Target) -> Result<(), ConfigError> {
        let invalid = |message: String| Err(ConfigError::Invalid(message));
        if self.hidden_size != target.hidden_size {
            return invalid(format!(
                "drafter width {} is not the target's {}",
                self.hidden_size, target.hidden_size
            ));
        }
        if self.vocab_size != target.vocab_size {
            return invalid(format!(
                "drafter vocabulary {} is not the target's {}",
                self.vocab_size, target.vocab_size
            ));
        }
        if self.target_layers != target.num_hidden_layers {
            return invalid(format!(
                "drafter was trained on a {}-layer target, this one has {}",
                self.target_layers, target.num_hidden_layers
            ));
        }
        if self.num_attention_heads != target.num_attention_heads
            || self.head_dim != target.head_dim
            || self.q_lora_rank != target.q_lora_rank
            || self.o_groups != target.o_groups
            || self.o_lora_rank != target.o_lora_rank
        {
            return invalid(format!(
                "drafter attention {}x{} / q {} / o {}x{} is not the target's {}x{} / q {} / o {}x{}",
                self.num_attention_heads,
                self.head_dim,
                self.q_lora_rank,
                self.o_groups,
                self.o_lora_rank,
                target.num_attention_heads,
                target.head_dim,
                target.q_lora_rank,
                target.o_groups,
                target.o_lora_rank
            ));
        }
        if self.hc_mult != target.hc_mult {
            return invalid(format!(
                "drafter hc_mult {} is not the target's {}",
                self.hc_mult, target.hc_mult
            ));
        }
        if self.index_topk != target.index_topk || self.sliding_window != target.sliding_window {
            return invalid(format!(
                "drafter reads top-{} and {} window rows, the target selects top-{} and {}",
                self.index_topk, self.sliding_window, target.index_topk, target.sliding_window
            ));
        }
        for (draft, layer) in self.target_kv_layers.iter().enumerate() {
            if !target.index_source_layers.contains(layer) {
                return invalid(format!(
                    "draft layer {draft} reads layer {layer}'s selection, but this target's \
                     indexer runs on {:?}",
                    target.index_source_layers
                ));
            }
            if target.compress_ratio(*layer) != Some(1) {
                return invalid(format!(
                    "draft layer {draft} reads layer {layer}'s store, but this target compresses \
                     it at ratio {:?}",
                    target.compress_ratio(*layer)
                ));
            }
            target.store_owner(*layer)?;
        }
        Ok(())
    }

    /// The rows a draft layer attends per step: the selected compressed positions, the near
    /// window, and the block's own keys.
    #[must_use]
    pub fn read_positions(&self) -> usize {
        self.index_topk + self.sliding_window + self.block_size
    }

    /// The tokens a block drafts: every row but the anchor.
    #[must_use]
    pub fn drafts(&self) -> usize {
        self.block_size.saturating_sub(1)
    }

    /// Floats in one row's query vectors: a head width per query head.
    #[must_use]
    pub fn q_width(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    /// Floats in one row's output projection input: a low rank per group.
    #[must_use]
    pub fn o_width(&self) -> usize {
        self.o_groups * self.o_lora_rank
    }

    /// Floats in the concatenation the corrections read: the anchor's embedding and the
    /// target's last hidden state.
    #[must_use]
    pub fn correction_width(&self) -> usize {
        2 * self.hidden_size
    }
}

/// The GLM-5.3-Flash DFly2 drafter's shape and wiring ([AngelSlim/GLM-5.3-Flash-DFly2-B6],
/// docs/models/glm53-dfly2-b6.md), as its 'config.json' states them.
///
/// Unlike the DeepSeek release, this one is stored as a plain GLM-shaped text document (the
/// drafter's own three layers at the top level, the drafting facts under 'dflash_config'), in
/// BF16 only. Its layers are GLM's absorbed MLA with no rope (`qk_rope_head_dim` 0), a causal
/// block, a sigmoid noaux top-k over its own 128 experts with one shared expert, and the mHC
/// residual; its correction attends the last paired layer's cache through a gated read of the
/// block's own keys.
///
/// [AngelSlim/GLM-5.3-Flash-DFly2-B6]: https://huggingface.co/AngelSlim/GLM-5.3-Flash-DFly2-B6
#[derive(Debug, Clone, PartialEq)]
pub struct Dfly2GlmConfig {
    /// Model hidden width.
    pub hidden_size: usize,
    /// Target vocabulary size.
    pub vocab_size: usize,
    /// The drafter's own layers, one a paired target layer.
    pub num_hidden_layers: usize,
    /// Attention heads per layer.
    pub num_attention_heads: usize,
    /// Query LoRA rank.
    pub q_lora_rank: usize,
    /// Key/value LoRA rank.
    pub kv_lora_rank: usize,
    /// Non-RoPE query/key head width (DFly2-GLM sets RoPE width to zero).
    pub qk_nope_head_dim: usize,
    /// Value head width.
    pub v_head_dim: usize,
    /// Per-expert intermediate width.
    pub moe_intermediate_size: usize,
    /// Routed expert count in each draft layer.
    pub n_routed_experts: usize,
    /// Active routed experts selected per token.
    pub num_experts_per_tok: usize,
    /// Shared experts run alongside routed experts.
    pub n_shared_experts: usize,
    /// Scaling factor applied to routed expert weights.
    pub routed_scaling_factor: f64,
    /// Whether top-k routing weights are normalised to sum to one.
    pub norm_topk_prob: bool,
    /// Upper clamp applied to SwiGLU outputs.
    pub swiglu_limit: f64,
    /// Whether the shared expert uses the same SwiGLU clamp.
    pub shared_expert_swiglu_clamp: bool,
    /// Hyper-connection residual stream count.
    pub hc_mult: usize,
    /// Sinkhorn iterations for hyper-connection mixing.
    pub hc_sinkhorn_iters: usize,
    /// Epsilon for hyper-connection mixing normalisation.
    pub hc_eps: f64,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f64,
    /// The rows a block takes: the anchor, then `block_size - 1` drafts.
    pub block_size: usize,
    /// Token id placed in draft mask positions.
    pub mask_token_id: u32,
    /// The target layer each draft layer is paired with, in layer order.
    pub target_kv_layers: Vec<usize>,
    /// The selections a paired layer keeps a row.
    pub target_index_topk: usize,
    /// The correction MLP's intermediate width.
    pub correction_inter: usize,
}

#[derive(Deserialize)]
struct GlmRoot {
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    model_type: String,
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    moe_intermediate_size: usize,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    n_shared_experts: usize,
    routed_scaling_factor: f64,
    norm_topk_prob: bool,
    swiglu_limit: f64,
    #[serde(default)]
    shared_expert_swiglu_clamp: bool,
    scoring_func: String,
    topk_method: String,
    #[serde(default)]
    first_k_dense_replace: usize,
    #[serde(default)]
    mlp_layer_types: Vec<String>,
    #[serde(default)]
    mhc: bool,
    hc_mult: usize,
    hc_sinkhorn_iters: usize,
    hc_eps: f64,
    rms_norm_eps: f64,
    dflash_config: GlmDflashSection,
}

#[derive(Deserialize)]
struct GlmDflashSection {
    block_size: usize,
    mask_token_id: u32,
    causal: bool,
    target_kv_layers: Vec<usize>,
    target_index_topk: usize,
    mtp_fusion: String,
    hidden_correction: GlmCorrectionSection,
}

#[derive(Deserialize)]
struct GlmCorrectionSection {
    intermediate_size: usize,
    attentive: GlmAttentiveSection,
}

#[derive(Deserialize)]
struct GlmAttentiveSection {
    source_layer: i64,
    block_mode: String,
    block_kv_in: String,
}

impl Dfly2GlmConfig {
    /// The checkpoint class this module runs.
    pub const ARCHITECTURE: &'static str = "DFlyGlm53DraftModel";

    /// Whether a 'config.json' document names this drafter's class.
    #[must_use]
    pub fn names_class(text: &str) -> bool {
        serde_json::from_str::<serde_json::Value>(text).is_ok_and(|root| {
            root.get("architectures")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|classes| {
                    classes
                        .iter()
                        .any(|class| class.as_str() == Some(Self::ARCHITECTURE))
                })
        })
    }

    /// Parse the GLM DFly2 drafter's 'config.json'.
    ///
    /// # Errors
    /// [ConfigError::Json] for a malformed document and [ConfigError::Invalid], by name, for a
    /// drafter this arm does not run: another class, a rope, a non-causal block, a fusion or
    /// correction mode other than the release's, a route other than the sigmoid noaux top-k, a
    /// dense layer, or a block past [MIN_BLOCK_SIZE]..=[MAX_BLOCK_SIZE].
    pub fn from_json(text: &str) -> Result<Self, ConfigError> {
        let root: GlmRoot =
            serde_json::from_str(text).map_err(|error| ConfigError::Json(error.to_string()))?;
        let refuse = |what: String| Err(ConfigError::Invalid(what));
        if !root
            .architectures
            .iter()
            .any(|name| name == Self::ARCHITECTURE)
        {
            return refuse(format!(
                "architectures {:?} do not name {}",
                root.architectures,
                Self::ARCHITECTURE
            ));
        }
        if !root.model_type.is_empty() && root.model_type != "glm5_next_text" {
            return refuse(format!(
                "model_type {:?}; the GLM drafter is stored as glm5_next_text",
                root.model_type
            ));
        }
        let section = root.dflash_config;
        let attentive = &section.hidden_correction.attentive;
        let checks: [(bool, String); 12] = [
            (
                root.qk_rope_head_dim == 0,
                format!(
                    "qk_rope_head_dim {}; the target's MLA has no rope",
                    root.qk_rope_head_dim
                ),
            ),
            (
                section.causal,
                "dflash_config.causal false; this arm drafts a causal block".to_owned(),
            ),
            (
                section.mtp_fusion == "slot0",
                format!("mtp_fusion {:?}; only slot0 is run", section.mtp_fusion),
            ),
            (
                attentive.block_mode == "gated",
                format!(
                    "attentive.block_mode {:?}; only gated is run",
                    attentive.block_mode
                ),
            ),
            (
                attentive.block_kv_in == "hidden_embed",
                format!(
                    "attentive.block_kv_in {:?}; only hidden_embed is run",
                    attentive.block_kv_in
                ),
            ),
            (
                attentive.source_layer == -1,
                format!(
                    "attentive.source_layer {}; the correction reads the last paired layer (-1)",
                    attentive.source_layer
                ),
            ),
            (
                root.scoring_func == "sigmoid" && root.topk_method == "noaux_tc",
                format!(
                    "scoring_func {:?} / topk_method {:?}; only the sigmoid noaux_tc route is run",
                    root.scoring_func, root.topk_method
                ),
            ),
            (
                root.first_k_dense_replace == 0
                    && root.mlp_layer_types.iter().all(|kind| kind == "sparse"),
                "a dense draft layer; every draft layer here is routed".to_owned(),
            ),
            (
                root.mhc,
                "mhc false; the draft layers run the target's manifold mix".to_owned(),
            ),
            (
                (MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE).contains(&section.block_size),
                format!(
                    "block_size {}; a block takes {MIN_BLOCK_SIZE}..={MAX_BLOCK_SIZE} rows",
                    section.block_size
                ),
            ),
            (
                section.target_kv_layers.len() == root.num_hidden_layers,
                format!(
                    "target_kv_layers {:?} pair {} layers, the drafter has {}",
                    section.target_kv_layers,
                    section.target_kv_layers.len(),
                    root.num_hidden_layers
                ),
            ),
            (
                root.n_shared_experts == 1 && root.num_experts_per_tok <= root.n_routed_experts,
                format!(
                    "{} shared experts, top-{} of {}; the arm runs one shared expert",
                    root.n_shared_experts, root.num_experts_per_tok, root.n_routed_experts
                ),
            ),
        ];
        if let Some((_, what)) = checks.into_iter().find(|(ok, _)| !ok) {
            return refuse(what);
        }
        Ok(Self {
            hidden_size: root.hidden_size,
            vocab_size: root.vocab_size,
            num_hidden_layers: root.num_hidden_layers,
            num_attention_heads: root.num_attention_heads,
            q_lora_rank: root.q_lora_rank,
            kv_lora_rank: root.kv_lora_rank,
            qk_nope_head_dim: root.qk_nope_head_dim,
            v_head_dim: root.v_head_dim,
            moe_intermediate_size: root.moe_intermediate_size,
            n_routed_experts: root.n_routed_experts,
            num_experts_per_tok: root.num_experts_per_tok,
            n_shared_experts: root.n_shared_experts,
            routed_scaling_factor: root.routed_scaling_factor,
            norm_topk_prob: root.norm_topk_prob,
            swiglu_limit: root.swiglu_limit,
            shared_expert_swiglu_clamp: root.shared_expert_swiglu_clamp,
            hc_mult: root.hc_mult,
            hc_sinkhorn_iters: root.hc_sinkhorn_iters,
            hc_eps: root.hc_eps,
            rms_norm_eps: root.rms_norm_eps,
            block_size: section.block_size,
            mask_token_id: section.mask_token_id,
            target_kv_layers: section.target_kv_layers,
            target_index_topk: section.target_index_topk,
            correction_inter: section.hidden_correction.intermediate_size,
        })
    }

    /// The drafts a block proposes after its anchor.
    #[must_use]
    pub const fn drafts(&self) -> usize {
        self.block_size - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The released drafter's document, at its own numbers. The release's file is not
    /// redistributed; this is its structure and its values, as the checkpoint's headers state
    /// them (docs/models/ds41-dfly2-b6.md).
    const RELEASED: &str = r#"{
        "architectures": ["DFlyDeepseekV41DraftModel"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8", "expert_dtype": "fp4",
            "weight_block_size": [32, 32], "scale_fmt": "ue8m0"
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 129280, "hidden_size": 5120, "moe_intermediate_size": 2304,
            "num_hidden_layers": 40, "num_attention_heads": 64, "head_dim": 512,
            "q_lora_rank": 1280, "o_lora_rank": 1024, "o_groups": 8,
            "rms_norm_eps": 1e-20, "swiglu_limit": 10.0, "hc_mult": 4,
            "sliding_window": 128,
            "compress_rope_theta": 160000,
            "compress_ratios": [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                0, 0, 0],
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "index_topk": 512,
            "num_nextn_predict_layers": 3
        },
        "dfly_config": {
            "block_size": 6, "causal_block": false,
            "target_kv_layers": [28, 32, 36], "target_index_layers": [28, 32, 36],
            "index_topk": 512, "mask_token_id": 128799,
            "rope": {"theta": 160000.0, "original_seq_len": 65536, "factor": 16.0,
                     "beta_fast": 32.0, "beta_slow": 1.0},
            "mtp_fusion": "slot0",
            "hidden_correction": {"intermediate_size": 5120},
            "attentive_correction": {"source_layer": -1, "block_keys": true,
                                     "block_mode": "gated", "block_kv_in": "hidden_embed",
                                     "max_block_slots": 16},
            "dense_dtype": "bfloat16"
        }
    }"#;

    /// The GLM release's document at its own numbers (docs/models/glm53-dfly2-b6.md).
    const RELEASED_GLM: &str = r#"{
        "architectures": ["DFlyGlm53DraftModel"], "model_type": "glm5_next_text",
        "hidden_size": 4096, "vocab_size": 154880, "num_hidden_layers": 3,
        "num_attention_heads": 64, "q_lora_rank": 1536, "kv_lora_rank": 512,
        "qk_nope_head_dim": 256, "qk_rope_head_dim": 0, "v_head_dim": 256,
        "moe_intermediate_size": 2048, "n_routed_experts": 128, "num_experts_per_tok": 3,
        "n_shared_experts": 1, "routed_scaling_factor": 2.5, "norm_topk_prob": true,
        "swiglu_limit": 10.0, "shared_expert_swiglu_clamp": true, "scoring_func": "sigmoid",
        "topk_method": "noaux_tc", "first_k_dense_replace": 0,
        "mlp_layer_types": ["sparse", "sparse", "sparse"], "mhc": true, "hc_mult": 4,
        "hc_sinkhorn_iters": 20, "hc_eps": 1e-6, "rms_norm_eps": 1e-5,
        "dflash_config": {
            "block_size": 6, "mask_token_id": 154821, "causal": true,
            "target_kv_layers": [35, 39, 43], "target_index_topk": 2048, "mtp_fusion": "slot0",
            "hidden_correction": {"intermediate_size": 4096,
                "attentive": {"source_layer": -1, "block_mode": "gated",
                              "block_kv_in": "hidden_embed"}}
        }
    }"#;

    #[test]
    fn the_released_glm_drafter_parses_and_a_rope_is_refused() {
        assert!(Dfly2GlmConfig::names_class(RELEASED_GLM));
        let config = Dfly2GlmConfig::from_json(RELEASED_GLM).unwrap();
        assert_eq!(config.target_kv_layers, vec![35, 39, 43]);
        assert_eq!(config.drafts(), 5);
        assert_eq!(config.correction_inter, 4096);
        let roped = RELEASED_GLM.replace("\"qk_rope_head_dim\": 0", "\"qk_rope_head_dim\": 64");
        let error = Dfly2GlmConfig::from_json(&roped).unwrap_err().to_string();
        assert!(error.contains("qk_rope_head_dim 64"), "{error}");
        let parallel = RELEASED_GLM.replace("\"causal\": true", "\"causal\": false");
        assert!(Dfly2GlmConfig::from_json(&parallel).is_err());
        assert!(!Dfly2GlmConfig::names_class(RELEASED));
    }

    #[test]
    fn the_released_drafter_parses() {
        let config = Dfly2Config::from_json(RELEASED).expect("the released config parses");
        assert_eq!(config.block_size, 6);
        assert_eq!(config.drafts(), 5);
        assert_eq!(config.num_hidden_layers, 3);
        assert_eq!(config.target_kv_layers, vec![28, 32, 36]);
        assert_eq!(config.read_positions(), 646);
        assert_eq!(config.q_width(), 64 * 512);
        assert_eq!(config.o_width(), 8 * 1024);
        assert_eq!(config.correction_width(), 10_240);
        assert_eq!(config.expert_block, 32);
        assert_eq!(config.hc_mult, 4);
        assert_eq!(config.mask_token_id, 128_799);
        assert!((config.rope.theta - 160_000.0).abs() < f64::EPSILON);
    }

    /// The release's config does not state the drafter's own routed geometry: its
    /// text_config.n_routed_experts is the target's 384, while the checkpoint stores 128
    /// experts a layer. The parse says so instead of reading the target's number.
    #[test]
    fn the_routed_geometry_is_reported_unsourced() {
        let config = Dfly2Config::from_json(RELEASED).expect("the released config parses");
        assert_eq!(config.routed_experts, None);
        assert_eq!(config.experts_per_token, None);
        let missing = config.unsourced();
        assert_eq!(missing.len(), 2, "{missing:?}");
        assert!(missing[0].contains("routed-expert count"));
        assert!(missing[1].contains("top-k"));
    }

    /// A release that states the drafter's own routed geometry is read, and then nothing is
    /// unsourced.
    #[test]
    fn a_document_that_states_the_routed_geometry_is_complete() {
        let stated = RELEASED.replace(
            "\"dense_dtype\": \"bfloat16\"",
            "\"dense_dtype\": \"bfloat16\", \"n_routed_experts\": 128, \
             \"num_experts_per_tok\": 6",
        );
        let config = Dfly2Config::from_json(&stated).expect("the stated config parses");
        assert_eq!(config.routed_experts, Some(128));
        assert_eq!(config.experts_per_token, Some(6));
        assert!(config.unsourced().is_empty());
    }

    fn target_of(text: &str) -> Dfly2Target {
        let root: RootConfig = serde_json::from_str(text).expect("the test document parses");
        Dfly2Target::from_text(root.text_config).expect("the test target is consistent")
    }

    #[test]
    fn the_released_drafter_fits_its_target() {
        let config = Dfly2Config::from_json(RELEASED).expect("the released config parses");
        let target = target_of(RELEASED);
        config
            .check_target(&target)
            .expect("the drafter fits DeepSeek-V4.1-Flash");
        assert_eq!(target.store_owner(28), Ok(20));
        assert_eq!(target.store_owner(36), Ok(20));
    }

    #[test]
    fn the_targets_own_document_parses() {
        // The target's config.json states its geometry and no drafter section.
        let mut root: serde_json::Value =
            serde_json::from_str(RELEASED).expect("the test document parses");
        let object = root.as_object_mut().expect("the document is an object");
        object.remove("dfly_config");
        let target = Dfly2Target::from_json(&root.to_string()).expect("the target parses");
        let config = Dfly2Config::from_json(RELEASED).expect("the released config parses");
        config
            .check_target(&target)
            .expect("the drafter fits its target's own document");
    }

    #[test]
    fn a_drafter_for_another_target_is_refused() {
        let config = Dfly2Config::from_json(RELEASED).expect("the released config parses");
        let narrow = Dfly2Target {
            hidden_size: 4096,
            ..target_of(RELEASED)
        };
        assert!(config.check_target(&narrow).is_err());
        let shallow = Dfly2Target {
            num_hidden_layers: 45,
            ..target_of(RELEASED)
        };
        assert!(config.check_target(&shallow).is_err());
        let windowless = Dfly2Target {
            sliding_window: 64,
            ..target_of(RELEASED)
        };
        assert!(config.check_target(&windowless).is_err());
    }

    #[test]
    fn a_pairing_that_is_not_a_ratio_one_index_source_is_refused() {
        // Layer 25 compresses at ratio 1 but runs no indexer; layer 37 runs no indexer either.
        // Layer 24 is a legal pairing (ratio 1, index source), just not the one the release
        // chose, and the parse accepts it.
        let legal = RELEASED.replace(
            "[28, 32, 36], \"target_index_layers\": [28, 32, 36]",
            "[24, 32, 36], \"target_index_layers\": [24, 32, 36]",
        );
        assert!(
            Dfly2Config::from_json(&legal).is_ok(),
            "layer 24 pairs legally"
        );
        for layer in [25, 37] {
            let bad = RELEASED.replace(
                "[28, 32, 36], \"target_index_layers\": [28, 32, 36]",
                &format!("[{layer}, 32, 36], \"target_index_layers\": [{layer}, 32, 36]"),
            );
            assert!(
                Dfly2Config::from_json(&bad).is_err(),
                "layer {layer} must be refused"
            );
        }
    }

    #[test]
    fn a_block_the_arm_does_not_run_is_refused() {
        let causal = RELEASED.replace("\"causal_block\": false", "\"causal_block\": true");
        assert!(Dfly2Config::from_json(&causal).is_err());
        let wide = RELEASED.replace("\"block_size\": 6", "\"block_size\": 16");
        assert!(Dfly2Config::from_json(&wide).is_err());
        let narrow = RELEASED.replace("\"block_size\": 6", "\"block_size\": 1");
        assert!(Dfly2Config::from_json(&narrow).is_err());
        let dense = RELEASED.replace("\"dense_dtype\": \"bfloat16\"", "\"dense_dtype\": \"fp8\"");
        assert!(Dfly2Config::from_json(&dense).is_err());
        let fused = RELEASED.replace("\"mtp_fusion\": \"slot0\"", "\"mtp_fusion\": \"slot1\"");
        assert!(Dfly2Config::from_json(&fused).is_err());
        let elsewhere = RELEASED.replace("\"source_layer\": -1", "\"source_layer\": 0");
        assert!(Dfly2Config::from_json(&elsewhere).is_err());
        let hidden = RELEASED.replace(
            "\"block_kv_in\": \"hidden_embed\"",
            "\"block_kv_in\": \"x\"",
        );
        assert!(Dfly2Config::from_json(&hidden).is_err());
        let short = RELEASED.replace(
            "\"target_kv_layers\": [28, 32, 36]",
            "\"target_kv_layers\": [28, 32]",
        );
        assert!(Dfly2Config::from_json(&short).is_err());
    }

    #[test]
    fn a_drafter_only_checkpoint_is_named_for_the_reader() {
        let root: serde_json::Value =
            serde_json::from_str(RELEASED).expect("the test document parses");
        let note = drafter_note(&root).expect("the released document is a drafter");
        assert!(note.contains("3 draft layers"), "{note}");
        assert!(note.contains("blocks of 6"), "{note}");
        assert!(note.contains("5 drafts"), "{note}");
        assert!(note.contains("a 40-layer target"), "{note}");
        let target: serde_json::Value = serde_json::from_str(
            r#"{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41"}"#,
        )
        .expect("the target document parses");
        assert_eq!(drafter_note(&target), None);
        let root: serde_json::Value =
            serde_json::from_str(RELEASED_GLM).expect("the GLM test document parses");
        let note = drafter_note(&root).expect("the released GLM document is a drafter");
        assert!(note.contains("GLM-5.3-Flash's DFly2 drafter"), "{note}");
        assert!(note.contains("3 draft layers"), "{note}");
        assert!(note.contains("blocks of 6"), "{note}");
        assert!(note.contains("docs/models/glm53-dfly2-b6.md"), "{note}");
    }

    #[test]
    fn another_drafters_document_is_refused() {
        let dflash = RELEASED.replace("DFlyDeepseekV41DraftModel", "DFlash2DraftModel");
        let error = Dfly2Config::from_json(&dflash).expect_err("DFlash 2 is not DFly2");
        assert!(
            error.to_string().contains("DFlyDeepseekV41DraftModel"),
            "{error}"
        );
    }
}
