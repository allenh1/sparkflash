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

//! The model configuration: the flat runtime hyperparameters, checked.
//!
//! The engine reads the *runtime* configuration, not the released HF config. Those are different
//! documents: the HF config nests everything under `text_config`/`vision_config` and names a few
//! keys differently, while the runtime config is flat and is what the reference implementation
//! feeds straight into `ModelArgs(**json.load(...))` (inference/generate.py:121-123, and the
//! docstring at model.py:46 says the field names are exactly the JSON keys). This module uses the
//! runtime keys, so a value here and a value in the reference are the same value.
//!
//! [`ModelConfig::v41_flash`] parses the copy of that configuration carried in this crate at
//! `config/deepseek_v41_flash.runtime.json`. The file is a byte-for-byte semantic copy: the same 64
//! keys and values as the released runtime config, re-serialised. Its provenance, including the
//! source digest, is in the `README.md` beside it.
//!
//! Two fields are deliberately absent from the released file and carry the reference's own defaults:
//! `gate_temp` (1.0) and `norm_topk_prob` (true), both declared in `ModelArgs` at model.py:67-68.
//!
//! The checkpoint also ships the released HF `config.json` at its root, and that document is not the
//! runtime one: it nests everything under `text_config`/`vision_config` and renames several keys
//! (`hidden_size` for `dim`, `num_nextn_predict_layers` for `n_mtp_layers`,
//! `routed_scaling_factor` for `route_scale`, and more). [`ModelConfig::from_released_json`] maps it
//! field by field and [`ModelConfig::from_json`] accepts either document, so `sparkflash serve`
//! with `--checkpoint` reads the checkpoint as it was released instead of requiring its `inference/`
//! config to be extracted first. Every key is accounted for - mapped, checked against the value the rest of
//! the engine assumes, or explicitly ignored with its reason - and an unrecognised key is refused by
//! name rather than dropped; `tests/released_config.rs` pins the schema, so the next drift fails a
//! test.
//!
//! The released document carries no `first_k_dense_replace`, `n_group` or `topk_group`, and neither
//! does the runtime one: they are DeepSeek-V3-era fields, every released V4.1 block is a MoE block
//! (model.py:929) and the gate is an ungrouped top-k over all routed experts (model.py:808-823). A
//! document that does carry `first_k_dense_replace` (with the dense `intermediate_size`) gets that
//! many leading blocks whose FFN is one dense gated MLP; the grouped gate stays unread. `gate.bias_vl` is absent for a different reason: it is a tensor
//! rather than a config field, present only where the vision tower exists (model.py:807), and the
//! text path never reads it (forward/moe.rs:461).

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

/// The block a release that does not state one uses: the released power-of-two grid.
fn default_weight_block() -> usize {
    32
}

/// The scale values a release that does not state them uses.
fn default_weight_scale() -> String {
    "ue8m0".to_owned()
}

/// Whether `block` is the released grid's, which the open manifest leaves out as it always did.
fn is_default_weight_block(block: &usize) -> bool {
    *block == default_weight_block()
}

/// Whether `scale` is the released grid's, which the open manifest leaves out as it always did.
fn is_default_weight_scale(scale: &str) -> bool {
    scale == default_weight_scale()
}

use sparkflash_model::format::{FormatLayout, StoredFormat};
use sparkflash_weights::linalg::ScaleGrid;

impl ModelConfig {
    /// The dense projections' stored format, as the checkpoint declares it.
    ///
    /// A dense body that reads the 32 x 32 B12x tiling takes the same arithmetic in that layout;
    /// a 128-tile release is row-major as stored.
    #[must_use]
    pub fn dense_format(&self) -> StoredFormat {
        self.declared_format(&self.dtype, self.weight_block, &self.weight_scale)
    }

    /// The routed experts' stored format, as the checkpoint declares it.
    ///
    /// A 4-bit release names its own convention: `nvfp4-folded` is one E4M3 scale a 16-value
    /// group with a weight global and an activation global, `nvfp4-outer` is the same group
    /// scale with a per-expert amax and outer denominator, and `fp4` is the released row-scaled
    /// MXFP4.
    #[must_use]
    pub fn expert_format(&self) -> StoredFormat {
        let block = if self.expert_dtype.contains("nvfp4") {
            16
        } else if self.expert_dtype.contains("fp4") {
            32
        } else {
            self.weight_block
        };
        self.declared_format(&self.expert_dtype, block, &self.weight_scale)
    }

    /// The per-layer expert formats a joint declaration states, when it states ranges.
    ///
    /// `expert_dtype: "nvfp4-folded@0-3,mx-fp8-row@4-7"` is one format a range; a plain
    /// `expert_dtype` is no list and every layer takes [Self::expert_format].
    #[must_use]
    pub fn expert_formats(&self) -> Option<Vec<sparkflash_model::format::BlockPartFormat>> {
        sparkflash_model::format::block_part_formats(&self.expert_dtype)
    }

    /// The routed experts' format for one backbone layer.
    ///
    /// `None` is a layer the declaration's ranges do not cover, which the bind refuses by name
    /// rather than reading the nearest arithmetic.
    #[must_use]
    pub fn expert_format_at(&self, layer: usize) -> Option<StoredFormat> {
        self.expert_format_at_layer(layer)
    }

    /// The activation rule `layer`'s routed experts apply to their inputs, `None` for wide ones.
    #[must_use]
    pub fn expert_activation_at(
        &self,
        layer: usize,
    ) -> Option<sparkflash_model::format::ActivationRule> {
        self.expert_activations.get(layer).copied().flatten()
    }

    fn expert_format_at_layer(&self, layer: usize) -> Option<StoredFormat> {
        match self.expert_formats() {
            Some(formats) => formats
                .into_iter()
                .find(|format| format.covers(layer))
                .map(|format| format.format),
            None => Some(self.expert_format()),
        }
    }

    fn declared_format(&self, method: &str, block: usize, scale: &str) -> StoredFormat {
        // The packed form is the same arithmetic as BF16 in the one arrangement F2 made: the
        // checkpoint states it by name because no dtype word can say which layout the bytes are
        // in. Every other method parses through the release's vocabulary.
        let format = if method.eq_ignore_ascii_case("packed-bf16") {
            StoredFormat::PACKED_BF16
        } else {
            sparkflash_model::architecture::WeightFormat::from_name(
                Some(method),
                Some(block),
                Some(scale),
            )
            .stored_format()
        };
        if format.values() == sparkflash_model::format::FormatValues::Fp8E4M3
            && format.has_scale(sparkflash_model::format::ScaleKind::PowerOfTwoGrid)
            && !format.has_scale(sparkflash_model::format::ScaleKind::Row)
        {
            format.with_layout(FormatLayout::Tile32)
        } else {
            format
        }
    }

    /// The scale grid a dense weight's companion grid follows.
    ///
    /// The reference and the served host twin multiply a decoded code by its grid entry through
    /// this one value, so a release stored on another grid is read on that grid.
    #[must_use]
    pub fn dense_grid(&self) -> Option<ScaleGrid> {
        grid_of(self.dense_format())
    }

    /// The scale grid a routed expert's companion grid follows.
    #[must_use]
    pub fn expert_grid(&self) -> Option<ScaleGrid> {
        grid_of(self.expert_format())
    }
}

/// The [ScaleGrid] one stored format's scales index by.
///
/// A row scale is one plane a row (the fp4 expert arrangement), a 32-value block is the released
/// dense grid, and any other square block is a tile. An unscaled format has no grid.
#[must_use]
pub fn grid_of(format: StoredFormat) -> Option<ScaleGrid> {
    use sparkflash_model::format::ScaleKind;
    if format.is_unscaled() {
        return None;
    }
    if format.has_scale(ScaleKind::Group) {
        return Some(ScaleGrid::PerRow16);
    }
    if format.has_scale(ScaleKind::Row) {
        return Some(ScaleGrid::PerRow32);
    }
    match format.block() {
        32 => Some(ScaleGrid::Block32),
        side => Some(ScaleGrid::Tile(side)),
    }
}

/// The runtime configuration carried in this crate.
pub const V41_FLASH_RUNTIME_CONFIG: &str =
    include_str!("../config/deepseek_v41_flash.runtime.json");

pub use sparkflash_weights::ConfigError;

/// A grouped-query layer's geometry in a DeepSeek-shaped stack (`gqa_attn_config`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GqaGeometry {
    /// Query heads.
    pub heads: usize,
    /// Key/value heads.
    pub kv_heads: usize,
    /// One head's width.
    pub head_dim: usize,
    /// The floats of a head that rotate: every one (the stack's `partial_rotary_factor` is MLA's).
    pub rotary: usize,
    /// The rotary base: the stack's `rope_theta`, unscaled (the stack's YaRN is MLA's).
    pub theta: f64,
    /// The attention output is multiplied by an activation of the query projection's gate half
    /// (`attn_output_gate`; the activation is the layout's `gqa_attention.gate_activation`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub gated: bool,
    /// The q/k norm weights are zero-centred, `norm(x) * (1 + weight)` (the layout's
    /// `rms_norm.weight = zero_centred`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub zero_centred: bool,
    /// The multimodal rotary's sections over the rotated half-width (`mrope_section`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mrope_section: Option<[usize; 3]>,
    /// Whether the sections interleave over the frequencies (`mrope_interleaved`), the one form
    /// the base turns image positions in.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mrope_interleaved: bool,
    /// Whether the query and key heads each take an RMSNorm over `head_dim` before the rotary
    /// (the layout's `gqa_attention.qk_norm`); `None` where the layout states nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qk_norm: Option<bool>,
    /// The positions a row attends to, itself and the ones before it (`sliding_window` on a
    /// sliding layer); `None` attends to every cached position (doc 12 G3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<usize>,
    /// The rotary's YaRN scaling: its frequencies and the attention factor on its cosine and
    /// sine (doc 12 G4); `None` turns at the plain frequencies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yarn: Option<GqaYarn>,
    /// An output gate from a projection of its own (`g_proj`, Laguna's `gating`): the softplus of
    /// one value a head, or one a channel, multiplied into the attended heads before `wo`
    /// (doc 12 G2). Qwen's query-carried sigmoid gate is [Self::gated].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub own_gate: Option<OwnGate>,
}

/// A grouped-query rotary's YaRN scaling ([sparkflash_weights::gqa::Yarn], here so the geometry
/// serialises).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GqaYarn {
    /// `factor`.
    pub factor: f64,
    /// `original_max_position_embeddings`.
    pub original: usize,
    /// `beta_fast`.
    pub beta_fast: f64,
    /// `beta_slow`.
    pub beta_slow: f64,
    /// `attention_factor`, on the cosine and sine.
    pub attention_factor: f64,
}

impl GqaYarn {
    /// The weights crate's spelling of the same scaling.
    #[must_use]
    pub fn rule(&self) -> sparkflash_weights::gqa::Yarn {
        sparkflash_weights::gqa::Yarn {
            factor: self.factor,
            original: self.original,
            beta_fast: self.beta_fast,
            beta_slow: self.beta_slow,
            attention_factor: self.attention_factor,
        }
    }
}

/// What an output gate of its own projection gates: one value a head, or one a channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OwnGate {
    /// `g_proj` gives one value a head, multiplied into each of the head's floats.
    Heads,
    /// `g_proj` gives one value a channel of the attended heads.
    Channels,
}

impl GqaGeometry {
    /// Refuse, by name, a stated form the base's grouped body cannot run faithfully: a gated
    /// attention whose layout states no q/k norm (the producer's gated attention normalises both,
    /// and running without would drop it silently), and a multimodal rotary over image positions
    /// in a form other than the interleaved one `token_rope_mrope` turns. A text token's three
    /// positions are equal, so its sections turn as the plain rotary does; `text_only` says the
    /// caller feeds text positions alone.
    ///
    /// # Errors
    /// The unrunnable forms, joined into one refusal that names `site`.
    pub fn refuse_unbuilt(&self, site: &str, text_only: bool) -> Result<(), String> {
        let mut unbuilt = Vec::new();
        if self.gated && self.qk_norm.is_none() {
            unbuilt.push(
                "an output-gated attention whose layout states no q/k norm (gqa_attention.qk_norm)",
            );
        }
        if let (Some(section), false) = (self.mrope_section, text_only) {
            if !self.mrope_interleaved {
                unbuilt.push(
                    "the multimodal rotary in contiguous sections over image positions \
                     (gqa_mrope_section without gqa_mrope_interleaved)",
                );
            }
            if 2 * section.iter().sum::<usize>() != self.rotary {
                unbuilt.push(
                    "a multimodal rotary whose sections do not cover the rotated half-width \
                     (gqa_mrope_section)",
                );
            }
        }
        if unbuilt.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "{site}: the base's grouped-query body does not run {}",
                unbuilt.join(", ")
            ))
        }
    }
}

/// A Gated DeltaNet layer's geometry in a DeepSeek-shaped stack (`text_config.linear_*`, the
/// Qwen3-Next spelling).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdnGeometry {
    /// Key heads (`linear_num_key_heads`).
    pub key_heads: usize,
    /// Value heads, a whole multiple of the key heads (`linear_num_value_heads`).
    pub value_heads: usize,
    /// A key head's width (`linear_key_head_dim`).
    pub key_dim: usize,
    /// A value head's width (`linear_value_head_dim`).
    pub value_dim: usize,
    /// The conv's taps (`linear_conv_kernel_dim`).
    pub conv: usize,
}

/// Relative attention (doc 09 A): learned relative-position logits in place of a rotary, a
/// per-head sink logit projected from the query input, L2 clips on the queries, keys and
/// relative state at learned per-head gains, log scaling on the full layers, per-head value
/// RMS norms and a sigmoid output gate; the arithmetic is
/// [sparkflash_weights::relative_attention]. A windowed layer reads the last `window` cached
/// positions; the relative bank covers `rel_extent` distances back.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RelativeGeometry {
    /// Query heads.
    pub heads: usize,
    /// Key/value heads.
    pub kv_heads: usize,
    /// One head's width.
    pub head_dim: usize,
    /// One head's relative-state width.
    pub d_rel: usize,
    /// The distances back the relative bank scores.
    pub rel_extent: usize,
    /// The windowed layers' window; zero for a stack of full layers only.
    pub window: usize,
    /// The query and key L2 clip, zero for none.
    pub qk_clip: f64,
    /// The relative state's L2 clip, zero for none.
    pub rel_clip: f64,
    /// The full layers' log scaling `(n_floor, alpha)`: `tau = 1 + alpha ln(max(1, (p + 1) /
    /// n_floor))`; `None` for a stack whose full layers scale by one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_scaling: Option<(usize, f64)>,
    /// Whether every head's values are RMS-normed (no gain) before the mix.
    pub value_norm: bool,
}

/// Inkling's short convolutions (doc 09 C), each a residual depthwise causal convolution
/// ([sparkflash_weights::short_conv]): every sublayer's output passes a static one
/// (`layers.{l}.attn_out_conv`, `layers.{l}.ffn_out_conv`); a relative layer's keys and values
/// pass a static one on a windowed layer and a dynamic one on a full layer, whose per-token taps
/// are projected from the key or value input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortConvStack {
    /// The taps a convolution reads, the current row's among them.
    pub kernel: usize,
}

/// The routed experts' softcapped SwiGLU (doc 09 M): `cap_g(gate) * sigmoid(gate) * cap_u(up)`,
/// `cap(x) = c * tanh(x / c)` (no cap where `c` is zero), the sigmoid over the uncapped gate
/// (`softcapped_activation.sigmoid_input = uncapped_gate`), in f32.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActivationSoftcaps {
    /// The gate's cap.
    pub gate: f64,
    /// The up projection's cap.
    pub up: f64,
}

/// The block-attention residual (doc 09 R): the stream is one row a position, and each sublayer
/// reads its input as a softmax mix over the position's block summaries and its partial stream;
/// the arithmetic is [sparkflash_weights::block_residual].
///
/// Layer `l`'s attention entry reads the bank `layers.{l}.attn_res_query`, its FFN entry
/// `layers.{l}.ffn_res_query`, and the head `head_res_query` before the final norm. Layer 0's
/// attention entry reads the stream itself (the producer holds no bank for it). The attention
/// sublayer at a block start (`layer % layers_per_block == 0`) pushes the partial onto the
/// summaries and its output becomes the new partial; every other leave adds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockResidualStack {
    /// Decoder layers a summary block spans.
    pub layers_per_block: usize,
    /// Whether every stacked entry is RMS-normed (no gain) before the queries score it.
    pub normalize: bool,
    /// The query rows each layer's attention entry reads, one input a row; zero at layer 0.
    pub attention_queries: Vec<usize>,
}

/// The per-layer n-gram embedding (PLE) a stack's listed layers add to the widened residual
/// before their token mixer (Qwen3.8's `ple_layer_ids`); the arithmetic is
/// [sparkflash_weights::ple].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleStack {
    /// The backbone blocks that carry the branch, ascending (zero-indexed).
    pub layers: Vec<usize>,
    /// The looked-up embedding's width: every head's row, concatenated.
    pub embed_dim: usize,
    /// The depthwise convolution's taps.
    pub conv_kernel: usize,
    /// The longest n-gram the hash reads (also the convolution's dilation).
    pub ngram_size: usize,
    /// Hashed heads per n-gram order.
    pub heads_per_ngram: usize,
    /// The lower bound of every head's bucket count.
    pub vocab_base: u64,
    /// The table's padded row count is a multiple of this.
    pub vocab_multiple: u64,
    /// The checkpoint shards the table is stored in.
    pub shards: usize,
    /// The hash multipliers' seed.
    pub seed: u64,
    /// The id that ends a segment and stands in for a shift outside it.
    pub eos: u32,
}

impl PleStack {
    /// The hashed heads: one set per n-gram order above the unigram.
    #[must_use]
    pub const fn heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// One head's row width.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.embed_dim / if self.heads() == 0 { 1 } else { self.heads() }
    }

    /// The table's bucket layout.
    #[must_use]
    pub fn layout(&self) -> sparkflash_weights::ple::PleLayout {
        sparkflash_weights::ple::PleLayout::new(
            self.heads(),
            self.vocab_base,
            self.vocab_multiple,
            self.shards,
        )
    }

    /// The rows each shard of the table stores.
    #[must_use]
    pub fn shard_rows(&self) -> usize {
        (self.layout().padded_rows / self.shards.max(1) as u64) as usize
    }
}

/// A Kimi Delta Attention layer's geometry in a DeepSeek-shaped stack
/// (`text_config.linear_attn_config`, the GLM-5.3-Flash spelling).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KdaGeometry {
    /// Heads (`num_heads`); the query, key and value share them.
    pub heads: usize,
    /// One head's width (`head_dim`).
    pub head_dim: usize,
    /// The short convolution's taps (`short_conv_kernel_size`).
    pub conv: usize,
    /// The forget gate's lower bound (`gate_lower_bound`).
    pub lower_bound: f64,
}

/// The absorbed (V3-form) MLA's latent: the queries read the key/value latent through `kv_b`'s
/// key rows, and the mixed latent leaves through its value rows. A stack whose layout states
/// the single-latent form has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbsorbedLatent {
    /// The key/value latent's width (`kv_lora_rank`).
    pub kv_lora_rank: usize,
    /// One head's value width (`v_head_dim`).
    pub v_head_dim: usize,
    /// The producer's own order, for parity checks (D125: absorbing a low-rank projection is an allowed reorder): expand every cached position through
    /// `wkv_b` into per-head keys and values, round both to BF16 where the producer's module
    /// output is, and score and mix them. The absorbed form (`false`) is the same linear map
    /// evaluated in another order and is what a rank serves; this is the host reference's second
    /// mode, so the absorbed form's distance from it can be measured on the same inputs.
    pub expanded: bool,
}

/// The wiring a description states beside the release's, each from a layout fact cited to the
/// producer's line (`models/layouts/*.toml`). The release states its own schedule (the previous
/// sublayer's mix, the last pre-mix at the head, f32 values, no pooled keys) and carries `None`,
/// so its open manifest records no field for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StatedWiring {
    /// Each sublayer collapses the copies with the pre-mix its own connection computed
    /// (`manifold_hyper_connection.collapse = own_mix`), not the sublayer's before it.
    pub own_mix: bool,
    /// The head folds the copies by their unweighted mean (`head_fold = mean`), not through the
    /// last pre-mix.
    pub mean_fold: bool,
    /// The producer's type map (`manifold_hyper_connection.stream_update = bfloat16`): the
    /// streams, every module output and every norm's output are BF16, and the values stay f32
    /// only where the producer casts them (the norms' mean square, the mix coefficients and
    /// Sinkhorn, the router, the indexer's scores and pool softmax, the attention's softmax and
    /// the KDA decay, recurrence and state).
    pub bf16_stream: bool,
    /// An FP8 linear's input is quantised at run time on tiles this wide, E4M3 codes at
    /// `amax / 448` in f32 (`quantization_config.activation_scheme = dynamic`); zero when the
    /// stored format reads its input unquantised.
    pub activation_tile: usize,
    /// The indexer's keys are pooled by this many positions (`index_kpool` under
    /// `indexer.pool_compress`); zero for an indexer over single keys.
    pub index_pool: usize,
    /// The selection appends the incomplete pool's visible positions
    /// (`index_kpool_always_select_tail`).
    pub index_tail: bool,
    /// The widened residual is the low-rank gated one (`hyper_connection.form = low_rank`):
    /// each sublayer reads the streams through its connection's bottleneck mix and adds its
    /// output back to each stream under that stream's injection weight, and the head folds the
    /// streams through the stack's mixer with no injection and no final norm
    /// ([sparkflash_weights::lowrank_hyper]). Every sublayer collapses with its own mix.
    #[serde(default, skip_serializing_if = "is_false")]
    pub low_rank: bool,
    /// The residual is one plain stream (every layer's `Residual::Plain` on a stated stack,
    /// Qwen3.6): the low-rank mixer's degenerate case ([sparkflash_weights::lowrank_hyper]), one
    /// stream with no bottleneck. Each sublayer reads the stream through its own norm
    /// (`attn_norm`, `ffn_norm`) and adds its output back with weight one, and the head is the
    /// final norm (`norm.weight`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub plain_residual: bool,
    /// Every RMSNorm's stored gain is zero-centred (`rms_norm.weight = zero_centred`): the
    /// norm multiplies by `1 + w`, widened to f32 (`rms_norm.weight_multiply = f32`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub zero_centred: bool,
    /// The shared expert's output is scaled per token by `sigmoid(shared_gate . x)` before the
    /// sum (`moe.shared_gate = sigmoid`), the gate one `[1, dim]` row (`ffn.shared_gate`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub shared_gate: bool,
    /// On a stated BF16 stream, the router's weights take its logits' type
    /// (`moe.router_weights = logits`): the gate's linear returns BF16 logits, the softmax and
    /// shares run in f32 over them, the selected weights are cast back to BF16 and each routed
    /// output is multiplied by its weight in BF16 (doc 09 N3).
    #[serde(default, skip_serializing_if = "is_false")]
    pub typed_router: bool,
    /// On a stated BF16 stream, the head's linear returns BF16 logits (`lm_head.logits`, N3).
    #[serde(default, skip_serializing_if = "is_false")]
    pub bf16_logits: bool,
    /// The router selects on its scores alone: the architecture states no selection bias, so
    /// the checkpoint holds no `ffn.gate.bias` and the noaux selection runs over a zero bias,
    /// which is the plain top-k of the scores.
    #[serde(default, skip_serializing_if = "is_false")]
    pub unbiased_router: bool,
    /// The Gated DeltaNet's output norm gates by a sigmoid (`text_config.output_gate_type =
    /// sigmoid`, the architecture's), not the SiLU the Qwen3-Next form takes.
    #[serde(default, skip_serializing_if = "is_false")]
    pub gdn_sigmoid_gate: bool,
    /// The grouped-query layers' indexer pools its raw keys by their mean (`sparse_indexer.pool
    /// = mean`, Qwen's QSA): each complete `index_pool`-key block's f32 mean is RMS-normed by the
    /// indexer's key norm and turned at the block's first position, each pool scores the sum over
    /// index heads of `relu(q . k)` over `sqrt(index_head_dim)`, and the attention reads the best
    /// `index_topk / index_pool` pools and the incomplete pool's positions.
    #[serde(default, skip_serializing_if = "is_false")]
    pub index_mean_pool: bool,
    /// A routed expert stores its gate and up projections as one `w13`, `[2 * inter, dim]`, row
    /// `2c` the gate of column `c` and `2c + 1` its up (`moe.gate_up = interleaved`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub interleaved_gate_up: bool,
    /// The embedding row passes an RMSNorm with the stored `embed_norm.weight` gain before the
    /// first block (`embedding.norm = rms`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub embedding_norm: bool,
    /// A draft stage's entry folds the streams of the row it reads by their sum
    /// (`hyper_connection.draft_fold = sum`), not their mean.
    #[serde(default, skip_serializing_if = "is_false")]
    pub draft_sum_fold: bool,
    /// A draft stage's entry folds nothing: it projects each stream of the row it reads and adds
    /// the embedding's projection to every one (`hyper_connection.draft_fold = each`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub draft_each: bool,
    /// On a BF16 stream, an RMSNorm multiplies the normalised f32 row by its gain widened to f32
    /// and rounds the product once (`rms_norm.weight_multiply = f32`, Inkling's RMSNorm), not
    /// GLM's normalise-round-multiply-round. The f32 stream multiplies in f32 already and never
    /// sets it.
    #[serde(default, skip_serializing_if = "is_false")]
    pub wide_norm_product: bool,
    /// On a stated BF16 stream, the router's linear returns BF16 logits and its f32 score reads
    /// them (`moe.router_logits = bfloat16`, Laguna's `F.linear(...).float()`); the selected
    /// shares are cast to BF16 and each routed output multiplied by its weight in BF16, as
    /// [Self::typed_router]'s are, while the score stays the stated rule's (doc 12 G5).
    #[serde(default, skip_serializing_if = "is_false")]
    pub bf16_router_logits: bool,
    /// On a stated BF16 stream, a token's weighted expert rows are summed in BF16, in ascending
    /// expert order, each add rounded (`moe.combine = bfloat16`, Laguna's `index_add_` into a
    /// BF16 row), not summed in f32 and cast once.
    #[serde(default, skip_serializing_if = "is_false")]
    pub bf16_combine: bool,
    /// The route scale multiplies a token's routed sum, in its type, before the shared expert is
    /// added (`moe.route_scale = routed_sum`, Laguna's), not each selected weight.
    #[serde(default, skip_serializing_if = "is_false")]
    pub scale_routed_sum: bool,
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl StatedWiring {
    /// Whether every field is the release's, so a description states nothing beside it.
    #[must_use]
    pub fn is_release(&self) -> bool {
        *self == Self::default()
    }

    /// Whether the residual runs on the low-rank mixer: the gated low-rank form, or its one-stream
    /// plain case.
    #[must_use]
    pub const fn low_rank_mixer(&self) -> bool {
        self.low_rank || self.plain_residual
    }
}

/// Whether a width is zero: a stack without the block it sizes, whose field the open manifest
/// leaves out so the released configuration records the fields it always has.
fn is_zero(value: &usize) -> bool {
    *value == 0
}

fn is_unset(value: &f64) -> bool {
    *value == 0.0
}

/// A backbone block's token mixer, as [ModelConfig::mixer] answers it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mixer {
    /// The released multi-head latent attention.
    Mla,
    /// Grouped-query attention, with the stack's geometry.
    Gqa(GqaGeometry),
    /// A Gated DeltaNet, with the stack's geometry.
    Gdn(GdnGeometry),
    /// Kimi Delta Attention, with the stack's geometry.
    Kda(KdaGeometry),
    /// Relative attention, with the stack's geometry; `windowed` on a sliding layer.
    Relative {
        /// The stack's geometry.
        geometry: RelativeGeometry,
        /// Whether the layer reads the last `window` positions only.
        windowed: bool,
    },
}

/// The hyperparameters of one DeepSeek-V4.1-Flash-shaped model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Size of the token vocabulary.
    pub vocab_size: usize,
    /// Residual stream width.
    pub dim: usize,
    /// Intermediate width of one routed expert.
    pub moe_inter_dim: usize,
    /// The backbone blocks whose FFN is one dense gated MLP instead of the MoE block
    /// (`first_k_dense_replace`), ascending. The released stack has none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dense_ffn_layers: Vec<usize>,
    /// The dense gated MLP's intermediate width (`intermediate_size`); zero without one.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub dense_inter_dim: usize,
    /// The backbone blocks whose token mixer is grouped-query attention instead of MLA
    /// (`layer_types` naming `gqa_attention`), ascending. The released stack has none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gqa_layers: Vec<usize>,
    /// The grouped-query layers' geometry (`gqa_attn_config`); `None` without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gqa: Option<GqaGeometry>,
    /// The grouped-query blocks that slide over a window, ascending, beside [Self::gqa_layers]
    /// (Laguna's `sliding_attention` layers, doc 12 G3). Empty on every other stack.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gqa_windowed_layers: Vec<usize>,
    /// Their geometry: their own heads, window and rotary; `None` without them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gqa_windowed: Option<GqaGeometry>,
    /// The backbone blocks whose token mixer is a Gated DeltaNet instead of MLA (`layer_types`
    /// naming `linear_attention`), ascending. The released stack has none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gdn_layers: Vec<usize>,
    /// The Gated DeltaNet layers' geometry; `None` without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gdn: Option<GdnGeometry>,
    /// The backbone blocks whose token mixer is Kimi Delta Attention instead of MLA
    /// (`linear_attn_config.kda_layers`), ascending. The released stack has none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kda_layers: Vec<usize>,
    /// The Kimi Delta Attention layers' geometry; `None` without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kda: Option<KdaGeometry>,
    /// The per-layer n-gram embedding; `None` without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple: Option<PleStack>,
    /// The block-attention residual in place of the widened one; `None` without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_residual: Option<BlockResidualStack>,
    /// The backbone blocks whose token mixer is relative attention, ascending.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relative_layers: Vec<usize>,
    /// The relative layers that read a window, ascending (a subset of `relative_layers`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relative_windowed: Vec<usize>,
    /// The relative layers' geometry; `None` without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative: Option<RelativeGeometry>,
    /// The short convolutions; `None` without them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_conv: Option<ShortConvStack>,
    /// The routed experts' softcapped SwiGLU; `None` for the plain (or clamped) one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub softcaps: Option<ActivationSoftcaps>,
    /// Each backbone layer's expert activation rule (D127: activations follow the release's recipe): the release's
    /// `required_activation_quantization` under the profile's `numerics.activations`; empty when
    /// the release states none or the profile runs them wide.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expert_activations: Vec<Option<sparkflash_model::format::ActivationRule>>,
    /// The head's logit softcap `c * tanh(x / c)`; `None` for uncapped logits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logit_softcap: Option<f64>,
    /// The ids past this one score nothing (the vocabulary's padding); zero when every id the
    /// head computes is a token.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub unpadded_vocab: usize,
    /// The router holds no image-span bias (`ffn.gate.bias_vl`) beside a vision tower: a
    /// described stack whose layout declares none (Inkling's, GLM's). The release's own tower
    /// makes the bias exist (model.py:807), so false keeps that reading.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_image_routing_bias: bool,
    /// The absorbed MLA's latent, when the layout states that form; `None` for the released
    /// single-latent form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub absorbed_latent: Option<AbsorbedLatent>,
    /// The pooled indexer's key LayerNorm epsilon (`sparse_indexer.key_norm_eps`), zero for a
    /// stack whose indexer has no key norm of its own.
    #[serde(default, skip_serializing_if = "is_unset")]
    pub index_key_norm_eps: f64,
    /// The wiring the description states beside the release's; `None` for the release.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wiring: Option<StatedWiring>,
    /// Backbone blocks.
    pub n_layers: usize,
    /// DSpark MTP stages, which the checkpoint names `mtp.{0..n_mtp_layers-1}`.
    pub n_mtp_layers: usize,
    /// Tokens one DSpark block drafts.
    pub dspark_block_size: usize,
    /// The token a draft slot is seeded with when nothing better is known.
    pub dspark_noise_token_id: u32,
    /// The backbone layers whose hidden states feed the MTP stages.
    pub dspark_target_layer_ids: Vec<usize>,
    /// Width of the Markov head's embedding.
    pub dspark_markov_rank: usize,
    /// Routed experts per MTP stage.
    pub dspark_n_routed_experts: usize,
    /// Experts activated per token per MTP stage.
    pub dspark_n_activated_experts: usize,
    /// Query heads.
    pub n_heads: usize,
    /// Routed experts per backbone block.
    pub n_routed_experts: usize,
    /// Shared experts. The reference asserts this is exactly 1 (model.py:886).
    pub n_shared_experts: usize,
    /// Experts activated per token per backbone block.
    pub n_activated_experts: usize,
    /// The routing score function: `sqrtsoftplus`, `sigmoid` or `softmax`.
    pub score_func: String,
    /// Multiplier applied to the routed weights after normalisation.
    pub route_scale: f64,
    /// Clamp applied to the SwiGLU gate branch.
    pub swiglu_limit: f64,
    /// Query LoRA rank.
    pub q_lora_rank: usize,
    /// MLA latent width, including the rotated slice.
    pub head_dim: usize,
    /// The last `rope_head_dim` dims of `head_dim` are rotated.
    pub rope_head_dim: usize,
    /// RMSNorm epsilon.
    pub norm_eps: f64,
    /// Output projection groups.
    pub o_groups: usize,
    /// Per-group output width.
    pub o_lora_rank: usize,
    /// Sliding window width.
    pub window_size: usize,
    /// Layers that own the main KV and publish index keys.
    pub kv_source_layers: Vec<usize>,
    /// Layers that run an HSI indexer.
    pub index_source_layers: Vec<usize>,
    /// The trained sequence length, which sizes the RoPE scaling.
    pub original_seq_len: usize,
    /// RoPE base.
    pub rope_theta: f64,
    /// RoPE scaling factor.
    pub rope_factor: f64,
    /// RoPE correction bound (fast).
    pub beta_fast: f64,
    /// RoPE correction bound (slow).
    pub beta_slow: f64,
    /// Indexer heads.
    pub index_n_heads: usize,
    /// Indexer head width.
    pub index_head_dim: usize,
    /// Index entries kept per query.
    pub index_topk: usize,
    /// The layer that builds the HSI candidate pool.
    pub candidate_source_layer: usize,
    /// Blocks in that pool.
    pub candidate_topk_blocks: usize,
    /// Tokens per pool block.
    pub candidate_block_size: usize,
    /// mHC streams: the stream count `n`, giving `hc_dim = n * dim`.
    pub hc_mult: usize,
    /// Sinkhorn iterations used to normalise the mHC coefficients.
    pub hc_sinkhorn_iters: usize,
    /// mHC epsilon.
    pub hc_eps: f64,
    /// Layers carrying an Engram table.
    pub engram_layer_ids: Vec<usize>,
    /// The Engram vocabulary as the config declares it.
    pub engram_vocab_size: usize,
    /// Rows in each Engram table, one per layer in `engram_layer_ids`.
    pub engram_num_embeddings: Vec<usize>,
    /// Longest n-gram the Engram keys on.
    pub engram_max_ngram_size: usize,
    /// The padding token the Engram compressor skips.
    pub engram_pad_id: u32,
    /// The compressed vocabulary the Engram keys are drawn from.
    pub engram_compressed_vocab_size: usize,
    /// Engram heads.
    pub engram_n_heads: usize,
    /// Engram head width.
    pub engram_head_dim: usize,
    /// The dense weight format, as the config spells it (`fp8`).
    pub dtype: String,
    /// The expert weight format (`fp4`, or `fp8` for a release that stores the experts as tiles).
    pub expert_dtype: String,
    /// The block one weight scale covers: 32 for a power-of-two grid, 128 for a tile.
    #[serde(
        default = "default_weight_block",
        skip_serializing_if = "is_default_weight_block"
    )]
    pub weight_block: usize,
    /// The scale plane's values, as the config spells them (`ue8m0`, `f32` or `bf16`).
    #[serde(
        default = "default_weight_scale",
        skip_serializing_if = "is_default_weight_scale"
    )]
    pub weight_scale: String,
    /// RoPE base for the compressor.
    pub compress_rope_theta: f64,
    /// Per-layer compression ratio, over `n_layers + n_mtp_layers` entries.
    pub compress_ratios: Vec<usize>,
    /// The image placeholder token, or None when the checkpoint names none: then no id is a
    /// placeholder, and a prompt may hold any of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_token_id: Option<u32>,
    /// Routing temperature. Absent from the released config; the reference default is 1.0.
    #[serde(default = "default_gate_temp")]
    pub gate_temp: f64,
    /// Whether the top-k routing weights are renormalised. Absent from the released config; the
    /// reference default is true.
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    /// Vision tower depth, or `None` when the config carries no vision tower.
    #[serde(default)]
    pub vision_n_layers: Option<usize>,
    /// Vision tower width.
    #[serde(default)]
    pub vision_dim: Option<usize>,
    /// Vision tower heads.
    #[serde(default)]
    pub vision_n_heads: Option<usize>,
    /// Vision MLP width.
    #[serde(default)]
    pub vision_inter_dim: Option<usize>,
    /// Vision patch size.
    #[serde(default)]
    pub vision_patch_size: Option<usize>,
    /// Vision patch downsample ratio.
    #[serde(default)]
    pub vision_downsample_ratio: Option<usize>,
    /// Most tokens one image may contribute.
    #[serde(default)]
    pub vision_max_n_token: Option<usize>,
    /// Fewest pixels an image may have.
    #[serde(default)]
    pub vision_min_pixels: Option<usize>,
    /// Aspect-ratio bound for image resizing.
    #[serde(default)]
    pub vision_max_wh_ratio: Option<f64>,
    /// Vision RoPE base.
    #[serde(default)]
    pub vision_rope_theta: Option<f64>,
}

fn default_gate_temp() -> f64 {
    1.0
}

fn default_norm_topk_prob() -> bool {
    true
}

impl ModelConfig {
    /// The released DeepSeek-V4.1-Flash runtime configuration, parsed from the copy in this crate.
    ///
    /// Parsing rather than constructing is deliberate: it puts the shipped constants through the
    /// same deserialiser a user's own config goes through, so a key this struct stops accepting is
    /// a test failure rather than a silent divergence between two constructors.
    pub fn v41_flash() -> Result<Self, ConfigError> {
        Self::from_json(V41_FLASH_RUNTIME_CONFIG)
    }

    /// Parse a configuration from JSON and check it.
    ///
    /// Accepts either of the two documents the checkpoint distribution carries: the flat runtime
    /// configuration ([the copy in this crate](V41_FLASH_RUNTIME_CONFIG)) and the released HF
    /// `config.json`, which [`ModelConfig::from_released_json`] maps. A `text_config` key selects
    /// the released reader; the two shapes cannot be confused.
    pub fn from_json(text: &str) -> Result<Self, ConfigError> {
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|e| ConfigError::Json(e.to_string()))?;
        let released_document = value.get("text_config").is_some();
        let architecture = if released_document {
            Some(crate::architecture::architecture_from_json(text)?)
        } else {
            None
        };
        let config = if released_document {
            released::from_value(value)?
        } else {
            serde_json::from_value(value).map_err(|e| ConfigError::Json(e.to_string()))?
        };
        config.validate()?;
        if let Some(architecture) = architecture {
            config.cross_check(&architecture)?;
        }
        Ok(config)
    }

    /// Parse the released HF `config.json` - the checkpoint's own configuration document.
    ///
    /// This is the document the checkpoint ships at its root, not the flat runtime copy in this crate:
    /// the same model, nested under `text_config`/`vision_config` with the HF key names. The
    /// mapping is explicit and total - a key the released document carries is assigned to a field,
    /// checked against the value the rest of the engine assumes, or ignored with its reason - and a
    /// key this loader was not written for is an error naming the key.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Json`] when the document does not have the released schema, and
    /// [`ConfigError::Invalid`] when a value contradicts an assumption the engine makes elsewhere.
    pub fn from_released_json(text: &str) -> Result<Self, ConfigError> {
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|e| ConfigError::Json(e.to_string()))?;
        let architecture = crate::architecture::architecture_from_json(text)?;
        let config = released::from_value(value)?;
        config.validate()?;
        config.cross_check(&architecture)?;
        Ok(config)
    }

    /// The released configuration, parsed once and cached.
    ///
    /// The shipped configuration is a compile-time constant that a test parses on every run, so a
    /// failure here would already have failed the build's tests. Panicking is therefore honest: it
    /// means the crate and its own fixture disagree, not that a user supplied something bad.
    ///
    /// # Panics
    ///
    /// Panics if the shipped configuration does not parse or does not validate.
    pub fn v41_flash_cached() -> &'static ModelConfig {
        static CACHED: OnceLock<ModelConfig> = OnceLock::new();
        CACHED.get_or_init(|| {
            ModelConfig::v41_flash().expect("the shipped runtime configuration must parse")
        })
    }

    /// A structurally complete configuration with tiny shapes, for tests that must run without the
    /// checkpoint.
    ///
    /// Every relation the real model has is preserved - a real compressor layer, a real indexer
    /// layer, an Engram layer, an MTP stage - so a test that walks the plan exercises the same code
    /// paths at a size that fits in a few kilobytes.
    pub fn tiny() -> Self {
        ModelConfig {
            vocab_size: 128,
            dim: 64,
            moe_inter_dim: 32,
            dense_ffn_layers: Vec::new(),
            dense_inter_dim: 0,
            gqa_layers: Vec::new(),
            gqa: None,
            gqa_windowed_layers: Vec::new(),
            gqa_windowed: None,
            gdn_layers: Vec::new(),
            gdn: None,
            kda_layers: Vec::new(),
            kda: None,
            ple: None,
            block_residual: None,
            relative_layers: Vec::new(),
            relative_windowed: Vec::new(),
            relative: None,
            short_conv: None,
            softcaps: None,
            expert_activations: Vec::new(),
            logit_softcap: None,
            unpadded_vocab: 0,
            no_image_routing_bias: false,
            absorbed_latent: None,
            index_key_norm_eps: 0.0,
            wiring: None,
            n_layers: 2,
            n_mtp_layers: 1,
            dspark_block_size: 2,
            dspark_noise_token_id: 127,
            dspark_target_layer_ids: vec![1],
            dspark_markov_rank: 8,
            dspark_n_routed_experts: 2,
            dspark_n_activated_experts: 1,
            n_heads: 2,
            n_routed_experts: 4,
            n_shared_experts: 1,
            n_activated_experts: 2,
            score_func: "sqrtsoftplus".to_string(),
            route_scale: 1.5,
            swiglu_limit: 10.0,
            q_lora_rank: 32,
            head_dim: 16,
            rope_head_dim: 4,
            norm_eps: 1e-20,
            o_groups: 2,
            o_lora_rank: 8,
            window_size: 8,
            kv_source_layers: vec![0],
            index_source_layers: vec![0, 1],
            original_seq_len: 64,
            rope_theta: 10_000.0,
            rope_factor: 2.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            index_n_heads: 2,
            index_head_dim: 8,
            index_topk: 4,
            candidate_source_layer: 0,
            candidate_topk_blocks: 4,
            candidate_block_size: 2,
            hc_mult: 2,
            hc_sinkhorn_iters: 2,
            hc_eps: 1e-6,
            engram_layer_ids: vec![1],
            engram_vocab_size: 100,
            // Large enough for the whole bucket range: the reference indexes the table with the
            // hash id itself (model.py:309, 317), so the rows have to cover every offset plus every
            // one of the (orders - 1) * n_heads bucket primes, which for this vocabulary are drawn
            // just above engram_vocab_size. 64 rows was smaller than the sum of two such primes and
            // made tiny an invalid configuration the layout refused.
            engram_num_embeddings: vec![1024],
            engram_max_ngram_size: 2,
            engram_pad_id: 2,
            engram_compressed_vocab_size: 32,
            engram_n_heads: 2,
            engram_head_dim: 8,
            dtype: "fp8".to_string(),
            expert_dtype: "fp4".to_string(),
            weight_block: 32,
            weight_scale: "ue8m0".to_string(),
            compress_rope_theta: 160_000.0,
            compress_ratios: vec![2, 2, 0],
            image_token_id: Some(127),
            gate_temp: 1.0,
            norm_topk_prob: true,
            vision_n_layers: None,
            vision_dim: None,
            vision_n_heads: None,
            vision_inter_dim: None,
            vision_patch_size: None,
            vision_downsample_ratio: None,
            vision_max_n_token: None,
            vision_min_pixels: None,
            vision_max_wh_ratio: None,
            vision_rope_theta: None,
        }
    }

    /// Check the relations the architecture depends on.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let bad = |field: &'static str, detail: String| Err(ConfigError::Invalid { field, detail });
        if self.dim == 0 || self.moe_inter_dim == 0 || self.n_heads == 0 || self.head_dim == 0 {
            return bad(
                "dim",
                "the model shape must be non-zero in every dimension".into(),
            );
        }
        if self.head_dim < self.rope_head_dim {
            return bad(
                "rope_head_dim",
                format!(
                    "the rotated slice ({}) is wider than the latent ({})",
                    self.rope_head_dim, self.head_dim
                ),
            );
        }
        if !self.rope_head_dim.is_multiple_of(2) {
            return bad(
                "rope_head_dim",
                "RoPE rotates pairs, so this must be even".into(),
            );
        }
        // The absorbed form leaves through `wo` whole; only the grouped output has groups. The
        // latent's projections are the MLA's: a stack with no MLA block (Inkling's relative
        // layers) states none.
        let grouped_output = self.absorbed_latent.is_none();
        let runs_mla = (0..self.n_layers + self.n_mtp_layers)
            .any(|layer| matches!(self.mixer(layer), Ok(Mixer::Mla)));
        if runs_mla
            && ((grouped_output && (self.o_groups == 0 || self.o_lora_rank == 0))
                || self.q_lora_rank == 0)
        {
            return bad(
                "o_groups",
                "the attention projections must be non-zero".into(),
            );
        }
        // A stack states one shared expert (the reference asserts exactly one) or none.
        if self.n_shared_experts > 1 {
            return bad(
                "n_shared_experts",
                format!(
                    "the base runs one shared expert or none, this config has {}",
                    self.n_shared_experts
                ),
            );
        }
        if self.n_activated_experts == 0 || self.n_activated_experts > self.n_routed_experts {
            return bad(
                "n_activated_experts",
                "top-k must be in 1..=n_routed_experts".into(),
            );
        }
        // A stack whose draft taps no target layers runs no DSpark stage, so it routes no
        // draft experts.
        let drafts = !self.dspark_target_layer_ids.is_empty();
        if drafts
            && (self.dspark_n_activated_experts == 0
                || self.dspark_n_activated_experts > self.dspark_n_routed_experts)
        {
            return bad(
                "dspark_n_activated_experts",
                "the MTP top-k must be in 1..=dspark_n_routed_experts".into(),
            );
        }
        let expected = self.n_layers + self.n_mtp_layers;
        if self.compress_ratios.len() != expected {
            return bad(
                "compress_ratios",
                format!(
                    "expected one ratio per backbone layer and MTP stage ({expected}), found {}",
                    self.compress_ratios.len()
                ),
            );
        }
        // A retired convention spelling is refused by name: the lenient reader would take any
        // `nvfp4` name as the folded convention.
        if let Some((retired, current)) =
            sparkflash_model::format::retired_format_name(&self.expert_dtype)
        {
            return bad(
                "quantization_config.expert_dtype",
                format!(
                    "{:?}: the format name {retired:?} is retired, the convention is now spelled \
                     {current:?}",
                    self.expert_dtype
                ),
            );
        }
        if let Some(ranges) = self.expert_formats() {
            for range in &ranges {
                if range.first > range.last || range.last >= self.n_layers {
                    return bad(
                        "quantization_config.expert_dtype",
                        format!(
                            "the range {}..={} is outside the {} backbone layers",
                            range.first, range.last, self.n_layers
                        ),
                    );
                }
            }
            for layer in 0..self.n_layers {
                if !ranges.iter().any(|range| range.covers(layer)) {
                    return bad(
                        "quantization_config.expert_dtype",
                        format!("the ranges name no expert format for layer {layer}"),
                    );
                }
            }
        }

        for (field, ids) in [
            ("kv_source_layers", &self.kv_source_layers),
            ("index_source_layers", &self.index_source_layers),
        ] {
            if let Some(&id) = ids.iter().find(|&&id| id >= self.n_layers) {
                return bad(field, format!("layer {id} is not a backbone layer"));
            }
        }
        if self.candidate_source_layer >= self.n_layers {
            return bad(
                "candidate_source_layer",
                "the pool builder must be a backbone layer".into(),
            );
        }
        if self.engram_layer_ids.len() != self.engram_num_embeddings.len() {
            return bad(
                "engram_num_embeddings",
                format!(
                    "expected one row count per Engram layer ({}), found {}",
                    self.engram_layer_ids.len(),
                    self.engram_num_embeddings.len()
                ),
            );
        }
        if let Some(&id) = self
            .engram_layer_ids
            .iter()
            .find(|&&id| id >= self.n_layers)
        {
            return bad(
                "engram_layer_ids",
                format!("layer {id} is not a backbone layer"),
            );
        }
        if !self.engram_layer_ids.is_empty()
            && (self.engram_n_heads == 0 || self.engram_head_dim == 0)
        {
            return bad(
                "engram_head_dim",
                "the Engram heads must be non-zero".into(),
            );
        }
        if drafts && self.dspark_target_layer_ids.len() != self.n_mtp_layers {
            return bad(
                "dspark_target_layer_ids",
                format!(
                    "expected one target layer per MTP stage ({}), found {}",
                    self.n_mtp_layers,
                    self.dspark_target_layer_ids.len()
                ),
            );
        }
        // Each target must NAME a backbone layer, not merely be a plausible count: the released
        // model targets 37, 38 and 39 of 40 layers (model.py:1111-1113). A configuration whose target
        // index is out of range describes a model that cannot exist, and the plan would happily
        // describe it, so it is refused here.
        for &id in &self.dspark_target_layer_ids {
            if id >= self.n_layers {
                return bad(
                    "dspark_target_layer_ids",
                    format!(
                        "target layer {id} is not a backbone layer of {}",
                        self.n_layers
                    ),
                );
            }
        }
        // The window is the single-latent MLA's ring; the absorbed form keeps every position. A
        // block residual mixes the stream in place of the manifold, and a plain residual adds
        // each branch to its one stream, so neither states Sinkhorn passes.
        if (runs_mla && grouped_output && self.window_size == 0)
            || self.hc_mult == 0
            || (self.hc_sinkhorn_iters == 0
                && self.block_residual.is_none()
                && !self.stated().plain_residual)
        {
            return bad(
                "window_size",
                "the attention and mHC widths must be non-zero".into(),
            );
        }
        Ok(())
    }

    /// Whether the configuration carries a vision tower.
    ///
    /// The tower is what makes `ffn.gate.bias_vl` exist at all (model.py:807 creates the bias inside
    /// the `vision_enabled` branch), so a plan must ask this rather than assume the released shape.
    ///
    /// Zero disables the vision path in exactly the way an absent field does: `vision_n_layers`
    /// defaults to 0 and the reference computes `self.vision_enabled = self.vision_n_layers > 0`
    /// (model.py:116-117, 138-140). Testing for `Some(_)` rather than a positive count would accept
    /// the reference's own disabled sentinel and plan 43 `ffn.gate.bias_vl` tensors that a
    /// vision-disabled checkpoint cannot contain.
    pub fn vision_enabled(&self) -> bool {
        self.vision_n_layers.is_some_and(|layers| layers > 0)
    }

    /// Whether the router holds the image-span bias `ffn.gate.bias_vl`: a vision tower's,
    /// unless the description states the router has none ([Self::no_image_routing_bias]).
    pub fn image_routing_bias(&self) -> bool {
        self.vision_enabled() && !self.no_image_routing_bias
    }

    /// The per-layer routed-expert counts a coverage recorder is seeded with.
    ///
    /// A block whose FFN is one dense MLP is listed with none, which is how the committed layout
    /// states it: the dump's layer rows then carry an empty hit vector rather than the stack's
    /// expert count, so an expert hit is never attributed to a layer that routes none.
    #[must_use]
    pub fn routed_experts_by_layer(&self) -> Vec<usize> {
        (0..self.n_layers)
            .map(|layer| {
                if self.dense_ffn_layers.contains(&layer) {
                    0
                } else {
                    self.n_routed_experts
                }
            })
            .collect()
    }

    /// The wiring the description states beside the release's (the release's own when none).
    #[must_use]
    pub fn stated(&self) -> StatedWiring {
        self.wiring.unwrap_or_default()
    }

    /// The token mixer of backbone block `layer`: grouped-query attention, a Gated DeltaNet or
    /// Kimi Delta Attention where [Self::gqa_layers], [Self::gdn_layers] or [Self::kda_layers]
    /// lists it, with the stack's geometry, and MLA
    /// otherwise. Every reader of a block's mixer asks here, so a stacked block has one answer.
    ///
    /// # Errors
    /// A block listed without its stack's geometry: the document parser refuses that, so only a
    /// configuration put together by hand reaches it.
    pub fn mixer(&self, layer: usize) -> Result<Mixer, String> {
        if self.relative_layers.contains(&layer) {
            return self
                .relative
                .map(|geometry| Mixer::Relative {
                    geometry,
                    windowed: self.relative_windowed.contains(&layer),
                })
                .ok_or_else(|| {
                    format!("block {layer} is relative attention and the stack has no geometry")
                });
        }
        if self.gdn_layers.contains(&layer) {
            return self.gdn.map(Mixer::Gdn).ok_or_else(|| {
                format!("block {layer} is a Gated DeltaNet and the stack has no geometry")
            });
        }
        if self.kda_layers.contains(&layer) {
            return self.kda.map(Mixer::Kda).ok_or_else(|| {
                format!("block {layer} is Kimi Delta Attention and the stack has no geometry")
            });
        }
        if self.gqa_windowed_layers.contains(&layer) {
            return self.gqa_windowed.map(Mixer::Gqa).ok_or_else(|| {
                format!(
                    "block {layer} is windowed grouped-query attention and the stack has no geometry for it"
                )
            });
        }
        if self.gqa_layers.contains(&layer) {
            return self.gqa.map(Mixer::Gqa).ok_or_else(|| {
                format!("block {layer} is grouped-query attention and the stack has no geometry")
            });
        }
        Ok(Mixer::Mla)
    }

    /// Every grouped-query block, full and sliding, in layer order.
    #[must_use]
    pub fn grouped_layers(&self) -> Vec<usize> {
        let mut layers: Vec<usize> = self
            .gqa_layers
            .iter()
            .chain(&self.gqa_windowed_layers)
            .copied()
            .collect();
        layers.sort_unstable();
        layers.dedup();
        layers
    }

    /// A grouped-query block's geometry: a sliding layer's own (`gqa_windowed`), else the
    /// stack's (`gqa`), as [Self::mixer] chooses; `None` for another block. An MTP stage past
    /// the backbone ([Self::is_mtp]) is a full block, so it takes the stack's (Qwen4's and
    /// Qwen3.8's single stage attends as their full layers do).
    #[must_use]
    pub fn grouped_geometry(&self, layer: usize) -> Option<GqaGeometry> {
        if self.gqa_windowed_layers.contains(&layer) {
            self.gqa_windowed
        } else if self.gqa_layers.contains(&layer) || self.is_mtp(layer) {
            self.gqa
        } else {
            None
        }
    }

    /// Whether a layer index addresses an MTP stage rather than a backbone block.
    pub fn is_mtp(&self, layer: usize) -> bool {
        layer >= self.n_layers
    }

    /// The routed and activated expert counts for a block, which differ between the backbone and the
    /// MTP stages (model.py:142-149, `get_moe_config`).
    pub fn moe_config(&self, layer: usize) -> (usize, usize) {
        if self.is_mtp(layer) {
            (
                self.dspark_n_routed_experts,
                self.dspark_n_activated_experts,
            )
        } else {
            (self.n_routed_experts, self.n_activated_experts)
        }
    }

    /// The compression ratio of a block, or `None` when the index is out of range.
    pub fn compress_ratio(&self, layer: usize) -> Option<usize> {
        self.compress_ratios.get(layer).copied()
    }

    /// The Engram table rows for a layer, or `None` when that layer has no table.
    pub fn engram_rows(&self, layer: usize) -> Option<usize> {
        self.engram_layer_ids
            .iter()
            .position(|&l| l == layer)
            .map(|position| self.engram_num_embeddings[position])
    }

    /// The number of mHC coefficient groups: `(2 + n) * n`.
    pub fn hc_mix_count(&self) -> usize {
        (2 + self.hc_mult) * self.hc_mult
    }

    /// The width of the mHC stream: `n * dim`.
    pub fn hc_width(&self) -> usize {
        self.hc_mult * self.dim
    }
}

/// The released HF `config.json`, mapped onto [`ModelConfig`].
///
/// The checkpoint ships two configuration documents and they are not the same file. This module reads
/// the released HF one - the `config.json` at the checkpoint root - and maps it onto the flat runtime
/// configuration. The mapping is explicit in both directions: every key of the released document is
/// named here, `deny_unknown_fields` refuses a key this loader was not written for, and a value the
/// rest of the engine depends on (the quantisation scheme, the activation, the KV-head count) is
/// checked rather than accepted silently.
mod released {
    use serde::Deserialize;

    use super::{
        ConfigError, GdnGeometry, GqaGeometry, KdaGeometry, ModelConfig, default_gate_temp,
    };

    use sparkflash_model::architecture::GDN_LAYER_TYPE;

    /// The released document's top-level object.
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Document {
        /// The HF architecture the checkpoint belongs to.
        architectures: Vec<String>,
        /// The HF model family.
        model_type: String,
        /// The safetensors storage dtype (`bfloat16`), which is not the runtime `dtype`.
        #[allow(dead_code)]
        dtype: String,
        /// Informational: which `transformers` wrote the file.
        #[allow(dead_code)]
        transformers_version: String,
        /// Tokenizer contract, not a runtime field.
        #[allow(dead_code)]
        bos_token_id: u32,
        /// Tokenizer contract, not a runtime field.
        #[allow(dead_code)]
        eos_token_id: u32,
        /// Tokenizer contract, not a runtime field.
        #[allow(dead_code)]
        pad_token_id: u32,
        /// The image placeholder token.
        image_token_id: u32,
        /// How the checkpoint stores its weights.
        quantization_config: Quantization,
        /// The language model.
        text_config: Text,
        /// The vision tower.
        vision_config: Vision,
    }

    /// `quantization_config`: checked because the plan and the decode assume it.
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Quantization {
        /// `fp8`: the dense weight format the plan describes.
        quant_method: String,
        /// Per-token dynamic activation scaling: a kernel strategy, not a model hyperparameter.
        #[allow(dead_code)]
        activation_scheme: String,
        /// The 32x32 block the UE8M0 scale grid assumes.
        weight_block_size: [usize; 2],
        /// `ue8m0`: the scale format `linalg` decodes.
        scale_fmt: String,
        /// `fp4`: the expert format the plan describes.
        expert_dtype: String,
    }

    /// `text_config`: the released names of the runtime hyperparameters.
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Text {
        /// `deepseek_v41_text`.
        model_type: String,
        /// Vocabulary rows.
        vocab_size: usize,
        /// Residual width; the runtime name is `dim`.
        hidden_size: usize,
        /// One routed expert's intermediate width.
        moe_intermediate_size: usize,
        /// The leading blocks whose FFN is one dense gated MLP; absent in the release.
        #[serde(default)]
        first_k_dense_replace: Option<usize>,
        /// The dense gated MLP's intermediate width; read only beside `first_k_dense_replace`.
        #[serde(default)]
        intermediate_size: Option<usize>,
        /// Each block's token mixer: `compressed_attention` (MLA), `gqa_attention` or
        /// `linear_attention` (Gated DeltaNet); absent in the release, where every block is MLA.
        #[serde(default)]
        layer_types: Option<Vec<String>>,
        /// The `gqa_attention` blocks' geometry; required beside one.
        #[serde(default)]
        gqa_attn_config: Option<GqaAttnConfig>,
        /// The `linear_attention` (Gated DeltaNet) blocks' key heads; required beside one, with
        /// the four widths below.
        #[serde(default)]
        linear_num_key_heads: Option<usize>,
        /// Their value heads.
        #[serde(default)]
        linear_num_value_heads: Option<usize>,
        /// A key head's width.
        #[serde(default)]
        linear_key_head_dim: Option<usize>,
        /// A value head's width.
        #[serde(default)]
        linear_value_head_dim: Option<usize>,
        /// The conv's taps.
        #[serde(default)]
        linear_conv_kernel_dim: Option<usize>,
        /// The Kimi Delta Attention geometry (the GLM-5.3-Flash spelling). Beside it the
        /// `linear_attention` blocks are KDA, not a Gated DeltaNet.
        #[serde(default)]
        linear_attn_config: Option<LinearAttnConfig>,
        /// The Gated DeltaNet's output gate; SiLU, the Qwen3-Next default, is the only one a
        /// DeepSeek-shaped stack runs.
        #[serde(default)]
        output_gate_type: Option<String>,
        /// Backbone blocks.
        num_hidden_layers: usize,
        /// DSpark stages; the runtime name is `n_mtp_layers`.
        num_nextn_predict_layers: usize,
        /// Query heads.
        num_attention_heads: usize,
        /// KV heads: the reference's MLA has exactly one.
        num_key_value_heads: usize,
        /// MLA latent width, including the rotated slice.
        head_dim: usize,
        /// The rotated slice of `head_dim`.
        qk_rope_head_dim: usize,
        /// Query LoRA rank.
        q_lora_rank: usize,
        /// Output LoRA rank.
        o_lora_rank: usize,
        /// Output projection groups.
        o_groups: usize,
        /// Routed experts per backbone block.
        n_routed_experts: usize,
        /// Shared experts per block.
        n_shared_experts: usize,
        /// Experts per token per block.
        num_experts_per_tok: usize,
        /// `sqrtsoftplus`, `sigmoid` or `softmax`.
        scoring_func: String,
        /// Multiplier after normalisation; the runtime name is `route_scale`.
        routed_scaling_factor: f64,
        /// SwiGLU gate clamp.
        swiglu_limit: f64,
        /// RMSNorm epsilon; the runtime name is `norm_eps`.
        rms_norm_eps: f64,
        /// RoPE base.
        rope_theta: f64,
        /// Sliding window width; the runtime name is `window_size`.
        sliding_window: usize,
        /// Per-layer compression ratio.
        compress_ratios: Vec<usize>,
        /// Compressor RoPE base.
        compress_rope_theta: f64,
        /// Layers that own the main KV.
        kv_source_layer_ids: Vec<usize>,
        /// Layers that run the indexer.
        index_source_layer_ids: Vec<usize>,
        /// Indexer heads.
        index_n_heads: usize,
        /// Indexer head width.
        index_head_dim: usize,
        /// Index entries kept per query.
        index_topk: usize,
        /// The layer that builds the HSI candidate pool.
        candidate_source_layer_id: usize,
        /// Blocks in the pool.
        candidate_topk_blocks: usize,
        /// Tokens per block.
        candidate_block_size: usize,
        /// mHC stream count.
        hc_mult: usize,
        /// Sinkhorn iterations.
        hc_sinkhorn_iters: usize,
        /// mHC epsilon.
        hc_eps: f64,
        /// Layers with an Engram table.
        engram_layer_ids: Vec<usize>,
        /// Rows in each Engram table.
        engram_num_embeddings: Vec<usize>,
        /// Longest Engram n-gram.
        engram_max_ngram_size: usize,
        /// Engram vocabulary.
        engram_vocab_size: usize,
        /// Engram heads.
        engram_n_heads: usize,
        /// Engram head width.
        engram_head_dim: usize,
        /// Token the Engram compressor skips; the runtime name is `engram_pad_id`.
        engram_pad_token_id: u32,
        /// Compressed vocabulary.
        engram_compressed_vocab_size: usize,
        /// Tokens one DSpark block drafts.
        dspark_block_size: usize,
        /// Draft seed token.
        dspark_noise_token_id: u32,
        /// Backbone layers feeding the MTP stages.
        dspark_target_layer_ids: Vec<usize>,
        /// Markov head width.
        dspark_markov_rank: usize,
        /// Routed experts per MTP stage.
        dspark_n_routed_experts: usize,
        /// Experts per token per MTP stage; the runtime name is `dspark_n_activated_experts`.
        dspark_num_experts_per_tok: usize,
        /// Whether the top-k weights are renormalised. The released document states this; the
        /// runtime document omits it and relies on the reference default.
        norm_topk_prob: bool,
        /// Activation function. Checked as `silu` rather than mapped: no runtime field carries it.
        hidden_act: String,
        /// Whether attention has a bias. The released MLA has none.
        attention_bias: bool,
        /// Dropout probability: inference-only, ignored.
        #[allow(dead_code)]
        attention_dropout: f64,
        /// Weight init range: training-only, ignored.
        #[allow(dead_code)]
        initializer_range: f64,
        /// The model's maximum positions. The runtime document carries no sequence-length field and
        /// the reference passes `max_seq_len` separately, so this is ignored.
        #[allow(dead_code)]
        max_position_embeddings: usize,
        /// Whether the forward returns the cache. The harness owns the KV cache, so this is ignored.
        #[allow(dead_code)]
        use_cache: bool,
        /// Whether the head shares the embedding table. The index stores `head.weight` separately, so
        /// the released value is checked false.
        tie_word_embeddings: bool,
        /// The expert-selection method. Checked as `noaux_tc`, which is what the gate implements.
        topk_method: String,
        /// RoPE scaling.
        rope_scaling: Scaling,
    }

    /// `text_config.gqa_attn_config`.
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct GqaAttnConfig {
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
    }

    /// `text_config.linear_attn_config`: the Kimi Delta Attention blocks' geometry. Every width
    /// is required; the block lists, when stated, must name the `layer_types` blocks.
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct LinearAttnConfig {
        num_heads: usize,
        head_dim: usize,
        short_conv_kernel_size: usize,
        gate_lower_bound: f64,
        #[serde(default)]
        kda_layers: Option<Vec<usize>>,
        #[serde(default)]
        full_attn_layers: Option<Vec<usize>>,
    }

    /// `vision_config`: the tower the released checkpoint carries.
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Vision {
        /// `deepseek_v41_vision`.
        model_type: String,
        /// Tower depth.
        num_hidden_layers: usize,
        /// Tower width.
        hidden_size: usize,
        /// Tower heads.
        num_attention_heads: usize,
        /// Tower MLP width.
        intermediate_size: usize,
        /// Patch edge.
        patch_size: usize,
        /// Tower RoPE base.
        rope_theta: f64,
        /// Patch downsample ratio.
        downsample_ratio: usize,
        /// Most tokens one image contributes.
        max_image_tokens: usize,
        /// Fewest pixels an image may have.
        min_pixels: usize,
        /// Aspect-ratio bound, `null` in the released file.
        max_wh_ratio: Option<f64>,
    }

    /// `rope_scaling`: the YaRN parameters.
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Scaling {
        /// `yarn`: the only scaling this loader accepts.
        rope_type: String,
        /// The scaling factor.
        factor: f64,
        /// Correction bound (fast).
        beta_fast: f64,
        /// Correction bound (slow).
        beta_slow: f64,
        /// The trained length the scaling is anchored to; the runtime name is `original_seq_len`.
        original_max_position_embeddings: usize,
    }

    /// Map the released document onto the runtime configuration.
    pub(super) fn from_value(value: serde_json::Value) -> Result<ModelConfig, ConfigError> {
        let document: Document =
            serde_json::from_value(value).map_err(|error| ConfigError::Json(error.to_string()))?;
        let Document {
            architectures,
            model_type,
            image_token_id,
            quantization_config: quant,
            text_config: text,
            vision_config: vision,
            ..
        } = document;

        if model_type != "deepseek_v41"
            || !architectures
                .iter()
                .any(|name| name == "DeepseekV41ForCausalLM")
        {
            return Err(ConfigError::Json(format!(
                "the document is not a DeepSeek-V4.1-Flash configuration: model_type {model_type:?}, \
                 architectures {architectures:?}"
            )));
        }
        if text.model_type != "deepseek_v41_text" {
            return Err(ConfigError::Invalid {
                field: "text_config.model_type",
                detail: format!(
                    "the released document says {:?}, not \"deepseek_v41_text\"",
                    text.model_type
                ),
            });
        }
        if vision.model_type != "deepseek_v41_vision" {
            return Err(ConfigError::Invalid {
                field: "vision_config.model_type",
                detail: format!(
                    "the released document says {:?}, not \"deepseek_v41_vision\"",
                    vision.model_type
                ),
            });
        }
        require("text_config.hidden_act", &text.hidden_act, "silu")?;
        require("text_config.topk_method", &text.topk_method, "noaux_tc")?;
        require(
            "text_config.rope_scaling.rope_type",
            &text.rope_scaling.rope_type,
            "yarn",
        )?;
        // The dense class is the released MXFP8/FP8 tile arithmetic or an unquantized BF16 row
        // (the packed word form is that same BF16 arithmetic in its packed arrangement).
        if !matches!(
            quant.quant_method.to_ascii_lowercase().as_str(),
            "fp8" | "bf16" | "packed-bf16"
        ) {
            return Err(ConfigError::Invalid {
                field: "quantization_config.quant_method",
                detail: format!(
                    "the dense class is fp8, bf16 or packed-bf16, the document says {:?}",
                    quant.quant_method
                ),
            });
        }
        require_flag("text_config.attention_bias", text.attention_bias, false)?;
        require_flag(
            "text_config.tie_word_embeddings",
            text.tie_word_embeddings,
            false,
        )?;
        // The stored format is the document's: a 32 x 32 power-of-two grid (the released MXFP8)
        // or a 128 x 128 tile whose inverse scale is f32 or bf16. Anything else is refused by
        // name rather than read as one of the two.
        let [block_n, block_m] = quant.weight_block_size;
        if block_n != block_m || !matches!(block_n, 32 | 128) {
            return Err(ConfigError::Invalid {
                field: "quantization_config.weight_block_size",
                detail: format!(
                    "a weight scale covers a square 32 x 32 or 128 x 128 block, the document says {:?}",
                    quant.weight_block_size
                ),
            });
        }
        let dense = sparkflash_model::architecture::WeightFormat::from_name(
            Some(&quant.quant_method),
            Some(block_n),
            Some(&quant.scale_fmt),
        )
        .stored_format();
        let tile = dense.has_scale(sparkflash_model::format::ScaleKind::Tile);
        let dense_ok = match dense.values() {
            sparkflash_model::format::FormatValues::Fp8E4M3 => {
                dense.has_scale(sparkflash_model::format::ScaleKind::Tile)
                    || dense.has_scale(sparkflash_model::format::ScaleKind::PowerOfTwoGrid)
            }
            sparkflash_model::format::FormatValues::Bf16 => dense.is_unscaled(),
            _ => false,
        };
        if !dense_ok
            || (tile && dense.block() != 128)
            || (!tile && !dense.is_unscaled() && dense.block() != 32)
        {
            return Err(ConfigError::Invalid {
                field: "quantization_config.quant_method",
                detail: format!(
                    "the dense format is E4M3 on a {} x {} block with {} scales, the document says \
                     quant_method {:?}, scale_fmt {:?}",
                    block_n,
                    block_m,
                    dense.scale_values().name(),
                    quant.quant_method,
                    quant.scale_fmt
                ),
            });
        }
        let expert_block = if quant.expert_dtype.contains("nvfp4") {
            16
        } else if quant.expert_dtype.contains("fp4") {
            32
        } else {
            block_n
        };
        let expert = sparkflash_model::architecture::WeightFormat::from_name(
            Some(&quant.expert_dtype),
            Some(expert_block),
            Some(&quant.scale_fmt),
        )
        .stored_format();
        let acceptable = |format: sparkflash_model::format::StoredFormat| match format.values() {
            sparkflash_model::format::FormatValues::Fp4E2M1 => {
                (format.has_scale(sparkflash_model::format::ScaleKind::Row) && format.block() == 32)
                    || (format.has_scale(sparkflash_model::format::ScaleKind::Group)
                        && format.block() == 16
                        && format.has_scale(sparkflash_model::format::ScaleKind::TensorWide))
            }
            sparkflash_model::format::FormatValues::Fp8E4M3 => {
                (format.has_scale(sparkflash_model::format::ScaleKind::Tile)
                    && format.block() == 128)
                    || (format.has_scale(sparkflash_model::format::ScaleKind::Row)
                        && format.block() == 32
                        && !format.has_scale(sparkflash_model::format::ScaleKind::Tile))
            }
            sparkflash_model::format::FormatValues::Bf16 => format.is_unscaled(),
            _ => false,
        };
        let ranges = sparkflash_model::format::block_part_formats(&quant.expert_dtype);
        let expert_ok = acceptable(expert)
            && ranges
                .as_ref()
                .is_none_or(|ranges| ranges.iter().all(|range| acceptable(range.format)));
        if !expert_ok {
            return Err(ConfigError::Invalid {
                field: "quantization_config.expert_dtype",
                detail: format!(
                    "the expert format is E2M1 with a power-of-two scale a 32-value block, E4M3 \
                     with a 128 x 128 tile scale, or E4M3 with one power-of-two scale a row, every \
                     32 columns; the document says expert_dtype {:?} with {:?} scales",
                    quant.expert_dtype, quant.scale_fmt
                ),
            });
        }
        if text.num_key_value_heads != 1 {
            return Err(ConfigError::Invalid {
                field: "text_config.num_key_value_heads",
                detail: format!(
                    "the reference's MLA has exactly one KV head, the released document says {}",
                    text.num_key_value_heads
                ),
            });
        }

        let mut gqa_layers = Vec::new();
        let mut gdn_layers = Vec::new();
        let mut kda_layers = Vec::new();
        if let Some(types) = text.layer_types.as_ref() {
            if types.len() != text.num_hidden_layers {
                return Err(ConfigError::Invalid {
                    field: "text_config.layer_types",
                    detail: format!(
                        "names {} blocks and the document has {}",
                        types.len(),
                        text.num_hidden_layers
                    ),
                });
            }
            for (layer, kind) in types.iter().enumerate() {
                match kind.as_str() {
                    "compressed_attention" => {}
                    sparkflash_model::architecture::GQA_LAYER_TYPE => gqa_layers.push(layer),
                    GDN_LAYER_TYPE if text.linear_attn_config.is_some() => {
                        kda_layers.push(layer);
                    }
                    GDN_LAYER_TYPE => gdn_layers.push(layer),
                    other => {
                        return Err(ConfigError::Invalid {
                            field: "text_config.layer_types",
                            detail: format!(
                                "block {layer} is {other:?}; a block is compressed_attention, {:?} or {GDN_LAYER_TYPE:?}",
                                sparkflash_model::architecture::GQA_LAYER_TYPE
                            ),
                        });
                    }
                }
            }
        }
        let gqa = match (&text.gqa_attn_config, gqa_layers.is_empty()) {
            (Some(nested), false) => Some(GqaGeometry {
                heads: nested.num_attention_heads,
                kv_heads: nested.num_key_value_heads,
                head_dim: nested.head_dim,
                rotary: nested.head_dim,
                theta: text.rope_theta,
                gated: false,
                zero_centred: false,
                mrope_section: None,
                mrope_interleaved: false,
                qk_norm: None,
                window: None,
                yarn: None,
                own_gate: None,
            }),
            (None, false) => {
                return Err(ConfigError::Invalid {
                    field: "text_config.gqa_attn_config",
                    detail: format!(
                        "blocks {gqa_layers:?} are grouped-query attention and the document states no geometry for them"
                    ),
                });
            }
            (Some(_), true) => {
                return Err(ConfigError::Invalid {
                    field: "text_config.gqa_attn_config",
                    detail:
                        "the document states grouped-query geometry and no block is gqa_attention"
                            .to_owned(),
                });
            }
            (None, true) => None,
        };
        let kda = match (&text.linear_attn_config, kda_layers.is_empty()) {
            (Some(linear), false) => {
                if let Some(stated) = linear.kda_layers.as_ref().filter(|s| **s != kda_layers) {
                    return Err(ConfigError::Invalid {
                        field: "text_config.linear_attn_config.kda_layers",
                        detail: format!(
                            "names {stated:?} and layer_types makes {kda_layers:?} linear_attention"
                        ),
                    });
                }
                if let Some(full) = linear.full_attn_layers.as_ref() {
                    let others: Vec<usize> = (0..text.num_hidden_layers)
                        .filter(|layer| !kda_layers.contains(layer))
                        .collect();
                    if *full != others {
                        return Err(ConfigError::Invalid {
                            field: "text_config.linear_attn_config.full_attn_layers",
                            detail: format!(
                                "names {full:?} and layer_types leaves {others:?} as attention"
                            ),
                        });
                    }
                }
                if linear.num_heads == 0
                    || linear.head_dim == 0
                    || linear.short_conv_kernel_size == 0
                    || !linear.gate_lower_bound.is_finite()
                {
                    return Err(ConfigError::Invalid {
                        field: "text_config.linear_attn_config",
                        detail: format!(
                            "{} heads of {} with a {}-tap conv and lower bound {}; Kimi Delta Attention needs nonzero widths, one tap or more and a finite bound",
                            linear.num_heads,
                            linear.head_dim,
                            linear.short_conv_kernel_size,
                            linear.gate_lower_bound
                        ),
                    });
                }
                Some(KdaGeometry {
                    heads: linear.num_heads,
                    head_dim: linear.head_dim,
                    conv: linear.short_conv_kernel_size,
                    lower_bound: linear.gate_lower_bound,
                })
            }
            (Some(_), true) => {
                return Err(ConfigError::Invalid {
                    field: "text_config.linear_attn_config",
                    detail: "the document states Kimi Delta Attention geometry and no block is linear_attention".to_owned(),
                });
            }
            (None, _) => None,
        };
        let linear = [
            text.linear_num_key_heads,
            text.linear_num_value_heads,
            text.linear_key_head_dim,
            text.linear_value_head_dim,
            text.linear_conv_kernel_dim,
        ];
        if let Some(gate) = text
            .output_gate_type
            .as_deref()
            .filter(|gate| *gate != "silu")
        {
            return Err(ConfigError::Invalid {
                field: "text_config.output_gate_type",
                detail: format!(
                    "the Gated DeltaNet output gate is {gate:?}; this stack's recurrent blocks take silu"
                ),
            });
        }
        let gdn = match (linear, gdn_layers.is_empty()) {
            (
                [
                    Some(key_heads),
                    Some(value_heads),
                    Some(key_dim),
                    Some(value_dim),
                    Some(conv),
                ],
                false,
            ) => {
                if key_heads == 0
                    || key_dim == 0
                    || value_dim == 0
                    || value_heads % key_heads != 0
                    || conv == 0
                {
                    return Err(ConfigError::Invalid {
                        field: "text_config.linear_num_value_heads",
                        detail: format!(
                            "{value_heads} value heads over {key_heads} key heads with a {conv}-tap conv; a Gated DeltaNet needs nonzero head widths, a whole number of value heads a key head and one tap or more"
                        ),
                    });
                }
                Some(GdnGeometry {
                    key_heads,
                    value_heads,
                    key_dim,
                    value_dim,
                    conv,
                })
            }
            (_, false) => {
                return Err(ConfigError::Invalid {
                    field: "text_config.linear_num_key_heads",
                    detail: format!(
                        "blocks {gdn_layers:?} are Gated DeltaNet and the document does not state all of linear_num_key_heads, linear_num_value_heads, linear_key_head_dim, linear_value_head_dim and linear_conv_kernel_dim"
                    ),
                });
            }
            (linear, true) if linear.iter().any(Option::is_some) => {
                return Err(ConfigError::Invalid {
                    field: "text_config.linear_num_key_heads",
                    detail: format!(
                        "the document states Gated DeltaNet geometry and no block is {GDN_LAYER_TYPE}"
                    ),
                });
            }
            (_, true) => None,
        };
        Ok(ModelConfig {
            vocab_size: text.vocab_size,
            dim: text.hidden_size,
            moe_inter_dim: text.moe_intermediate_size,
            dense_ffn_layers: (0..text.first_k_dense_replace.unwrap_or(0)).collect(),
            dense_inter_dim: match (text.first_k_dense_replace, text.intermediate_size) {
                (Some(dense), Some(width)) if dense > 0 => width,
                (Some(dense), None) if dense > 0 => {
                    return Err(ConfigError::Invalid {
                        field: "text_config.intermediate_size",
                        detail: format!(
                            "first_k_dense_replace names {dense} dense blocks but the document \
                             states no dense intermediate_size"
                        ),
                    });
                }
                _ => 0,
            },
            gqa_layers: gqa_layers.clone(),
            gqa,
            gqa_windowed_layers: Vec::new(),
            gqa_windowed: None,
            gdn_layers,
            gdn,
            kda_layers,
            kda,
            ple: None,
            block_residual: None,
            relative_layers: Vec::new(),
            relative_windowed: Vec::new(),
            relative: None,
            short_conv: None,
            softcaps: None,
            expert_activations: Vec::new(),
            logit_softcap: None,
            unpadded_vocab: 0,
            no_image_routing_bias: false,
            absorbed_latent: None,
            index_key_norm_eps: 0.0,
            wiring: None,
            n_layers: text.num_hidden_layers,
            n_mtp_layers: text.num_nextn_predict_layers,
            dspark_block_size: text.dspark_block_size,
            dspark_noise_token_id: text.dspark_noise_token_id,
            dspark_target_layer_ids: text.dspark_target_layer_ids,
            dspark_markov_rank: text.dspark_markov_rank,
            dspark_n_routed_experts: text.dspark_n_routed_experts,
            dspark_n_activated_experts: text.dspark_num_experts_per_tok,
            n_heads: text.num_attention_heads,
            n_routed_experts: text.n_routed_experts,
            n_shared_experts: text.n_shared_experts,
            n_activated_experts: text.num_experts_per_tok,
            score_func: text.scoring_func,
            route_scale: text.routed_scaling_factor,
            swiglu_limit: text.swiglu_limit,
            q_lora_rank: text.q_lora_rank,
            head_dim: text.head_dim,
            rope_head_dim: text.qk_rope_head_dim,
            norm_eps: text.rms_norm_eps,
            o_groups: text.o_groups,
            o_lora_rank: text.o_lora_rank,
            window_size: text.sliding_window,
            kv_source_layers: text.kv_source_layer_ids,
            index_source_layers: text.index_source_layer_ids,
            original_seq_len: text.rope_scaling.original_max_position_embeddings,
            rope_theta: text.rope_theta,
            rope_factor: text.rope_scaling.factor,
            beta_fast: text.rope_scaling.beta_fast,
            beta_slow: text.rope_scaling.beta_slow,
            index_n_heads: text.index_n_heads,
            index_head_dim: text.index_head_dim,
            index_topk: text.index_topk,
            candidate_source_layer: text.candidate_source_layer_id,
            candidate_topk_blocks: text.candidate_topk_blocks,
            candidate_block_size: text.candidate_block_size,
            hc_mult: text.hc_mult,
            hc_sinkhorn_iters: text.hc_sinkhorn_iters,
            hc_eps: text.hc_eps,
            engram_layer_ids: text.engram_layer_ids,
            engram_vocab_size: text.engram_vocab_size,
            engram_num_embeddings: text.engram_num_embeddings,
            engram_max_ngram_size: text.engram_max_ngram_size,
            engram_pad_id: text.engram_pad_token_id,
            engram_compressed_vocab_size: text.engram_compressed_vocab_size,
            engram_n_heads: text.engram_n_heads,
            engram_head_dim: text.engram_head_dim,
            // Not the safetensors storage dtype: the plan needs the linear-weight format, which the
            // released document states in its quantisation block.
            dtype: quant.quant_method.clone(),
            expert_dtype: quant.expert_dtype.clone(),
            weight_block: block_n,
            weight_scale: quant.scale_fmt.clone(),
            compress_rope_theta: text.compress_rope_theta,
            compress_ratios: text.compress_ratios,
            image_token_id: Some(image_token_id),
            gate_temp: default_gate_temp(),
            norm_topk_prob: text.norm_topk_prob,
            vision_n_layers: Some(vision.num_hidden_layers),
            vision_dim: Some(vision.hidden_size),
            vision_n_heads: Some(vision.num_attention_heads),
            vision_inter_dim: Some(vision.intermediate_size),
            vision_patch_size: Some(vision.patch_size),
            vision_downsample_ratio: Some(vision.downsample_ratio),
            vision_max_n_token: Some(vision.max_image_tokens),
            vision_min_pixels: Some(vision.min_pixels),
            vision_max_wh_ratio: vision.max_wh_ratio,
            vision_rope_theta: Some(vision.rope_theta),
        })
    }

    /// Check a string field against the value the engine's other code assumes.
    fn require(field: &'static str, actual: &str, expected: &str) -> Result<(), ConfigError> {
        if actual == expected {
            Ok(())
        } else {
            Err(ConfigError::Invalid {
                field,
                detail: format!(
                    "the released document says {actual:?}, but the engine assumes {expected:?}"
                ),
            })
        }
    }

    /// Check a flag against the value the engine's other code assumes.
    fn require_flag(field: &'static str, actual: bool, expected: bool) -> Result<(), ConfigError> {
        if actual == expected {
            Ok(())
        } else {
            Err(ConfigError::Invalid {
                field,
                detail: format!(
                    "the released document says {actual}, but the engine assumes {expected}"
                ),
            })
        }
    }
}
