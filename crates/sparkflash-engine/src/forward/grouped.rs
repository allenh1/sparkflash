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

//! A grouped-query block inside the DeepSeek-shaped stack, on the host.
//!
//! The block's mHC entry, norms and FFN are the stack's; only its token mixer differs: the
//! `gqa_attn_config` heads project the normalised rows through `attn.wq`/`wk`/`wv`, turn query
//! and key by the stack's unscaled `rope_theta` over every float of a head, attend causally over
//! the block's own BF16 key/value cache and project back through `attn.wo` into BF16 rows.
//!
//! A gated geometry's query projection interleaves a gate head after each query head, and the
//! attended heads are multiplied by the sigmoid of their gates before `attn.wo`. Where the layout
//! states the q/k norm, each query and key head takes an RMSNorm over `head_dim` (zero-centred
//! gains when the stack's norms are) after its projection and before the rotary, which turns the
//! geometry's leading `rotary` floats of a head. A multimodal rotary turns a text position as the
//! plain one does (its three positions are equal); the host feeds text positions alone.
//!
//! Each layer takes its own geometry (doc 12 L2): a windowed layer's heads, window and rotary,
//! a YaRN-scaled rotary's frequencies and attention factor, and an output gate of its own
//! projection (`attn.wg`), whose softplus multiplies each head or channel before `attn.wo`.

use super::weight_view::WeightView;
use crate::config::{GqaGeometry, ModelConfig};
use crate::linalg::{EngineError, ScaleGrid};
use crate::quant;
use crate::weights::WeightSource;

/// One grouped-query block's cache: every consumed position's turned key and its value, each
/// narrowed to BF16, `[positions][kv_heads * head_dim]` each.
#[derive(Debug, Clone, Default)]
pub struct GroupedCache {
    keys: Vec<f32>,
    values: Vec<f32>,
    /// A mean-pooled indexer's raw keys, BF16, `[positions][index_head_dim]`.
    index_keys: Vec<f32>,
    /// Its complete pools, normed and turned at their block starts, `[blocks][index_head_dim]`.
    index_pools: Vec<f32>,
}

impl GroupedCache {
    /// The positions the cache holds.
    #[must_use]
    pub fn len(&self, geometry: &GqaGeometry) -> usize {
        self.keys
            .len()
            .checked_div(geometry.kv_heads * geometry.head_dim)
            .unwrap_or(0)
    }

    /// Whether the cache holds nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

/// A matrix's stem, the name a [WeightView] reads `.weight` (and its scale) below.
fn stem(name: &str) -> &str {
    name.strip_suffix(".weight").unwrap_or(name)
}

fn shape(what: &str, detail: String) -> EngineError {
    EngineError::Shape {
        what: what.to_owned(),
        detail,
    }
}

/// Runs block `layer`'s grouped-query attention over `x` (`[rows][dim]`, the normalised block
/// input) at `start_pos`, appending every row's key and value to `cache`, and writes the projected
/// rows into `out` (`[rows][dim]`).
///
/// # Errors
///
/// [EngineError::Shape] when the stack states no grouped-query geometry, the cache does not end at
/// `start_pos`, or a weight is not the geometry's shape; a read error from `source`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn grouped_attention_forward(
    config: &ModelConfig,
    layer: usize,
    prefix: &str,
    x: &[f32],
    start_pos: usize,
    cache: &mut GroupedCache,
    source: &dyn WeightSource,
    out: &mut Vec<f32>,
    limit: usize,
) -> Result<(), EngineError> {
    let what = format!("layer {layer} grouped-query attention");
    // The layer's own geometry: a windowed layer's heads, window and rotary are its kind's.
    let geometry = match config.mixer(layer) {
        Ok(crate::config::Mixer::Gqa(geometry)) => geometry,
        _ => {
            return Err(shape(
                &what,
                "the block is gqa_attention and the stack states no geometry for it".to_owned(),
            ));
        }
    };
    let geometry = &geometry;
    geometry
        .refuse_unbuilt(&what, true)
        .map_err(|detail| shape(&what, detail))?;
    let dim = config.dim;
    if dim == 0 || !x.len().is_multiple_of(dim) {
        return Err(shape(
            &what,
            format!("{} input values are not whole {dim}-wide rows", x.len()),
        ));
    }
    let rows = x.len() / dim;
    if cache.len(geometry) != start_pos {
        return Err(shape(
            &what,
            format!(
                "the cache holds {} positions and the chunk starts at {start_pos}",
                cache.len(geometry)
            ),
        ));
    }
    let (heads, kv_heads, head_dim) = (geometry.heads, geometry.kv_heads, geometry.head_dim);
    if geometry.rotary > head_dim || !geometry.rotary.is_multiple_of(2) {
        return Err(shape(
            &what,
            format!(
                "the rope turns {} floats of a {head_dim}-wide head",
                geometry.rotary
            ),
        ));
    }
    let query_width = heads * head_dim;
    let kv_width = kv_heads * head_dim;
    let grid = config.dense_grid().unwrap_or(ScaleGrid::Block32);
    let project = |name: &str, outputs: usize, inputs: usize, input: &[f32]| {
        let view = WeightView::read_optional_scale(
            source,
            &format!("{prefix}.attn.{name}"),
            outputs,
            inputs,
            grid,
            limit,
        )?;
        let count = input.len() / inputs;
        let mut projected = vec![0.0f32; count * outputs];
        view.matmul(&mut projected, input, outputs, inputs, count)?;
        // A stated BF16 stream holds each projection in it (the producer's BF16 linears).
        super::stated::hold(config, &mut projected);
        Ok::<_, EngineError>(projected)
    };
    // The producer's casts on a stated BF16 stream (`modeling_qwen4_exp.py` 146, 175-180,
    // 669-685, 823-825, 912); the identity, and today's bits, otherwise.
    let typed = config.stated().bf16_stream;
    let round = super::stated::stream_round(config);
    let names = crate::tensor::GQA_TENSORS;
    let short = |name: &'static str| {
        name.strip_prefix("attn.")
            .and_then(|name| name.strip_suffix(".weight"))
            .unwrap_or(name)
    };
    let (mut queries, gates) = if geometry.gated {
        // Each head's query floats, then its gate's.
        let interleaved = project(short(names.q), 2 * query_width, dim, x)?;
        let mut queries = vec![0.0f32; rows * query_width];
        let mut gates = vec![0.0f32; rows * query_width];
        for (index, pair) in interleaved.chunks_exact(2 * head_dim).enumerate() {
            let at = index * head_dim;
            queries[at..at + head_dim].copy_from_slice(&pair[..head_dim]);
            gates[at..at + head_dim].copy_from_slice(&pair[head_dim..]);
        }
        (queries, Some(gates))
    } else {
        (project(short(names.q), query_width, dim, x)?, None)
    };
    let mut keys = project(short(names.k), kv_width, dim, x)?;
    let values = project(short(names.v), kv_width, dim, x)?;
    if geometry.qk_norm == Some(true) {
        let eps = config.norm_eps as f32;
        for (name, heads_of) in [(names.q_norm, &mut queries), (names.k_norm, &mut keys)] {
            let gains = crate::linalg::decode_by_name(source, &format!("{prefix}.{name}"), limit)?;
            if gains.len() != head_dim {
                return Err(shape(
                    &what,
                    format!(
                        "{name} holds {} gains for a {head_dim}-wide head",
                        gains.len()
                    ),
                ));
            }
            if geometry.zero_centred {
                let wide: Vec<f32> = gains.iter().copied().cycle().take(heads_of.len()).collect();
                *heads_of = sparkflash_weights::lowrank_hyper::grouped_norm_rounded(
                    heads_of, &wide, head_dim, eps, round,
                );
            } else if typed {
                super::stated::rms_norm(config, heads_of, &gains, eps)?;
            } else {
                crate::linalg::rms_norm(heads_of, &gains, head_dim, eps)?;
            }
        }
    }
    // The rotary's frequencies, YaRN's where the geometry scales them (doc 12 G4), whose
    // attention factor multiplies the cosine and sine before they narrow.
    let (frequencies, attention_factor) = match geometry.yarn {
        Some(yarn) => (
            sparkflash_weights::gqa::yarn_frequencies(
                geometry.theta,
                geometry.rotary,
                &yarn.rule(),
            ),
            yarn.attention_factor as f32,
        ),
        None => (
            sparkflash_weights::gqa::rotary_frequencies(
                geometry.theta.max(1.0) as f32,
                geometry.rotary,
                1.0,
            ),
            1.0,
        ),
    };
    let indexer = MeanPoolIndexer::open(config, layer, prefix, x, start_pos, cache, source, limit)?;
    if indexer.is_some() && geometry.window.is_some() {
        return Err(shape(
            &what,
            "the layer runs an indexer over a sliding window, which the base has not built"
                .to_owned(),
        ));
    }
    let mut selected = Vec::new();
    let mut attended = vec![0.0f32; rows * query_width];
    for row in 0..rows {
        let position = start_pos + row;
        let query = &mut queries[row * query_width..(row + 1) * query_width];
        let key = &mut keys[row * kv_width..(row + 1) * kv_width];
        sparkflash_weights::gqa::rotate_half_at(
            query,
            (heads, head_dim),
            &frequencies,
            attention_factor,
            position,
            round,
        );
        sparkflash_weights::gqa::rotate_half_at(
            key,
            (kv_heads, head_dim),
            &frequencies,
            attention_factor,
            position,
            round,
        );
        // The cache holds BF16 keys and values, as the device's does (and a BF16 reference's
        // cache): the turned key and the value narrow once on the way in.
        cache
            .keys
            .extend(key.iter().map(|value| quant::bf16_round(*value)));
        cache.values.extend(
            values[row * kv_width..(row + 1) * kv_width]
                .iter()
                .map(|value| quant::bf16_round(*value)),
        );
        let heads_out = match indexer.as_ref() {
            Some(indexer) => {
                indexer.select(row, position, cache, &mut selected);
                sparkflash_weights::gqa::attend_rounded(
                    query,
                    (&cache.keys, &cache.values),
                    (heads, kv_heads, head_dim),
                    Some(&selected),
                    round,
                )
            }
            // A windowed layer attends to the row and the `window - 1` before it, the producer's
            // sliding mask (doc 12 G3).
            None => match geometry.window {
                Some(window) => {
                    selected.clear();
                    selected.extend((position + 1).saturating_sub(window)..=position);
                    sparkflash_weights::gqa::attend_rounded(
                        query,
                        (&cache.keys, &cache.values),
                        (heads, kv_heads, head_dim),
                        Some(&selected),
                        round,
                    )
                }
                None => sparkflash_weights::gqa::attend_rounded(
                    query,
                    (&cache.keys, &cache.values),
                    (heads, kv_heads, head_dim),
                    None,
                    round,
                ),
            },
        };
        attended[row * query_width..(row + 1) * query_width].copy_from_slice(&heads_out);
    }
    if let Some(gates) = gates {
        for (value, gate) in attended.iter_mut().zip(&gates) {
            *value = round(*value * round(sparkflash_weights::lowrank_hyper::sigmoid(*gate)));
        }
    }
    // An own-projection gate (doc 12 G2): the softplus of `attn.wg`'s projection of the block
    // input, one value a head or a channel, narrowed and multiplied into the attended heads.
    if let Some(form) = geometry.own_gate {
        let (width, span) = match form {
            crate::config::OwnGate::Heads => (heads, head_dim),
            crate::config::OwnGate::Channels => (query_width, 1),
        };
        let gates = project(short(names.g), width, dim, x)?;
        for (index, value) in attended.iter_mut().enumerate() {
            let (row, channel) = (index / query_width, index % query_width);
            let gate = gates[row * width + channel / span];
            *value = round(*value * round(super::moe::softplus(gate)));
        }
    }
    let projected = project(short(names.o), dim, query_width, &attended)?;
    // The output narrows to BF16 once, as the device's output projection writes it for the
    // attention all-reduce's BF16 wire.
    out.clear();
    out.extend(projected.iter().map(|value| quant::bf16_round(*value)));
    Ok(())
}

/// A grouped-query layer's mean-pooled indexer over one chunk (doc 09 Q3, Qwen's QSA): the
/// projected index queries, normed and turned at their positions, and the raw keys, which it
/// pools into the cache as each block completes.
struct MeanPoolIndexer {
    heads: usize,
    width: usize,
    pool: usize,
    budget: usize,
    tail: bool,
    rotary: usize,
    theta: f32,
    eps: f32,
    zero_centred: bool,
    /// Whether the stream is stated BF16: the producer's casts (`modeling_qwen4_exp.py`
    /// 724-765).
    typed: bool,
    /// The chunk's index queries then raw key, `[rows][(heads + 1) * width]`.
    projected: Vec<f32>,
    query_gains: Vec<f32>,
    key_gains: Vec<f32>,
}

impl MeanPoolIndexer {
    /// The layer's indexer over `x`, or `None` for a layer that runs none.
    #[allow(clippy::too_many_arguments)]
    fn open(
        config: &ModelConfig,
        layer: usize,
        prefix: &str,
        x: &[f32],
        start_pos: usize,
        cache: &GroupedCache,
        source: &dyn WeightSource,
        limit: usize,
    ) -> Result<Option<Self>, EngineError> {
        if !config.index_source_layers.contains(&layer) {
            return Ok(None);
        }
        let what = format!("layer {layer} grouped-query indexer");
        let wiring = config.stated();
        if !wiring.index_mean_pool {
            return Err(shape(
                &what,
                "the layer runs an indexer and the layout states no pool arithmetic (sparse_indexer.pool)"
                    .to_owned(),
            ));
        }
        let geometry = config
            .gqa
            .as_ref()
            .ok_or_else(|| shape(&what, "the stack states no gqa_attn_config".to_owned()))?;
        if wiring.bf16_stream && !geometry.zero_centred {
            return Err(shape(
                &what,
                "a BF16 stream's indexer norms with plain gains, which the typed indexer has not built"
                    .to_owned(),
            ));
        }
        let (heads, width, pool) = (
            config.index_n_heads,
            config.index_head_dim,
            wiring.index_pool,
        );
        let budget = config.index_topk.checked_div(pool).unwrap_or(0);
        if heads == 0 || width == 0 || budget == 0 || !width.is_multiple_of(2) {
            return Err(shape(
                &what,
                format!(
                    "{heads} index heads of {width} floats keep {} keys in pools of {pool}",
                    config.index_topk
                ),
            ));
        }
        if cache.index_keys.len() != start_pos * width
            || cache.index_pools.len() != (start_pos / pool) * width
        {
            return Err(shape(
                &what,
                format!(
                    "the index cache holds {} keys and {} pools and the chunk starts at {start_pos}",
                    cache.index_keys.len() / width,
                    cache.index_pools.len() / width
                ),
            ));
        }
        let names = crate::tensor::GQA_TENSORS;
        let dim = config.dim;
        let outputs = (heads + 1) * width;
        let view = WeightView::read_optional_scale(
            source,
            // The view reads `{name}.weight` (and its scale) from the matrix's stem.
            &format!("{prefix}.{}", stem(names.index_qk)),
            outputs,
            dim,
            config.dense_grid().unwrap_or(ScaleGrid::Block32),
            limit,
        )?;
        let rows = x.len() / dim;
        let mut projected = vec![0.0f32; rows * outputs];
        view.matmul(&mut projected, x, outputs, dim, rows)?;
        super::stated::hold(config, &mut projected);
        let gains = |name: &str| -> Result<Vec<f32>, EngineError> {
            let gains = crate::linalg::decode_by_name(source, &format!("{prefix}.{name}"), limit)?;
            if gains.len() != width {
                return Err(shape(
                    &what,
                    format!("{name} holds {} gains for a {width}-wide head", gains.len()),
                ));
            }
            Ok(gains)
        };
        Ok(Some(Self {
            heads,
            width,
            pool,
            budget,
            tail: wiring.index_tail,
            rotary: geometry.rotary.min(width),
            theta: geometry.theta.max(1.0) as f32,
            eps: config.norm_eps as f32,
            zero_centred: geometry.zero_centred,
            typed: wiring.bf16_stream,
            query_gains: gains(names.index_q_norm)?,
            key_gains: gains(names.index_k_norm)?,
            projected,
        }))
    }

    /// The stream type's cast: BF16 on a stated BF16 stream, the identity otherwise.
    fn round(&self) -> impl Fn(f32) -> f32 + Copy {
        let typed = self.typed;
        move |value: f32| {
            if typed {
                quant::bf16_round(value)
            } else {
                value
            }
        }
    }

    /// The norm the stack's q/k heads take, over `width`-wide heads.
    fn norm(&self, values: &mut Vec<f32>, gains: &[f32]) {
        if self.zero_centred {
            let wide: Vec<f32> = gains.iter().copied().cycle().take(values.len()).collect();
            *values = sparkflash_weights::lowrank_hyper::grouped_norm_rounded(
                values,
                &wide,
                self.width,
                self.eps,
                self.round(),
            );
        } else if self.typed {
            panic!("a typed indexer norm takes zero-centred gains; open refuses the others");
        } else {
            crate::linalg::rms_norm(values, gains, self.width, self.eps)
                .expect("the gains are one head wide");
        }
    }

    /// Row `row`'s pick at `position` into `selected`: its raw key joins the cache, a block it
    /// completes is pooled (the f32 mean of its raw keys in position order, normed, turned at
    /// its first position), every complete pool scores the sum over heads of `relu(q . k)` over
    /// `sqrt(width)`, and [topk::top_pools](sparkflash_weights::topk::top_pools) keeps the best.
    fn select(
        &self,
        row: usize,
        position: usize,
        cache: &mut GroupedCache,
        selected: &mut Vec<usize>,
    ) {
        let (heads, width, pool) = (self.heads, self.width, self.pool);
        let at = row * (heads + 1) * width;
        let mut queries = self.projected[at..at + heads * width].to_vec();
        cache.index_keys.extend(
            self.projected[at + heads * width..at + (heads + 1) * width]
                .iter()
                .map(|value| quant::bf16_round(*value)),
        );
        self.norm(&mut queries, &self.query_gains);
        sparkflash_weights::gqa::rotate_half_rounded(
            &mut queries,
            (heads, width),
            self.rotary,
            (self.theta, 1.0),
            position,
            self.round(),
        );
        if (position + 1).is_multiple_of(pool) {
            let start = position + 1 - pool;
            let mut mean = vec![0.0f32; width];
            for key in cache.index_keys[start * width..(start + pool) * width].chunks_exact(width) {
                for (slot, value) in mean.iter_mut().zip(key) {
                    *slot += value;
                }
            }
            let round = self.round();
            for value in &mut mean {
                *value = round(*value / pool as f32);
            }
            self.norm(&mut mean, &self.key_gains);
            sparkflash_weights::gqa::rotate_half_rounded(
                &mut mean,
                (1, width),
                self.rotary,
                (self.theta, 1.0),
                start,
                round,
            );
            cache.index_pools.extend(mean);
        }
        let root = (width as f32).sqrt();
        let scores: Vec<f32> = cache
            .index_pools
            .chunks_exact(width)
            .map(|key| {
                let mut score = 0.0f32;
                for query in queries.chunks_exact(width) {
                    let mut dot = 0.0f32;
                    for (query, key) in query.iter().zip(key) {
                        dot += query * key;
                    }
                    score += dot.max(0.0);
                }
                score / root
            })
            .collect();
        sparkflash_weights::topk::top_pools(
            &scores,
            pool,
            self.budget,
            position,
            self.tail,
            selected,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic::SyntheticWeights;
    use crate::tensor::TensorPlan;

    fn grouped_tiny() -> ModelConfig {
        ModelConfig {
            gqa_layers: vec![1],
            gqa: Some(GqaGeometry {
                heads: 4,
                kv_heads: 2,
                head_dim: 16,
                rotary: 16,
                theta: 10_000.0,
                gated: false,
                zero_centred: false,
                mrope_section: None,
                mrope_interleaved: false,
                qk_norm: None,
                window: None,
                yarn: None,
                own_gate: None,
            }),
            // The tiny stack's MLA layer keeps its indexer; the grouped block runs none.
            index_source_layers: vec![0],
            ..ModelConfig::tiny()
        }
    }

    fn rows(config: &ModelConfig, count: usize) -> Vec<f32> {
        (0..count * config.dim)
            .map(|index| ((index * 37 % 101) as f32 - 50.0) * 0.01)
            .collect()
    }

    /// The writer plans the four projections and none of MLA's tensors at the grouped block.
    #[test]
    fn the_plan_holds_the_grouped_block_s_projections_only() {
        let config = grouped_tiny();
        let plan = TensorPlan::language_model(&config);
        for name in ["wq", "wk", "wv", "wo"] {
            assert!(plan.contains(&format!("layers.1.attn.{name}.weight")));
            assert!(!plan.contains(&format!("layers.0.attn.{name}.weight")));
        }
        for name in ["wq_a.weight", "wkv.weight", "attn_sink", "q_norm.weight"] {
            assert!(!plan.contains(&format!("layers.1.attn.{name}")));
            assert!(plan.contains(&format!("layers.0.attn.{name}")));
        }
        assert!(plan.contains("layers.1.attn_norm.weight"));
    }

    /// One chunk and the same rows a position at a time leave the same bits and the same cache, and
    /// a lone first position attends to its own value only.
    #[test]
    fn chunks_are_causal_and_split_anywhere() {
        let config = grouped_tiny();
        let source = SyntheticWeights::from_plan(&TensorPlan::language_model(&config), 3);
        let limit = 1 << 22;
        let x = rows(&config, 5);
        let mut whole_cache = GroupedCache::default();
        let mut whole = Vec::new();
        grouped_attention_forward(
            &config,
            1,
            "layers.1",
            &x,
            0,
            &mut whole_cache,
            &source,
            &mut whole,
            limit,
        )
        .unwrap();
        let mut split_cache = GroupedCache::default();
        let mut split = Vec::new();
        for (start, end) in [(0, 2), (2, 3), (3, 5)] {
            let mut out = Vec::new();
            grouped_attention_forward(
                &config,
                1,
                "layers.1",
                &x[start * config.dim..end * config.dim],
                start,
                &mut split_cache,
                &source,
                &mut out,
                limit,
            )
            .unwrap();
            split.extend_from_slice(&out);
        }
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&whole), bits(&split));
        assert_eq!(bits(&whole_cache.keys), bits(&split_cache.keys));
        assert_eq!(whole_cache.len(config.gqa.as_ref().unwrap()), 5);
        assert!(whole.iter().any(|value| value.to_bits() != 0));

        // The first position's output is wo over its own values, each query head reading its group's.
        let geometry = config.gqa.unwrap();
        let kv_width = geometry.kv_heads * geometry.head_dim;
        let mut expanded = Vec::new();
        for head in 0..geometry.heads {
            let kv_head = head / (geometry.heads / geometry.kv_heads);
            expanded.extend_from_slice(
                &whole_cache.values[kv_head * geometry.head_dim..(kv_head + 1) * geometry.head_dim],
            );
        }
        assert_eq!(whole_cache.values.len(), 5 * kv_width);
        let wo = WeightView::read_optional_scale(
            &source,
            "layers.1.attn.wo",
            config.dim,
            geometry.heads * geometry.head_dim,
            config.dense_grid().unwrap_or(ScaleGrid::Block32),
            limit,
        )
        .unwrap();
        let mut first = vec![0.0f32; config.dim];
        wo.matmul(&mut first, &expanded, config.dim, expanded.len(), 1)
            .unwrap();
        assert_eq!(bits(&first), bits(&whole[..config.dim]));
    }

    /// A stack holding a grouped-query block prefills in chunks with the bits of one whole pass,
    /// and its decode step reads the cache the prefill left.
    #[test]
    fn a_stack_with_a_grouped_block_prefills_in_any_chunks() {
        use crate::forward::{InferenceEngine, SequenceState};
        let config = grouped_tiny();
        let engine = || {
            let source = SyntheticWeights::from_plan(&TensorPlan::language_model(&config), 9);
            InferenceEngine::new(config.clone(), Box::new(source), 1 << 22).unwrap()
        };
        let prompt = [3u32, 17, 42, 5, 99, 1];
        let whole_engine = engine();
        let mut whole = SequenceState::new(&config);
        let one = whole_engine.prefill(&mut whole, &prompt).unwrap();
        let split_engine = engine();
        let mut split = SequenceState::new(&config);
        split_engine.prefill(&mut split, &prompt[..2]).unwrap();
        let two = split_engine.prefill(&mut split, &prompt[2..]).unwrap();
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&one.logits), bits(&two.logits));
        assert_eq!(
            whole.grouped[1].len(config.gqa.as_ref().unwrap()),
            prompt.len()
        );
        assert!(whole.grouped[0].is_empty());
        let next = whole_engine.decode(&mut whole, 7).unwrap();
        let next_split = split_engine.decode(&mut split, 7).unwrap();
        assert_eq!(bits(&next.logits), bits(&next_split.logits));
    }

    /// The tiny grouped stack on the block-attention residual (doc 09 R): one row a position,
    /// a bank at layer 1, blocks `per_block` layers wide.
    fn block_tiny(per_block: usize, normalize: bool) -> ModelConfig {
        let base = grouped_tiny();
        ModelConfig {
            hc_mult: 1,
            // No MTP stage, so no MTP ratio: one compress ratio per backbone layer.
            n_mtp_layers: 0,
            compress_ratios: base.compress_ratios[..base.n_layers].to_vec(),
            dspark_target_layer_ids: Vec::new(),
            block_residual: Some(crate::config::BlockResidualStack {
                layers_per_block: per_block,
                normalize,
                attention_queries: vec![0, 1],
            }),
            ..base
        }
    }

    /// The block residual's summaries are each position's own: a prompt prefilled in chunks
    /// has the bits of one whole pass and the decode step after it, at blocks of one layer (both
    /// layers push) and of two (layer 1 adds). The plan holds the banks in place of the hyper
    /// mixers, and the residual is read: normalising the entries moves the logits.
    #[test]
    fn a_block_residual_stack_prefills_in_any_chunks() {
        use crate::forward::{InferenceEngine, SequenceState};
        let plan = TensorPlan::language_model(&block_tiny(2, true));
        assert!(
            !plan.contains("layers.0.attn_res_query"),
            "layer 0 reads the stream"
        );
        for name in [
            "layers.1.attn_res_query",
            "layers.0.ffn_res_query",
            "layers.1.ffn_res_query",
            "head_res_query",
        ] {
            assert!(plan.contains(name), "{name}");
        }
        assert!(!plan.contains("layers.0.hc_attn_fn"));
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        let prompt = [3u32, 17, 42, 5, 99, 1];
        let mut last = Vec::new();
        for (per_block, normalize) in [(1, true), (2, true), (2, false)] {
            let config = block_tiny(per_block, normalize);
            let engine = || {
                let source = crate::sequence_fixture::FiniteFp32Weights::from_plan(
                    &TensorPlan::language_model(&config),
                    9,
                );
                InferenceEngine::new(config.clone(), Box::new(source), 1 << 22).unwrap()
            };
            let whole_engine = engine();
            let mut whole = SequenceState::new(&config);
            let one = whole_engine.prefill(&mut whole, &prompt).unwrap();
            let split_engine = engine();
            let mut split = SequenceState::new(&config);
            split_engine.prefill(&mut split, &prompt[..2]).unwrap();
            let two = split_engine.prefill(&mut split, &prompt[2..]).unwrap();
            assert_eq!(
                bits(&one.logits),
                bits(&two.logits),
                "{per_block} {normalize}"
            );
            assert!(one.logits.iter().all(|value| value.is_finite()));
            let next = whole_engine.decode(&mut whole, 7).unwrap();
            let next_split = split_engine.decode(&mut split, 7).unwrap();
            assert_eq!(bits(&next.logits), bits(&next_split.logits));
            assert_ne!(bits(&one.logits), last, "{per_block} {normalize}");
            last = bits(&one.logits);
        }
    }

    /// The tiny stack as Inkling's (doc 09 A, C): both layers relative attention on the block
    /// residual, layer 0 windowed (three positions, its bank the window) and layer 1 full with
    /// its three inputs and log scaling, every sublayer output convolved.
    fn relative_tiny() -> ModelConfig {
        let geometry = crate::config::RelativeGeometry {
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            d_rel: 4,
            rel_extent: 4,
            window: 3,
            qk_clip: 2.5,
            rel_clip: 1.5,
            log_scaling: Some((2, 0.3)),
            value_norm: true,
        };
        ModelConfig {
            gqa_layers: Vec::new(),
            gqa: None,
            index_source_layers: Vec::new(),
            relative_layers: vec![0, 1],
            relative_windowed: vec![0],
            relative: Some(geometry),
            short_conv: Some(crate::config::ShortConvStack { kernel: 4 }),
            block_residual: Some(crate::config::BlockResidualStack {
                layers_per_block: 1,
                normalize: true,
                attention_queries: vec![0, 3],
            }),
            ..block_tiny(1, true)
        }
    }

    /// A relative stack's caches, windows and convolution histories carry across chunks: a
    /// prompt prefilled in chunks (one inside the window and the convolutions' reach, one past
    /// both) has the bits of one whole pass and the decode step after it. The plan holds the
    /// windowed layer's static key/value taps, the full layer's tables, tap projections and
    /// input norms, every layer's output convolutions, and none of MLA's tensors.
    #[test]
    fn a_relative_stack_prefills_in_any_chunks() {
        use crate::forward::{InferenceEngine, SequenceState};
        let config = relative_tiny();
        let plan = TensorPlan::language_model(&config);
        for name in [
            "layers.0.attn.k_conv.weight",
            "layers.0.attn.v_conv.weight",
            "layers.1.attn.k_conv_taps",
            "layers.1.attn.v_conv_proj.weight",
            "layers.1.attn_key_input_norm.weight",
            "layers.1.attn_value_input_norm.weight",
            "layers.0.attn_out_conv.weight",
            "layers.1.ffn_out_conv.weight",
            "layers.1.attn.rel_bank",
            "layers.0.attn.sink.weight",
            "layers.1.attn_res_query",
        ] {
            assert!(plan.contains(name), "{name}");
        }
        for name in [
            "layers.0.attn.wq_a.weight",
            "layers.1.attn.attn_sink",
            "layers.0.attn.k_conv_taps",
            "layers.1.attn.k_conv.weight",
            "layers.0.attn_key_input_norm.weight",
        ] {
            assert!(!plan.contains(name), "{name}");
        }
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        let engine = || {
            let source = crate::sequence_fixture::FiniteFp32Weights::from_plan(&plan, 11);
            InferenceEngine::new(config.clone(), Box::new(source), 1 << 22).unwrap()
        };
        let prompt = [3u32, 17, 42, 5, 99, 1, 64];
        let whole_engine = engine();
        let mut whole = SequenceState::new(&config);
        let one = whole_engine.prefill(&mut whole, &prompt).unwrap();
        assert!(one.logits.iter().all(|value| value.is_finite()));
        let next = whole_engine.decode(&mut whole, 7).unwrap();
        for cut in [1, 2, 5] {
            let split_engine = engine();
            let mut split = SequenceState::new(&config);
            split_engine.prefill(&mut split, &prompt[..cut]).unwrap();
            let two = split_engine.prefill(&mut split, &prompt[cut..]).unwrap();
            assert_eq!(bits(&one.logits), bits(&two.logits), "cut {cut}");
            let next_split = split_engine.decode(&mut split, 7).unwrap();
            assert_eq!(bits(&next.logits), bits(&next_split.logits), "cut {cut}");
        }
        // The window is read: a stack whose windowed layer sees every position scores
        // otherwise once the prompt is longer than the window.
        let mut wide = config.clone();
        if let Some(geometry) = wide.relative.as_mut() {
            geometry.window = 4;
        }
        let wide_engine = {
            let source = crate::sequence_fixture::FiniteFp32Weights::from_plan(&plan, 11);
            InferenceEngine::new(wide.clone(), Box::new(source), 1 << 22).unwrap()
        };
        let mut state = SequenceState::new(&wide);
        let other = wide_engine.prefill(&mut state, &prompt).unwrap();
        assert_ne!(bits(&one.logits), bits(&other.logits));
    }

    /// The relative stack with Inkling's MoE and head (doc 09 M): a sigmoid router, interleaved
    /// gate/up rows, the softcapped SwiGLU, no shared expert, the embedding's RMSNorm, the
    /// head's softcap and the unpadded cut at `unpadded` of the 128 ids.
    fn inkling_tiny(caps: (f64, f64), unpadded: usize) -> ModelConfig {
        let base = relative_tiny();
        ModelConfig {
            score_func: "sigmoid".to_owned(),
            n_shared_experts: 0,
            swiglu_limit: 0.0,
            softcaps: Some(crate::config::ActivationSoftcaps {
                gate: caps.0,
                up: caps.1,
            }),
            logit_softcap: Some(3.0),
            unpadded_vocab: unpadded,
            wiring: Some(crate::config::StatedWiring {
                interleaved_gate_up: true,
                embedding_norm: true,
                ..base.stated()
            }),
            ..base
        }
    }

    /// Inkling's MoE and head on the host walk: the plan holds w13 in place of w1/w3, the
    /// embedding norm and no shared expert; chunked prefill and the decode after it keep one
    /// pass's bits; every scored logit sits inside the softcap and every padding id scores
    /// negative infinity; the softcaps are read (other caps move the logits) and an uncapped
    /// side is the identity, not a NaN.
    #[test]
    fn inkling_s_moe_and_head_prefill_in_any_chunks() {
        use crate::forward::{InferenceEngine, SequenceState};
        let config = inkling_tiny((4.0, 25.0), 120);
        let plan = TensorPlan::language_model(&config);
        for name in ["layers.0.ffn.experts.0.w13.weight", "embed_norm.weight"] {
            assert!(plan.contains(name), "{name}");
        }
        for name in [
            "layers.0.ffn.experts.0.w1.weight",
            "layers.0.ffn.experts.0.w3.weight",
            "layers.0.ffn.shared_experts.w1.weight",
        ] {
            assert!(!plan.contains(name), "{name}");
        }
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        let run = |config: &ModelConfig, prompt: &[u32], cut: usize| {
            let source = crate::sequence_fixture::FiniteFp32Weights::from_plan(&plan, 13);
            let engine = InferenceEngine::new(config.clone(), Box::new(source), 1 << 22).unwrap();
            let mut state = SequenceState::new(config);
            if cut > 0 {
                engine.prefill(&mut state, &prompt[..cut]).unwrap();
            }
            let logits = engine.prefill(&mut state, &prompt[cut..]).unwrap().logits;
            let next = engine.decode(&mut state, 7).unwrap().logits;
            (logits, next)
        };
        let prompt = [3u32, 17, 42, 5, 99, 1, 64];
        let (one, next) = run(&config, &prompt, 0);
        assert_eq!(one.len(), config.vocab_size);
        for (id, value) in one.iter().enumerate() {
            if id < 120 {
                assert!(value.is_finite() && value.abs() <= 3.0, "{id} {value}");
            } else {
                assert_eq!(*value, f32::NEG_INFINITY, "{id}");
            }
        }
        for cut in [1, 4] {
            let (two, next_split) = run(&config, &prompt, cut);
            assert_eq!(bits(&one), bits(&two), "cut {cut}");
            assert_eq!(bits(&next), bits(&next_split), "cut {cut}");
        }
        // The finite source's activations are small, so caps that bind them are small too.
        let (other, _) = run(&inkling_tiny((1e-3, 1e-3), 120), &prompt, 0);
        assert_ne!(bits(&one), bits(&other));
        let (uncapped, _) = run(&inkling_tiny((f64::INFINITY, 25.0), 128), &prompt, 0);
        assert!(uncapped.iter().all(|value| value.is_finite()));
    }

    fn gated_tiny() -> ModelConfig {
        let mut config = grouped_tiny();
        let geometry = config.gqa.as_mut().unwrap();
        geometry.rotary = 4;
        geometry.gated = true;
        geometry.zero_centred = true;
        geometry.qk_norm = Some(true);
        config
    }

    /// Doc 09 Q1: a gated, q/k-normed, partially rotated block equals the Qwen crate's oracle
    /// arithmetic (`sparse_attention` over every position, `gated_attention`), written out here:
    /// each head's query then gate from the interleaved projection, the zero-centred head norms
    /// before the leading `rotary` floats turn, BF16 keys and values, the f32 softmax, the sigmoid
    /// gate and the output projection narrowed to BF16.
    #[test]
    fn a_gated_normed_block_is_the_oracle_s_arithmetic() {
        let config = gated_tiny();
        let geometry = config.gqa.unwrap();
        let plan = TensorPlan::language_model(&config);
        for name in ["q_head_norm.weight", "k_head_norm.weight"] {
            assert!(plan.contains(&format!("layers.1.attn.{name}")), "{name}");
        }
        let source = crate::sequence_fixture::FiniteFp32Weights::from_plan(&plan, 5);
        let limit = 1 << 22;
        let x = rows(&config, 6);
        let mut cache = GroupedCache::default();
        let mut got = Vec::new();
        grouped_attention_forward(
            &config, 1, "layers.1", &x, 0, &mut cache, &source, &mut got, limit,
        )
        .unwrap();

        let (heads, kv_heads, head_dim, dim) = (
            geometry.heads,
            geometry.kv_heads,
            geometry.head_dim,
            config.dim,
        );
        let (query_width, kv_width) = (heads * head_dim, kv_heads * head_dim);
        let grid = config.dense_grid().unwrap_or(ScaleGrid::Block32);
        let matrix = |name: &str, outputs: usize, inputs: usize| {
            WeightView::read_optional_scale(
                &source,
                &format!("layers.1.attn.{name}"),
                outputs,
                inputs,
                grid,
                limit,
            )
            .unwrap()
            .to_f32(outputs, inputs)
            .unwrap()
        };
        let matvec = |weights: &[f32], input: &[f32]| -> Vec<f32> {
            sparkflash_weights::lowrank_hyper::matvec(weights, input)
        };
        let (wq, wk, wv, wo) = (
            matrix("wq", 2 * query_width, dim),
            matrix("wk", kv_width, dim),
            matrix("wv", kv_width, dim),
            matrix("wo", dim, query_width),
        );
        let gains = |name: &str| {
            crate::linalg::decode_by_name(&source, &format!("layers.1.attn.{name}.weight"), limit)
                .unwrap()
        };
        let (q_gain, k_gain) = (gains("q_head_norm"), gains("k_head_norm"));
        let eps = config.norm_eps as f32;
        let norm = |values: &mut Vec<f32>, gain: &[f32]| {
            let wide: Vec<f32> = gain.iter().copied().cycle().take(values.len()).collect();
            *values = sparkflash_weights::lowrank_hyper::grouped_norm(values, &wide, head_dim, eps);
        };
        let (mut keys, mut values) = (Vec::<Vec<f32>>::new(), Vec::<Vec<f32>>::new());
        let mut want = Vec::new();
        for (position, row) in x.chunks_exact(dim).enumerate() {
            let qg = matvec(&wq, row);
            let mut query = vec![0.0f32; query_width];
            let mut gate = vec![0.0f32; query_width];
            for head in 0..heads {
                for at in 0..head_dim {
                    query[head * head_dim + at] = qg[head * head_dim * 2 + at];
                    gate[head * head_dim + at] = qg[head * head_dim * 2 + head_dim + at];
                }
            }
            norm(&mut query, &q_gain);
            let theta = geometry.theta as f32;
            sparkflash_weights::gqa::rotate_half(
                &mut query,
                (heads, head_dim),
                4,
                (theta, 1.0),
                position,
            );
            let mut key = matvec(&wk, row);
            norm(&mut key, &k_gain);
            sparkflash_weights::gqa::rotate_half(
                &mut key,
                (kv_heads, head_dim),
                4,
                (theta, 1.0),
                position,
            );
            keys.push(key.iter().map(|value| quant::bf16_round(*value)).collect());
            values.push(
                matvec(&wv, row)
                    .iter()
                    .map(|value| quant::bf16_round(*value))
                    .collect(),
            );
            let mut attended = vec![0.0f32; query_width];
            for head in 0..heads {
                let kv_head = head / (heads / kv_heads);
                let logits: Vec<f32> = keys
                    .iter()
                    .map(|key| {
                        let mut dot = 0.0f32;
                        for at in 0..head_dim {
                            dot += query[head * head_dim + at] * key[kv_head * head_dim + at];
                        }
                        dot / (head_dim as f32).sqrt()
                    })
                    .collect();
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = logits.iter().map(|value| (value - max).exp()).collect();
                let total: f32 = weights.iter().sum();
                for (weight, value) in weights.iter().zip(&values) {
                    for at in 0..head_dim {
                        attended[head * head_dim + at] +=
                            weight / total * value[kv_head * head_dim + at];
                    }
                }
                for at in 0..head_dim {
                    let index = head * head_dim + at;
                    attended[index] *= sparkflash_weights::lowrank_hyper::sigmoid(gate[index]);
                }
            }
            want.extend(
                matvec(&wo, &attended)
                    .iter()
                    .map(|value| quant::bf16_round(*value)),
            );
        }
        assert_eq!(got.len(), want.len());
        // The two sum the softmax in different orders; BF16 output narrowing bounds the rest.
        let (mut error, mut scale) = (0.0f64, 0.0f64);
        for (got, want) in got.iter().zip(&want) {
            error += f64::from(got - want).powi(2);
            scale += f64::from(*want).powi(2);
        }
        let relative = (error / scale.max(1e-30)).sqrt();
        assert!(relative < 2e-3, "relative L2 {relative}");
        assert!(want.iter().any(|value| *value != 0.0));
    }

    fn indexed_tiny() -> ModelConfig {
        let mut config = gated_tiny();
        config.index_source_layers = vec![0, 1];
        // Two heads of eight floats score pools of two keys and keep two pools and the tail.
        (
            config.index_n_heads,
            config.index_head_dim,
            config.index_topk,
        ) = (2, 8, 4);
        config.wiring = Some(crate::config::StatedWiring {
            index_mean_pool: true,
            index_pool: 2,
            index_tail: true,
            ..Default::default()
        });
        config
    }

    /// Doc 09 Q3: a mean-pooled indexed block equals the Qwen crate's oracle arithmetic
    /// (`sparse_attention`'s indexer, `topk::top_pools`, `gated_attention`), written out here: the
    /// index queries normed per head and turned at their position, the raw keys narrowed to BF16,
    /// each complete pool the f32 mean of its keys, normed and turned at its block start, the
    /// relu-sum scores over `sqrt(index_dim)`, the best pools and the tail, then the gated
    /// attention over those positions alone. Ten rows over pools of two keep two of up to five
    /// pools, so the pick drops positions; a chunked run matches the whole one bit for bit.
    #[test]
    fn a_mean_pooled_indexed_block_is_the_oracle_s_arithmetic() {
        let config = indexed_tiny();
        let geometry = config.gqa.unwrap();
        let plan = TensorPlan::language_model(&config);
        let names = crate::tensor::GQA_TENSORS;
        for name in [names.index_qk, names.index_q_norm, names.index_k_norm] {
            assert!(plan.contains(&format!("layers.1.{name}")), "{name}");
        }
        assert!(!plan.contains("layers.1.attn.indexer.wq_b.weight"));
        let source = crate::sequence_fixture::FiniteFp32Weights::from_plan(&plan, 7);
        let limit = 1 << 22;
        let count = 10;
        let x = rows(&config, count);
        let mut cache = GroupedCache::default();
        let mut got = Vec::new();
        grouped_attention_forward(
            &config, 1, "layers.1", &x, 0, &mut cache, &source, &mut got, limit,
        )
        .unwrap();
        let dim = config.dim;
        let (mut split_cache, mut split, mut part) =
            (GroupedCache::default(), Vec::new(), Vec::new());
        for (start, end) in [(0, 3), (3, 4), (4, 9), (9, 10)] {
            grouped_attention_forward(
                &config,
                1,
                "layers.1",
                &x[start * dim..end * dim],
                start,
                &mut split_cache,
                &source,
                &mut part,
                limit,
            )
            .unwrap();
            split.extend_from_slice(&part);
        }
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&got), bits(&split), "chunks split anywhere");

        let (heads, kv_heads, head_dim) = (geometry.heads, geometry.kv_heads, geometry.head_dim);
        let (query_width, kv_width) = (heads * head_dim, kv_heads * head_dim);
        let (index_heads, index_dim, ratio) = (2, 8, 2);
        let grid = config.dense_grid().unwrap_or(ScaleGrid::Block32);
        let matrix = |name: &str, outputs: usize, inputs: usize| {
            WeightView::read_optional_scale(
                &source,
                &format!("layers.1.{}", stem(name)),
                outputs,
                inputs,
                grid,
                limit,
            )
            .unwrap()
            .to_f32(outputs, inputs)
            .unwrap()
        };
        let matvec = |weights: &[f32], input: &[f32]| -> Vec<f32> {
            sparkflash_weights::lowrank_hyper::matvec(weights, input)
        };
        let (wq, wk, wv, wo, wqk) = (
            matrix("attn.wq.weight", 2 * query_width, dim),
            matrix("attn.wk.weight", kv_width, dim),
            matrix("attn.wv.weight", kv_width, dim),
            matrix("attn.wo.weight", dim, query_width),
            matrix(names.index_qk, (index_heads + 1) * index_dim, dim),
        );
        let gains = |name: &str| {
            crate::linalg::decode_by_name(&source, &format!("layers.1.{name}"), limit).unwrap()
        };
        let (q_gain, k_gain) = (gains(names.q_norm), gains(names.k_norm));
        let (iq_gain, ik_gain) = (gains(names.index_q_norm), gains(names.index_k_norm));
        let eps = config.norm_eps as f32;
        let norm = |values: &mut Vec<f32>, gain: &[f32], width: usize| {
            let wide: Vec<f32> = gain.iter().copied().cycle().take(values.len()).collect();
            *values = sparkflash_weights::lowrank_hyper::grouped_norm(values, &wide, width, eps);
        };
        let theta = geometry.theta as f32;
        let rope = |values: &mut Vec<f32>, heads: usize, width: usize, position: usize| {
            sparkflash_weights::gqa::rotate_half(values, (heads, width), 4, (theta, 1.0), position);
        };
        let (mut keys, mut values, mut index_keys) = (
            Vec::<Vec<f32>>::new(),
            Vec::<Vec<f32>>::new(),
            Vec::<Vec<f32>>::new(),
        );
        let mut want = Vec::new();
        let mut dropped = false;
        for (position, row) in x.chunks_exact(dim).enumerate() {
            let qg = matvec(&wq, row);
            let mut query = vec![0.0f32; query_width];
            let mut gate = vec![0.0f32; query_width];
            for head in 0..heads {
                for at in 0..head_dim {
                    query[head * head_dim + at] = qg[head * head_dim * 2 + at];
                    gate[head * head_dim + at] = qg[head * head_dim * 2 + head_dim + at];
                }
            }
            norm(&mut query, &q_gain, head_dim);
            rope(&mut query, heads, head_dim, position);
            let mut key = matvec(&wk, row);
            norm(&mut key, &k_gain, head_dim);
            rope(&mut key, kv_heads, head_dim, position);
            keys.push(key.iter().map(|value| quant::bf16_round(*value)).collect());
            values.push(
                matvec(&wv, row)
                    .iter()
                    .map(|value| quant::bf16_round(*value))
                    .collect(),
            );

            let index = matvec(&wqk, row);
            let mut index_queries = index[..index_heads * index_dim].to_vec();
            index_keys.push(
                index[index_heads * index_dim..]
                    .iter()
                    .map(|value| quant::bf16_round(*value))
                    .collect(),
            );
            norm(&mut index_queries, &iq_gain, index_dim);
            rope(&mut index_queries, index_heads, index_dim, position);
            let blocks = (position + 1) / ratio;
            let mut scores = vec![0.0f32; blocks];
            for (block, score) in scores.iter_mut().enumerate() {
                let start = block * ratio;
                let mut mean = vec![0.0f32; index_dim];
                for key in &index_keys[start..start + ratio] {
                    for at in 0..index_dim {
                        mean[at] += key[at];
                    }
                }
                for value in &mut mean {
                    *value /= ratio as f32;
                }
                norm(&mut mean, &ik_gain, index_dim);
                rope(&mut mean, 1, index_dim, start);
                for head in 0..index_heads {
                    let mut dot = 0.0f32;
                    for at in 0..index_dim {
                        dot += index_queries[head * index_dim + at] * mean[at];
                    }
                    *score += dot.max(0.0);
                }
                *score /= (index_dim as f32).sqrt();
            }
            let mut selected = Vec::new();
            sparkflash_weights::topk::top_pools(&scores, ratio, 2, position, true, &mut selected);
            dropped |= selected.len() < position + 1;
            let mut attended = vec![0.0f32; query_width];
            for head in 0..heads {
                let kv_head = head / (heads / kv_heads);
                let logits: Vec<f32> = selected
                    .iter()
                    .map(|token| {
                        let mut dot = 0.0f32;
                        for at in 0..head_dim {
                            dot +=
                                query[head * head_dim + at] * keys[*token][kv_head * head_dim + at];
                        }
                        dot / (head_dim as f32).sqrt()
                    })
                    .collect();
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = logits.iter().map(|value| (value - max).exp()).collect();
                let total: f32 = weights.iter().sum();
                for (weight, token) in weights.iter().zip(&selected) {
                    for at in 0..head_dim {
                        attended[head * head_dim + at] +=
                            weight / total * values[*token][kv_head * head_dim + at];
                    }
                }
                for at in 0..head_dim {
                    let index = head * head_dim + at;
                    attended[index] *= sparkflash_weights::lowrank_hyper::sigmoid(gate[index]);
                }
            }
            want.extend(
                matvec(&wo, &attended)
                    .iter()
                    .map(|value| quant::bf16_round(*value)),
            );
        }
        assert!(dropped, "the pick never dropped a position");
        assert_eq!(got.len(), want.len());
        // Q1's bar: the softmax sums in another order and the output narrows to BF16; a pick
        // that kept other positions would move whole rows past it.
        for (row, (got, want)) in got
            .chunks_exact(dim)
            .zip(want.chunks_exact(dim))
            .enumerate()
        {
            let (mut error, mut scale) = (0.0f64, 0.0f64);
            for (got, want) in got.iter().zip(want) {
                error += f64::from(got - want).powi(2);
                scale += f64::from(*want).powi(2);
            }
            let relative = (error / scale.max(1e-30)).sqrt();
            assert!(relative < 2e-3, "row {row}: relative L2 {relative}");
        }
    }

    /// An indexed grouped block whose layout states no pool arithmetic is refused by name.
    #[test]
    fn an_indexed_block_with_no_stated_pool_is_refused() {
        let mut config = indexed_tiny();
        let source = SyntheticWeights::from_plan(&TensorPlan::language_model(&config), 3);
        config.wiring = None;
        let error = grouped_attention_forward(
            &config,
            1,
            "layers.1",
            &rows(&config, 1),
            0,
            &mut GroupedCache::default(),
            &source,
            &mut Vec::new(),
            1 << 22,
        )
        .unwrap_err();
        assert!(error.to_string().contains("sparse_indexer.pool"), "{error}");
    }

    /// A gated geometry whose layout states no q/k norm is refused by name, not run without.
    #[test]
    fn a_gated_block_with_no_stated_norm_is_refused() {
        let mut config = gated_tiny();
        config.gqa.as_mut().unwrap().qk_norm = None;
        let source = SyntheticWeights::from_plan(&TensorPlan::language_model(&gated_tiny()), 3);
        let mut out = Vec::new();
        let error = grouped_attention_forward(
            &config,
            1,
            "layers.1",
            &rows(&config, 1),
            0,
            &mut GroupedCache::default(),
            &source,
            &mut out,
            1 << 22,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("gqa_attention.qk_norm"),
            "{error}"
        );
    }

    /// A chunk that does not start where the cache ends is refused by name.
    #[test]
    fn a_chunk_past_the_cache_is_refused() {
        let config = grouped_tiny();
        let source = SyntheticWeights::from_plan(&TensorPlan::language_model(&config), 3);
        let mut out = Vec::new();
        let error = grouped_attention_forward(
            &config,
            1,
            "layers.1",
            &rows(&config, 1),
            4,
            &mut GroupedCache::default(),
            &source,
            &mut out,
            1 << 22,
        )
        .unwrap_err();
        assert!(error.to_string().contains("starts at 4"), "{error}");
    }
}
