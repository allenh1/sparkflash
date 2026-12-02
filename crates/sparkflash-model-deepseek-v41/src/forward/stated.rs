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

//! The value types a description states, on the host's shared helpers.
//!
//! The base's host forward holds its values in f32 and rounds to BF16 where DeepSeek's reference
//! does. A description whose layout states a BF16 stream ([StatedWiring::bf16_stream]) holds each
//! module output in BF16, as its producer's modules return it, and quantises an FP8 linear's
//! input on the stated tiles ([StatedWiring::activation_tile]). Each helper here is the release
//! arithmetic when nothing is stated, so a DeepSeek call site keeps its bits.
//!
//! [StatedWiring::bf16_stream]: crate::config::StatedWiring::bf16_stream
//! [StatedWiring::activation_tile]: crate::config::StatedWiring::activation_tile

use super::weight_view::WeightView;
use crate::config::ModelConfig;
use crate::dtype::DType;
use crate::linalg::{self, EngineError, ScaleGrid};
use crate::quant;
use crate::weights::WeightSource;

/// Every value narrowed to BF16 in place, round-to-nearest-even.
pub(crate) fn round_bf16(values: &mut [f32]) {
    for value in values.iter_mut() {
        *value = quant::bf16_round(*value);
    }
}

/// Round to BF16 when the stream is stated BF16; the f32 values otherwise.
pub(crate) fn hold(config: &ModelConfig, values: &mut [f32]) {
    if config.stated().bf16_stream {
        round_bf16(values);
    }
}

/// The input an FP8 linear multiplies: each `inputs`-wide row quantised on the stated tiles
/// (`amax / 448` an f32 scale a tile, E4M3 codes) and decoded back, as the release's dynamic
/// scheme hands its GEMM; `None` when nothing is stated or the weight is not FP8.
///
/// # Errors
/// A row that is not whole tiles, or a value the quantiser refuses.
fn quantised_input(
    config: &ModelConfig,
    source: &dyn WeightSource,
    weight: &str,
    input: &[f32],
    inputs: usize,
) -> Result<Option<Vec<f32>>, EngineError> {
    let tile = config.stated().activation_tile;
    if tile == 0 || source.spec(weight)?.dtype != DType::F8E4M3 {
        return Ok(None);
    }
    if inputs == 0 || !inputs.is_multiple_of(tile) {
        return Err(EngineError::Shape {
            what: format!("{weight}'s input"),
            detail: format!("a {inputs}-wide row is not whole {tile}-wide activation tiles"),
        });
    }
    let mut out = Vec::with_capacity(input.len());
    for row in input.chunks(inputs) {
        out.extend(
            quant::dequantized_activation_fp8_tiles(row, tile).map_err(|error| {
                EngineError::Shape {
                    what: format!("{weight}'s input"),
                    detail: error.to_string(),
                }
            })?,
        );
    }
    Ok(Some(out))
}

/// `{base}.weight` (with its scale when the source has one) times every `inputs`-wide row of
/// `input`: the input quantised first when the description states an activation tile and the
/// weight is FP8, the output held in the stated stream type.
///
/// # Errors
/// A weight that is not `[outputs, inputs]`, a read error, or the quantiser's refusal.
#[allow(clippy::too_many_arguments)] // one linear's operands; bundling them would hide the shape
pub(crate) fn project(
    config: &ModelConfig,
    source: &dyn WeightSource,
    base: &str,
    outputs: usize,
    inputs: usize,
    input: &[f32],
    grid: ScaleGrid,
    limit: usize,
) -> Result<Vec<f32>, EngineError> {
    let view = WeightView::read_optional_scale(source, base, outputs, inputs, grid, limit)?;
    let quantised = quantised_input(config, source, &format!("{base}.weight"), input, inputs)?;
    let operand = quantised.as_deref().unwrap_or(input);
    let count = operand.len() / inputs.max(1);
    let mut projected = vec![0.0f32; count * outputs];
    view.matmul(&mut projected, operand, outputs, inputs, count)?;
    hold(config, &mut projected);
    Ok(projected)
}

/// [project] through a view the caller already holds (an expert body's), with the weight's
/// stored name for the activation rule.
///
/// # Errors
/// As [project].
pub(crate) fn project_view(
    config: &ModelConfig,
    source: &dyn WeightSource,
    view: &WeightView<'_>,
    weight: &str,
    (outputs, inputs): (usize, usize),
    input: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    let quantised = quantised_input(config, source, weight, input, inputs)?;
    let operand = quantised.as_deref().unwrap_or(input);
    let count = operand.len() / inputs.max(1);
    view.matmul(out, operand, outputs, inputs, count)?;
    hold(config, out);
    Ok(())
}

/// A sublayer's RMSNorm in the stated type: on a BF16 stream the producer's, which normalises in
/// f32, rounds to BF16, then multiplies by the BF16 weight and rounds again
/// (`modeling_glm5_next.py` 74-79), or, where the layout states an f32 product
/// ([crate::config::StatedWiring::wide_norm_product]), multiplies the f32 row by the widened gain
/// and rounds once (`modeling_inkling2.py` 105-110); the release's f32 norm otherwise.
///
/// # Errors
/// [linalg::rms_norm]'s shape refusals.
pub(crate) fn rms_norm(
    config: &ModelConfig,
    rows: &mut [f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), EngineError> {
    let dim = weight.len();
    // A zero-centred gain is `1 + w`, widened to f32 before the multiply (Qwen's
    // `modeling_qwen*.py` RMSNorm; the crate's `lowrank_hyper::grouped_norm` order).
    let shifted: Vec<f32>;
    let weight = if config.stated().zero_centred {
        shifted = weight.iter().map(|gain| 1.0 + gain).collect();
        &shifted
    } else {
        weight
    };
    if !config.stated().bf16_stream {
        return linalg::rms_norm(rows, weight, dim, eps);
    }
    if dim == 0 || !rows.len().is_multiple_of(dim) {
        return Err(EngineError::Shape {
            what: "the stated RMSNorm".to_owned(),
            detail: format!("{} values are not whole {dim}-wide rows", rows.len()),
        });
    }
    let once = config.stated().wide_norm_product;
    for row in rows.chunks_mut(dim) {
        let mean = row.iter().map(|value| value * value).sum::<f32>() / dim as f32;
        let inverse = 1.0 / (mean + eps).sqrt();
        for (value, scale) in row.iter_mut().zip(weight) {
            let normed = *value * inverse;
            *value = quant::bf16_round(
                *scale
                    * if once {
                        normed
                    } else {
                        quant::bf16_round(normed)
                    },
            );
        }
    }
    Ok(())
}

/// The stream update after a sublayer in the stated type. On a BF16 stream it is the producer's
/// expression (`modeling_glm5_next.py` 1317-1328): `post` and `comb` cast to BF16, the post term
/// `post * out` one BF16 product, the comb term one BF16 matmul over the source copies (f32
/// accumulation, one round), and their sum rounded. Otherwise the shared [super::mhc::hc_post].
///
/// # Errors
/// [super::mhc::hc_post]'s shape refusals.
pub(crate) fn hc_post(
    config: &ModelConfig,
    x: &[f32],
    residual_hc: &[f32],
    post_mix: &[f32],
    comb: &[f32],
    out_hc: &mut [f32],
) -> Result<(), EngineError> {
    super::mhc::hc_post(config, x, residual_hc, post_mix, comb, out_hc)?;
    if !config.stated().bf16_stream {
        return Ok(());
    }
    let (hc, dim) = (config.hc_mult, config.dim);
    let width = hc * dim;
    let bf16 = quant::bf16_round;
    for token in 0..out_hc.len() / width {
        for copy in 0..hc {
            let post = bf16(post_mix[token * hc + copy]);
            for column in 0..dim {
                let mut mixed = 0.0f32;
                for source in 0..hc {
                    mixed += bf16(comb[token * hc * hc + source * hc + copy])
                        * residual_hc[token * width + source * dim + column];
                }
                let expanded = bf16(post * x[token * dim + column]);
                out_hc[token * width + copy * dim + column] = bf16(expanded + bf16(mixed));
            }
        }
    }
    Ok(())
}

/// The collapse a sublayer reads, in the stated type: `(pre * streams).sum` over the copies in
/// f32, narrowed to the stream type (`modeling_glm5_next.py` 295).
///
/// # Errors
/// [super::mhc::hc_pre]'s shape refusals.
pub(crate) fn hc_pre(
    config: &ModelConfig,
    pre_mix: &[f32],
    x_hc: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    super::mhc::hc_pre(config, pre_mix, x_hc, out)?;
    hold(config, out);
    Ok(())
}

/// The head's fold of the streams: the mean over the copies when the description states it
/// (`modeling_glm5_next.py` 332-336, accumulated in f32 and narrowed once), else the base's
/// collapse through the last pre-mix.
///
/// # Errors
/// [super::mhc::hc_pre]'s shape refusals.
pub(crate) fn head_fold(
    config: &ModelConfig,
    pre_mix: &[f32],
    x_hc: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    if !config.stated().mean_fold {
        return super::mhc::hc_pre(config, pre_mix, x_hc, out);
    }
    let (hc, dim) = (config.hc_mult, config.dim);
    if hc == 0 || x_hc.len() != out.len() * hc {
        return Err(EngineError::Shape {
            what: "the head fold".to_owned(),
            detail: format!(
                "{} stream values do not fold {hc} copies into {}",
                x_hc.len(),
                out.len()
            ),
        });
    }
    for (token, row) in out.chunks_mut(dim).enumerate() {
        for (column, value) in row.iter_mut().enumerate() {
            let sum: f32 = (0..hc)
                .map(|copy| x_hc[(token * hc + copy) * dim + column])
                .sum();
            *value = sum / hc as f32;
        }
    }
    hold(config, out);
    Ok(())
}

/// One low-rank connection's weights, decoded to f32: its per-stream norm gains, its bottleneck
/// (`down`, `up`) and, on a sublayer's connection, its per-stream injection rows.
struct LowRank {
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Option<Vec<f32>>,
}

impl LowRank {
    /// The connection `stem` (`layers.{layer}.hc_attn`, `layers.{layer}.hc_ffn` or `hc_head`).
    /// On a plain residual ([crate::config::StatedWiring::plain_residual]) the connection is the
    /// sublayer's own norm (`layers.{layer}.attn_norm`, `layers.{layer}.ffn_norm`, or the final
    /// `norm`), with no bottleneck and no injection rows.
    fn decode(
        config: &ModelConfig,
        source: &dyn WeightSource,
        stem: &str,
        inject: bool,
        limit: usize,
    ) -> Result<Self, EngineError> {
        if config.stated().plain_residual {
            let norm = match stem.rsplit_once('.') {
                Some((prefix, "hc_attn")) => format!("{prefix}.attn_norm.weight"),
                Some((prefix, "hc_ffn")) => format!("{prefix}.ffn_norm.weight"),
                None if stem == "hc_head" => "norm.weight".to_owned(),
                _ => {
                    return Err(EngineError::Shape {
                        what: format!("the plain residual's connection {stem}"),
                        detail: "is not a sublayer's or the head's".to_owned(),
                    });
                }
            };
            return Ok(Self {
                norm: linalg::decode_by_name(source, &norm, limit)?,
                down: Vec::new(),
                up: Vec::new(),
                inject: None,
            });
        }
        let read =
            |tail: &str| linalg::decode_by_name(source, &format!("{stem}_{tail}.weight"), limit);
        Ok(Self {
            norm: read("norm")?,
            down: read("down")?,
            up: read("up")?,
            inject: if inject { Some(read("inject")?) } else { None },
        })
    }

    fn weights(&self) -> sparkflash_weights::lowrank_hyper::LowRankWeights<'_> {
        sparkflash_weights::lowrank_hyper::LowRankWeights {
            norm: &self.norm,
            mix: (!self.down.is_empty()).then_some((&self.down, &self.up)),
            inject: self.inject.as_deref(),
        }
    }
}

/// The rounding a stack's stream values take: BF16 on a stated BF16 stream (the producer's
/// typed module outputs, doc 09 N3), none on the f32 reference stream.
pub(crate) fn stream_round(config: &ModelConfig) -> impl Fn(f32) -> f32 + Copy {
    let typed = config.stated().bf16_stream;
    move |value| {
        if typed {
            crate::quant::bf16_round(value)
        } else {
            value
        }
    }
}

/// The shapes a low-rank connection's tensors must have for `hc` streams of `dim`: the norm one
/// gain a stream value, the bottleneck `[low, hc dim]` and `[hc dim, low]`, the injection one
/// row a stream.
fn low_rank_shape(
    connection: &LowRank,
    (hc, dim): (usize, usize),
    stem: &str,
) -> Result<(), EngineError> {
    let width = hc * dim;
    // The plain residual: one stream, its norm's gains, no bottleneck.
    if connection.down.is_empty() && connection.up.is_empty() && connection.inject.is_none() {
        return if hc == 1 && connection.norm.len() == width {
            Ok(())
        } else {
            Err(EngineError::Shape {
                what: format!("the plain residual's connection {stem}"),
                detail: format!(
                    "norm {} values do not make one stream of {dim} ({hc} streams)",
                    connection.norm.len()
                ),
            })
        };
    }
    let low = connection.down.len() / width.max(1);
    let fits = connection.norm.len() == width
        && low > 0
        && connection.down.len() == low * width
        && connection.up.len() == width * low
        && connection
            .inject
            .as_ref()
            .is_none_or(|rows| rows.len() == hc * width);
    if fits {
        Ok(())
    } else {
        Err(EngineError::Shape {
            what: format!("the low-rank connection {stem}"),
            detail: format!(
                "norm {}, down {}, up {}, inject {:?} values do not make {hc} streams of {dim}",
                connection.norm.len(),
                connection.down.len(),
                connection.up.len(),
                connection.inject.as_ref().map(Vec::len)
            ),
        })
    }
}

/// A sublayer's entry through its low-rank connection `stem`: each position's `hc` streams of
/// `streams` normed and mixed into the sublayer's input row of `input`, with the position's
/// `hc` injection weights returned for [low_rank_leave] (the shared host body,
/// [sparkflash_weights::lowrank_hyper::mix]).
///
/// # Errors
/// The connection's tensors do not decode, or their shapes or the rows disagree.
pub(crate) fn low_rank_enter(
    config: &ModelConfig,
    source: &dyn WeightSource,
    stem: &str,
    streams: &[f32],
    input: &mut [f32],
    limit: usize,
) -> Result<Vec<f32>, EngineError> {
    let (hc, dim) = (config.hc_mult, config.dim);
    let connection = LowRank::decode(config, source, stem, true, limit)?;
    low_rank_shape(&connection, (hc, dim), stem)?;
    if streams.len() != input.len() * hc {
        return Err(EngineError::Shape {
            what: format!("the low-rank entry {stem}"),
            detail: format!(
                "{} stream values do not feed {} input values over {hc} streams",
                streams.len(),
                input.len()
            ),
        });
    }
    // The plain residual's entry is the sublayer's own norm in the stack's form ([rms_norm]:
    // the gains, and on a BF16 stream the producer's product), its injection weight one.
    if config.stated().plain_residual {
        input.copy_from_slice(streams);
        rms_norm(config, input, &connection.norm, config.norm_eps as f32)?;
        return Ok(vec![1.0; input.len() / dim.max(1)]);
    }
    let weights = connection.weights();
    let mut injection = Vec::with_capacity(input.len() / dim.max(1) * hc);
    for (row, out) in streams
        .chunks_exact(hc * dim)
        .zip(input.chunks_exact_mut(dim))
    {
        let (mixed, weights) = sparkflash_weights::lowrank_hyper::mix_rounded(
            &weights,
            row,
            (hc, dim),
            config.norm_eps as f32,
            true,
            stream_round(config),
        );
        out.copy_from_slice(&mixed);
        injection.extend_from_slice(&weights);
    }
    Ok(injection)
}

/// A sublayer's leave through its low-rank connection: the sublayer's output row added into each
/// of the position's streams under that stream's injection weight
/// ([sparkflash_weights::lowrank_hyper::inject]).
///
/// # Errors
/// The rows, the output and the injection weights disagree.
pub(crate) fn low_rank_leave(
    config: &ModelConfig,
    output: &[f32],
    injection: &[f32],
    streams: &mut [f32],
) -> Result<(), EngineError> {
    let (hc, dim) = (config.hc_mult, config.dim);
    let positions = output.len() / dim.max(1);
    if streams.len() != positions * hc * dim || injection.len() != positions * hc {
        return Err(EngineError::Shape {
            what: "the low-rank leave".to_owned(),
            detail: format!(
                "{} stream values, {} output values and {} injection weights over {hc} streams of {dim}",
                streams.len(),
                output.len(),
                injection.len()
            ),
        });
    }
    for position in 0..positions {
        let row = &mut streams[position * hc * dim..][..hc * dim];
        let added = sparkflash_weights::lowrank_hyper::inject_rounded(
            row,
            &output[position * dim..][..dim],
            &injection[position * hc..][..hc],
            dim,
            stream_round(config),
        );
        row.copy_from_slice(&added);
    }
    Ok(())
}

/// The head's fold through the stack's low-rank mixer (`hc_head`): each position's streams
/// normed and mixed into one row, with no injection; the stack has no final norm after it.
///
/// # Errors
/// The mixer's tensors do not decode, or their shapes or the rows disagree.
pub(crate) fn low_rank_fold(
    config: &ModelConfig,
    source: &dyn WeightSource,
    streams: &[f32],
    out: &mut [f32],
    limit: usize,
) -> Result<(), EngineError> {
    let (hc, dim) = (config.hc_mult, config.dim);
    let connection = LowRank::decode(config, source, "hc_head", false, limit)?;
    low_rank_shape(&connection, (hc, dim), "hc_head")?;
    if streams.len() != out.len() * hc {
        return Err(EngineError::Shape {
            what: "the low-rank head fold".to_owned(),
            detail: format!(
                "{} stream values do not fold {hc} streams into {}",
                streams.len(),
                out.len()
            ),
        });
    }
    // The plain residual's head fold is the final norm in the stack's form ([rms_norm]).
    if config.stated().plain_residual {
        out.copy_from_slice(streams);
        return rms_norm(config, out, &connection.norm, config.norm_eps as f32);
    }
    let weights = connection.weights();
    for (row, folded) in streams
        .chunks_exact(hc * dim)
        .zip(out.chunks_exact_mut(dim))
    {
        let (mixed, _) = sparkflash_weights::lowrank_hyper::mix_rounded(
            &weights,
            row,
            (hc, dim),
            config.norm_eps as f32,
            false,
            stream_round(config),
        );
        folded.copy_from_slice(&mixed);
    }
    Ok(())
}

/// A sublayer's entry through the block-attention residual: each position's inputs are the
/// softmax mixes of its block summaries and its partial stream under the query rows `query`
/// names ([sparkflash_weights::block_residual::mix]), or the stream itself when `query` is
/// `None` (layer 0's attention entry, which the producer gives no bank). `input` holds
/// `count` inputs of the stream's length one after another (three for a relative layer's query,
/// key and value inputs), and the bank `count` rows. The sublayer's own norms follow at the
/// caller.
///
/// # Errors
/// The stack has no block residual, the query does not decode or is not `count` rows of the
/// stream width, or a summary, the stream and the input disagree on the positions.
pub(crate) fn block_enter(
    config: &ModelConfig,
    source: &dyn WeightSource,
    query: Option<&str>,
    summaries: &[Vec<f32>],
    hidden: &[f32],
    input: &mut [f32],
    limit: usize,
) -> Result<(), EngineError> {
    let dim = config.dim;
    let Some(block) = config.block_residual.as_ref() else {
        return Err(EngineError::Shape {
            what: "the block-residual entry".to_owned(),
            detail: "the stack states no block-attention residual".to_owned(),
        });
    };
    let count = input.len().checked_div(hidden.len()).unwrap_or(0);
    if count == 0
        || count * hidden.len() != input.len()
        || summaries.iter().any(|entry| entry.len() != hidden.len())
    {
        return Err(EngineError::Shape {
            what: "the block-residual entry".to_owned(),
            detail: format!(
                "a stream of {} values, an input of {} and summaries of {:?}",
                hidden.len(),
                input.len(),
                summaries.iter().map(Vec::len).collect::<Vec<_>>()
            ),
        });
    }
    let Some(query) = query else {
        for out in input.chunks_exact_mut(hidden.len()) {
            out.copy_from_slice(hidden);
        }
        return Ok(());
    };
    let row = linalg::decode_by_name(source, query, limit)?;
    if row.len() != count * dim {
        return Err(EngineError::Shape {
            what: format!("the block-residual query {query}"),
            detail: format!("{} values for {count} rows of {dim}", row.len()),
        });
    }
    let stream = hidden.len();
    for (position, partial) in hidden.chunks_exact(dim).enumerate() {
        let stack: Vec<&[f32]> = summaries
            .iter()
            .map(|entry| &entry[position * dim..][..dim])
            .collect();
        let mixed = sparkflash_weights::block_residual::mix(
            partial,
            &stack,
            &row,
            block.normalize,
            config.norm_eps as f32,
        );
        for (input_index, value) in mixed.chunks_exact(dim).enumerate() {
            input[input_index * stream + position * dim..][..dim].copy_from_slice(value);
        }
    }
    Ok(())
}

/// A sublayer's leave through the block-attention residual
/// ([sparkflash_weights::block_residual::leave], elementwise over the chunk's positions): at a
/// block start the stream is pushed onto the summaries and the output becomes the stream;
/// otherwise the output is added in.
///
/// # Errors
/// The output is narrower than the stream.
pub(crate) fn block_leave(
    output: &[f32],
    summaries: &mut Vec<Vec<f32>>,
    hidden: &mut [f32],
    block_start: bool,
) -> Result<(), EngineError> {
    let Some(output) = output.get(..hidden.len()) else {
        return Err(EngineError::Shape {
            what: "the block-residual leave".to_owned(),
            detail: format!(
                "{} output values for a stream of {}",
                output.len(),
                hidden.len()
            ),
        });
    };
    let mut partial = hidden.to_vec();
    sparkflash_weights::block_residual::leave(&mut partial, summaries, output, block_start);
    hidden.copy_from_slice(&partial);
    Ok(())
}
