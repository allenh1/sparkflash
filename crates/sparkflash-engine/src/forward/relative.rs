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

//! Relative attention and the short convolutions inside the DeepSeek-shaped stack, on the host
//! (doc 09 A, C).
//!
//! A relative layer reads three inputs: its query input feeds the query, relative-state, gate and
//! sink projections, and its key and value inputs their own projections (a windowed layer's three
//! are one row). The keys and values pass a short convolution, static on a windowed layer and
//! dynamic on a full one, whose per-token taps are projected from the key or value input. The
//! cache holds the convolved keys and values in f32; the attention is
//! [sparkflash_weights::relative_attention::attention] over the positions the layer sees (the
//! last `window` on a windowed layer, whose bank covers the window), with the log scaling's tau
//! on a full layer. The projected output goes back through `attn.wo` in f32. Every sublayer's
//! output then passes its static convolution ([branch_conv]) before the leave.
//!
//! The arithmetic is f32 throughout, as the deleted Inkling crate's host forward was: no product
//! narrows to BF16 on the way.

use super::stated;
use super::weight_view::WeightView;
use crate::config::{ModelConfig, RelativeGeometry};
use crate::linalg::{self, EngineError, ScaleGrid};
use crate::tensor::RELATIVE_TENSORS;
use crate::weights::WeightSource;

/// One layer's relative-attention and short-convolution state: the keys and values the layer
/// can still see (every consumed position on a full layer, the last `window` on a windowed one),
/// the positions consumed, and each convolution's history (its last `kernel - 1` input rows,
/// oldest first).
#[derive(Debug, Clone, Default)]
pub struct RelativeState {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    positions: usize,
    key_history: Vec<Vec<f32>>,
    value_history: Vec<Vec<f32>>,
    /// The attention and FFN outputs' convolution histories.
    branch_history: [Vec<Vec<f32>>; 2],
}

fn shape(what: &str, detail: String) -> EngineError {
    EngineError::Shape {
        what: what.to_owned(),
        detail,
    }
}

/// Keeps the last `keep` rows of `history ++ rows` in `history`.
fn carry(history: &mut Vec<Vec<f32>>, rows: &[Vec<f32>], keep: usize) {
    history.extend(rows.iter().cloned());
    let excess = history.len().saturating_sub(keep);
    history.drain(..excess);
}

fn split_rows(values: &[f32], width: usize) -> Vec<Vec<f32>> {
    values.chunks_exact(width).map(<[f32]>::to_vec).collect()
}

/// The stack's short-convolution taps; a layer that reads one without them is refused.
fn kernel(config: &ModelConfig, what: &str) -> Result<usize, EngineError> {
    config.short_conv.map(|conv| conv.kernel).ok_or_else(|| {
        shape(
            what,
            "the layer reads a short convolution and the stack states none".to_owned(),
        )
    })
}

/// Runs block `layer`'s relative attention over `inputs` (the query, key and value inputs, each
/// `[rows][dim]` and normed) at `start_pos`, appending every row's key and value to `state`, and
/// writes the projected rows into `out` (`[rows][dim]`).
///
/// # Errors
///
/// [EngineError::Shape] when the layer is not a relative one, the state does not end at
/// `start_pos`, or a tensor is not the geometry's shape; a read error from `source`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relative_attention_forward(
    config: &ModelConfig,
    layer: usize,
    prefix: &str,
    inputs: [&[f32]; 3],
    start_pos: usize,
    state: &mut RelativeState,
    source: &dyn WeightSource,
    out: &mut Vec<f32>,
    limit: usize,
) -> Result<(), EngineError> {
    let what = format!("layer {layer} relative attention");
    let crate::config::Mixer::Relative { geometry, windowed } =
        config.mixer(layer).map_err(|detail| shape(&what, detail))?
    else {
        return Err(shape(
            &what,
            "the block is not relative attention".to_owned(),
        ));
    };
    let RelativeGeometry {
        heads,
        kv_heads,
        head_dim,
        d_rel,
        ..
    } = geometry;
    let dim = config.dim;
    let [q_in, k_in, v_in] = inputs;
    if dim == 0
        || !q_in.len().is_multiple_of(dim)
        || k_in.len() != q_in.len()
        || v_in.len() != q_in.len()
    {
        return Err(shape(
            &what,
            format!(
                "inputs of {}, {} and {} values are not one chunk of whole {dim}-wide rows",
                q_in.len(),
                k_in.len(),
                v_in.len()
            ),
        ));
    }
    let rows = q_in.len() / dim;
    if state.positions != start_pos {
        return Err(shape(
            &what,
            format!(
                "the cache holds {} positions and the chunk starts at {start_pos}",
                state.positions
            ),
        ));
    }
    let kernel = kernel(config, &what)?;
    let query_width = heads * head_dim;
    let kv_width = kv_heads * head_dim;
    let grid = config.dense_grid().unwrap_or(ScaleGrid::Block32);
    let names = RELATIVE_TENSORS;
    let project = |name: &str, outputs: usize, inputs: usize, input: &[f32]| {
        let view = WeightView::read_optional_scale(
            source,
            &format!("{prefix}.{}", crate::tensor::matrix(name)),
            outputs,
            inputs,
            grid,
            limit,
        )?;
        let count = input.len() / inputs;
        let mut projected = vec![0.0f32; count * outputs];
        view.matmul(&mut projected, input, outputs, inputs, count)?;
        // Every projection returns the stated stream type (BF16 where the producer is BF16, D128).
        stated::hold(config, &mut projected);
        Ok::<_, EngineError>(projected)
    };
    // The convolutions are f32 modules on BF16 inputs: they compute in f32 and return the
    // input's type (`modeling_inkling2.py` 290-291, 339-340).
    let held = |mut rows: Vec<Vec<f32>>| {
        for row in &mut rows {
            stated::hold(config, row);
        }
        rows
    };
    let vector = |name: &str, len: usize| {
        let values = linalg::decode_by_name(source, &format!("{prefix}.{name}"), limit)?;
        if values.len() == len {
            Ok(values)
        } else {
            Err(shape(
                &what,
                format!("{name} holds {} values, not {len}", values.len()),
            ))
        }
    };
    let queries = project(names.q, query_width, dim, q_in)?;
    let raw_keys = split_rows(&project(names.k, kv_width, dim, k_in)?, kv_width);
    let raw_values = split_rows(&project(names.v, kv_width, dim, v_in)?, kv_width);
    let rel = project(names.rel, heads * d_rel, dim, q_in)?;
    let gates = project(names.gate, query_width, dim, q_in)?;
    let sinks = project(names.sink, heads, dim, q_in)?;

    // The key and value convolutions read the projected rows after the history; a full layer's
    // taps are each row's own, projected from its key or value input.
    let (keys, values) = if windowed {
        let k_taps = vector(names.conv[0], kv_width * kernel)?;
        let v_taps = vector(names.conv[1], kv_width * kernel)?;
        (
            held(sparkflash_weights::short_conv::static_conv(
                &raw_keys,
                &state.key_history,
                &k_taps,
                kv_width,
                kernel,
            )),
            held(sparkflash_weights::short_conv::static_conv(
                &raw_values,
                &state.value_history,
                &v_taps,
                kv_width,
                kernel,
            )),
        )
    } else {
        let mut convolved = Vec::with_capacity(2);
        for (side, (rows_of, (history, input))) in [
            (&raw_keys, (&state.key_history, k_in)),
            (&raw_values, (&state.value_history, v_in)),
        ]
        .into_iter()
        .enumerate()
        {
            let table = vector(names.conv_taps[side], kernel * kv_width)?;
            let taps = split_rows(
                &project(names.conv_proj[side], kv_heads * kernel, dim, input)?,
                kv_heads * kernel,
            );
            convolved.push(held(sparkflash_weights::short_conv::dynamic_conv(
                rows_of, history, &table, &taps, kv_width, kernel, head_dim,
            )));
        }
        let values = convolved.pop().unwrap_or_default();
        let keys = convolved.pop().unwrap_or_default();
        (keys, values)
    };
    // The histories hold the convolutions' inputs, the projected rows.
    carry(&mut state.key_history, &raw_keys, kernel - 1);
    carry(&mut state.value_history, &raw_values, kernel - 1);

    let q_gain = vector(names.q_clip, query_width)?;
    let rel_gain = vector(names.rel_clip, heads * d_rel)?;
    let rel_extent = if windowed {
        geometry.window
    } else {
        geometry.rel_extent
    };
    let rel_bank = vector(names.rel_bank, d_rel * geometry.rel_extent)?;
    if rel_extent > geometry.rel_extent {
        return Err(shape(
            &what,
            format!(
                "the window of {rel_extent} reads further back than the bank's {} distances",
                geometry.rel_extent
            ),
        ));
    }
    let mut attended = vec![0.0f32; rows * query_width];
    for (row, (key, value)) in keys.into_iter().zip(values).enumerate() {
        let position = start_pos + row;
        state.keys.push(key);
        state.values.push(value);
        state.positions += 1;
        if windowed {
            let excess = state.keys.len().saturating_sub(geometry.window);
            state.keys.drain(..excess);
            state.values.drain(..excess);
        }
        let tau = match (windowed, geometry.log_scaling) {
            (false, Some((floor, alpha))) => {
                let ratio = ((position + 1) as f32 / floor as f32).max(1.0);
                1.0 + alpha as f32 * ratio.ln()
            }
            _ => 1.0,
        };
        let at = row * query_width;
        let heads_out = sparkflash_weights::relative_attention::attention_typed(
            &queries[at..at + query_width],
            &gates[at..at + query_width],
            &state.keys,
            &state.values,
            &rel[row * heads * d_rel..(row + 1) * heads * d_rel],
            &rel_bank,
            &sinks[row * heads..(row + 1) * heads],
            &q_gain,
            None,
            &rel_gain,
            &sparkflash_weights::relative_attention::AttentionParams {
                heads,
                kv_heads,
                head_dim,
                d_rel,
                rel_extent,
                qk_clip: geometry.qk_clip as f32,
                rel_clip: geometry.rel_clip as f32,
                tau,
                value_norm: geometry.value_norm,
                eps: config.norm_eps,
            },
            // The weights crate rounds with its own bf16_round, so the wide parity mode is passed.
            config.stated().bf16_stream && !crate::quant::wide_types(),
        )
        .map_err(|detail| shape(&what, detail))?;
        attended[at..at + query_width].copy_from_slice(&heads_out);
    }
    *out = project(names.o, dim, query_width, &attended)?;
    Ok(())
}

/// The static convolution on sublayer `branch`'s output (0 attention, 1 FFN): the first
/// `rows * dim` values of `output`, in place, with the layer's history.
///
/// # Errors
///
/// [EngineError::Shape] when the stack states no short convolutions or the taps are not the
/// stream's; a read error from `source`.
pub(crate) fn branch_conv(
    config: &ModelConfig,
    prefix: &str,
    branch: usize,
    output: &mut [f32],
    state: &mut RelativeState,
    source: &dyn WeightSource,
    limit: usize,
) -> Result<(), EngineError> {
    let name = RELATIVE_TENSORS.out_conv[branch];
    let what = format!("{prefix}.{name}");
    let kernel = kernel(config, &what)?;
    let dim = config.dim;
    let taps = linalg::decode_by_name(source, &what, limit)?;
    if taps.len() != dim * kernel || !output.len().is_multiple_of(dim) {
        return Err(shape(
            &what,
            format!(
                "{} taps for a {dim}-wide stream of {kernel} taps, over {} output values",
                taps.len(),
                output.len()
            ),
        ));
    }
    let rows = split_rows(output, dim);
    let history = &mut state.branch_history[branch];
    let convolved = sparkflash_weights::short_conv::static_conv(&rows, history, &taps, dim, kernel);
    carry(history, &rows, kernel - 1);
    for (slot, row) in output.chunks_exact_mut(dim).zip(convolved) {
        slot.copy_from_slice(&row);
    }
    // An f32 module returning its BF16 input's type (`modeling_inkling2.py` 290-291).
    stated::hold(config, output);
    Ok(())
}
