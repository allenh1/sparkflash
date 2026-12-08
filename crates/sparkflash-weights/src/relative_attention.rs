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

//! Relative attention on the host: one query position over a key/value cache, with a learned
//! relative-position bias, a per-head sink logit, L2 clips on the queries, keys and relative
//! state, a log-scaling factor, per-head value RMS norms and a sigmoid output gate.
//!
//! The arithmetic is f32 throughout: each head's scores over the cache in position order (the
//! query-key dot over `sqrt(head_dim)`, plus the relative bias at the key's distance back when it
//! is inside the bank), the softmax with the sink in its denominator, and the value mix in
//! position order. The base's host walk runs it; the Inkling crate's oracle
//! (`reference::attention`) was its bit-equal twin until the crate was deleted on 2026-11-30.

/// Everything one attention call needs beyond its tensors.
#[derive(Debug, Clone, Copy)]
pub struct AttentionParams {
    /// Query heads.
    pub heads: usize,
    /// Key/value heads.
    pub kv_heads: usize,
    /// Width of one head.
    pub head_dim: usize,
    /// Relative dimensions per head.
    pub d_rel: usize,
    /// Distances the learned relative bank covers.
    pub rel_extent: usize,
    /// The L2 clip on queries and keys, or 0 for none.
    pub qk_clip: f32,
    /// The L2 clip on the relative state, or 0 for none.
    pub rel_clip: f32,
    /// The log-scaling factor on full layers, 1 on sliding ones.
    pub tau: f32,
    /// Whether values are RMS-normalised per head before the mix.
    pub value_norm: bool,
    /// The norm epsilon.
    pub eps: f64,
}

/// Relative attention for one query position over a cache already trimmed to the window.
///
/// `keys` and `values` are `[positions, kv_heads * head_dim]` newest last; `q`, `gate` and
/// `q_scale` are `[heads * head_dim]`; `rel` and `rel_scale` are `[heads * d_rel]`; `sink` is
/// `[heads]`; and `rel_bank` is `[d_rel, rel_extent]`. The result is `[heads * head_dim]`,
/// after the sigmoid output gate and before the output projection.
///
/// # Errors
/// A tensor whose length does not match the parameters.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &[f32],
    gate: &[f32],
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    rel: &[f32],
    rel_bank: &[f32],
    sink: &[f32],
    q_scale: &[f32],
    k_scale: Option<&[f32]>,
    rel_scale: &[f32],
    params: &AttentionParams,
) -> Result<Vec<f32>, String> {
    attention_typed(
        q, gate, keys, values, rel, rel_bank, sink, q_scale, k_scale, rel_scale, params, false,
    )
}

/// [attention] in the producer's module types when `bf16` is set (`modeling_inkling2.py`,
/// BF16 where the producer is BF16, D128): the clipped query, key and relative state rounded to BF16 (the clip modules' outputs,
/// 135-136 and 148-151), the full layer's `tau` product rounded again (583, 589); the normed value
/// rounded (456, 586); the attention's output rounded (383), then the gate product
/// `bf16(out * sigmoid(gate))` (484, 615). The attention's interior - the scores, the relative
/// bias, the softmax with the sink and the value mix's weights - stays f32, as the model's fused
/// kernel keeps it (the producer's eager path materialises it only because no other backend
/// takes its score modification, 1150-1156). The inputs are the projections' BF16 values. With
/// `bf16` unset it is [attention]'s f32 arithmetic, bit for bit.
///
/// # Errors
/// As [attention].
#[allow(clippy::too_many_arguments)]
pub fn attention_typed(
    q: &[f32],
    gate: &[f32],
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    rel: &[f32],
    rel_bank: &[f32],
    sink: &[f32],
    q_scale: &[f32],
    k_scale: Option<&[f32]>,
    rel_scale: &[f32],
    params: &AttentionParams,
    bf16: bool,
) -> Result<Vec<f32>, String> {
    let held = |value: f32| {
        if bf16 {
            crate::quant::bf16_round(value)
        } else {
            value
        }
    };
    let AttentionParams {
        heads,
        kv_heads,
        head_dim,
        d_rel,
        rel_extent,
        qk_clip,
        rel_clip,
        tau,
        value_norm,
        eps,
    } = *params;
    let q_width = heads * head_dim;
    if q.len() != q_width || gate.len() != q_width || q_scale.len() != q_width {
        return Err("the query, gate and q scale must be heads * head_dim wide".to_owned());
    }
    if rel.len() != heads * d_rel || rel_scale.len() != heads * d_rel {
        return Err("the relative state and its scale must be heads * d_rel wide".to_owned());
    }
    if sink.len() != heads {
        return Err("the sink must hold one logit a head".to_owned());
    }
    if rel_bank.len() < d_rel * rel_extent {
        return Err("the relative bank is narrower than d_rel * rel_extent".to_owned());
    }
    if keys.len() != values.len() {
        return Err("the key and value caches disagree".to_owned());
    }

    let mut q = q.to_vec();
    let mut rel = rel.to_vec();
    for head in 0..heads {
        let row = &mut q[head * head_dim..(head + 1) * head_dim];
        for (value, scale) in row
            .iter_mut()
            .zip(&q_scale[head * head_dim..(head + 1) * head_dim])
        {
            *value *= *scale;
        }
        clip_l2(row, qk_clip);
        for value in row.iter_mut() {
            *value = held(held(*value) * tau);
        }
        let row = &mut rel[head * d_rel..(head + 1) * d_rel];
        for (value, scale) in row
            .iter_mut()
            .zip(&rel_scale[head * d_rel..(head + 1) * d_rel])
        {
            *value *= *scale;
        }
        clip_l2(row, rel_clip);
        for value in row.iter_mut() {
            *value = held(held(*value) * tau);
        }
    }

    let groups = heads / kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let positions = keys.len();
    // Keys carry the same L2 clip as queries, at their own per-head gain; the released
    // checkpoint has no learned key scale, so `k_scale` is optional.
    let mut clipped_keys = Vec::with_capacity(positions);
    for key in keys {
        let mut row = key.clone();
        for kv_head in 0..kv_heads {
            let run = &mut row[kv_head * head_dim..(kv_head + 1) * head_dim];
            if let Some(scale) = k_scale {
                for (value, gain) in run
                    .iter_mut()
                    .zip(&scale[kv_head * head_dim..(kv_head + 1) * head_dim])
                {
                    *value *= *gain;
                }
            }
            clip_l2(run, qk_clip);
        }
        for value in &mut row {
            *value = held(*value);
        }
        clipped_keys.push(row);
    }
    let keys = &clipped_keys;
    let mut output = vec![0f32; q_width];
    for head in 0..heads {
        let kv_head = head / groups;
        let mut scores = Vec::with_capacity(positions);
        for (slot, key) in keys.iter().enumerate() {
            let mut dot = 0.0f32;
            for dim in 0..head_dim {
                dot += q[head * head_dim + dim] * key[kv_head * head_dim + dim];
            }
            let distance = positions - 1 - slot;
            let bias = if distance < rel_extent {
                // rel_bank is [d_rel, rel_extent]: one row per relative dimension.
                let mut value = 0.0f32;
                for dim in 0..d_rel {
                    value += rel[head * d_rel + dim] * rel_bank[dim * rel_extent + distance];
                }
                value
            } else {
                0.0
            };
            scores.push(dot * scale + bias);
        }
        let maximum = scores
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
            .max(sink[head]);
        let mut denominator = (sink[head] - maximum).exp();
        for score in &mut scores {
            *score = (*score - maximum).exp();
            denominator += *score;
        }
        for (slot, score) in scores.iter().enumerate() {
            let weight = *score / denominator;
            let mut normalised = Vec::new();
            let value = if value_norm {
                normalised
                    .extend_from_slice(&values[slot][kv_head * head_dim..(kv_head + 1) * head_dim]);
                rms_norm_in_place(&mut normalised, eps);
                for value in &mut normalised {
                    *value = held(*value);
                }
                &normalised
            } else {
                &values[slot][kv_head * head_dim..(kv_head + 1) * head_dim]
            };
            for dim in 0..head_dim {
                output[head * head_dim + dim] += weight * value[dim];
            }
        }
    }
    for (value, gate) in output.iter_mut().zip(gate) {
        *value = held(held(*value) * (1.0 / (1.0 + (-gate).exp())));
    }
    Ok(output)
}

fn clip_l2(input: &mut [f32], threshold: f32) {
    if threshold <= 0.0 {
        return;
    }
    let norm = input.iter().map(|value| value * value).sum::<f32>().sqrt();
    let scale = (threshold / (norm + 1e-6)).min(1.0);
    for value in input {
        *value *= scale;
    }
}

fn rms_norm_in_place(input: &mut [f32], epsilon: f64) {
    let mean = input.iter().map(|value| value * value).sum::<f32>() / input.len() as f32;
    let scale = 1.0 / (mean + epsilon as f32).sqrt();
    for value in input {
        *value *= scale;
    }
}

#[cfg(test)]
mod tests {
    use super::{AttentionParams, attention};

    fn values(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|index| ((index * 29 + seed * 113) % 197) as f32 / 61.0 - 1.5)
            .collect()
    }

    fn params(positions: usize) -> AttentionParams {
        AttentionParams {
            heads: 4,
            kv_heads: 2,
            head_dim: 8,
            d_rel: 4,
            rel_extent: positions.max(1),
            qk_clip: 2.0,
            rel_clip: 1.5,
            tau: 1.25,
            value_norm: true,
            eps: 1e-6,
        }
    }

    /// With one cached position and a sink far below it, every head reads its group's normed
    /// value, gated.
    #[test]
    fn a_lone_key_under_a_low_sink_is_its_value() {
        let p = params(1);
        let q = values(32, 1);
        let gate = values(32, 2);
        let keys = vec![values(16, 3)];
        let value = values(16, 4);
        let out = attention(
            &q,
            &gate,
            &keys,
            std::slice::from_ref(&value),
            &values(16, 5),
            &values(4, 6),
            &[-1e4; 4],
            &[1.0; 32],
            None,
            &[1.0; 16],
            &p,
        )
        .unwrap();
        for head in 0..4 {
            let run = &value[(head / 2) * 8..][..8];
            let mean = run.iter().map(|v| v * v).sum::<f32>() / 8.0;
            let scale = 1.0 / (mean + 1e-6f32).sqrt();
            for dim in 0..8 {
                let expected = run[dim] * scale / (1.0 + (-gate[head * 8 + dim]).exp());
                assert!(
                    (out[head * 8 + dim] - expected).abs() < 1e-5,
                    "{head} {dim}"
                );
            }
        }
    }

    /// The sink only takes weight away: a sink at minus infinity and one far below every score
    /// give the same output, and a high sink drives the output towards zero.
    #[test]
    fn the_sink_takes_weight_away() {
        let p = params(5);
        let keys: Vec<Vec<f32>> = (0..5).map(|row| values(16, 10 + row)).collect();
        let vals: Vec<Vec<f32>> = (0..5).map(|row| values(16, 20 + row)).collect();
        let run = |sink: f32| {
            attention(
                &values(32, 1),
                &values(32, 2),
                &keys,
                &vals,
                &values(16, 3),
                &values(20, 4),
                &[sink; 4],
                &[1.0; 32],
                None,
                &[1.0; 16],
                &p,
            )
            .unwrap()
        };
        let free = run(f32::NEG_INFINITY);
        let low = run(-1e4);
        assert_eq!(free, low);
        let high = run(1e4);
        assert!(high.iter().all(|value| value.abs() < 1e-6));
    }

    #[test]
    fn mismatched_widths_are_refused() {
        let p = params(1);
        let refused = attention(
            &[0.0; 31],
            &[0.0; 32],
            &[vec![0.0; 16]],
            &[vec![0.0; 16]],
            &[0.0; 16],
            &[0.0; 4],
            &[0.0; 4],
            &[1.0; 32],
            None,
            &[1.0; 16],
            &p,
        );
        assert!(refused.is_err());
    }
}
