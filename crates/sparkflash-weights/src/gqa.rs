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

//! Grouped-query attention on the host: Hugging Face's `rotate_half` RoPE and causal softmax
//! attention of one row's query heads over a key/value cache.
//!
//! The host paths that run a grouped-query block (the dynamic host serve path and the DeepSeek
//! reference's grouped-query layers) share this arithmetic; each keeps its own projections, norms
//! and output gate.

use crate::linalg::softmax;

/// Hugging Face's `rotate_half` RoPE over `heads` heads of `head_dim` floats at `position`:
/// dimension `i` pairs with `i + rotated / 2` inside each head, and exactly the first `rotated`
/// dimensions turn. Pair `i` turns at `1 / theta^(2i / rotated) / scaling` a position.
///
/// `rotated` below 2 rotates nothing; the caller refuses an odd `rotated` or one wider than a
/// head before it gets here.
pub fn rotate_half(
    values: &mut [f32],
    (heads, head_dim): (usize, usize),
    rotated: usize,
    (theta, scaling): (f32, f32),
    position: usize,
) {
    rotate_half_rounded(
        values,
        (heads, head_dim),
        rotated,
        (theta, scaling),
        position,
        |value| value,
    );
}

/// [rotate_half] with every value the producer's typed expression returns passed through
/// `round`: the cosine and sine as the rotary embedding casts them, each product
/// (`q * cos`, `rotate_half(q) * sin`) and their sum (`modeling_qwen4_exp.py` 146 and 669-685).
/// The identity is [rotate_half]'s arithmetic, bit for bit.
pub fn rotate_half_rounded(
    values: &mut [f32],
    (heads, head_dim): (usize, usize),
    rotated: usize,
    (theta, scaling): (f32, f32),
    position: usize,
    round: impl Fn(f32) -> f32,
) {
    if rotated < 2 {
        return;
    }
    rotate_half_at(
        values,
        (heads, head_dim),
        &rotary_frequencies(theta, rotated, scaling),
        1.0,
        position,
        round,
    );
}

/// The plain rotary's frequency of each of a head's `rotated / 2` pairs:
/// `1 / theta^(2i / rotated) / scaling`, in f32 (Hugging Face's default `inv_freq`).
#[must_use]
pub fn rotary_frequencies(theta: f32, rotated: usize, scaling: f32) -> Vec<f32> {
    (0..rotated / 2)
        .map(|pair| 1.0 / theta.powf((2 * pair) as f32 / rotated as f32) / scaling)
        .collect()
}

/// A YaRN-scaled rotary as Hugging Face states it (`rope_type = "yarn"`): the interpolation
/// factor over the original context, the two rotation counts that bound the blended band, and
/// the attention factor that multiplies the cosine and sine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Yarn {
    /// `factor`: how far the context is stretched.
    pub factor: f64,
    /// `original_max_position_embeddings`.
    pub original: usize,
    /// `beta_fast`: pairs turning at least this often inside the original context keep their
    /// frequency.
    pub beta_fast: f64,
    /// `beta_slow`: pairs turning at most this often are divided by the factor.
    pub beta_slow: f64,
    /// `attention_factor`: the cosine and sine are multiplied by it.
    pub attention_factor: f64,
}

/// YaRN's frequency of each of a head's `rotated / 2` pairs, as transformers'
/// `_compute_yarn_parameters` computes them with its default `truncate`: the plain frequencies
/// (extrapolation) and those divided by the factor (interpolation), blended over the pairs between
/// the floored `beta_fast` and ceiled `beta_slow` correction dimensions by a clamped linear ramp.
/// The band edges are Python floats there (f64 here); every tensor step is f32.
#[must_use]
pub fn yarn_frequencies(theta: f64, rotated: usize, yarn: &Yarn) -> Vec<f32> {
    let pairs = rotated / 2;
    let dim = rotated as f64;
    let corrected = |rotations: f64| {
        dim * (yarn.original as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln()
            / (2.0 * theta.ln())
    };
    let low = corrected(yarn.beta_fast).floor().max(0.0);
    let mut high = corrected(yarn.beta_slow).ceil().min(dim - 1.0);
    if low == high {
        high += 0.001;
    }
    let (low, span) = (low as f32, (high - low) as f32);
    let factor = yarn.factor as f32;
    (0..pairs)
        .map(|pair| {
            let position = (theta as f32).powf((2 * pair) as f32 / rotated as f32);
            let extrapolation = 1.0 / position;
            let interpolation = 1.0 / (factor * position);
            let ramp = ((pair as f32 - low) / span).clamp(0.0, 1.0);
            let keep = 1.0 - ramp;
            interpolation * (1.0 - keep) + extrapolation * keep
        })
        .collect()
}

/// Hugging Face's `rotate_half` over `heads` heads of `head_dim` floats at `position`, at the
/// given frequency of each pair (`frequencies.len()` pairs, so the first `2 * len` dimensions of
/// a head turn): dimension `i` pairs with `i + len` inside the turned span. The cosine and sine
/// are multiplied by `attention_factor` (YaRN's, 1 otherwise) before `round` casts them, as the
/// rotary embedding returns them; each product and their sum pass through `round` too.
pub fn rotate_half_at(
    values: &mut [f32],
    (heads, head_dim): (usize, usize),
    frequencies: &[f32],
    attention_factor: f32,
    position: usize,
    round: impl Fn(f32) -> f32,
) {
    let half = frequencies.len();
    for (pair, frequency) in frequencies.iter().enumerate() {
        let angle = position as f32 * frequency;
        let (sin, cos) = angle.sin_cos();
        let (sin, cos) = (round(sin * attention_factor), round(cos * attention_factor));
        for head in 0..heads {
            let base = head * head_dim;
            let left = values[base + pair];
            let right = values[base + pair + half];
            values[base + pair] = round(round(left * cos) + round(-(right * sin)));
            values[base + pair + half] = round(round(right * cos) + round(left * sin));
        }
    }
}

/// One row's attention: each of `heads` query heads reads its group's key/value head over every
/// cached position (`keys`/`values` are `[positions][kv_heads * head_dim]`), softmax at
/// `1 / sqrt(head_dim)`. Returns the attended heads, `[heads * head_dim]`, ungated.
#[must_use]
pub fn attend(
    queries: &[f32],
    (keys, values): (&[f32], &[f32]),
    (heads, kv_heads, head_dim): (usize, usize, usize),
) -> Vec<f32> {
    let positions = keys.len().checked_div(kv_heads * head_dim).unwrap_or(0);
    attend_positions(
        queries,
        (keys, values),
        (heads, kv_heads, head_dim),
        0..positions,
        |value| value,
    )
}

/// [attend] over the cached positions in `selected` alone, in its order (a sparse indexer's
/// pick); the arithmetic is [attend]'s.
///
/// # Panics
///
/// When a selected position is past the cache.
#[must_use]
pub fn attend_selected(
    queries: &[f32],
    (keys, values): (&[f32], &[f32]),
    (heads, kv_heads, head_dim): (usize, usize, usize),
    selected: &[usize],
) -> Vec<f32> {
    attend_positions(
        queries,
        (keys, values),
        (heads, kv_heads, head_dim),
        selected.iter().copied(),
        |value| value,
    )
}

/// [attend] (over `selected` alone when given) with the producer's typed values passed through
/// `round`: the f32 softmax's probabilities cast to the query's type and the attended heads as
/// the probability-value product returns them (`modeling_qwen4_exp.py` 823-825); the scores
/// stay f32. The identity is [attend]'s arithmetic, bit for bit.
#[must_use]
pub fn attend_rounded(
    queries: &[f32],
    (keys, values): (&[f32], &[f32]),
    (heads, kv_heads, head_dim): (usize, usize, usize),
    selected: Option<&[usize]>,
    round: impl Fn(f32) -> f32 + Copy,
) -> Vec<f32> {
    match selected {
        Some(selected) => attend_positions(
            queries,
            (keys, values),
            (heads, kv_heads, head_dim),
            selected.iter().copied(),
            round,
        ),
        None => {
            let positions = keys.len().checked_div(kv_heads * head_dim).unwrap_or(0);
            attend_positions(
                queries,
                (keys, values),
                (heads, kv_heads, head_dim),
                0..positions,
                round,
            )
        }
    }
}

fn attend_positions(
    queries: &[f32],
    (keys, values): (&[f32], &[f32]),
    (heads, kv_heads, head_dim): (usize, usize, usize),
    positions: impl Iterator<Item = usize> + Clone,
    round: impl Fn(f32) -> f32 + Copy,
) -> Vec<f32> {
    let kv_width = kv_heads * head_dim;
    let groups = heads / kv_heads.max(1);
    let scale = (head_dim as f32).sqrt().recip();
    let mut out = vec![0.0f32; heads * head_dim];
    for head in 0..heads {
        let kv_head = head / groups;
        let query = &queries[head * head_dim..(head + 1) * head_dim];
        let mut scores = Vec::new();
        for position in positions.clone() {
            let key = &keys[position * kv_width + kv_head * head_dim
                ..position * kv_width + (kv_head + 1) * head_dim];
            scores.push(
                query
                    .iter()
                    .zip(key)
                    .map(|(query, key)| query * key)
                    .sum::<f32>()
                    * scale,
            );
        }
        softmax(&mut scores);
        let target = &mut out[head * head_dim..(head + 1) * head_dim];
        for (position, probability) in positions.clone().zip(&scores) {
            let probability = round(*probability);
            let value = &values[position * kv_width + kv_head * head_dim
                ..position * kv_width + (kv_head + 1) * head_dim];
            for (slot, value) in target.iter_mut().zip(value) {
                *slot += probability * value;
            }
        }
        for slot in target.iter_mut() {
            *slot = round(*slot);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_zero_turns_nothing_and_one_cached_row_is_its_value() {
        let mut row = vec![1.0, 2.0, 3.0, 4.0];
        rotate_half(&mut row, (1, 4), 4, (10_000.0, 1.0), 0);
        assert_eq!(row, vec![1.0, 2.0, 3.0, 4.0]);
        // Two query heads share one key/value head: one cached row attends to itself whole.
        let out = attend(
            &[1.0, 0.0, 0.0, 1.0],
            (&[0.5, 0.5], &[3.0, -2.0]),
            (2, 1, 2),
        );
        assert_eq!(out, vec![3.0, -2.0, 3.0, -2.0]);
    }

    #[test]
    fn a_turn_keeps_each_pair_length() {
        let mut row = vec![3.0, 0.0, 4.0, 1.0];
        rotate_half(&mut row, (1, 4), 4, (10_000.0, 1.0), 7);
        let first = (row[0] * row[0] + row[2] * row[2]).sqrt();
        let second = (row[1] * row[1] + row[3] * row[3]).sqrt();
        assert!((first - 5.0).abs() < 1e-5 && (second - 1.0).abs() < 1e-5);
    }

    #[test]
    fn yarn_keeps_the_fast_pairs_and_divides_the_slow_ones() {
        // Laguna's full layers: theta 500,000 over the first 64 dimensions, a factor of 128 over
        // 8,192 positions, beta 32 and 1. The first pairs keep the plain frequency, the last are
        // divided by the factor, and the band between blends them.
        let yarn = Yarn {
            factor: 128.0,
            original: 8192,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: 1.0,
        };
        let plain = rotary_frequencies(500_000.0, 64, 1.0);
        let scaled = yarn_frequencies(500_000.0, 64, &yarn);
        assert_eq!(scaled.len(), 32);
        assert_eq!(scaled[0], plain[0]);
        assert_eq!(scaled[31], 1.0 / (128.0 * 500_000f32.powf(62.0 / 64.0)));
        assert!(scaled[15] < plain[15] && scaled[15] > plain[15] / 128.0);
    }

    #[test]
    fn the_attention_factor_scales_a_turned_pair() {
        let mut plain = vec![3.0, 0.0, 4.0, 1.0];
        let mut scaled = plain.clone();
        let frequencies = rotary_frequencies(10_000.0, 4, 1.0);
        rotate_half_at(&mut plain, (1, 4), &frequencies, 1.0, 7, |value| value);
        rotate_half_at(&mut scaled, (1, 4), &frequencies, 2.0, 7, |value| value);
        for (plain, scaled) in plain.iter().zip(&scaled) {
            assert!((2.0 * plain - scaled).abs() < 1e-5);
        }
    }
}
