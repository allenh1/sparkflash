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

//! The low-rank hyper-connection on the host: a widened residual of `streams` rows of `hidden`
//! floats, read before each branch through a bottleneck mix and written back after it through a
//! per-stream injection.
//!
//! Before a branch the streams are normed group by group (one group a stream, zero-centred
//! gains), and the branch's input is the mean over streams of
//! `sigmoid(up(silu(down(normed) / streams))) * normed`. The branch's output goes back into each
//! stream scaled by `2 * sigmoid(inject(normed) / streams)`. The head's fold is the same mix with
//! no injection. One stream is the plain residual: the branch reads the stream's pre-norm and its
//! output is added back with weight one.
//!
//! The arithmetic is f32 throughout, each dot product summed in column order from zero. The
//! hyper arm's host forward runs it, and the device's `sparkflash_ops::roles::LowRankMixer` is
//! held to it.

/// One low-rank hyper-connection's weights, f32 row-major.
#[derive(Debug, Clone, Copy)]
pub struct LowRankWeights<'a> {
    /// The per-stream norm gains, `[streams * hidden]`, zero-centred (the gain is `1 + w`).
    pub norm: &'a [f32],
    /// The bottleneck: `down` `[lowrank, streams * hidden]` and `up` `[streams * hidden,
    /// lowrank]`; `None` on a plain residual.
    pub mix: Option<(&'a [f32], &'a [f32])>,
    /// The per-stream injection rows, `[streams, streams * hidden]`; `None` on the head's fold
    /// and on a plain residual (whose injection is one).
    pub inject: Option<&'a [f32]>,
}

/// The zero-centred grouped RMSNorm: each `group`-wide block of `input` scaled by the inverse
/// root of its mean square plus `eps`, then by `1 + weight`.
///
/// # Panics
/// When `weight` is not as wide as `input`, or `group` does not divide it.
#[must_use]
pub fn grouped_norm(input: &[f32], weight: &[f32], group: usize, eps: f32) -> Vec<f32> {
    grouped_norm_rounded(input, weight, group, eps, |value| value)
}

/// [grouped_norm] with each normed value passed through `round`: the producer's RMSNorm, whose
/// f32 product with the widened `1 + weight` is cast back once (`modeling_qwen4_exp.py`
/// 175-180). The identity is [grouped_norm]'s arithmetic, bit for bit.
///
/// # Panics
/// As [grouped_norm].
#[must_use]
pub fn grouped_norm_rounded(
    input: &[f32],
    weight: &[f32],
    group: usize,
    eps: f32,
    round: impl Fn(f32) -> f32,
) -> Vec<f32> {
    assert_eq!(input.len(), weight.len(), "norm width");
    assert!(group > 0 && input.len().is_multiple_of(group));
    let mut out = vec![0.0; input.len()];
    for start in (0..input.len()).step_by(group) {
        let block = &input[start..start + group];
        let mean_square: f32 = block.iter().map(|value| value * value).sum::<f32>() / group as f32;
        let scale = 1.0 / (mean_square + eps).sqrt();
        for offset in 0..group {
            out[start + offset] = round(block[offset] * scale * (1.0 + weight[start + offset]));
        }
    }
    out
}

/// `matrix [rows, input.len()] x input`, each row summed in column order from zero.
#[must_use]
pub fn matvec(matrix: &[f32], input: &[f32]) -> Vec<f32> {
    let columns = input.len();
    assert!(
        columns > 0 && matrix.len().is_multiple_of(columns),
        "matvec shape"
    );
    matrix
        .chunks_exact(columns)
        .map(|row| {
            let mut accumulator = 0.0f32;
            for (value, activation) in row.iter().zip(input) {
                accumulator += value * activation;
            }
            accumulator
        })
        .collect()
}

/// `1 / (1 + exp(-x))`, the spelling the device kernels mirror.
#[must_use]
pub fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// `x / (1 + exp(-x))`, the spelling the device kernels mirror.
#[must_use]
pub fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// Before a branch (or at the head): one row's `streams` `[streams * hidden]` normed and mixed
/// into the branch's input `[hidden]`, with the row's injection weights `[streams]` when
/// `inject` (one on a plain residual, empty otherwise).
///
/// # Panics
/// When an injecting mix has no injection rows, or a shape disagrees.
#[must_use]
pub fn mix(
    weights: &LowRankWeights<'_>,
    streams: &[f32],
    (count, hidden): (usize, usize),
    eps: f32,
    inject: bool,
) -> (Vec<f32>, Vec<f32>) {
    mix_rounded(weights, streams, (count, hidden), eps, inject, |value| {
        value
    })
}

/// [mix] with every value the producer's gated residual returns passed through `round`
/// (`modeling_qwen4_exp.py` 1017-1048, each module output in the stream's type): the normed
/// streams, the bottleneck's projection, its scale and SiLU, the up projection and its sigmoid,
/// each gated stream, the mean over the streams (accumulated in f32, cast once), and the
/// injection's projection, scale, sigmoid and doubling. The identity is [mix]'s arithmetic, bit
/// for bit.
///
/// # Panics
/// As [mix].
#[must_use]
pub fn mix_rounded(
    weights: &LowRankWeights<'_>,
    streams: &[f32],
    (count, hidden): (usize, usize),
    eps: f32,
    inject: bool,
    round: impl Fn(f32) -> f32 + Copy,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(streams.len(), count * hidden, "hyper row width");
    let normed = grouped_norm_rounded(streams, weights.norm, hidden, eps, round);
    let Some((down, up)) = weights.mix else {
        return (normed, if inject { vec![1.0] } else { Vec::new() });
    };
    let scale = count as f32;
    let low: Vec<f32> = matvec(down, &normed)
        .into_iter()
        .map(|value| round(silu(round(round(value) / scale))))
        .collect();
    let raw = matvec(up, &low);
    let mut mixed = vec![0.0f32; hidden];
    for stream in 0..count {
        for column in 0..hidden {
            mixed[column] += round(
                round(sigmoid(round(raw[stream * hidden + column])))
                    * normed[stream * hidden + column],
            );
        }
    }
    for value in &mut mixed {
        *value = round(*value / scale);
    }
    let injection = if inject {
        let rows = weights
            .inject
            .expect("an injecting hyper-connection has its injection rows");
        matvec(rows, &normed)
            .into_iter()
            .map(|value| round(2.0 * round(sigmoid(round(round(value) / scale)))))
            .collect()
    } else {
        Vec::new()
    };
    (mixed, injection)
}

/// After a branch: the branch's row `[hidden]` added into each of the row's streams, scaled by
/// that stream's injection weight.
#[must_use]
pub fn inject(streams: &[f32], branch: &[f32], injection: &[f32], hidden: usize) -> Vec<f32> {
    inject_rounded(streams, branch, injection, hidden, |value| value)
}

/// [inject] with the producer's typed values passed through `round`: each scaled branch row and
/// each stream's sum (`modeling_qwen4_exp.py` 1314-1315). The identity is [inject]'s arithmetic,
/// bit for bit.
#[must_use]
pub fn inject_rounded(
    streams: &[f32],
    branch: &[f32],
    injection: &[f32],
    hidden: usize,
    round: impl Fn(f32) -> f32,
) -> Vec<f32> {
    let mut out = streams.to_vec();
    for (stream, weight) in injection.iter().enumerate() {
        for column in 0..hidden {
            let at = stream * hidden + column;
            out[at] = round(out[at] + round(branch[column] * weight));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_stream_is_the_plain_residual() {
        let norm = [0.0f32; 4];
        let weights = LowRankWeights {
            norm: &norm,
            mix: None,
            inject: None,
        };
        let row = [1.0f32, -2.0, 3.0, -4.0];
        let (mixed, injection) = mix(&weights, &row, (1, 4), 1e-6, true);
        assert_eq!(mixed, grouped_norm(&row, &norm, 4, 1e-6));
        assert_eq!(injection, [1.0]);
        let back = inject(&row, &[1.0; 4], &injection, 4);
        assert_eq!(back, [2.0, -1.0, 4.0, -3.0]);
    }

    #[test]
    fn the_mix_averages_the_gated_streams() {
        // Zero bottleneck weights: every gate is sigmoid(0) = 1/2, so the mix is half the mean of
        // the normed streams and every injection weight is 2 * sigmoid(0) = 1.
        let (count, hidden, lowrank) = (2, 4, 3);
        let width = count * hidden;
        let norm = vec![0.0f32; width];
        let down = vec![0.0f32; lowrank * width];
        let up = vec![0.0f32; width * lowrank];
        let rows = vec![0.0f32; count * width];
        let weights = LowRankWeights {
            norm: &norm,
            mix: Some((&down, &up)),
            inject: Some(&rows),
        };
        let row: Vec<f32> = (0..width).map(|index| index as f32 - 3.5).collect();
        let normed = grouped_norm(&row, &norm, hidden, 1e-6);
        let (mixed, injection) = mix(&weights, &row, (count, hidden), 1e-6, true);
        for column in 0..hidden {
            let want = (0.5 * normed[column] + 0.5 * normed[hidden + column]) / 2.0;
            assert!((mixed[column] - want).abs() < 1e-6);
        }
        assert_eq!(injection, [1.0, 1.0]);
    }
}
