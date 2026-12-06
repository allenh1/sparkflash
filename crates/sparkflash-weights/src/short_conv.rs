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

//! Inkling's short convolutions on the host: depthwise and causal over a row history, each a
//! residual convolution scaled back by the tap count.
//!
//! The static form is `(conv(x) + x) / sqrt(taps + 1)` with `taps` in conv1d order (index 0 the
//! oldest), the shared [crate::linear_attention::causal_conv_with] body with a residual epilogue.
//! The dynamic form adds a per-row, per-head tap row to a static table, both in backward-distance
//! order (index 0 weights the current row), and is `(conv(x) + x) / sqrt(2 * taps + 1)`; its sum
//! runs from one row back to the oldest, then the current row, which is the order the Inkling
//! crate's decode oracle summed in. Rows before the history read zeros. The Inkling crate's
//! `reference::short_conv_decode` and `short_conv_dynamic_decode` were the bit-equal twins of
//! these until the crate was deleted on 2026-11-30; the base's host walk runs them now.

use crate::linear_attention::causal_conv_with;

/// The static short convolution over `rows` after `history` (oldest first), `taps` of
/// `[width][kernel]` in conv1d order.
#[must_use]
pub fn static_conv(
    rows: &[Vec<f32>],
    history: &[Vec<f32>],
    taps: &[f32],
    width: usize,
    kernel: usize,
) -> Vec<Vec<f32>> {
    let scale = 1.0 / ((kernel + 1) as f32).sqrt();
    causal_conv_with(rows, history, taps, width, kernel, |sum, input| {
        (sum + input) * scale
    })
}

/// The dynamic short convolution over `rows` after `history` (oldest first): `static_taps` is
/// `[kernel][width]` and each row's `dynamic_taps` entry `[width / head_dim][kernel]`, both in
/// backward-distance order.
///
/// # Panics
/// When a row's dynamic taps are not one row of `kernel` a head.
#[must_use]
pub fn dynamic_conv(
    rows: &[Vec<f32>],
    history: &[Vec<f32>],
    static_taps: &[f32],
    dynamic_taps: &[Vec<f32>],
    width: usize,
    kernel: usize,
    head_dim: usize,
) -> Vec<Vec<f32>> {
    let scale = 1.0 / ((2 * kernel + 1) as f32).sqrt();
    let heads = width / head_dim.max(1);
    assert_eq!(dynamic_taps.len(), rows.len(), "one dynamic tap row a row");
    let source = |index: usize, back: usize, channel: usize| -> f32 {
        if index >= back {
            rows[index - back][channel]
        } else {
            let hist_back = back - index;
            if hist_back <= history.len() {
                history[history.len() - hist_back][channel]
            } else {
                0.0
            }
        }
    };
    let mut out = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let dynamic = &dynamic_taps[index];
        assert_eq!(
            dynamic.len(),
            heads * kernel,
            "the dynamic taps of row {index}"
        );
        let mut convolved = vec![0.0f32; width];
        for (channel, slot) in convolved.iter_mut().enumerate() {
            let head = channel / head_dim;
            let current = row[channel];
            let mut sum = 0.0f32;
            for lag in 1..kernel {
                let weight = static_taps[lag * width + channel] + dynamic[head * kernel + lag];
                sum += weight * source(index, lag, channel);
            }
            sum += (static_taps[channel] + dynamic[head * kernel]) * current;
            *slot = (sum + current) * scale;
        }
        out.push(convolved);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{dynamic_conv, static_conv};

    fn values(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|index| ((index * 31 + seed * 89) % 173) as f32 / 57.0 - 1.5)
            .collect()
    }

    /// Zero taps leave the residual alone: the output is the input over the scale's root.
    #[test]
    fn zero_taps_are_the_scaled_input() {
        let rows: Vec<Vec<f32>> = (0..3).map(|row| values(4, row)).collect();
        let out = static_conv(&rows, &[], &[0.0; 16], 4, 4);
        for (row, conv) in rows.iter().zip(&out) {
            for (x, y) in row.iter().zip(conv) {
                assert_eq!(*y, x * (1.0 / 5.0f32.sqrt()));
            }
        }
        let dynamic = vec![vec![0.0f32; 4]; 3];
        let out = dynamic_conv(&rows, &[], &[0.0; 16], &dynamic, 4, 4, 4);
        for (row, conv) in rows.iter().zip(&out) {
            for (x, y) in row.iter().zip(conv) {
                assert_eq!(*y, x * (1.0 / 9.0f32.sqrt()));
            }
        }
    }

    /// A chunk split anywhere, with the history carried, has the bits of one pass.
    #[test]
    fn a_split_chunk_is_one_pass() {
        let (width, kernel, head_dim) = (8, 4, 4);
        let rows: Vec<Vec<f32>> = (0..7).map(|row| values(width, row)).collect();
        let taps = values(width * kernel, 50);
        let static_taps = values(kernel * width, 51);
        let dynamic: Vec<Vec<f32>> = (0..7).map(|row| values(2 * kernel, 60 + row)).collect();
        let whole = static_conv(&rows, &[], &taps, width, kernel);
        let whole_dynamic =
            dynamic_conv(&rows, &[], &static_taps, &dynamic, width, kernel, head_dim);
        for split in 1..7 {
            let history: Vec<Vec<f32>> = rows[..split].to_vec();
            let tail = static_conv(&rows[split..], &history, &taps, width, kernel);
            assert_eq!(tail, whole[split..], "static, split {split}");
            let tail = dynamic_conv(
                &rows[split..],
                &history,
                &static_taps,
                &dynamic[split..],
                width,
                kernel,
                head_dim,
            );
            assert_eq!(tail, whole_dynamic[split..], "dynamic, split {split}");
        }
    }
}
