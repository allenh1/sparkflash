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

//! The block-attention residual on the host: a depth-wise attention over one position's block
//! summaries and its partial stream.
//!
//! A stack of this kind keeps, for each position, the stream as it stood at every block start
//! (the summaries) beside the stream since the last one (the partial). A sublayer reads its
//! input as a softmax mix over `summaries ++ [partial]`: each learned query row scores every
//! entry by its dot product over `sqrt(hidden)`, and the input is the softmax-weighted sum of the
//! entries. With `normalize`, every entry is first scaled by its inverse root mean square (no
//! gain), and the mix is over the normed entries. A query bank of `k * hidden` values gives `k`
//! inputs (a full attention layer reads its query, key and value inputs this way).
//!
//! After the sublayer, its output is added into the partial; at a block start the partial is
//! pushed onto the summaries first and the output becomes the new partial ([leave]).
//!
//! The arithmetic is f32 throughout, each dot product summed in index order from zero and the
//! softmax over the entries in stack order, the summaries' then the partial's. The base's host
//! walk runs it; the Inkling crate's host forward was its bit-equal twin until the crate was
//! deleted on 2026-11-30.

/// The block-attention residual's inputs for one position: `queries.len() / hidden` rows of
/// `hidden`, each a softmax mix over `summaries` and `partial` under one query row.
///
/// # Panics
/// When `partial` is empty, a summary is not as wide as it, or the query bank is not whole
/// rows of that width.
#[must_use]
pub fn mix(
    partial: &[f32],
    summaries: &[&[f32]],
    queries: &[f32],
    normalize: bool,
    eps: f32,
) -> Vec<f32> {
    let hidden = partial.len();
    assert!(hidden > 0, "an empty partial stream");
    assert!(
        summaries.iter().all(|summary| summary.len() == hidden),
        "a summary narrower or wider than the partial"
    );
    assert!(
        !queries.is_empty() && queries.len().is_multiple_of(hidden),
        "the query bank is not whole rows of the stream width"
    );
    let mut stack: Vec<Vec<f32>> = summaries.iter().map(|summary| summary.to_vec()).collect();
    stack.push(partial.to_vec());
    if normalize {
        for entry in &mut stack {
            let mean = entry.iter().map(|value| value * value).sum::<f32>() / hidden as f32;
            let scale = 1.0 / (mean + eps).sqrt();
            for value in entry.iter_mut() {
                *value *= scale;
            }
        }
    }
    let root = (hidden as f32).sqrt();
    let mut out = Vec::with_capacity(queries.len());
    for query in queries.chunks_exact(hidden) {
        let scores: Vec<f32> = stack
            .iter()
            .map(|entry| {
                let mut dot = 0.0f32;
                for (weight, value) in query.iter().zip(entry) {
                    dot += weight * value;
                }
                dot / root
            })
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = scores.iter().map(|score| (score - max).exp()).sum();
        let mut value = vec![0.0f32; hidden];
        for (entry, score) in stack.iter().zip(&scores) {
            let weight = (score - max).exp() / sum;
            for (slot, item) in value.iter_mut().zip(entry) {
                *slot += weight * item;
            }
        }
        out.extend_from_slice(&value);
    }
    out
}

/// A sublayer's leave for one position: at a block start the partial is pushed onto the
/// summaries and the sublayer's `output` becomes the new partial; otherwise `output` is added
/// into the partial.
///
/// # Panics
/// When `output` is not as wide as `partial`.
pub fn leave(
    partial: &mut Vec<f32>,
    summaries: &mut Vec<Vec<f32>>,
    output: &[f32],
    block_start: bool,
) {
    assert_eq!(partial.len(), output.len(), "the sublayer output width");
    if block_start {
        summaries.push(std::mem::replace(partial, output.to_vec()));
    } else {
        for (slot, value) in partial.iter_mut().zip(output) {
            *slot += value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{leave, mix};

    fn values(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|index| ((index * 37 + seed * 101) % 211) as f32 / 53.0 - 2.0)
            .collect()
    }

    /// With no summaries the softmax has one entry, so the input is the (normed) partial.
    #[test]
    fn a_lone_partial_is_its_own_input() {
        let partial = values(8, 1);
        let query = values(8, 2);
        assert_eq!(mix(&partial, &[], &query, false, 1e-6), partial);
        let normed = mix(&partial, &[], &query, true, 1e-6);
        let mean = partial.iter().map(|value| value * value).sum::<f32>() / 8.0;
        let scale = 1.0 / (mean + 1e-6f32).sqrt();
        let expected: Vec<f32> = partial.iter().map(|value| value * scale).collect();
        assert_eq!(normed, expected);
    }

    /// A three-row bank gives three inputs, each the one-row mix under its own query.
    #[test]
    fn a_wide_bank_gives_one_input_a_row() {
        let partial = values(16, 3);
        let first = values(16, 4);
        let second = values(16, 5);
        let summaries = [first.as_slice(), second.as_slice()];
        let bank = values(48, 6);
        let all = mix(&partial, &summaries, &bank, true, 1e-6);
        assert_eq!(all.len(), 48);
        for (row, query) in bank.as_chunks::<16>().0.iter().enumerate() {
            let one = mix(&partial, &summaries, query, true, 1e-6);
            assert_eq!(&all[row * 16..][..16], one.as_slice(), "row {row}");
        }
    }

    /// The weights sum to one, so a stack of equal entries mixes to that entry.
    #[test]
    fn equal_entries_mix_to_themselves() {
        let entry = vec![0.5f32; 4];
        let summaries = [entry.as_slice(), entry.as_slice()];
        let out = mix(&entry, &summaries, &values(4, 7), false, 1e-6);
        for value in out {
            assert!((value - 0.5).abs() < 1e-6, "{value}");
        }
    }

    #[test]
    fn a_block_start_pushes_the_partial_and_restarts_it() {
        let mut partial = vec![1.0f32, 2.0];
        let mut summaries = Vec::new();
        leave(&mut partial, &mut summaries, &[0.5, 0.25], false);
        assert_eq!(partial, [1.5, 2.25]);
        leave(&mut partial, &mut summaries, &[3.0, 4.0], true);
        assert_eq!(summaries, [vec![1.5, 2.25]]);
        assert_eq!(partial, [3.0, 4.0]);
    }
}
