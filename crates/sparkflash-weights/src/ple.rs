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

//! Qwen3.8's per-layer n-gram embedding (PLE) on the host: the bucket layout, the hash
//! multipliers, the rolling hash under its EOS segment rule, and the branch that writes the
//! looked-up embedding into the widened residual.
//!
//! The base's host walk and the Qwen crate's oracle share this arithmetic; each keeps its own
//! weight reading and table paging.
//!
//! * [PleLayout]: each of the `(ngram_size - 1) * heads_per_ngram` heads owns the next prime at
//!   or above `vocab_base`, and its bucket range starts at the running sum of the earlier moduli.
//!   The padded row count is rounded up to the larger of the stated multiple and the shard count,
//!   so every shard holds the same rows.
//! * [layer_multipliers]: one odd multiplier per lookback shift,
//!   `2 * (splitmix64(seed + 10007 * ple_layer + GAMMA * (shift + 1)) % half_bound) + 1`. The
//!   half bound keeps `id * multiplier` inside an i64.
//! * [PleHash::rows]: the lookback window of each position, newest first. A shift is valid only
//!   inside the current EOS-delimited segment, and an invalid shift contributes the EOS id. Each
//!   order XOR-combines its shifts' products and reduces modulo each of its heads' primes.
//! * [ple_branch]: the branch over one row of the widened residual, as listed at that function.
//!
//! # Attribution
//!
//! The arithmetic is the per-layer embedding of the Qwen3.8-Flash-Next release
//! (`Qwen4ExpTextNGramEmbedding` and its PLE block; Alibaba Cloud Qwen Team, Apache-2.0), read for
//! the arithmetic; no source is copied. See the root NOTICE file.

use crate::lowrank_hyper::{grouped_norm_rounded, matvec, sigmoid, silu};
use crate::rng::{SPLITMIX_GAMMA, is_prime, splitmix64};

/// The factor in a PLE layer's multiplier seed: `seed + 10007 * ple_layer`.
pub const MULTIPLIER_SEED_FACTOR: u64 = 10_007;

/// The floor a gate's magnitude takes before its square root.
pub const GATE_FLOOR: f32 = 1e-6;

/// The `count`-th prime strictly after `start`.
///
/// # Panics
/// When `count` is zero.
#[must_use]
pub fn nth_prime_after(start: u64, count: usize) -> u64 {
    assert!(count > 0, "nth_prime_after needs at least one draw");
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// The odd hash multipliers of PLE layer `ple_layer` (its place among the PLE layers), one per
/// lookback shift.
///
/// # Panics
/// When `vocab_size` or `ngram_size` is zero.
#[must_use]
pub fn layer_multipliers(
    vocab_size: usize,
    ngram_size: usize,
    ple_layer: usize,
    seed: u64,
) -> Vec<u64> {
    assert!(vocab_size > 0, "the vocabulary cannot be empty");
    assert!(ngram_size > 0, "ngram_size must be positive");
    let max_long = (1u64 << 63) - 1;
    let half_bound = (max_long / vocab_size as u64 / 2).max(1);
    let base_seed = seed.wrapping_add(MULTIPLIER_SEED_FACTOR * ple_layer as u64);
    (0..ngram_size)
        .map(|shift| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(shift as u64 + 1));
            2 * (splitmix64(value) % half_bound) + 1
        })
        .collect()
}

/// One hashed head's bucket range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramHead {
    /// The bucket modulus: a prime at or above the stated base.
    pub vocab_size: u64,
    /// The row offset of this head's range in the concatenated table.
    pub offset: u64,
}

/// The per-head bucket layout of a PLE table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleLayout {
    /// Heads in the reference's order: every bigram head, then every trigram head.
    pub heads: Vec<NgramHead>,
    /// The sum of every head's modulus, before padding.
    pub rows: u64,
    /// `rows` rounded up so the table divides into its shards and the stated multiple.
    pub padded_rows: u64,
}

impl PleLayout {
    /// The layout of `heads` heads over primes from `vocab_base`, padded to a multiple of the
    /// larger of `multiple` and `shards`.
    #[must_use]
    pub fn new(heads: usize, vocab_base: u64, multiple: u64, shards: usize) -> Self {
        let mut layout = Vec::with_capacity(heads);
        let mut offset = 0u64;
        for head in 0..heads {
            let vocab_size = nth_prime_after(vocab_base.saturating_sub(1), head + 1);
            layout.push(NgramHead { vocab_size, offset });
            offset += vocab_size;
        }
        let divisor = multiple.max(shards as u64).max(1);
        Self {
            heads: layout,
            rows: offset,
            padded_rows: offset.div_ceil(divisor) * divisor,
        }
    }
}

/// One PLE layer's hash: its window depth, the EOS that delimits segments, its multipliers and
/// its layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleHash {
    /// The longest n-gram, which is also the lookback depth.
    pub ngram_size: usize,
    /// The id that ends a segment and stands in for an invalid shift.
    pub eos: u32,
    /// One multiplier per shift ([layer_multipliers]).
    pub multipliers: Vec<u64>,
    /// The table's bucket layout.
    pub layout: PleLayout,
}

impl PleHash {
    /// Each position's global table rows from `start` to the end of `ids`, which holds the whole
    /// sequence so far. Each position has one row per head, so a prefill and its decode steps
    /// hash alike.
    ///
    /// The segment rule reads the last EOS strictly before a position, so an EOS hashes with the
    /// segment it ends.
    ///
    /// # Panics
    /// When the multipliers do not cover the window or the heads do not split evenly over the
    /// orders.
    #[must_use]
    pub fn rows(&self, ids: &[u32], start: usize) -> Vec<Vec<u64>> {
        let depth = self.ngram_size;
        assert!(
            depth >= 2 && self.multipliers.len() >= depth,
            "the hash window"
        );
        let heads = self.layout.heads.len();
        assert!(heads.is_multiple_of(depth - 1), "heads per order");
        let per_order = heads / (depth - 1);
        let mut last_eos = ids[..start.min(ids.len())]
            .iter()
            .rposition(|id| *id == self.eos);
        let mut out = Vec::with_capacity(ids.len().saturating_sub(start));
        let mut window = vec![self.eos; depth];
        for position in start..ids.len() {
            let segment_start = last_eos.map_or(0, |eos| eos + 1);
            for (shift, slot) in window.iter_mut().enumerate() {
                *slot = if position >= segment_start + shift {
                    ids[position - shift]
                } else {
                    self.eos
                };
            }
            let mut columns = vec![0u64; heads];
            for order in 2..=depth {
                let mut mixed = u64::from(window[0]).wrapping_mul(self.multipliers[0]);
                for (shift, id) in window.iter().enumerate().take(order).skip(1) {
                    mixed ^= u64::from(*id).wrapping_mul(self.multipliers[shift]);
                }
                let base = (order - 2) * per_order;
                for (head, slot) in columns.iter_mut().enumerate().skip(base).take(per_order) {
                    let spec = self.layout.heads[head];
                    *slot = spec.offset + mixed % spec.vocab_size;
                }
            }
            out.push(columns);
            if ids[position] == self.eos {
                last_eos = Some(position);
            }
        }
        out
    }
}

/// One PLE branch's weights, widened to f32, and its geometry.
#[derive(Debug, Clone)]
pub struct PleBranch<'a> {
    /// `[streams * dim, embed]`: one key per stream.
    pub key_proj: &'a [f32],
    /// `[dim, embed]`: the value every stream shares.
    pub value_proj: &'a [f32],
    /// `[streams * dim]` zero-centred gains on each stream's key.
    pub norm_key: &'a [f32],
    /// `[streams * dim]` zero-centred gains on each stream's row.
    pub norm_query: &'a [f32],
    /// `[streams * dim]` zero-centred gains on the convolution's input.
    pub norm_conv: &'a [f32],
    /// `[streams * dim, taps]`: the depthwise convolution.
    pub conv: &'a [f32],
    /// The stream count.
    pub streams: usize,
    /// One stream's width.
    pub dim: usize,
    /// The convolution's taps.
    pub taps: usize,
    /// The convolution's dilation (the n-gram size).
    pub dilation: usize,
    /// The norms' epsilon.
    pub eps: f32,
}

impl PleBranch<'_> {
    /// The convolution history a sequence keeps: `(taps - 1) * dilation` normed rows.
    #[must_use]
    pub const fn history_rows(&self) -> usize {
        (self.taps.saturating_sub(1)) * self.dilation
    }
}

/// The PLE branch over `rows` (`[count][streams * dim]`, the widened residual entering the layer)
/// and their looked-up `embeddings` (`[count][embed]`), returning what each row gains.
/// `history` holds the earlier normed convolution inputs, oldest first, and is left holding the
/// last [PleBranch::history_rows] of them.
///
/// Per row:
/// 1. each stream's key is the key projection of the embedding, normed per stream, and the
///    stream's row is normed by the query gains;
/// 2. the stream's gate is their dot product over `sqrt(dim)`, then the signed square root of its
///    magnitude floored at [GATE_FLOOR], then a sigmoid;
/// 3. each stream carries `gate * value`, where the value is the embedding's value projection;
/// 4. that gated row is normed by the convolution gains and convolved depthwise and causally
///    with SiLU (`x / (1 + exp(-x))`): tap `taps - 1` reads the current row and tap `k` the row
///    `(taps - 1 - k) * dilation` back, a fresh sequence's history being zeros;
/// 5. the row gains the gated row plus its convolution.
///
/// The norms are zero-centred RMSNorms over each stream's `dim` floats
/// ([crate::lowrank_hyper::grouped_norm]).
///
/// # Panics
/// When a weight or row is not the geometry's shape.
#[must_use]
pub fn ple_branch(
    branch: &PleBranch<'_>,
    rows: &[f32],
    embeddings: &[f32],
    history: &mut Vec<Vec<f32>>,
) -> Vec<f32> {
    ple_branch_rounded(branch, rows, embeddings, history, |value| value)
}

/// [ple_branch] with the producer's typed values passed through `round`
/// (`modeling_qwen4_exp.py` 1251-1272 on a BF16 model): each projection, norm and product, the
/// gate's sum (accumulated in f32 and rounded once), its quotient, floor, root and sigmoid, the
/// convolution (accumulated in f32) and its SiLU, and the branch's sum. The identity is
/// [ple_branch]'s arithmetic, bit for bit.
///
/// # Panics
/// As [ple_branch].
#[must_use]
pub fn ple_branch_rounded(
    branch: &PleBranch<'_>,
    rows: &[f32],
    embeddings: &[f32],
    history: &mut Vec<Vec<f32>>,
    round: impl Fn(f32) -> f32 + Copy,
) -> Vec<f32> {
    let rounded = |values: Vec<f32>| -> Vec<f32> { values.into_iter().map(round).collect() };
    let (streams, dim, eps) = (branch.streams, branch.dim, branch.eps);
    let width = streams * dim;
    assert!(
        width > 0 && rows.len().is_multiple_of(width),
        "widened rows"
    );
    let count = rows.len() / width;
    assert!(
        count == 0 || embeddings.len().is_multiple_of(count),
        "one embedding a row"
    );
    let embed = embeddings.len().checked_div(count).unwrap_or(0);
    assert_eq!(branch.conv.len(), width * branch.taps, "the convolution");
    let root = (dim as f32).sqrt();
    // A fresh sequence's history is zeros, as the reference's convolution pads its state.
    let keep = branch.history_rows();
    if history.len() < keep {
        let missing = keep - history.len();
        history.splice(0..0, std::iter::repeat_n(vec![0.0f32; width], missing));
    }
    let mut out = Vec::with_capacity(rows.len());
    for (row, embedding) in rows
        .chunks_exact(width)
        .zip(embeddings.chunks_exact(embed.max(1)))
    {
        let key = grouped_norm_rounded(
            &rounded(matvec(branch.key_proj, embedding)),
            branch.norm_key,
            dim,
            eps,
            round,
        );
        let value = rounded(matvec(branch.value_proj, embedding));
        assert_eq!(value.len(), dim, "the shared value");
        let query = grouped_norm_rounded(row, branch.norm_query, dim, eps, round);
        let mut gated = vec![0.0f32; width];
        for stream in 0..streams {
            let at = stream * dim;
            let mut dot = 0.0f32;
            for column in 0..dim {
                dot += round(key[at + column] * query[at + column]);
            }
            let gate = round(round(dot) / root);
            let magnitude = round(round(gate.abs().max(GATE_FLOOR)).sqrt());
            let gate = round(sigmoid(magnitude.copysign(gate)));
            for column in 0..dim {
                gated[at + column] = round(gate * value[column]);
            }
        }
        let normed = grouped_norm_rounded(&gated, branch.norm_conv, dim, eps, round);
        history.push(normed);
        let frames = history.len();
        for channel in 0..width {
            let mut accumulator = 0.0f32;
            for tap in 0..branch.taps {
                let back = (branch.taps - 1 - tap) * branch.dilation;
                accumulator +=
                    branch.conv[channel * branch.taps + tap] * history[frames - 1 - back][channel];
            }
            out.push(round(gated[channel] + round(silu(round(accumulator)))));
        }
        if history.len() > keep {
            history.drain(..history.len() - keep);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The released NVFP4 config's PLE: 248,320 ids, trigrams, eight heads an order, primes from
    /// twenty million, 128 shards, seed 1234, EOS 248,044.
    fn released() -> PleHash {
        PleHash {
            ngram_size: 3,
            eos: 248_044,
            multipliers: layer_multipliers(248_320, 3, 0, 1234),
            layout: PleLayout::new(16, 20_000_000, 1, 128),
        }
    }

    #[test]
    fn the_released_layout_is_16_ascending_primes_above_twenty_million() {
        let layout = released().layout;
        assert_eq!(layout.heads.len(), 16);
        assert_eq!(layout.heads[0].vocab_size, 20_000_003);
        assert_eq!(layout.heads[15].offset, 300_001_275);
        assert_eq!(layout.rows, 320_001_446);
        assert_eq!(layout.padded_rows, 320_001_536);
        assert_eq!(layout.padded_rows / 128, 2_500_012);
        for pair in layout.heads.windows(2) {
            assert!(pair[1].vocab_size > pair[0].vocab_size);
            assert_eq!(pair[1].offset, pair[0].offset + pair[0].vocab_size);
        }
    }

    #[test]
    fn the_released_multipliers_match_the_reference_pins() {
        assert_eq!(
            layer_multipliers(248_320, 3, 0, 1234),
            vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        assert_eq!(
            layer_multipliers(248_320, 3, 1, 1234),
            vec![3_352_040_966_061, 19_752_442_147_475, 10_742_103_100_073]
        );
    }

    /// The Qwen crate's pinned rows (a Python transcription of the reference), the EOS at the
    /// fourth position included.
    #[test]
    fn the_reference_rows_are_reproduced() {
        let rows = released().rows(&[10, 20, 30, 248_044, 50], 0);
        let expected: [[u64; 16]; 5] = [
            [
                6826666, 27775725, 51991156, 74082527, 82622748, 119600976, 135816374, 152166807,
                174244281, 190221032, 211723794, 232787707, 243645790, 275729718, 280030017,
                303574322,
            ],
            [
                4810669, 34962340, 40038404, 63145186, 97237011, 115267695, 122313706, 158375242,
                171840321, 191688874, 219996824, 228806855, 252506948, 276566639, 284666446,
                305764640,
            ],
            [
                9878115, 26555603, 54895210, 62571545, 80580723, 119917398, 128922427, 147596134,
                168936175, 195223391, 219226064, 233524685, 246670267, 279816194, 297531600,
                306108296,
            ],
            [
                13714628, 30087929, 52684691, 77259450, 97195726, 118115344, 130376726, 155038357,
                177884092, 193470248, 210338423, 236000444, 254907184, 274872366, 295096076,
                317978052,
            ],
            [
                6968327, 28671820, 53265338, 63886977, 96882706, 102012836, 130456444, 143111416,
                171370341, 182647785, 202002617, 234079976, 252591074, 272328110, 299179713,
                315479992,
            ],
        ];
        assert_eq!(rows, expected.to_vec());
    }

    #[test]
    fn a_continued_sequence_hashes_as_its_whole() {
        let hash = released();
        let ids = [5, 6, 248_044, 8, 9, 10];
        let whole = hash.rows(&ids, 0);
        let mut pieces = hash.rows(&ids[..2], 0);
        pieces.extend(hash.rows(&ids[..3], 2));
        pieces.extend(hash.rows(&ids, 3));
        assert_eq!(whole, pieces);
    }

    /// The branch's convolution history spans the dilation: a row split from the next by more
    /// than `(taps - 1) * dilation` rows never reads it, and a chunked run equals the whole one.
    #[test]
    fn the_branch_is_causal_and_chunks_anywhere() {
        let (streams, dim, embed, taps, dilation) = (2, 4, 6, 4, 3);
        let width = streams * dim;
        let fill = |count: usize, salt: usize| -> Vec<f32> {
            (0..count)
                .map(|index| (((index * 37 + salt * 11) % 23) as f32 - 11.0) * 0.05)
                .collect()
        };
        let (key_proj, value_proj) = (fill(width * embed, 1), fill(dim * embed, 2));
        let (norm_key, norm_query, norm_conv) = (fill(width, 3), fill(width, 4), fill(width, 5));
        let conv = fill(width * taps, 6);
        let branch = PleBranch {
            key_proj: &key_proj,
            value_proj: &value_proj,
            norm_key: &norm_key,
            norm_query: &norm_query,
            norm_conv: &norm_conv,
            conv: &conv,
            streams,
            dim,
            taps,
            dilation,
            eps: 1e-6,
        };
        let count = 14;
        let (rows, embeddings) = (fill(count * width, 7), fill(count * embed, 8));
        let mut history = Vec::new();
        let whole = ple_branch(&branch, &rows, &embeddings, &mut history);
        assert_eq!(history.len(), branch.history_rows());
        assert!(history.iter().all(|row| row.len() == width));
        let mut chunked = Vec::new();
        let mut history = Vec::new();
        for (start, end) in [(0, 1), (1, 5), (5, 6), (6, 14)] {
            chunked.extend(ple_branch(
                &branch,
                &rows[start * width..end * width],
                &embeddings[start * embed..end * embed],
                &mut history,
            ));
        }
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&whole), bits(&chunked));
        assert!(whole.iter().any(|value| *value != 0.0));
    }
}
