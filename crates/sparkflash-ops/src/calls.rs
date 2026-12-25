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

//! Typed calls of the token image's shared kernels: norm, rotary, residual add, SwiGLU, copy,
//! zero, embedding, the BF16 cache append, the row GEMV, the head deinterleave and the split full
//! attention.
//!
//! Every device arm launches these bodies from the Qwen token image (`kernels/token_sm121.cu`
//! and `kernels/token_attention_sm121.cu`), the block drafter ([crate::dflash]) included, and each
//! spelled their argument lists and grids by hand. A [Call] is one launch's grid, block and
//! arguments in the kernel's order, built from what the launch means; the epilogue plans
//! ([crate::epilogue::NormPlan], [crate::epilogue::RopePlan], [crate::epilogue::ActivationPlan])
//! resolve to these bodies (`token_rmsnorm`, `token_rope`, `token_swiglu`) among their candidates. The
//! grids are the arms' own: the elementwise bodies walk a grid stride, so any grid computes the
//! same values, and the row bodies take one block a row or group.

/// The threads of every token body here but the rotary (`TOKEN_BLOCK`).
pub const BLOCK: u32 = 256;

/// The threads of a rotary block: a head of one token.
pub const ROPE_BLOCK: u32 = 128;

/// One launch: its grid, its block and its arguments in the kernel's order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Call<const N: usize> {
    /// The grid.
    pub grid: (u32, u32, u32),
    /// The block.
    pub block: (u32, u32, u32),
    /// The arguments, pointers as device addresses.
    pub args: [u64; N],
}

/// The blocks an elementwise body takes over `count` values: one a [BLOCK] of them, at least
/// one.
#[must_use]
pub const fn flat_blocks(count: usize) -> u32 {
    let blocks = count.div_ceil(BLOCK as usize);
    (if blocks == 0 { 1 } else { blocks }) as u32
}

const fn flat<const N: usize>(count: usize, args: [u64; N]) -> Call<N> {
    Call {
        grid: (flat_blocks(count), 1, 1),
        block: (BLOCK, 1, 1),
        args,
    }
}

/// `token_add`: `into[i] += from[i]` over `count` floats.
#[must_use]
pub const fn add(into: u64, from: u64, count: usize) -> Call<3> {
    flat(count, [into, from, count as u64])
}

/// `token_add_held`: `into[i] = bf16(into[i] + from[i])` over `count` floats, a BF16 producer's
/// sum of two BF16 tensors.
#[must_use]
pub const fn add_held(into: u64, from: u64, count: usize) -> Call<3> {
    flat(count, [into, from, count as u64])
}

/// `token_swiglu`: `out[i] = silu(gate[i]) * up[i]` over `count` floats (`out` may be `up`).
#[must_use]
pub const fn swiglu(gate: u64, up: u64, out: u64, count: usize) -> Call<4> {
    flat(count, [gate, up, out, count as u64])
}

/// `token_swiglu_clamped`: [swiglu] with the gate clamped to at most `limit` and up to
/// `[-limit, limit]` first (a release's `swiglu_limit`).
#[must_use]
pub const fn swiglu_clamped(gate: u64, up: u64, out: u64, count: usize, limit: f32) -> Call<5> {
    flat(count, [gate, up, out, count as u64, limit.to_bits() as u64])
}

/// `token_decode_f8e4m3`: `count` E4M3 codes widened to f32 times `scale` (a PLE table row's
/// decode, the host's `f8e4m3_to_f32(code) * scale`), unrounded or (`typed`) rounded to BF16.
#[must_use]
pub const fn decode_e4m3(codes: u64, out: u64, count: usize, scale: f32, typed: bool) -> Call<5> {
    flat(
        count,
        [
            codes,
            out,
            count as u64,
            scale.to_bits() as u64,
            typed as u64,
        ],
    )
}

/// `token_copy_flat`: `count` floats from `src` to `dst`.
#[must_use]
pub const fn copy(dst: u64, src: u64, count: usize) -> Call<3> {
    flat(count, [dst, src, count as u64])
}

/// `token_narrow_bf16`: `count` floats from `src` narrowed to BF16 words at `dst`.
#[must_use]
pub const fn narrow(dst: u64, src: u64, count: usize) -> Call<3> {
    flat(count, [dst, src, count as u64])
}

/// `token_copy_rows`: `rows` rows of `width` floats, `src_stride` floats apart in `src`, into
/// rows `dst_stride` apart in `dst`.
#[must_use]
pub const fn copy_rows(
    (dst, dst_stride): (u64, usize),
    (src, src_stride): (u64, usize),
    width: usize,
    rows: usize,
) -> Call<6> {
    Call {
        grid: (flat_blocks(width), rows as u32, 1),
        block: (BLOCK, 1, 1),
        args: [
            dst,
            src,
            rows as u64,
            width as u64,
            dst_stride as u64,
            src_stride as u64,
        ],
    }
}

/// `token_swiglu_held`: [swiglu_clamped] in the producer's BF16 types, the activation and the
/// product each rounded to BF16 (`limit` 0 clamps nothing).
#[must_use]
pub const fn swiglu_held(gate: u64, up: u64, out: u64, count: usize, limit: f32) -> Call<5> {
    flat(count, [gate, up, out, count as u64, limit.to_bits() as u64])
}

/// `token_swiglu_held_parts`: [swiglu_held] over `count` values whose gate and up sums a K-sliced
/// projection left in `parts` planes of `count` floats each, added in plane order.
#[must_use]
pub const fn swiglu_held_parts(
    (gate, up): (u64, u64),
    out: u64,
    count: usize,
    limit: f32,
    parts: usize,
) -> Call<7> {
    flat(
        count,
        [
            gate,
            up,
            out,
            count as u64,
            limit.to_bits() as u64,
            parts as u64,
            count as u64,
        ],
    )
}

/// `token_combine_held`: `rows` tokens' `topk` held expert outputs `y` ([rows][topk][dim]) times
/// their BF16 weights ([rows][topk]), summed in slot order, rounded and added to the held `shared`
/// output, as BF16 words at `out` ([combine_held_gated] with no gate and no order).
#[must_use]
pub const fn combine_held(
    (y, weights, shared): (u64, u64, u64),
    out: u64,
    (rows, topk, dim): (usize, usize, usize),
) -> Call<9> {
    combine_held_gated((y, weights, shared), (0, 0, topk), out, (rows, topk, dim))
}

/// `token_combine_held` with a gated shared expert: [combine_held] over `weights` `weight_stride`
/// floats a row, the choices summed in ascending expert order by `indices` ([rows][topk] i32;
/// 0 takes slot order), and the shared row scaled by the BF16 sigmoid of `shared_gate`'s BF16
/// logit ([rows] f32; 0 adds it ungated).
#[must_use]
pub const fn combine_held_gated(
    (y, weights, shared): (u64, u64, u64),
    (shared_gate, indices, weight_stride): (u64, u64, usize),
    out: u64,
    (rows, topk, dim): (usize, usize, usize),
) -> Call<9> {
    Call {
        grid: (flat_blocks(dim), rows as u32, 1),
        block: (BLOCK, 1, 1),
        args: [
            y,
            weights,
            shared,
            shared_gate,
            indices,
            out,
            dim as u64,
            topk as u64,
            weight_stride as u64,
        ],
    }
}

/// `token_combine_held_summed`: [combine_held_gated]'s call `held` with the routed sum rounded
/// after every add where `rounded` (`moe.combine = bfloat16`) and multiplied by `scale` in BF16
/// before the shared row is added (`moe.route_scale = routed_sum`; one leaves it).
#[must_use]
pub const fn combine_held_summed(held: Call<9>, rounded: bool, scale: f32) -> Call<11> {
    let [y, weights, shared, gate, indices, out, dim, topk, stride] = held.args;
    Call {
        grid: held.grid,
        block: held.block,
        args: [
            y,
            weights,
            shared,
            gate,
            indices,
            out,
            dim,
            topk,
            stride,
            rounded as u64,
            scale.to_bits() as u64,
        ],
    }
}

/// `token_zero`: `count` floats of `dst` set to zero.
#[must_use]
pub const fn zero(dst: u64, count: usize) -> Call<2> {
    flat(count, [dst, count as u64])
}

/// `token_sum_slots`: this rank's `count` floats at `own` summed with every peer's at
/// `slots + peer * count`, in ascending rank order from 0.0, into `own` (the rank's own slot is
/// not read). `count` is a multiple of four: a thread sums a float4.
#[must_use]
pub const fn sum_slots(own: u64, slots: u64, count: usize, rank: usize, world: usize) -> Call<5> {
    flat(
        count / 4,
        [own, slots, count as u64, rank as u64, world as u64],
    )
}

/// `token_cache_bf16`: `count` f32 values of `rows` narrowed to BF16 into `cache`, one contiguous
/// run (a chunk's keys or values, appended at once).
#[must_use]
pub const fn cache_bf16(cache: u64, rows: u64, count: usize) -> Call<3> {
    flat(count, [cache, rows, count as u64])
}

/// `token_cache_rows_bf16`: `rows` rows of `width` f32 values, `src_stride` floats apart in
/// `src`, narrowed to BF16 rows `dst_stride` apart in `cache`.
#[must_use]
pub const fn cache_rows_bf16(
    (cache, dst_stride): (u64, usize),
    (src, src_stride): (u64, usize),
    width: usize,
    rows: usize,
) -> Call<5> {
    Call {
        grid: (flat_blocks(width), rows as u32, 1),
        block: (BLOCK, 1, 1),
        args: [
            cache,
            src,
            width as u64,
            dst_stride as u64,
            src_stride as u64,
        ],
    }
}

/// `token_embed` for one row: `token`'s BF16 row of `table` (`hidden` wide) widened to f32 into
/// `out`, its `width` floats (the hidden, or the hidden times the residual streams).
#[must_use]
pub const fn embed(table: u64, out: u64, token: u32, (hidden, width): (usize, usize)) -> Call<6> {
    Call {
        grid: (flat_blocks(width), 1, 1),
        block: (BLOCK, 1, 1),
        args: [table, out, token as u64, hidden as u64, width as u64, 0],
    }
}

/// `token_embed` for `rows` rows, `width` floats apart in `out`, their ids read on the device from
/// `tokens` (`[rows]` u32).
#[must_use]
pub const fn embed_rows(
    table: u64,
    out: u64,
    tokens: u64,
    (hidden, width): (usize, usize),
    rows: usize,
) -> Call<6> {
    Call {
        grid: (flat_blocks(width), rows as u32, 1),
        block: (BLOCK, 1, 1),
        args: [table, out, 0, hidden as u64, width as u64, tokens],
    }
}

/// `token_rmsnorm` and `token_rmsnorm_rows`: RMSNorm of `width`-wide rows from `input` into
/// `output` (which may be `input`), by `group` floats at a time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsNorm {
    /// The rows normed, f32.
    pub input: u64,
    /// The gains, BF16.
    pub weight: u64,
    /// The normed rows, f32.
    pub output: u64,
    /// A row's floats.
    pub width: usize,
    /// The floats one norm covers: the row, or a head of it.
    pub group: usize,
    /// The epsilon.
    pub eps: f32,
    /// Whether the gains are zero-centred (`1 + w`) rather than multiplied directly.
    pub zero_centred: bool,
    /// Whether each group takes the same `group` gains (a per-head norm) rather than its
    /// columns of a row's.
    pub weight_per_group: bool,
    /// Whether each normed value is rounded to BF16 (a BF16 producer's norm, the kernels'
    /// `TOKEN_NORM_ROUNDED` bit).
    pub rounded: bool,
    /// Whether the normalised row is rounded to BF16 before its gain multiplies it (a producer
    /// whose gain multiplies the input-typed row, the kernels' `TOKEN_NORM_TYPED_INPUT` bit).
    pub typed_input: bool,
}

impl RmsNorm {
    /// One norm a row, its gains multiplied directly.
    #[must_use]
    pub const fn new(input: u64, weight: u64, output: u64, width: usize, eps: f32) -> Self {
        Self {
            input,
            weight,
            output,
            width,
            group: width,
            eps,
            zero_centred: false,
            weight_per_group: false,
            rounded: false,
            typed_input: false,
        }
    }

    /// The same norm, each normed value rounded to BF16 or not.
    #[must_use]
    pub const fn rounded(self, rounded: bool) -> Self {
        Self { rounded, ..self }
    }

    /// The same norm, its normalised row rounded to BF16 before the gain multiplies it or not.
    #[must_use]
    pub const fn typed_input(self, typed_input: bool) -> Self {
        Self {
            typed_input,
            ..self
        }
    }

    /// The same norm, its gains zero-centred or not.
    #[must_use]
    pub const fn zero_centred(self, zero_centred: bool) -> Self {
        Self {
            zero_centred,
            ..self
        }
    }

    /// The same norm by `group` floats a norm, each group's gains its own columns or (with
    /// `weight_per_group`) the same `group` gains.
    #[must_use]
    pub const fn groups(self, group: usize, weight_per_group: bool) -> Self {
        Self {
            group,
            weight_per_group,
            ..self
        }
    }

    const fn head(&self) -> [u64; 8] {
        [
            self.input,
            self.weight,
            self.output,
            self.width as u64,
            self.group as u64,
            self.eps.to_bits() as u64,
            self.zero_centred as u64
                | ((self.rounded as u64) << 1)
                | ((self.typed_input as u64) << 2),
            self.weight_per_group as u64,
        ]
    }

    /// `token_rmsnorm` over `rows` contiguous rows: a block a group.
    #[must_use]
    pub const fn call(&self, rows: usize) -> Call<8> {
        Call {
            grid: ((rows * self.width / self.group) as u32, 1, 1),
            block: (BLOCK, 1, 1),
            args: self.head(),
        }
    }

    /// `token_rmsnorm_rows` over `rows` rows, `src_stride` floats apart in the input and
    /// `dst_stride` in the output: a block a row's group.
    #[must_use]
    pub const fn rows_call(&self, rows: usize, src_stride: usize, dst_stride: usize) -> Call<10> {
        let head = self.head();
        // A row whole (or no group at all) is one block; a per-head norm a block a head.
        let groups = if self.group > 0 && self.width / self.group > 1 {
            self.width / self.group
        } else {
            1
        };
        Call {
            grid: (groups as u32, rows as u32, 1),
            block: (BLOCK, 1, 1),
            args: [
                head[0],
                head[1],
                head[2],
                head[3],
                head[4],
                head[5],
                head[6],
                head[7],
                src_stride as u64,
                dst_stride as u64,
            ],
        }
    }
}

/// `token_rope`: NeoX rotary over `tokens` rows of `heads` heads, in place, `row_stride` floats a
/// row, row t at `position + t`; the first `rotary` floats of each `head_dim` rotate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rope {
    /// The rows, f32.
    pub rows: u64,
    /// The heads a row holds.
    pub heads: usize,
    /// A head's floats.
    pub head_dim: usize,
    /// The floats of a head that rotate.
    pub rotary: usize,
    /// The first row's position.
    pub position: usize,
    /// The rotary base.
    pub theta: f32,
    /// A row's floats.
    pub row_stride: usize,
    /// The rows.
    pub tokens: usize,
}

impl Rope {
    /// A block a (head, row), in f32.
    #[must_use]
    pub const fn call(&self) -> Call<8> {
        self.typed_call(false)
    }

    /// A block a (head, row), in a BF16 producer's types when `typed` (the kernel's
    /// `token_rope_pair_rounded`: rounded cosine and sine, products and sums).
    #[must_use]
    pub const fn typed_call(&self, typed: bool) -> Call<8> {
        Call {
            grid: (self.heads as u32, self.tokens as u32, 1),
            block: (ROPE_BLOCK, 1, 1),
            args: [
                self.rows,
                self.head_dim as u64,
                self.rotary as u64,
                self.position as u64,
                self.theta.to_bits() as u64,
                self.row_stride as u64,
                self.tokens as u64,
                typed as u64,
            ],
        }
    }
}

/// A rotary's frequency table on the device (`token_rope_table`, doc 12 G4): the frequency of
/// each of the turned span's pairs (f32, as `sparkflash_weights::gqa::yarn_frequencies` computes
/// them) and the factor the cosine and sine take before they narrow (YaRN's attention factor).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeTable {
    /// The frequencies, `rotary / 2` f32.
    pub frequencies: u64,
    /// The cosine and sine's factor.
    pub factor: f32,
}

impl Rope {
    /// The same turn at `table`'s frequencies (`token_rope_table`): a block a (head, row), the
    /// first `rotary` floats of a head turning.
    #[must_use]
    pub const fn table_call(&self, typed: bool, table: RopeTable) -> Call<9> {
        Call {
            grid: (self.heads as u32, self.tokens as u32, 1),
            block: (ROPE_BLOCK, 1, 1),
            args: [
                self.rows,
                self.head_dim as u64,
                table.frequencies,
                (self.rotary / 2) as u64,
                table.factor.to_bits() as u64,
                self.position as u64,
                self.row_stride as u64,
                self.tokens as u64,
                typed as u64,
            ],
        }
    }
}

/// The words a lane's multimodal rotary table holds an image (`TOKEN_MROPE_WORDS`): its first
/// placeholder's slot, its placeholders, its merged grid's width, the position its first
/// placeholder turns at and the position the slot after its last placeholder turns at.
pub const MROPE_WORDS: usize = 5;

/// A lane's multimodal rotary table on the device: `images` entries of [MROPE_WORDS] `u32`
/// ([mrope_words]), in prompt order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MropeTable {
    /// The table.
    pub spans: u64,
    /// Its images (at least one: a lane with none turns through `token_rope`).
    pub images: usize,
}

/// Which interleaved frequencies the height and width axes take (Qwen's `mrope_section[1..]`):
/// frequency `3k + 1` below `3 h_pairs` turns at the height, `3k + 2` below `3 w_pairs` at the
/// width, every other at the time axis (`token_mrope_axis`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MropeSections {
    /// The height's frequencies.
    pub h_pairs: usize,
    /// The width's frequencies.
    pub w_pairs: usize,
}

/// One image's placeholders in a prompt, for [mrope_words]: the slot of its first placeholder
/// and its merged grid (`rows x columns` placeholders in raster order).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MropeImage {
    /// The first placeholder's slot.
    pub first: usize,
    /// The merged grid's rows.
    pub rows: usize,
    /// The merged grid's columns.
    pub columns: usize,
}

/// The table `token_mrope_position` reads for a prompt's images in prompt order (Qwen's
/// `get_rope_index`): text turns at one position on every axis, counting on from the last;
/// placeholder `i` of an image whose first placeholder would turn at `base` turns at `(base,
/// base + i / columns, base + i % columns)`; the text after it resumes at `base + max(rows,
/// columns)`.
///
/// # Errors
/// Images out of order or overlapping, an empty grid, or a position past `u32`, by name.
pub fn mrope_words(images: &[MropeImage]) -> Result<Vec<u32>, String> {
    let mut words = Vec::with_capacity(images.len() * MROPE_WORDS);
    // The position a slot turns at is the slot plus this shift, between images.
    let mut shift: i64 = 0;
    let mut end = 0usize;
    for (index, image) in images.iter().enumerate() {
        let tokens = image.rows * image.columns;
        if tokens == 0 {
            return Err(format!("the rotary's image {index} has an empty grid"));
        }
        if image.first < end {
            return Err(format!(
                "the rotary's image {index} starts at slot {} inside the one before (to {end})",
                image.first
            ));
        }
        let base = image.first as i64 + shift;
        let next = base + image.rows.max(image.columns) as i64;
        end = image.first + tokens;
        shift = next - end as i64;
        let word = |value: i64| {
            u32::try_from(value)
                .map_err(|_| format!("the rotary's image {index} turns at {value}, past u32"))
        };
        words.extend([
            word(image.first as i64)?,
            word(tokens as i64)?,
            word(image.columns as i64)?,
            word(base)?,
            word(next)?,
        ]);
    }
    Ok(words)
}

/// The host twin of `token_mrope_position`: the (time, height, width) positions `slot` turns at
/// under `words` ([mrope_words]).
#[must_use]
pub fn mrope_position(slot: usize, words: &[u32]) -> (usize, usize, usize) {
    let mut position = slot;
    for entry in words.as_chunks::<MROPE_WORDS>().0 {
        let [first, tokens, width, base, next] = entry.map(|word| word as usize);
        if slot < first {
            break;
        }
        let inside = slot - first;
        if inside < tokens {
            return (base, base + inside / width, base + inside % width);
        }
        position = next + (inside - tokens);
    }
    (position, position, position)
}

impl Rope {
    /// [Self::typed_call] for a lane whose prompt holds images (`token_rope_mrope`): each
    /// frequency turns at its axis's position of the row's slot under `table`.
    #[must_use]
    pub const fn mrope_call(
        &self,
        typed: bool,
        table: MropeTable,
        sections: MropeSections,
    ) -> Call<12> {
        let plain = self.typed_call(typed);
        Call {
            grid: plain.grid,
            block: plain.block,
            args: [
                plain.args[0],
                plain.args[1],
                plain.args[2],
                plain.args[3],
                plain.args[4],
                plain.args[5],
                plain.args[6],
                plain.args[7],
                table.spans,
                table.images as u64,
                sections.h_pairs as u64,
                sections.w_pairs as u64,
            ],
        }
    }
}

/// The warps of a row GEMV block (`token_gemv_bf16`): [BLOCK] threads.
pub const GEMV_WARPS: usize = BLOCK as usize / 32;

/// `token_gemv_bf16`: `output[t][r] = weight[r] . input[t]` for `batch` rows (at most
/// [crate::gemv::GEMV_MAX_BATCH]) over a row-major `rows x columns` BF16 weight.
///
/// One output row a warp for a single row, two for a batch: the grid follows the kernel's
/// row-to-warp mapping, or half the blocks exit unused.
#[must_use]
pub const fn gemv_bf16(
    weight: u64,
    input: u64,
    output: u64,
    (rows, columns): (usize, usize),
    batch: usize,
) -> Call<6> {
    let per_block = if batch > 1 {
        GEMV_WARPS * 2
    } else {
        GEMV_WARPS
    };
    Call {
        grid: (rows.div_ceil(per_block) as u32, 1, 1),
        block: (BLOCK, 1, 1),
        args: [
            weight,
            input,
            output,
            rows as u64,
            columns as u64,
            batch as u64,
        ],
    }
}

/// `token_deinterleave`: a gated query projection's `[head0 query | head0 gate | ...]` rows split
/// into `[rows][heads * head_dim]` queries and gates.
#[must_use]
pub const fn deinterleave(
    interleaved: u64,
    (query, gate): (u64, u64),
    (heads, head_dim): (usize, usize),
    rows: usize,
) -> Call<5> {
    Call {
        grid: (flat_blocks(heads * head_dim), rows as u32, 1),
        block: (BLOCK, 1, 1),
        args: [interleaved, query, gate, heads as u64, head_dim as u64],
    }
}

/// `token_ple_gate`: the PLE branch's gate and its post-gate norm over `rows` rows of `streams`
/// groups of `dim` (doc 09 P1). Per group, the gate is the normed key's dot with the normed query
/// over `sqrt(dim)`, the signed square root of its magnitude floored at 1e-6, then a sigmoid;
/// `gated` is the gate times the shared value, and `normed` is `gated` under a zero-centred RMSNorm
/// with the BF16 `conv_norm` gains. A block a group, `blockIdx.y` a row. `key`, `query`, `gated`
/// and `normed` are `[rows][streams * dim]`, `value` `[rows][dim]`, all f32 and none aliased.
/// `typed` runs it in a BF16 producer's types (`sparkflash_weights::ple::ple_branch_rounded`).
#[must_use]
pub const fn ple_gate(
    (key, value, query): (u64, u64, u64),
    conv_norm: u64,
    (gated, normed): (u64, u64),
    (streams, dim): (usize, usize),
    rows: usize,
    (eps, typed): (f32, bool),
) -> Call<10> {
    Call {
        grid: (streams as u32, rows as u32, 1),
        block: (BLOCK, 1, 1),
        args: [
            key,
            value,
            query,
            conv_norm,
            gated,
            normed,
            streams as u64,
            dim as u64,
            eps.to_bits() as u64,
            typed as u64,
        ],
    }
}

/// `token_ple_conv`: the PLE branch's dilated depthwise convolution with SiLU over `rows`
/// consecutive rows of one sequence, `width` channels a row. `history` holds the sequence's last
/// `(taps - 1) * dilation` normed rows (oldest first, f32) and is left holding the pass's last
/// ones; `weight` is BF16 `[width][taps]`. With a snapshot `(slab, rows, stride)` the history as it
/// stood after row t is copied to `slab + t * stride` floats for t below `rows`; `(0, 0, 0)` keeps
/// none. `normed` and `out` are `[rows][width]` f32, not aliased. `typed` rounds the sum and its
/// SiLU to BF16.
#[must_use]
pub const fn ple_conv(
    (normed, history, weight, out): (u64, u64, u64, u64),
    (width, taps, dilation): (usize, usize, usize),
    rows: usize,
    (slab, kept, stride): (u64, usize, u64),
    typed: bool,
) -> Call<12> {
    Call {
        grid: (flat_blocks(width), 1, 1),
        block: (BLOCK, 1, 1),
        args: [
            normed,
            history,
            weight,
            out,
            width as u64,
            taps as u64,
            dilation as u64,
            rows as u64,
            slab,
            kept as u64,
            stride,
            typed as u64,
        ],
    }
}

/// Keys a `token_attn_full` block takes a pass (`TOKEN_FULL_TILE`).
pub const FULL_ATTENTION_TILE: usize = 256;

/// The most blocks `token_attn_full` splits one row's context over (`TOKEN_FULL_SPLITS`).
pub const FULL_ATTENTION_SPLITS: usize = 16;

/// The splits a row that sees `visible` positions takes (`token_full_splits`).
#[must_use]
pub const fn full_attention_splits(visible: usize) -> usize {
    let splits = visible.div_ceil(FULL_ATTENTION_TILE);
    if splits == 0 {
        1
    } else if splits > FULL_ATTENTION_SPLITS {
        FULL_ATTENTION_SPLITS
    } else {
        splits
    }
}

/// `token_attn_full` and `token_attn_full_combine`: causal grouped-query attention of `rows` query
/// rows at absolute `position` over a BF16 `[position][kv_heads * head_dim]` key and value
/// cache, each row's context split over up to [FULL_ATTENTION_SPLITS] blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FullAttention {
    /// The queries, `[rows][heads][head_dim]` f32.
    pub query: u64,
    /// The cached keys, BF16.
    pub keys: u64,
    /// The cached values, BF16.
    pub values: u64,
    /// The split partials, `[rows][heads][FULL_ATTENTION_SPLITS][head_dim + 2]` f32
    /// ([Self::partial_floats]).
    pub partials: u64,
    /// The first row's absolute position: row `t` sees `position + t + 1` keys.
    pub position: usize,
    /// The query rows.
    pub rows: usize,
    /// The query heads.
    pub heads: usize,
    /// The key/value heads.
    pub kv_heads: usize,
    /// A head's floats (at most [BLOCK]).
    pub head_dim: usize,
}

impl FullAttention {
    /// The partial floats `rows` rows of `heads` heads of `head_dim` take.
    #[must_use]
    pub const fn partial_floats(rows: usize, heads: usize, head_dim: usize) -> usize {
        rows * heads * FULL_ATTENTION_SPLITS * (head_dim + 2)
    }

    /// The split pass: a block a (head, row, split).
    #[must_use]
    pub const fn call(&self) -> Call<9> {
        let groups = match self.heads.checked_div(self.kv_heads) {
            Some(groups) => groups,
            None => 1,
        };
        Call {
            grid: (
                self.heads as u32,
                self.rows as u32,
                full_attention_splits(self.position + self.rows) as u32,
            ),
            block: (BLOCK, 1, 1),
            args: [
                self.query,
                self.keys,
                self.values,
                self.partials,
                self.position as u64,
                self.heads as u64,
                self.kv_heads as u64,
                self.head_dim as u64,
                groups as u64,
            ],
        }
    }

    /// The typed form's stats pass (`token_attn_full_stats`): each split's maximum and sum, a
    /// block a (head, row, split) as [Self::call].
    #[must_use]
    pub const fn stats(&self) -> Call<8> {
        let full = self.call();
        let a = full.args;
        Call {
            grid: full.grid,
            block: full.block,
            args: [a[0], a[1], a[3], a[4], a[5], a[6], a[7], a[8]],
        }
    }

    /// The combine into `out` (`[rows][heads][head_dim]`), times `sigmoid(gate)` when `gate`
    /// is not null: a block a (head, row). The typed form's value pass (`token_attn_full_typed`)
    /// takes [Self::call]'s arguments and its combine (`token_attn_full_typed_combine`) these.
    #[must_use]
    pub const fn combine(&self, gate: u64, out: u64) -> Call<6> {
        Call {
            grid: (self.heads as u32, self.rows as u32, 1),
            block: (BLOCK, 1, 1),
            args: [
                self.partials,
                gate,
                out,
                self.position as u64,
                self.heads as u64,
                self.head_dim as u64,
            ],
        }
    }
}

/// The query rows a `gqa_attn_mma` block takes (`SHARED_ATTN_Q`).
pub const GROUPED_MMA_Q: usize = 16;
/// The keys a `gqa_attn_mma` tile holds (`SHARED_ATTN_KEYS`).
pub const GROUPED_MMA_KEYS: usize = 32;
/// The most query heads a key/value head `gqa_attn_mma` takes (`GQA_ATTN_MMA_GROUPS`).
pub const GROUPED_MMA_GROUPS: usize = 16;

/// The keys of a `gqa_attn_mma` chunk: a row's keys are cut at its multiples of absolute
/// position, each chunk walked from an empty state and the chunks merged in ascending order
/// (doc 12 L5). A row whose live keys lie in one chunk takes the unchunked walk's bits.
pub const GROUPED_MMA_CHUNK_KEYS: usize = 1024;

/// `gqa_attn_mma`'s symbol for a head `head_dim` wide, if one is built.
#[must_use]
pub const fn grouped_mma_symbol(head_dim: usize) -> Option<&'static str> {
    match head_dim {
        16 => Some("gqa_attn_mma16"),
        64 => Some("gqa_attn_mma64"),
        128 => Some("gqa_attn_mma128"),
        256 => Some("gqa_attn_mma256"),
        _ => None,
    }
}

/// `gqa_attn_mma_combine`'s symbol for a head `head_dim` wide, if one is built.
#[must_use]
pub const fn grouped_mma_combine_symbol(head_dim: usize) -> Option<&'static str> {
    match head_dim {
        16 => Some("gqa_attn_mma_combine16"),
        64 => Some("gqa_attn_mma_combine64"),
        128 => Some("gqa_attn_mma_combine128"),
        256 => Some("gqa_attn_mma_combine256"),
        _ => None,
    }
}

/// `gqa_attn_mma`'s dynamic shared memory at `group` query heads a key/value head: the group's
/// BF16 query rows, a key tile and a value tile (53,248 bytes at Laguna's sliding layers at world
/// 4: nine heads of 128).
#[must_use]
pub const fn grouped_mma_shared_bytes(group: usize, head_dim: usize) -> u32 {
    ((group * GROUPED_MMA_Q + 2 * GROUPED_MMA_KEYS) * head_dim * 2) as u32
}

/// `gqa_attn_mma{head_dim}`: causal grouped-query attention of `tokens` query rows at absolute
/// `position` on the tensor cores in a BF16 producer's types, over a BF16
/// `[position][kv_heads * head_dim]` key and value cache, each row seeing the `window` keys
/// through its own (every causal key at 0). The attended heads narrow to BF16 into `out`, times
/// the BF16 of the softplus of `gate`'s value for the head (`gate_span` = `head_dim`) or channel
/// (`gate_span` = 1) where `gate` is not null (doc 12 L3).
///
/// A row's keys are cut into [GROUPED_MMA_CHUNK_KEYS] chunks (doc 12 L5). With `splits` 0 each
/// block walks and merges its chunks itself; with `splits` > 0 (at most [GROUPED_MMA_Q] rows,
/// `splits` = [Self::chunks]) a block a chunk leaves it in `partials` and [Self::combine]
/// merges them. The two take the same bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupedMma {
    /// The queries, `[tokens][q_stride]` f32.
    pub query: u64,
    /// The cached keys, BF16.
    pub keys: u64,
    /// The cached values, BF16.
    pub values: u64,
    /// The own gate's projection, `[tokens][gate_stride]` f32, or 0.
    pub gate: u64,
    /// The attended heads, `[tokens][out_stride]` f32.
    pub out: u64,
    /// The first row's absolute position.
    pub position: usize,
    /// The query rows.
    pub tokens: usize,
    /// The query heads.
    pub heads: usize,
    /// The key/value heads.
    pub kv_heads: usize,
    /// The keys a row sees through its own, 0 for every causal key.
    pub window: usize,
    /// A query row's floats.
    pub q_stride: usize,
    /// An output row's floats.
    pub out_stride: usize,
    /// A gate row's floats.
    pub gate_stride: usize,
    /// The channels one gate value multiplies.
    pub gate_span: usize,
    /// The split chunks' partials, `[tokens][heads][splits][head_dim + 2]` f32, or 0.
    pub partials: u64,
    /// 0: each block merges its own chunks. Else the launch's [Self::chunks], a block each.
    pub splits: usize,
}

impl GroupedMma {
    /// The key chunks a one-block launch walks: from the chunk of the first row's first tile to
    /// the last row's.
    #[must_use]
    pub const fn chunks(position: usize, tokens: usize, window: usize) -> usize {
        let first = if window > 0 && position + 1 > window {
            position + 1 - window
        } else {
            0
        };
        let start = first / GROUPED_MMA_KEYS * GROUPED_MMA_KEYS;
        let last = position + tokens.saturating_sub(1);
        last / GROUPED_MMA_CHUNK_KEYS - start / GROUPED_MMA_CHUNK_KEYS + 1
    }

    /// The partial floats a split launch of `tokens` rows of `heads` heads over `splits` chunks
    /// takes.
    #[must_use]
    pub const fn partial_floats(
        tokens: usize,
        heads: usize,
        head_dim: usize,
        splits: usize,
    ) -> usize {
        tokens * heads * splits * (head_dim + 2)
    }

    /// A block a (sixteen rows, key/value head[, split chunk]), a warp a query head of its group.
    #[must_use]
    pub const fn call(&self) -> Call<18> {
        let group = match self.heads.checked_div(self.kv_heads) {
            Some(group) => group,
            None => 1,
        };
        Call {
            grid: (
                self.tokens.div_ceil(GROUPED_MMA_Q) as u32,
                self.kv_heads as u32,
                if self.splits > 0 {
                    self.splits as u32
                } else {
                    1
                },
            ),
            block: ((group * 32) as u32, 1, 1),
            args: [
                self.query,
                self.keys,
                self.values,
                self.gate,
                self.out,
                self.position as u64,
                self.tokens as u64,
                self.heads as u64,
                self.kv_heads as u64,
                self.window as u64,
                self.q_stride as u64,
                self.out_stride as u64,
                self.gate_stride as u64,
                self.gate_span as u64,
                // A linear cache: an absolute position is its row (a ring is doc 12 L6's).
                0,
                GROUPED_MMA_CHUNK_KEYS as u64,
                self.partials,
                self.splits as u64,
            ],
        }
    }

    /// `gqa_attn_mma_combine{head_dim}` after a split [Self::call]: a block a (row, query
    /// head), a thread two channels. `head_dim` is the layer's.
    #[must_use]
    pub const fn combine(&self, head_dim: usize) -> Call<8> {
        Call {
            grid: (self.tokens as u32, self.heads as u32, 1),
            block: ((head_dim / 2) as u32, 1, 1),
            args: [
                self.partials,
                self.gate,
                self.out,
                self.heads as u64,
                self.splits as u64,
                self.out_stride as u64,
                self.gate_stride as u64,
                self.gate_span as u64,
            ],
        }
    }
}

/// BLOCK_RESIDUAL_MAX_BLOCKS: the most summaries a block-attention residual stack holds
/// (`kernels/short_conv_sm121.cu`), and the stride of its statistics.
pub const BLOCK_RESIDUAL_MAX_BLOCKS: usize = 16;

/// `block_residual_stats` (the relative stack's image): each stack row's RMS inverse and its
/// normalised dot with each of `nq` query rows over `sqrt(hidden)`, a block a stack row, query and
/// sequence row. The stack is a sequence row's `blocks` summaries (`[blocks][hidden]` f32 at
/// `summaries + row * summary_stride` floats) and then its `partial` row (`[rows][hidden]` f32);
/// `queries` is `[nq][hidden]` f32, and `stats` takes
/// `[rows][nq][BLOCK_RESIDUAL_MAX_BLOCKS + 1][2]` f32.
#[must_use]
pub const fn block_residual_stats(
    (summaries, partial, queries, stats): (u64, u64, u64, u64),
    (blocks, hidden, nq): (usize, usize, usize),
    (summary_stride, rows): (usize, usize),
    eps: f32,
) -> Call<9> {
    Call {
        grid: ((blocks + 1) as u32, nq as u32, rows as u32),
        block: (BLOCK, 1, 1),
        args: [
            summaries,
            partial,
            queries,
            stats,
            blocks as u64,
            hidden as u64,
            nq as u64,
            eps.to_bits() as u64,
            summary_stride as u64,
        ],
    }
}

/// `block_residual_mix`: the softmax over [block_residual_stats]' scores (the summaries' then
/// the partial's) and each query's mix of the normalised stack rows, into `out`
/// (`[rows][nq][hidden]` f32). Every block softmaxes the scores itself, so the grid's column
/// blocks hold the same probabilities.
#[must_use]
pub const fn block_residual_mix(
    (summaries, partial, stats, out): (u64, u64, u64, u64),
    (blocks, hidden, nq): (usize, usize, usize),
    (summary_stride, rows): (usize, usize),
) -> Call<8> {
    Call {
        grid: (flat_blocks(hidden), nq as u32, rows as u32),
        block: (BLOCK, 1, 1),
        args: [
            summaries,
            partial,
            stats,
            out,
            blocks as u64,
            hidden as u64,
            nq as u64,
            summary_stride as u64,
        ],
    }
}

/// The f32s of a sequence row's carry in the chained entry ([block_residual_chain]): its
/// share of the statistics rows carved for three queries
/// (`[BLOCK_RESIDUAL_MAX_BLOCKS + 1][3][2]`), which holds the chain's
/// `[BLOCK_RESIDUAL_MAX_BLOCKS + 1][1 + 3]` RMS inverses and scores.
pub const BLOCK_RESIDUAL_CHAIN_STRIDE: usize = (BLOCK_RESIDUAL_MAX_BLOCKS + 1) * 3 * 2;

/// `block_residual_chain_q<nq>_n<next>` (the relative stack's image): a block a sequence row for
/// all `nq` queries, the same bits as [block_residual_stats] and [block_residual_mix]. The
/// row's first `carried` summary rows take their RMS inverses and scores from `carry`
/// (`[rows][BLOCK_RESIDUAL_CHAIN_STRIDE]` f32, the previous call's promise); with
/// `next_queries` (`[next][hidden]` f32) the mix pass scores the summary rows against the next
/// call's queries into `carry`.
#[must_use]
pub const fn block_residual_chain(
    (summaries, partial, queries, out): (u64, u64, u64, u64),
    (carry, next_queries): (u64, u64),
    (blocks, hidden, carried): (usize, usize, usize),
    (summary_stride, rows): (usize, usize),
    eps: f32,
) -> Call<12> {
    Call {
        grid: (rows as u32, 1, 1),
        block: (BLOCK, 1, 1),
        args: [
            summaries,
            partial,
            queries,
            out,
            carry,
            next_queries,
            blocks as u64,
            hidden as u64,
            eps.to_bits() as u64,
            summary_stride as u64,
            carried as u64,
            BLOCK_RESIDUAL_CHAIN_STRIDE as u64,
        ],
    }
}

/// `epilogue_summary_push`: each of `rows` rows of `x` (`[rows][hidden]` f32) copied to entry
/// `slot` of that row's run at `summaries + row * stride` floats. With `stride = hidden` and slot
/// 0 it is a stream-ordered row copy. `block_residual_retire` takes the same arguments into a
/// BF16 stack (`stride` in elements).
#[must_use]
pub const fn summary_push(
    (x, summaries): (u64, u64),
    (hidden, slot, stride): (usize, usize, usize),
    rows: usize,
) -> Call<5> {
    Call {
        grid: (flat_blocks(hidden), rows as u32, 1),
        block: (BLOCK, 1, 1),
        args: [x, summaries, hidden as u64, slot as u64, stride as u64],
    }
}

/// `epilogue_residual_add`: `out = residual + delta` over `rows` rows of `width` f32, rounded once
/// (`out` may alias either input).
#[must_use]
pub const fn residual_add(
    (residual, delta, out): (u64, u64, u64),
    width: usize,
    rows: usize,
) -> Call<5> {
    Call {
        grid: (flat_blocks(width), rows as u32, 1),
        block: (BLOCK, 1, 1),
        args: [residual, delta, out, rows as u64, width as u64],
    }
}

/// The relative attention's head geometry and its per-layer constants, as `relative_attn_prefill`
/// takes them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelativeGeometry {
    /// Query heads this rank holds.
    pub heads: usize,
    /// Key/value heads this rank holds.
    pub kv_heads: usize,
    /// One head's width.
    pub head_dim: usize,
    /// Relative dimensions a head.
    pub d_rel: usize,
    /// The L2 clip on queries and keys, 0 for none.
    pub qk_clip: f32,
    /// The L2 clip on the relative state, 0 for none.
    pub rel_clip: f32,
    /// Whether each value row is RMS-normalised before the mix.
    pub value_norm: bool,
    /// The value norm's epsilon.
    pub eps: f32,
}

/// `epilogue_kv_store` (the relative stack's image): `rows` f32 key and value rows, `width`
/// floats each, rounded into the BF16 caches at slot `position + row` (modulo `cache_rows` on a
/// ring, absolute when it is 0).
#[must_use]
pub const fn kv_store(
    (key, value, key_cache, value_cache): (u64, u64, u64, u64),
    (rows, position): (usize, usize),
    (width, cache_rows): (usize, usize),
) -> Call<8> {
    Call {
        grid: (flat_blocks(width), rows as u32, 1),
        block: (BLOCK, 1, 1),
        args: [
            key,
            value,
            key_cache,
            value_cache,
            rows as u64,
            position as u64,
            width as u64,
            cache_rows as u64,
        ],
    }
}

/// `relative_attn_prefill`: a warp a (query head, row), the exact walk. `q` and `gate` are
/// `[rows][heads][head_dim]` f32, `rel` `[rows][heads][d_rel]` f32, `sink` `[rows][heads]` f32,
/// the caches `[slots][kv_heads][head_dim]` BF16, `bank` the layer's `[d_rel][rel_extent]` BF16,
/// `q_scale` `[heads][head_dim]` and `rel_scale` `[heads][d_rel]` f32 (no key scale: the release
/// has none), into `out` `[rows][heads][head_dim]` BF16. Row `r` sits at `first_position + r`
/// and reads back `window` positions (0: all of them) through a ring of `cache_rows` (0: linear);
/// `taus` is `[rows]` f32 or 0 for `tau` on every row.
#[must_use]
pub fn relative_attention(
    (q, gate, keys, values): (u64, u64, u64, u64),
    (rel, bank, sink, q_scale, rel_scale, out): (u64, u64, u64, u64, u64, u64),
    geometry: RelativeGeometry,
    (rows, first_position, window, cache_rows, rel_extent): (usize, usize, usize, usize, usize),
    (tau, taus): (f32, u64),
) -> Call<27> {
    let RelativeGeometry {
        heads,
        kv_heads,
        head_dim,
        d_rel,
        qk_clip,
        rel_clip,
        value_norm,
        eps,
    } = geometry;
    Call {
        grid: (heads as u32, rows as u32, 1),
        block: (32, 1, 1),
        args: [
            q,
            gate,
            keys,
            values,
            rel,
            bank,
            sink,
            q_scale,
            0,
            rel_scale,
            out,
            heads as u64,
            kv_heads as u64,
            head_dim as u64,
            (heads / kv_heads.max(1)) as u64,
            rows as u64,
            first_position as u64,
            window as u64,
            cache_rows as u64,
            rel_extent as u64,
            d_rel as u64,
            u64::from(qk_clip.to_bits()),
            u64::from(rel_clip.to_bits()),
            u64::from(tau.to_bits()),
            u64::from(value_norm),
            u64::from(eps.to_bits()),
            taus,
        ],
    }
}

/// `epilogue_position_taus`: the log-scaled temperature of each of `rows` rows at `position`
/// onward, `1 + alpha * ln(max((position + row + 1) / floor, 1))`, into `taus` (`[rows]` f32).
#[must_use]
pub const fn position_taus(
    taus: u64,
    (rows, position): (usize, usize),
    (floor, alpha): (f32, f32),
) -> Call<5> {
    Call {
        grid: (flat_blocks(rows), 1, 1),
        block: (BLOCK, 1, 1),
        args: [
            taus,
            rows as u64,
            position as u64,
            floor.to_bits() as u64,
            alpha.to_bits() as u64,
        ],
    }
}

/// The noise a rows head scores with: the uniform temperature's bits, seed and first position,
/// the shard's first id and the per-row words (0 for none), as `opt_rows_lm_head` takes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadNoise {
    /// The uniform inverse temperature's f32 bits (0: greedy).
    pub inv_t: u64,
    /// The uniform seed.
    pub seed: u64,
    /// Row 0's position.
    pub position: u64,
    /// This shard's first vocabulary id.
    pub id_base: u64,
    /// `[rows][4]` u32 `{inv_t bits, position, seed low, seed high}`, or 0.
    pub row_params: u64,
}

/// `epilogue_logit_softcap_scores`: `rows` rows of a shard's `vocab` f32 logits capped at `cap`
/// (0: none) and cut at the unpadded vocabulary `scored` in place, with each `chunk_entries`
/// chunk's best score and entry into `block_max` / `block_arg` (`[rows][chunks]`).
#[must_use]
pub const fn logit_softcap_scores(
    (logits, block_max, block_arg): (u64, u64, u64),
    (rows, vocab, chunk_entries): (usize, usize, usize),
    (scored, cap): (usize, f32),
    noise: HeadNoise,
) -> Call<12> {
    Call {
        grid: (rows as u32, vocab.div_ceil(chunk_entries) as u32, 1),
        block: (BLOCK, 1, 1),
        args: [
            logits,
            block_max,
            block_arg,
            vocab as u64,
            chunk_entries as u64,
            scored as u64,
            cap.to_bits() as u64,
            noise.inv_t,
            noise.seed,
            noise.position,
            noise.id_base,
            noise.row_params,
        ],
    }
}

/// `epilogue_widen_f32`: `count` BF16 values widened to f32, exactly.
#[must_use]
pub const fn widen_f32(src: u64, dst: u64, count: usize) -> Call<3> {
    Call {
        grid: (flat_blocks(count), 1, 1),
        block: (BLOCK, 1, 1),
        args: [src, dst, count as u64],
    }
}

/// `relative_typed_rows`: `rows` x `heads` runs of `width` f32 values at `data`
/// (`[rows][heads][width]`), typed in place: rounded to BF16 first when `round_in`, times the
/// learned gains `scale` (`[heads][width]`, 0 for none), then an unweighted RMSNorm at `eps`
/// (`norm`) or the L2 clip at `clip` and the row's tau (`taus` `[rows]`, 0 for `tau` on every
/// row), each result rounded to BF16.
#[must_use]
pub const fn relative_typed_rows(
    (data, scale, taus): (u64, u64, u64),
    (rows, heads, width): (usize, usize, usize),
    (tau, clip, eps): (f32, f32, f32),
    (round_in, norm): (bool, bool),
) -> Call<11> {
    Call {
        grid: (heads as u32, rows as u32, 1),
        block: (32, 1, 1),
        args: [
            data,
            scale,
            taus,
            tau.to_bits() as u64,
            clip.to_bits() as u64,
            eps.to_bits() as u64,
            rows as u64,
            heads as u64,
            width as u64,
            round_in as u64,
            norm as u64,
        ],
    }
}

/// `relative_gate_rows`: `count` BF16 attention outputs at `attended` times the sigmoid of their
/// f32 `gate`, rounded to BF16 and widened into `out` (f32).
#[must_use]
pub const fn relative_gate_rows(attended: u64, gate: u64, out: u64, count: usize) -> Call<4> {
    Call {
        grid: (flat_blocks(count), 1, 1),
        block: (BLOCK, 1, 1),
        args: [attended, gate, out, count as u64],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen's `get_rope_index` for one prompt, written as the reference reads: text runs count
    /// on from the last position, an image's placeholders sit at (st, st + row, st + column) and
    /// the text after resumes at st + max(rows, columns).
    fn rope_index(slots: usize, images: &[MropeImage]) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        let mut next = 0usize;
        let mut slot = 0usize;
        for image in images {
            while slot < image.first {
                out.push((next, next, next));
                next += 1;
                slot += 1;
            }
            let st = next;
            for index in 0..image.rows * image.columns {
                out.push((st, st + index / image.columns, st + index % image.columns));
            }
            slot += image.rows * image.columns;
            next = st + image.rows.max(image.columns);
        }
        while slot < slots {
            out.push((next, next, next));
            next += 1;
            slot += 1;
        }
        out
    }

    #[test]
    fn the_rotary_table_turns_every_slot_where_get_rope_index_does() {
        let cases: [&[MropeImage]; 4] = [
            &[],
            &[MropeImage {
                first: 5,
                rows: 3,
                columns: 7,
            }],
            &[
                MropeImage {
                    first: 1,
                    rows: 8,
                    columns: 2,
                },
                MropeImage {
                    first: 19,
                    rows: 4,
                    columns: 4,
                },
            ],
            &[
                MropeImage {
                    first: 3,
                    rows: 2,
                    columns: 2,
                },
                MropeImage {
                    first: 7,
                    rows: 1,
                    columns: 5,
                },
                MropeImage {
                    first: 40,
                    rows: 6,
                    columns: 3,
                },
            ],
        ];
        for images in cases {
            let words = mrope_words(images).unwrap();
            for (slot, want) in rope_index(80, images).into_iter().enumerate() {
                assert_eq!(
                    mrope_position(slot, &words),
                    want,
                    "slot {slot} of {images:?}"
                );
            }
        }
        let overlap = [
            MropeImage {
                first: 3,
                rows: 2,
                columns: 2,
            },
            MropeImage {
                first: 5,
                rows: 1,
                columns: 1,
            },
        ];
        assert!(
            mrope_words(&overlap)
                .unwrap_err()
                .contains("inside the one before")
        );
    }

    #[test]
    fn the_attention_and_projection_calls_are_the_arms_old_lists() {
        // Qwen's row GEMV (device.rs), one row and a batch.
        assert_eq!(
            gemv_bf16(1, 2, 3, (100, 64), 1),
            Call {
                grid: (13, 1, 1),
                block: (256, 1, 1),
                args: [1, 2, 3, 100, 64, 1],
            }
        );
        assert_eq!(gemv_bf16(1, 2, 3, (100, 64), 4).grid, (7, 1, 1));
        // Qwen's head deinterleave (blocks.rs).
        assert_eq!(
            deinterleave(1, (2, 3), (16, 256), 5),
            Call {
                grid: (16, 5, 1),
                block: (256, 1, 1),
                args: [1, 2, 3, 16, 256],
            }
        );
        // Qwen's full attention (blocks.rs) at a position past one split.
        let attention = FullAttention {
            query: 1,
            keys: 2,
            values: 3,
            partials: 4,
            position: 300,
            rows: 7,
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
        };
        assert_eq!(
            attention.call(),
            Call {
                grid: (16, 7, 2),
                block: (256, 1, 1),
                args: [1, 2, 3, 4, 300, 16, 2, 256, 8],
            }
        );
        assert_eq!(
            attention.combine(5, 6),
            Call {
                grid: (16, 7, 1),
                block: (256, 1, 1),
                args: [4, 5, 6, 300, 16, 256],
            }
        );
        assert_eq!(full_attention_splits(0), 1);
        assert_eq!(full_attention_splits(256), 1);
        assert_eq!(full_attention_splits(257), 2);
        assert_eq!(full_attention_splits(1 << 20), 16);
        assert_eq!(FullAttention::partial_floats(2, 3, 4), 2 * 3 * 16 * 6);
    }

    #[test]
    fn the_calls_are_the_arms_old_lists() {
        let eps = 1e-6f32;
        let bits = u64::from(eps.to_bits());
        // Qwen's `norm` (device.rs): a per-head, zero-centred norm of four rows.
        let norm = RmsNorm::new(1, 2, 3, 512, eps)
            .zero_centred(true)
            .groups(128, true);
        assert_eq!(
            norm.call(4),
            Call {
                grid: (16, 1, 1),
                block: (256, 1, 1),
                args: [1, 2, 3, 512, 128, bits, 1, 1],
            }
        );
        // GLM's and Inkling's strided rows (`norm_rows`).
        assert_eq!(
            RmsNorm::new(1, 2, 3, 64, eps).rows_call(5, 96, 128),
            Call {
                grid: (1, 5, 1),
                block: (256, 1, 1),
                args: [1, 2, 3, 64, 64, bits, 0, 0, 96, 128],
            }
        );
        // Qwen's query rotary (blocks.rs).
        let rope = Rope {
            rows: 7,
            heads: 16,
            head_dim: 256,
            rotary: 64,
            position: 40,
            theta: 1e7,
            row_stride: 4096,
            tokens: 3,
        };
        assert_eq!(
            rope.call(),
            Call {
                grid: (16, 3, 1),
                block: (128, 1, 1),
                args: [7, 256, 64, 40, u64::from(1e7f32.to_bits()), 4096, 3, 0],
            }
        );
        assert_eq!(
            rope.typed_call(true).args[7],
            1,
            "a typed rotary says so last"
        );
        assert_eq!(add(1, 2, 513).grid, (3, 1, 1));
        assert_eq!(add(1, 2, 0).grid, (1, 1, 1), "an empty launch is one block");
        assert_eq!(swiglu(1, 2, 2, 300).args, [1, 2, 2, 300]);
        assert_eq!(cache_bf16(1, 2, 256).grid, (1, 1, 1));
        assert_eq!(
            cache_rows_bf16((1, 128), (2, 640), 128, 9),
            Call {
                grid: (1, 9, 1),
                block: (256, 1, 1),
                args: [1, 2, 128, 128, 640],
            }
        );
        assert_eq!(
            embed(1, 2, 42, (2048, 8192)),
            Call {
                grid: (32, 1, 1),
                block: (256, 1, 1),
                args: [1, 2, 42, 2048, 8192, 0],
            }
        );
        assert_eq!(
            embed_rows(1, 2, 9, (2048, 2048), 4),
            Call {
                grid: (8, 4, 1),
                block: (256, 1, 1),
                args: [1, 2, 0, 2048, 2048, 9],
            }
        );
    }
}
