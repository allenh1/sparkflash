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

//! The projection of a release whose FP8 linears quantise their own input: E4M3 weights on
//! 128 x 128 tiles with an f32 inverse scale a tile, or BF16 rows, multiplied by f32 rows.
//!
//! The release's dynamic activation scheme (`quantization_config.activation_scheme = dynamic`)
//! quantises each input row per 128 columns at `amax / 448` before an FP8 linear multiplies it.
//! The bodies here read that activation, so they are the ones such a linear can run on:
//!
//! * up to [GEMV_GROUP_ROWS] rows, the tiled row GEMV (`token_gemv_tiled_e4m3_block`, which
//!   quantises a row as it reads it, and `token_gemv_tiled_bf16_parts`): the decode path, whose
//!   bits a verified row is defined by, a group of [GEMV_MAX_BATCH] rows a z-block. A BF16
//!   matrix's takes the tensor cores (`token_gemv_tiled_bf16_mma_n{1,2,4}`, [MMA_GROUP_ROWS]
//!   rows a z-block, each weight read once for the group) unless `decode.tensor_cores = false`,
//!   and so does an E4M3 matrix's whose input the release does not quantise
//!   (`token_gemv_tiled_e4m3_block_mma_n{1,2,4}`, the codes staged as the BF16 of their values);
//! * more rows, the bulk tiles: the rows quantised once (`block_quantise_rows`) into an E4M3 x
//!   E4M3 MMA that folds each block's sum by its two scales (`block_prefill_q8_mma`), and a BF16
//!   weight on the wide tile ([WideTile]) or the skinny kernels, else the row GEMV.
//!
//! The release's prefill activation ([TiledActivation]) picks the bulk FP8 body: the quantised
//! MMA, or the f32 input split into a BF16 head and remainder (`block_prefill_fp8b128_mma`), or
//! the head alone. An `exact` projection keeps the row GEMV's bits past [GEMV_MAX_BATCH] rows,
//! a BF16 part `block_prefill_exact_bf16` covers taking that body (the same floats).
//!
//! A `held` projection rounds its outputs to BF16 in place afterwards: the producer's module
//! returns them in BF16, and a reader that does not round on its own read takes them so.
//!
//! [TiledProjection::quantise_weight] makes the block-scaled E4M3 form of a BF16 matrix on the
//! device, for a reader that may trade its weights' precision for half their bytes (a drafter).
//!
//! These are GLM-5.3-Flash's bodies, moved here from its arm with their arguments unchanged.

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr};
use sparkflash_kernels::images::Image;
use sparkflash_model::backend::BackendError;

use crate::gemv::{
    GEMV_MAX_BATCH, TILED_GEMV_BLOCKS, TILED_GEMV_PARTIALS, TILED_GEMV_ROUND,
    tiled_gemv_e4m3_splits, tiled_gemv_splits,
};
use crate::plan::Precision;
use crate::projection::{Fp8Tile, Route, WIDE_SHARED, WidePolicy, WideTile, fp8_tile_fits};
use crate::roles::{Bound, KernelTable, Launcher};

/// The error code of the tiled projection's refusals.
const TILED: &str = "tiled projection";

/// The most rows one grouped GEMV launch takes.
pub const GEMV_GROUP_ROWS: usize = 512;
/// The groups of [GEMV_MAX_BATCH] rows a grouped GEMV launch holds partials and counters for.
pub const GEMV_GROUPS: usize = GEMV_GROUP_ROWS / GEMV_MAX_BATCH;
/// The rows of a tiled GEMV's tile.
const TILE_ROWS: usize = 32;
/// The tokens one z-block of the tensor-core row GEMV takes (`TGM_GROUP`).
pub const MMA_GROUP_ROWS: usize = 32;
/// The most rows a launch takes over a matrix's packed copy ([TiledProjection::packed_rows]):
/// one z-block, whose tokens share one read of the weight.
pub const PACKED_MMA_ROWS: usize = MMA_GROUP_ROWS;
/// The side of a block-scaled FP8 tile, and of an activation's quantised block.
pub const FP8_BLOCK: usize = 128;
/// BLOCK_Q8_SHARED: the q8 GEMM's cp.async stages and a column tile's weight scales.
const Q8_SHARED: u32 = 68_608;
/// GLM_Q8_BLOCKS: the widest inner, in 128-column blocks, the q8 GEMM holds the scales of.
const Q8_MAX_INNER: usize = 128 * FP8_BLOCK;
/// The exact BF16 body's outputs, rows and threads a block.
const EXACT_OUTS: usize = 32;
const EXACT_ROWS: usize = 32;
const EXACT_THREADS: u32 = 128;
/// The threads of every other launch here.
const BLOCK: u32 = 256;

/// How a bulk projection reads its f32 input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TiledActivation {
    /// The release's dynamic E4M3 codes into an E4M3 x E4M3 MMA (an FP8 weight's input), a BF16
    /// weight's as [Self::Split]: the default for a release whose linears quantise their input.
    Fp8,
    /// Each value as a BF16 head and remainder, two MMA chains: the default otherwise.
    Split,
    /// The BF16 head alone, one chain.
    Bf16,
}

/// One linear the tiled projection multiplies by: `rows x columns`, BF16 (`scales` absent) or
/// E4M3 with its f32 128 x 128 inverse scales, in up to four fused parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiledMatrix {
    /// The values: two bytes each for BF16, one for E4M3, row-major.
    pub weight: Deviceptr,
    /// The E4M3 matrix's `[ceil(rows / 128)][columns / 128]` f32 inverse scales.
    pub scales: Option<Deviceptr>,
    /// Output rows.
    pub rows: usize,
    /// Inner columns.
    pub columns: usize,
    /// The first rows of the second, third and fourth parts (`rows` for a part that is absent).
    pub parts: [usize; 3],
    /// A packed copy of a BF16 matrix's rows ([crate::packed]) beside them: its four tiled
    /// planes. The row GEMV reads it where it has a packed reader, and the BF16 rows stay for
    /// every other body; the bits are the BF16 rows' either way.
    pub packed: Option<[u64; 4]>,
}

impl TiledMatrix {
    /// A one-part matrix.
    #[must_use]
    pub const fn whole(
        weight: Deviceptr,
        scales: Option<Deviceptr>,
        rows: usize,
        columns: usize,
    ) -> Self {
        Self {
            weight,
            scales,
            rows,
            columns,
            parts: [rows; 3],
            packed: None,
        }
    }

    const fn element(&self) -> usize {
        if self.scales.is_some() { 1 } else { 2 }
    }

    /// Part `first..end`'s rows as a one-part matrix.
    fn part(&self, first: usize, end: usize) -> Self {
        let scales = self
            .scales
            .map(|scales| scales.offset((first / FP8_BLOCK) * (self.columns / FP8_BLOCK) * 4));
        Self::whole(
            self.weight.offset(first * self.columns * self.element()),
            scales,
            end - first,
            self.columns,
        )
    }

    /// Each non-empty part's first and end rows.
    fn spans(&self) -> impl Iterator<Item = (usize, usize)> {
        let starts = [0, self.parts[0], self.parts[1], self.parts[2], self.rows];
        (0..4)
            .map(move |part| (starts[part], starts[part + 1]))
            .filter(|(first, end)| end > first)
    }
}

/// The device scratch one rank's tiled projections share.
#[derive(Debug, Clone, Copy)]
pub struct TiledScratch {
    /// The GEMV's split partials: [TiledScratch::gemv_bytes].
    pub partials: Deviceptr,
    /// The GEMV's tile counters, zeroed once: [TiledScratch::gemv_bytes].
    pub counters: Deviceptr,
    /// A bulk input's E4M3 codes, one byte a value.
    pub codes: Deviceptr,
    /// Their scales, one f32 a 128-column block.
    pub code_scales: Deviceptr,
    /// The most values the codes hold.
    pub code_capacity: usize,
}

impl TiledScratch {
    /// The bytes of the partials and of the counters.
    #[must_use]
    pub const fn gemv_bytes() -> (usize, usize) {
        (
            TILED_GEMV_PARTIALS * GEMV_GROUPS * 4,
            TILED_GEMV_BLOCKS * GEMV_GROUPS * 4,
        )
    }

    /// The bytes of the codes and of their scales for `values` values.
    #[must_use]
    pub const fn code_bytes(values: usize) -> (usize, usize) {
        (values, values / FP8_BLOCK * 4)
    }
}

/// The tiled projection's kernels, loaded at open.
#[derive(Debug, Clone, Copy)]
pub struct TiledProjection {
    /// `token_gemv_tiled_bf16_parts`, `token_gemv_tiled_e4m3_block`, `token_gemv_tiled_packed_parts`.
    gemv: [Bound; 3],
    /// `token_gemv_tiled_bf16_mma_n{1,2,4}`: a BF16 matrix's row GEMV on the tensor cores, absent
    /// under `decode.tensor_cores = false`.
    mma: Option<[Bound; 3]>,
    /// `token_gemv_tiled_e4m3_block_mma_n{1,2,4}`: an E4M3 matrix's, for an input the release
    /// does not quantise; absent with [Self::mma].
    mma_fp8: Option<[Bound; 3]>,
    /// `token_gemv_tiled_packed_mma_n{1,2,4}`: [Self::mma] over a matrix's packed copy, the same
    /// bits from three quarters of the bytes; absent with [Self::mma].
    mma_packed: Option<[Bound; 3]>,
    /// `token_quantise_e4m3_blocks`: a BF16 matrix to that form.
    blocks: Bound,
    /// `block_quantise_rows`, `block_prefill_fp8b128_mma(_bf16a)`, `block_prefill_exact_bf16`.
    prefill: [Bound; 4],
    /// `block_prefill_fp8b128_mma(_bf16a)_held`: the two FP8 bodies rounding on their store.
    fp8_held: [Bound; 2],
    /// `block_prefill_skinny_bf16_1..4`: eight output columns a step.
    skinny: [Bound; 4],
    /// `block_prefill_skinny_bf16_a16_{1,2,3,4}`: the skinny bodies over BF16-word rows.
    skinny16: [Bound; 4],
    /// `block_prefill_q8_mma`, `block_prefill_bf16_wide(_bf16a)`, then the same three rounding
    /// on their store (`_held`), then the two wide bodies storing the low-rank mix (`_mix`), then
    /// the BF16-activation one storing it over BF16-word normed rows (`_bf16a_mix16`) and the
    /// BF16-activation tile over BF16-word rows (`_a16`).
    shared: [Bound; 10],
    /// `draft_round`: values rounded to BF16 in place.
    hold: Bound,
    /// Whether the release quantises its FP8 linears' input.
    quantise: bool,
    /// The bulk input's reading.
    activation: TiledActivation,
}

impl TiledProjection {
    /// The row GEMVs.
    pub const GEMV: KernelTable<3> = KernelTable {
        image: Image::Decode,
        symbols: [
            ("token_gemv_tiled_bf16_parts", Precision::Bf16),
            ("token_gemv_tiled_e4m3_block", Precision::Fp8E4M3),
            ("token_gemv_tiled_packed_parts", Precision::Bf16),
        ],
    };

    /// The BF16 row GEMV's tensor-core forms, by n8 tiles of tokens: one, two and four.
    pub const MMA: KernelTable<3> = KernelTable {
        image: Image::Decode,
        symbols: [
            ("token_gemv_tiled_bf16_mma_n1", Precision::Bf16),
            ("token_gemv_tiled_bf16_mma_n2", Precision::Bf16),
            ("token_gemv_tiled_bf16_mma_n4", Precision::Bf16),
        ],
    };

    /// The E4M3 row GEMV's tensor-core forms, as [Self::MMA].
    pub const MMA_FP8: KernelTable<3> = KernelTable {
        image: Image::Decode,
        symbols: [
            ("token_gemv_tiled_e4m3_block_mma_n1", Precision::Fp8E4M3),
            ("token_gemv_tiled_e4m3_block_mma_n2", Precision::Fp8E4M3),
            ("token_gemv_tiled_e4m3_block_mma_n4", Precision::Fp8E4M3),
        ],
    };

    /// The BF16 row GEMV's tensor-core forms over the packed form, as [Self::MMA].
    pub const MMA_PACKED: KernelTable<3> = KernelTable {
        image: Image::Decode,
        symbols: [
            ("token_gemv_tiled_packed_mma_n1", Precision::Bf16),
            ("token_gemv_tiled_packed_mma_n2", Precision::Bf16),
            ("token_gemv_tiled_packed_mma_n4", Precision::Bf16),
        ],
    };

    /// The weight quantiser ([Self::quantise_weight]).
    pub const BLOCKS: KernelTable<1> = KernelTable {
        image: Image::Decode,
        symbols: [("token_quantise_e4m3_blocks", Precision::Bf16)],
    };

    /// The bulk bodies without a shared-memory reservation.
    pub const PREFILL: KernelTable<10> = KernelTable {
        image: Image::BlockPrefill,
        symbols: [
            ("block_quantise_rows", Precision::F32),
            ("block_prefill_fp8b128_mma", Precision::Fp8E4M3),
            ("block_prefill_fp8b128_mma_bf16a", Precision::Fp8E4M3),
            ("block_prefill_exact_bf16", Precision::Bf16),
            ("block_prefill_skinny_bf16_1", Precision::Bf16),
            ("block_prefill_skinny_bf16_2", Precision::Bf16),
            ("block_prefill_skinny_bf16_3", Precision::Bf16),
            ("block_prefill_skinny_bf16_4", Precision::Bf16),
            ("block_prefill_fp8b128_mma_held", Precision::Fp8E4M3),
            ("block_prefill_fp8b128_mma_bf16a_held", Precision::Fp8E4M3),
        ],
    };

    /// The skinny bodies over BF16-word rows ([Self::project_bf16_rows]).
    pub const SKINNY_A16: KernelTable<4> = KernelTable {
        image: Image::BlockPrefill,
        symbols: [
            ("block_prefill_skinny_bf16_a16_1", Precision::Bf16),
            ("block_prefill_skinny_bf16_a16_2", Precision::Bf16),
            ("block_prefill_skinny_bf16_a16_3", Precision::Bf16),
            ("block_prefill_skinny_bf16_a16_4", Precision::Bf16),
        ],
    };

    /// The rounding a held projection takes.
    pub const HOLD: KernelTable<1> = KernelTable {
        image: Image::RelativeStack,
        symbols: [("draft_round", Precision::F32)],
    };

    /// The bodies loaded with a shared-memory reservation: symbol, arithmetic, bytes.
    const SHARED: [(&'static str, Precision, u32); 10] = [
        ("block_prefill_q8_mma", Precision::Fp8E4M3, Q8_SHARED),
        ("block_prefill_bf16_wide", Precision::Bf16, WIDE_SHARED),
        (
            "block_prefill_bf16_wide_bf16a",
            Precision::Bf16,
            WIDE_SHARED,
        ),
        ("block_prefill_q8_mma_held", Precision::Fp8E4M3, Q8_SHARED),
        ("block_prefill_bf16_wide_held", Precision::Bf16, WIDE_SHARED),
        (
            "block_prefill_bf16_wide_bf16a_held",
            Precision::Bf16,
            WIDE_SHARED,
        ),
        ("block_prefill_bf16_wide_mix", Precision::Bf16, WIDE_SHARED),
        (
            "block_prefill_bf16_wide_bf16a_mix",
            Precision::Bf16,
            WIDE_SHARED,
        ),
        (
            "block_prefill_bf16_wide_bf16a_mix16",
            Precision::Bf16,
            WIDE_SHARED,
        ),
        ("block_prefill_bf16_wide_a16", Precision::Bf16, WIDE_SHARED),
    ];

    /// Loads the kernels. `quantise` is the release's dynamic activation scheme; an
    /// [TiledActivation::Fp8] reading of a release without one is refused by name.
    ///
    /// # Errors
    /// That refusal, an image this build does not embed, or a symbol it does not export.
    pub fn open(cuda: &Cuda, quantise: bool, activation: TiledActivation) -> Result<Self, String> {
        if activation == TiledActivation::Fp8 && !quantise {
            return Err(
                "prefill.activation=fp8 quantises activations this release does not; take split \
                 or bf16"
                    .to_owned(),
            );
        }
        let gemv = Self::GEMV.load(cuda)?;
        // The decode rows take the tensor cores unless the profile turns them off.
        let (mma, mma_fp8, mma_packed) =
            if sparkflash_model::active_profile().decode.tensor_cores == Some(false) {
                (None, None, None)
            } else {
                (
                    Some(Self::MMA.load(cuda)?),
                    Some(Self::MMA_FP8.load(cuda)?),
                    Some(Self::MMA_PACKED.load(cuda)?),
                )
            };
        let [blocks] = Self::BLOCKS.load(cuda)?;
        let [
            quantiser,
            fp8,
            fp8_bf16a,
            exact,
            s1,
            s2,
            s3,
            s4,
            fp8_held,
            fp8_bf16a_held,
        ] = Self::PREFILL.load(cuda)?;
        let image = Image::BlockPrefill;
        let mut shared = Vec::with_capacity(Self::SHARED.len());
        for (symbol, precision, bytes) in Self::SHARED {
            shared.push(Bound::shared(
                cuda,
                image,
                image.bytes(),
                symbol,
                precision,
                bytes,
            )?);
        }
        let [hold] = Self::HOLD.load(cuda)?;
        let skinny16 = Self::SKINNY_A16.load(cuda)?;
        Ok(Self {
            gemv,
            mma,
            mma_fp8,
            mma_packed,
            blocks,
            prefill: [quantiser, fp8, fp8_bf16a, exact],
            fp8_held: [fp8_held, fp8_bf16a_held],
            skinny: [s1, s2, s3, s4],
            skinny16,
            shared: [
                shared[0], shared[1], shared[2], shared[3], shared[4], shared[5], shared[6],
                shared[7], shared[8], shared[9],
            ],
            hold,
            quantise,
            activation,
        })
    }

    /// The default reading for a release: [TiledActivation::Fp8] when it quantises, else
    /// [TiledActivation::Split].
    #[must_use]
    pub const fn default_activation(quantise: bool) -> TiledActivation {
        if quantise {
            TiledActivation::Fp8
        } else {
            TiledActivation::Split
        }
    }

    /// `output[rows][matrix.rows] = input[rows][matrix.columns] x matrixᵀ`, both f32, through
    /// `scratch`: the row GEMV up to [GEMV_MAX_BATCH] rows, the bulk tiles past that (the row
    /// GEMV's bits when `exact`), then rounded to BF16 in place when `held`: by the bulk kernel
    /// or the tensor-core row GEMV on its store, or by the rounding pass after the other row
    /// GEMVs (the same bits).
    ///
    /// # Errors
    /// An input that is not 16-byte aligned, a bulk input the scratch cannot quantise, or the
    /// driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn project<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        scratch: &TiledScratch,
        matrix: &TiledMatrix,
        (input, output): (Deviceptr, Deviceptr),
        rows: usize,
        (exact, held): (bool, bool),
    ) -> Result<(), BackendError> {
        if !input.0.is_multiple_of(16) {
            return Err(refusal(
                "a tiled projection's input is not 16-byte aligned; its reads would be torn",
            ));
        }
        if rows <= GEMV_MAX_BATCH {
            self.gemv_held(cx, scratch, matrix, (input, output), rows, held)
        } else if exact {
            self.exact(cx, scratch, matrix, (input, output), rows, held)
        } else {
            self.bulk(cx, scratch, matrix, (input, output), rows, held)
        }
    }

    /// The low-rank mix's up projection and its typed mix in one launch, where [Self::project]
    /// would run it on the wide tile: `matrix` is the up weight with each column's four streams'
    /// rows interleaved (row `4 * column + stream`), `input` the bottleneck rows, `normed` the
    /// streams' normed rows (`[rows][4][matrix.rows / 4]`), and `mixed` takes the mix
    /// (`[rows][matrix.rows / 4]`), `token_hyper_mix`'s typed bits over the sums
    /// [Self::project] would have written. Returns false, launching nothing, where the
    /// projection would take another body (few rows, an exact or held projection, a scaled
    /// matrix or another tile), so the caller projects and mixes apart.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn project_mix<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        matrix: &TiledMatrix,
        (input, normed, mixed): (Deviceptr, Deviceptr, Deviceptr),
        rows: usize,
        (exact, held): (bool, bool),
    ) -> Result<bool, BackendError> {
        if exact
            || held
            || rows <= GEMV_MAX_BATCH
            || matrix.scales.is_some()
            || matrix.parts != [matrix.rows; 3]
            || !matrix.rows.is_multiple_of(4)
            || !input.0.is_multiple_of(16)
            || WidePolicy::GLM.bulk(matrix.rows, matrix.columns, rows) != Route::Wide
        {
            return Ok(false);
        }
        let kernel = if self.activation == TiledActivation::Bf16 {
            self.shared[7]
        } else {
            self.shared[6]
        };
        let tile = WideTile::call(
            matrix.weight.0,
            input.0,
            mixed.0,
            matrix.rows,
            matrix.columns,
            rows,
        )
        .map_err(refusal)?;
        let mut args = tile.args.to_vec();
        args.push(normed.0);
        cx.launch(kernel, (tile.grid, (tile.block.0, 1, 1)), &args)?;
        Ok(true)
    }

    /// Whether [Self::project_mix16] takes `matrix` over `rows` rows: where [Self::project_mix]
    /// would, on a BF16-activation reading.
    #[must_use]
    pub fn takes_mix16(
        &self,
        matrix: &TiledMatrix,
        rows: usize,
        (exact, held): (bool, bool),
    ) -> bool {
        self.activation == TiledActivation::Bf16
            && !exact
            && !held
            && rows > GEMV_MAX_BATCH
            && matrix.scales.is_none()
            && matrix.parts == [matrix.rows; 3]
            && matrix.rows.is_multiple_of(4)
            && WidePolicy::GLM.bulk(matrix.rows, matrix.columns, rows) == Route::Wide
    }

    /// [Self::project_mix] over normed rows stored as BF16 words (`[rows][4][matrix.rows / 4]`),
    /// the f32 rows' bits.
    ///
    /// # Errors
    /// A projection [Self::takes_mix16] refuses, an input that is not 16-byte aligned, or the
    /// driver's refusal.
    pub fn project_mix16<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        matrix: &TiledMatrix,
        (input, normed, mixed): (Deviceptr, Deviceptr, Deviceptr),
        rows: usize,
        (exact, held): (bool, bool),
    ) -> Result<(), BackendError> {
        if !self.takes_mix16(matrix, rows, (exact, held)) || !input.0.is_multiple_of(16) {
            return Err(refusal(format!(
                "the mix over BF16 normed rows takes a whole, unscaled, unheld BF16-activation wide \
                 projection, not {} x {} over {rows} rows",
                matrix.rows, matrix.columns
            )));
        }
        let tile = WideTile::call(
            matrix.weight.0,
            input.0,
            mixed.0,
            matrix.rows,
            matrix.columns,
            rows,
        )
        .map_err(refusal)?;
        let mut args = tile.args.to_vec();
        args.push(normed.0);
        cx.launch(self.shared[8], (tile.grid, (tile.block.0, 1, 1)), &args)
    }

    /// Whether [Self::project_bf16_rows] takes `matrix` over `rows` rows: a whole, unscaled
    /// matrix on the bulk wide tile (unheld) or the skinny body, on a BF16-activation reading.
    #[must_use]
    pub fn takes_bf16_rows(
        &self,
        matrix: &TiledMatrix,
        rows: usize,
        (exact, held): (bool, bool),
    ) -> bool {
        self.activation == TiledActivation::Bf16
            && !exact
            && rows > GEMV_MAX_BATCH
            && matrix.scales.is_none()
            && matrix.parts == [matrix.rows; 3]
            && matrix.columns.is_multiple_of(8)
            && match WidePolicy::GLM.bulk(matrix.rows, matrix.columns, rows) {
                Route::Wide => !held,
                Route::Skinny => true,
                _ => false,
            }
    }

    /// [Self::project] over input rows stored as BF16 words (`[rows][matrix.columns]`), the
    /// bits of the f32 rows that hold the same values: the wide tile reads them as its
    /// fragments' heads, the skinny body widens them.
    ///
    /// # Errors
    /// A projection [Self::takes_bf16_rows] refuses, an input that is not 16-byte aligned, or
    /// the driver's refusal.
    pub fn project_bf16_rows<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        matrix: &TiledMatrix,
        (input, output): (Deviceptr, Deviceptr),
        rows: usize,
        (exact, held): (bool, bool),
    ) -> Result<(), BackendError> {
        if !self.takes_bf16_rows(matrix, rows, (exact, held)) || !input.0.is_multiple_of(16) {
            return Err(refusal(format!(
                "a projection over BF16 rows takes a whole, unscaled BF16-activation bulk \
                 projection, not {} x {} over {rows} rows",
                matrix.rows, matrix.columns
            )));
        }
        let columns = matrix.columns;
        if WidePolicy::GLM.bulk(matrix.rows, columns, rows) == Route::Wide {
            let tile = WideTile::call(
                matrix.weight.0,
                input.0,
                output.0,
                matrix.rows,
                columns,
                rows,
            )
            .map_err(refusal)?;
            return cx.launch(
                self.shared[9],
                (tile.grid, (tile.block.0, 1, 1)),
                &tile.args,
            );
        }
        cx.launch(
            self.skinny16[matrix.rows.div_ceil(8) - 1],
            ((rows.div_ceil(16) as u32, 1, 1), (BLOCK, 1, 1)),
            &[
                matrix.weight.0,
                input.0,
                output.0,
                matrix.rows as u64,
                columns as u64,
                rows as u64,
                u64::from(held),
            ],
        )
    }

    /// Rounds `count` f32 values at `values` to BF16 in place.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn hold<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        values: Deviceptr,
        count: usize,
    ) -> Result<(), BackendError> {
        crate::roles::round_bf16(cx, self.hold, values, count)
    }

    /// [Self::gemv] over one part's `rows` rows, its outputs rounded when `held`: on the
    /// tensor-core kernel's store, or by the pass after the other row GEMVs (the same bits).
    fn gemv_held<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        scratch: &TiledScratch,
        part: &TiledMatrix,
        (input, out): (Deviceptr, Deviceptr),
        rows: usize,
        held: bool,
    ) -> Result<(), BackendError> {
        let rounded = self.gemv(cx, scratch, part, (input, out), rows, held)?;
        if held && !rounded {
            self.hold(cx, out, rows * part.rows)?;
        }
        Ok(())
    }

    /// The loaded rounding kernel [Self::hold] launches, for a body that rounds its own values.
    #[must_use]
    pub const fn rounding(&self) -> Bound {
        self.hold
    }

    /// The tiled GEMV over up to [GEMV_GROUP_ROWS] rows a launch, a group of [GEMV_MAX_BATCH]
    /// rows a z-block, each the small launch's arithmetic. Returns whether the launches rounded
    /// their outputs to BF16 ([Self::gemv_launch]).
    fn gemv<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        scratch: &TiledScratch,
        matrix: &TiledMatrix,
        (input, output): (Deviceptr, Deviceptr),
        rows: usize,
        held: bool,
    ) -> Result<bool, BackendError> {
        let mut done = 0;
        let mut rounded = held;
        while done < rows {
            let count = GEMV_GROUP_ROWS.min(rows - done);
            rounded &= self.gemv_launch(
                cx,
                scratch,
                matrix,
                (
                    input.offset(done * matrix.columns * 4),
                    output.offset(done * matrix.rows * 4),
                ),
                count,
                held,
            )?;
            done += count;
        }
        Ok(rounded)
    }

    /// One launch of the row GEMV. Returns whether it rounded its outputs to BF16: the
    /// tensor-core kernel does on its store when `held`; the others leave a held output to the
    /// rounding pass ([Self::hold]).
    fn gemv_launch<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        scratch: &TiledScratch,
        matrix: &TiledMatrix,
        (input, output): (Deviceptr, Deviceptr),
        rows: usize,
        held: bool,
    ) -> Result<bool, BackendError> {
        let tiles = matrix.rows.div_ceil(TILE_ROWS);
        if let Some(kernel) = self.mma_kernel(matrix, rows) {
            let packed = self.packed_rows(matrix, rows);
            let mut args = match packed {
                Some(planes) => planes[..3].to_vec(),
                None => vec![matrix.weight.0],
            };
            args.extend(matrix.scales.map(|scales| scales.0));
            args.extend([
                input.0,
                output.0,
                matrix.rows as u64,
                matrix.columns as u64,
                rows as u64,
                scratch.partials.0,
                scratch.counters.0,
            ]);
            args.extend(matrix.parts.map(|start| start as u64));
            args.push(u64::from(held));
            args.extend(packed.map(|planes| planes[3]));
            cx.launch(
                kernel,
                (
                    (
                        tiles as u32,
                        tiled_gemv_splits(tiles, matrix.columns) as u32,
                        rows.div_ceil(MMA_GROUP_ROWS) as u32,
                    ),
                    (BLOCK, 1, 1),
                ),
                &args,
            )?;
            return Ok(held);
        }
        let (kernel, splits, mut args) = match (matrix.scales, matrix.packed) {
            (None, Some(planes)) => (
                self.gemv[2],
                tiled_gemv_splits(tiles, matrix.columns),
                planes[..3].to_vec(),
            ),
            (None, None) => (
                self.gemv[0],
                tiled_gemv_splits(tiles, matrix.columns),
                vec![matrix.weight.0],
            ),
            (Some(scales), _) => (
                self.gemv[1],
                tiled_gemv_e4m3_splits(tiles, matrix.columns),
                vec![matrix.weight.0, scales.0],
            ),
        };
        args.extend([
            input.0,
            output.0,
            matrix.rows as u64,
            matrix.columns as u64,
            rows as u64,
            scratch.partials.0,
            scratch.counters.0,
        ]);
        if matrix.scales.is_some() {
            args.push(u64::from(self.quantise));
        }
        args.extend(matrix.parts.map(|start| start as u64));
        if let (None, Some(planes)) = (matrix.scales, matrix.packed) {
            args.push(planes[3]);
        }
        let groups = rows.div_ceil(GEMV_MAX_BATCH) as u32;
        cx.launch(
            kernel,
            ((tiles as u32, splits as u32, groups), (BLOCK, 1, 1)),
            &args,
        )?;
        Ok(false)
    }

    /// The packed copy the tensor-core row GEMV reads for `rows` rows of `matrix`: a BF16
    /// matrix's, up to [PACKED_MMA_ROWS] rows. The row GEMV is bound by the weight's bytes there,
    /// and the packed kernel gives the BF16 one's bits from three quarters of them; past that the
    /// tiles are bound by their products and read the BF16 rows.
    fn packed_rows(&self, matrix: &TiledMatrix, rows: usize) -> Option<[u64; 4]> {
        self.mma_packed?;
        matrix
            .packed
            .filter(|_| matrix.scales.is_none() && rows <= PACKED_MMA_ROWS)
    }

    /// The tensor-core row GEMV for `rows` rows of `matrix`, when it takes them, under a profile
    /// that keeps `decode.tensor_cores` on: a BF16 matrix of whole 16-byte steps (over its packed
    /// copy where [Self::packed_rows] has it), or an E4M3 matrix of whole 128-column blocks whose
    /// parts start on a band of blocks, when the release does not quantise its input (the
    /// quantising row GEMV is the FMA one). The n8 tiles cover the launch's tokens, up to a
    /// group's 32.
    fn mma_kernel(&self, matrix: &TiledMatrix, rows: usize) -> Option<Bound> {
        if !matrix.weight.0.is_multiple_of(16) {
            return None;
        }
        let [n1, n2, n4] = if self.packed_rows(matrix, rows).is_some() {
            self.mma_packed?
        } else if matrix.scales.is_some() {
            let banded = |start: &usize| start.is_multiple_of(FP8_BLOCK) || *start == matrix.rows;
            if self.quantise
                || !matrix.columns.is_multiple_of(FP8_BLOCK)
                || !matrix.parts.iter().all(banded)
            {
                return None;
            }
            self.mma_fp8?
        } else {
            if !matrix.columns.is_multiple_of(8) {
                return None;
            }
            self.mma?
        };
        Some(match rows {
            0..=8 => n1,
            9..=16 => n2,
            _ => n4,
        })
    }

    /// This projection for a reader's own E4M3 copy of a BF16 matrix ([Self::quantise_weight]):
    /// the input is read as it is, whatever the release does before its own FP8 linears, so the
    /// copy's rows take the tensor cores ([Self::mma_kernel]). The copy is the reader's
    /// approximation (a drafter's head), never a matrix the release states as FP8.
    #[must_use]
    pub const fn unquantised(mut self) -> Self {
        self.quantise = false;
        self
    }

    /// Whether a row projection of an E4M3 matrix takes the tensor cores here
    /// ([Self::mma_kernel]): what makes an FP8 copy of a BF16 matrix worth its reader's while.
    #[must_use]
    pub const fn fp8_rows_on_tensor_cores(&self) -> bool {
        self.mma_fp8.is_some() && !self.quantise
    }

    /// The bytes of the codes and of the scales [Self::quantise_weight] writes for a
    /// `rows x columns` matrix.
    #[must_use]
    pub const fn weight_bytes(rows: usize, columns: usize) -> (usize, usize) {
        (
            rows * columns,
            rows.div_ceil(FP8_BLOCK) * (columns / FP8_BLOCK) * 4,
        )
    }

    /// The BF16 `rows x columns` matrix at `weight` as a block-scaled E4M3 one: a code a value at
    /// `codes` and one f32 scale a 128 x 128 block at `scales` ([Self::weight_bytes]), a block's
    /// scale its largest magnitude over 448 and a code the value over it, rounded to nearest.
    /// The launch is queued; the caller waits for it before it frees `weight`.
    ///
    /// # Errors
    /// A matrix that is not whole 128-column blocks, or the driver's refusal.
    pub fn quantise_weight<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        weight: Deviceptr,
        (codes, scales): (Deviceptr, Deviceptr),
        rows: usize,
        columns: usize,
    ) -> Result<(), BackendError> {
        if !columns.is_multiple_of(FP8_BLOCK) || rows == 0 {
            return Err(refusal(format!(
                "a weight is quantised in whole 128-column blocks, not {rows} x {columns}"
            )));
        }
        cx.launch(
            self.blocks,
            (
                (
                    (columns / FP8_BLOCK) as u32,
                    rows.div_ceil(FP8_BLOCK) as u32,
                    1,
                ),
                (BLOCK, 1, 1),
            ),
            &[weight.0, codes.0, scales.0, rows as u64, columns as u64],
        )
    }

    /// The bulk tiles over each part: an FP8 part's input quantised once for all parts, and a
    /// `held` part rounded to BF16 on the tile's store (a part on the row GEMV by the pass).
    fn bulk<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        scratch: &TiledScratch,
        matrix: &TiledMatrix,
        (input, output): (Deviceptr, Deviceptr),
        rows: usize,
        held: bool,
    ) -> Result<(), BackendError> {
        let round = usize::from(held) * 3;
        let columns = matrix.columns;
        let mut quantised = false;
        for (first, end) in matrix.spans() {
            let part = matrix.part(first, end);
            let out = output.offset(rows * first * 4);
            let Some(scales) = part.scales else {
                match WidePolicy::GLM.bulk(part.rows, columns, rows) {
                    Route::Wide => {
                        let wide = if self.activation == TiledActivation::Bf16 {
                            self.shared[2 + round]
                        } else {
                            self.shared[1 + round]
                        };
                        let tile =
                            WideTile::call(part.weight.0, input.0, out.0, part.rows, columns, rows)
                                .map_err(refusal)?;
                        cx.launch(wide, (tile.grid, (tile.block.0, 1, 1)), &tile.args)?;
                    }
                    Route::Skinny => cx.launch(
                        self.skinny[part.rows.div_ceil(8) - 1],
                        ((rows.div_ceil(16) as u32, 1, 1), (BLOCK, 1, 1)),
                        &[
                            part.weight.0,
                            input.0,
                            out.0,
                            part.rows as u64,
                            columns as u64,
                            rows as u64,
                            u64::from(held),
                        ],
                    )?,
                    _ => self.gemv_held(cx, scratch, &part, (input, out), rows, held)?,
                }
                continue;
            };
            // The block-scaled kernel indexes its scales a 128-column block at a time, so a
            // scaled part needs whole blocks, not just whole 32-column stages.
            if !fp8_tile_fits(part.rows, columns) || !first.is_multiple_of(FP8_BLOCK) {
                self.gemv_held(cx, scratch, &part, (input, out), rows, held)?;
                continue;
            }
            let grid = Fp8Tile::grid(part.rows, rows);
            if self.activation == TiledActivation::Fp8 && columns.is_multiple_of(FP8_BLOCK) {
                if columns > Q8_MAX_INNER {
                    return Err(refusal(format!(
                        "an FP8-activation prefill GEMM over {columns} columns is wider than its \
                         {Q8_MAX_INNER}; prefill.activation=split takes it"
                    )));
                }
                if !quantised {
                    self.quantise(cx, scratch, input, rows, columns)?;
                    quantised = true;
                }
                cx.launch(
                    self.shared[round],
                    (grid, (BLOCK, 1, 1)),
                    &[
                        part.weight.0,
                        scales.0,
                        scratch.codes.0,
                        scratch.code_scales.0,
                        out.0,
                        part.rows as u64,
                        columns as u64,
                        rows as u64,
                    ],
                )?;
            } else {
                let fp8 = match (self.activation == TiledActivation::Bf16, held) {
                    (true, false) => self.prefill[2],
                    (false, false) => self.prefill[1],
                    (true, true) => self.fp8_held[1],
                    (false, true) => self.fp8_held[0],
                };
                cx.launch(
                    fp8,
                    (grid, (BLOCK, 1, 1)),
                    &[
                        part.weight.0,
                        scales.0,
                        input.0,
                        out.0,
                        part.rows as u64,
                        columns as u64,
                        rows as u64,
                    ],
                )?;
            }
        }
        Ok(())
    }

    /// `rows` rows of `columns` f32 at `input` as the release's dynamic activation, into the
    /// scratch's E4M3 codes and per-128-column scales.
    fn quantise<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        scratch: &TiledScratch,
        input: Deviceptr,
        rows: usize,
        columns: usize,
    ) -> Result<(), BackendError> {
        self.quantise_into(
            cx,
            input,
            (scratch.codes, scratch.code_scales, scratch.code_capacity),
            rows,
            columns,
        )
    }

    /// [Self::quantise] into `codes` (one byte a value) and `scales` (one f32 a 128-column
    /// block), which hold `capacity` values: the bulk bodies' activation for a reader of its
    /// own, such as [GroupedExperts].
    ///
    /// # Errors
    /// A row that is not whole 128-column blocks, more values than `capacity`, or the driver's
    /// refusal.
    pub fn quantise_into<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        input: Deviceptr,
        (codes, scales, capacity): (Deviceptr, Deviceptr, usize),
        rows: usize,
        columns: usize,
    ) -> Result<(), BackendError> {
        if !columns.is_multiple_of(FP8_BLOCK) || rows * columns > capacity {
            return Err(refusal(format!(
                "the prefill quantises whole 128-column blocks of at most {capacity} values, not \
                 {rows} x {columns}"
            )));
        }
        // One warp a 128-column block.
        let warps = rows * columns / FP8_BLOCK;
        cx.launch(
            self.prefill[0],
            (
                ((warps * 32).div_ceil(BLOCK as usize) as u32, 1, 1),
                (BLOCK, 1, 1),
            ),
            &[input.0, codes.0, scales.0, rows as u64, columns as u64],
        )
    }

    /// The row GEMV's bits over more rows than its batch: each part on its own, a BF16 part on
    /// `block_prefill_exact_bf16` at the tiled GEMV's split count, which computes the same
    /// floats.
    fn exact<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        scratch: &TiledScratch,
        matrix: &TiledMatrix,
        (input, output): (Deviceptr, Deviceptr),
        rows: usize,
        held: bool,
    ) -> Result<(), BackendError> {
        if rows <= GEMV_GROUP_ROWS {
            let rounded = self.gemv_launch(cx, scratch, matrix, (input, output), rows, held)?;
            if held && !rounded {
                self.hold(cx, output, rows * matrix.rows)?;
            }
            return Ok(());
        }
        // Past a launch's rows the tensor-core row GEMV keeps its own bits: each part on its own
        // (its outputs are a run of `rows` of them), in launches of GEMV_GROUP_ROWS rows.
        if self.mma_kernel(matrix, rows).is_some() {
            for (first, end) in matrix.spans() {
                let part = matrix.part(first, end);
                let out = output.offset(rows * first * 4);
                self.gemv_held(cx, scratch, &part, (input, out), rows, held)?;
            }
            return Ok(());
        }
        let columns = matrix.columns;
        for (first, end) in matrix.spans() {
            let part = matrix.part(first, end);
            let out = output.offset(rows * first * 4);
            let splits = tiled_gemv_splits(part.rows.div_ceil(TILE_ROWS), columns);
            if part.scales.is_none()
                && columns.is_multiple_of(TILED_GEMV_ROUND)
                && part.weight.0.is_multiple_of(16)
            {
                cx.launch(
                    self.prefill[3],
                    (
                        (
                            part.rows.div_ceil(EXACT_OUTS) as u32,
                            rows.div_ceil(EXACT_ROWS) as u32,
                            1,
                        ),
                        (EXACT_THREADS, 1, 1),
                    ),
                    &[
                        part.weight.0,
                        input.0,
                        out.0,
                        part.rows as u64,
                        columns as u64,
                        rows as u64,
                        splits as u64,
                        u64::from(held),
                    ],
                )?;
                continue;
            }
            self.gemv_held(cx, scratch, &part, (input, out), rows, held)?;
        }
        Ok(())
    }
}

/// The slots one grouped expert item holds (`BLOCK_MOE_ROWS`): one expert's slots, one 128-row
/// tile of the q8 body.
pub const ITEM_ROWS: usize = 128;

/// The most items `slots` routed slots over `experts` experts lay out: every expert's last item
/// may be partial.
#[must_use]
pub const fn grouped_items(slots: usize, experts: usize) -> usize {
    let owners = if experts < slots { experts } else { slots };
    slots.div_ceil(ITEM_ROWS) + owners + 1
}

/// A chunk's routed experts grouped by expert, on the tiled projection's q8 tile: the shared
/// plan (`moe_plan`) orders the slots by expert and cuts them into items of [ITEM_ROWS], and
/// `block_experts_q8_mma` runs each item's expert over its slots' E4M3 rows, as
/// `block_prefill_q8_mma` runs a dense FP8 projection. The expert table is `[experts][2]`
/// (weight, scales) addresses, the stated walk's own.
///
/// The arithmetic is the bulk tile's, not the row GEMV's: a prompt chunk runs it, never a
/// verified row.
#[derive(Debug, Clone, Copy)]
pub struct GroupedExperts {
    plan: Bound,
    mma: Bound,
    /// `block_experts_q8_mma_bf16o`: the down projection's slot rows as BF16 words,
    /// [Self::project_bf16_rows].
    mma_bf16o: Bound,
    /// `block_experts_q8_swiglu_mma`: gate, up, the held SwiGLU and the activation's E4M3
    /// codes in one launch, [Self::project_swiglu].
    swiglu: Bound,
}

/// BLOCK_Q8_STAGES stages of `block_experts_q8_swiglu_mma`'s 64 rows over 256 weight rows, its
/// row map, both tables' weight scales and the rows' largest magnitudes.
const SWIGLU_Q8_SHARED: u32 = 4 * (64 * 64 + 256 * 64 + 64 * 4) + 64 * 4 + 2 * 128 * 4 + 4 * 64 * 4;

impl GroupedExperts {
    /// Loads the plan and the q8 expert tile.
    ///
    /// # Errors
    /// An image this build does not embed, or the driver's refusal.
    pub fn open(cuda: &Cuda) -> Result<Self, String> {
        let [plan] = KernelTable {
            image: Image::MoePlan,
            symbols: [("moe_plan", Precision::Bf16)],
        }
        .load(cuda)?;
        let image = Image::BlockRoutedExperts;
        let mma = Bound::shared(
            cuda,
            image,
            image.bytes(),
            "block_experts_q8_mma",
            Precision::Fp8E4M3,
            Q8_SHARED,
        )?;
        let mma_bf16o = Bound::shared(
            cuda,
            image,
            image.bytes(),
            "block_experts_q8_mma_bf16o",
            Precision::Fp8E4M3,
            Q8_SHARED,
        )?;
        let swiglu = Bound::shared(
            cuda,
            image,
            image.bytes(),
            "block_experts_q8_swiglu_mma",
            Precision::Fp8E4M3,
            SWIGLU_Q8_SHARED,
        )?;
        Ok(Self {
            plan,
            mma,
            mma_bf16o,
            swiglu,
        })
    }

    /// Orders and cuts the slots `call` names.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn plan<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        call: &crate::moe::MoePlanCall,
    ) -> Result<(), BackendError> {
        let (grid, block) = crate::moe::MoePlanCall::launch();
        cx.launch(self.plan, (grid, block), &call.args())
    }

    /// `out` = each item's expert from `table` over the E4M3 rows `(codes, scales)` (`inner`
    /// columns a row, one f32 scale a 128-column block), `cols` outputs a row. Without `route`
    /// a slot reads its token's row (slot / `top_k`) and writes its item's row; with it a slot
    /// reads its item's row and writes its own slot's row, times its weight in `route`.
    /// `items` and `sorted` are the plan's, `max_items` its bound.
    ///
    /// # Errors
    /// Outputs that are not whole 32-column tiles, an inner the tile does not hold, or the
    /// driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn project<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        table: Deviceptr,
        (items, sorted, max_items): (Deviceptr, Deviceptr, usize),
        (codes, scales): (Deviceptr, Deviceptr),
        out: Deviceptr,
        (cols, inner, top_k): (usize, usize, usize),
        route: Option<Deviceptr>,
    ) -> Result<(), BackendError> {
        self.launch_q8(
            cx,
            self.mma,
            table,
            (items, sorted, max_items),
            (codes, scales),
            out,
            (cols, inner, top_k),
            route,
        )
    }

    /// [Self::project] with `route`, each slot's row stored as `cols` BF16 words at `out`
    /// (`token_combine_held_bf16y` reads them): the f32 row's value rounded once, which
    /// `token_combine_held` would round on its read.
    ///
    /// # Errors
    /// As [Self::project].
    #[allow(clippy::too_many_arguments)]
    pub fn project_bf16_rows<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        table: Deviceptr,
        items: (Deviceptr, Deviceptr, usize),
        activation: (Deviceptr, Deviceptr),
        out: Deviceptr,
        shape: (usize, usize, usize),
        route: Deviceptr,
    ) -> Result<(), BackendError> {
        if !shape.0.is_multiple_of(2) {
            return Err(refusal(format!(
                "BF16 slot rows of an odd {} columns",
                shape.0
            )));
        }
        self.launch_q8(
            cx,
            self.mma_bf16o,
            table,
            items,
            activation,
            out,
            shape,
            Some(route),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_q8<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        kernel: Bound,
        table: Deviceptr,
        (items, sorted, max_items): (Deviceptr, Deviceptr, usize),
        (codes, scales): (Deviceptr, Deviceptr),
        out: Deviceptr,
        (cols, inner, top_k): (usize, usize, usize),
        route: Option<Deviceptr>,
    ) -> Result<(), BackendError> {
        if !cols.is_multiple_of(32) || !inner.is_multiple_of(FP8_BLOCK) || inner > Q8_MAX_INNER {
            return Err(refusal(format!(
                "a grouped expert tile of {cols} outputs over {inner} columns: the q8 tile takes \
                 whole 32-column outputs over whole 128-column blocks up to {Q8_MAX_INNER}"
            )));
        }
        cx.launch(
            kernel,
            (
                (cols.div_ceil(FP8_BLOCK) as u32, 1, max_items as u32),
                (BLOCK, 1, 1),
            ),
            &[
                table.0,
                items.0,
                codes.0,
                scales.0,
                out.0,
                cols as u64,
                inner as u64,
                sorted.0,
                top_k as u64,
                route.map_or(0, |route| route.0),
            ],
        )
    }

    /// [Self::project] over the gate table and again over the up table, `token_swiglu_held`
    /// (clamped at `limit` when it is positive) over both outputs and `block_quantise_rows` over
    /// the result, in one launch with the same bits: the activation's E4M3 codes and 128-column
    /// scales land in `activation` for the item rows alone, the down projection's input, and the
    /// gate, up and activation rows are never written. `codes` must not overlap `activation`.
    ///
    /// # Errors
    /// Outputs that are not whole 128-column blocks, an inner the tile does not hold, or the
    /// driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn project_swiglu<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        (gate, up): (Deviceptr, Deviceptr),
        (items, sorted, max_items): (Deviceptr, Deviceptr, usize),
        (codes, scales): (Deviceptr, Deviceptr),
        activation: (Deviceptr, Deviceptr),
        (cols, inner, top_k): (usize, usize, usize),
        limit: f32,
    ) -> Result<(), BackendError> {
        if !cols.is_multiple_of(FP8_BLOCK)
            || !inner.is_multiple_of(FP8_BLOCK)
            || inner > Q8_MAX_INNER
        {
            return Err(refusal(format!(
                "a fused gate and up of {cols} outputs over {inner} columns: the tile takes whole \
                 128-column outputs over whole 128-column blocks up to {Q8_MAX_INNER}"
            )));
        }
        cx.launch(
            self.swiglu,
            (
                ((cols / FP8_BLOCK * 2) as u32, 1, max_items as u32),
                (BLOCK, 1, 1),
            ),
            &[
                gate.0,
                up.0,
                items.0,
                codes.0,
                scales.0,
                activation.0.0,
                activation.1.0,
                cols as u64,
                inner as u64,
                sorted.0,
                top_k as u64,
                u64::from(limit.to_bits()),
            ],
        )
    }
}

fn refusal(detail: impl Into<String>) -> BackendError {
    BackendError::new(TILED, detail.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_table_is_carried() {
        TiledProjection::GEMV.check().expect("the row GEMVs");
        TiledProjection::PREFILL.check().expect("the bulk bodies");
        TiledProjection::HOLD.check().expect("the hold");
    }

    #[test]
    fn parts_split_at_their_starts() {
        let mut matrix = TiledMatrix::whole(Deviceptr(0x1000), None, 96, 256);
        assert_eq!(matrix.spans().collect::<Vec<_>>(), vec![(0, 96)]);
        matrix.parts = [32, 64, 96];
        assert_eq!(
            matrix.spans().collect::<Vec<_>>(),
            vec![(0, 32), (32, 64), (64, 96)]
        );
        assert_eq!(matrix.part(32, 64).weight, Deviceptr(0x1000 + 32 * 256 * 2));
    }
}
