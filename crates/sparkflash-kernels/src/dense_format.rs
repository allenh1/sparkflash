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

//! A dense projection whose stored class the released MXFP8 bodies do not read.
//!
//! The base's dense projections are MXFP8 (E4M3 with one power-of-two scale a 32 x 32 block,
//! B12x-tiled at load) and its fastest loops multiply a quantised row by them. A release stored
//! another way — FP8 on 128 x 128 tiles with f32 or BF16 inverse scales, or BF16 row-major — runs
//! on the shared bulk-prefill tile's dense mode (kernels/dense_format_sm121.cu), the body GLM's and
//! Qwen's projections already run on. The reference multiplies the unquantised rows by the
//! decoded weight, so the route reads the rows a site already holds before its quantiser: f32 rows
//! (as a BF16 head and remainder) or BF16 rows as stored, and writes f32 or BF16 rows as the next
//! reader takes them. One launch a projection, or one a group of same-shape projections on the
//! grid's z axis.
//!
//! Which entries a projection launches is the plan's choice, made at open from the catalogue
//! symbols that decode the projection's class ([DenseIo::prefix]); this module loads those symbols
//! from its image ([DenseFormat::load]) and launches them.
//!
//! A BF16 class may also carry decode rows (kernels/dense_rows_sm121.cu, [DenseFormat::with_rows]):
//! one warp an output column over at most [ROWS_MAX] rows, so a decode-sized projection streams
//! its weight over every SM instead of a few dozen 128-column tiles. A route opened with rows only
//! ([DenseFormat::rows_only]) refuses a launch of more rows than that.

use crate::cuda_driver::{Cuda, Kernel};

/// The tile's step: a projection's output columns and inner width are whole multiples of it.
pub const STEP: usize = 32;

/// The most rows the decode rows entries take in one launch.
pub const ROWS_MAX: usize = 8;

/// The decode rows entries' output columns a block (one warp each), and their threads.
const ROWS_COLS: usize = 8;
const ROWS_THREADS: u32 = 256;

/// The tile's rows and columns, and its threads.
const TILE_ROWS: usize = 128;
const TILE_COLS: usize = 128;
const TILE_THREADS: u32 = 256;

/// How a row is held on one side of a projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowForm {
    /// f32 values.
    F32,
    /// BF16 values.
    Bf16,
}

impl RowForm {
    const fn bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
        }
    }
}

/// A projection's input and output row forms: which of the class's four entries it launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseIo {
    /// The rows read.
    pub input: RowForm,
    /// The rows written.
    pub output: RowForm,
}

impl DenseIo {
    /// Every row form pair, in [DenseFormat::entries] order.
    pub const ALL: [Self; 4] = [
        Self::new(RowForm::F32, RowForm::F32),
        Self::new(RowForm::F32, RowForm::Bf16),
        Self::new(RowForm::Bf16, RowForm::F32),
        Self::new(RowForm::Bf16, RowForm::Bf16),
    ];

    /// The pair `input` -> `output`.
    #[must_use]
    pub const fn new(input: RowForm, output: RowForm) -> Self {
        Self { input, output }
    }

    /// The catalogue prefix of this pair's entries (`dense_format_<io>_<class>_sm121`).
    #[must_use]
    pub const fn prefix(self) -> &'static str {
        match (self.input, self.output) {
            (RowForm::F32, RowForm::F32) => "dense_format_f32a_f32o_",
            (RowForm::F32, RowForm::Bf16) => "dense_format_f32a_bf16o_",
            (RowForm::Bf16, RowForm::F32) => "dense_format_bf16a_f32o_",
            (RowForm::Bf16, RowForm::Bf16) => "dense_format_bf16a_bf16o_",
        }
    }

    const fn index(self) -> usize {
        match (self.input, self.output) {
            (RowForm::F32, RowForm::F32) => 0,
            (RowForm::F32, RowForm::Bf16) => 1,
            (RowForm::Bf16, RowForm::F32) => 2,
            (RowForm::Bf16, RowForm::Bf16) => 3,
        }
    }
}

/// One rank-local weight in a dense class the format route reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseMatrix {
    /// `[cols][inner]` row-major weight bytes (group 0's, for a grouped projection).
    pub weight: u64,
    /// The scale plane (one inverse scale a 128 x 128 tile), or 0 for BF16.
    pub scales: u64,
    /// Output columns.
    pub cols: usize,
    /// Reduction length.
    pub inner: usize,
}

/// The rows one launch multiplies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseRows {
    /// `[tokens][a_stride]` input rows; a row's first `inner` values are read.
    pub a: u64,
    /// Values between consecutive input rows.
    pub a_stride: usize,
    /// `[tokens][out_stride]` output rows; a row's first `cols` values are written.
    pub out: u64,
    /// Values between consecutive output rows.
    pub out_stride: usize,
    /// Rows.
    pub tokens: usize,
}

/// A grouped projection: `count` same-shape matrices, group `g` reading `a + g * a` values,
/// writing `out + g * out` values, its weight `g * weight` bytes and its scales `g * scales`
/// scale elements on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseGroups {
    /// Groups.
    pub count: usize,
    /// Input values between groups.
    pub a: u64,
    /// Output values between groups.
    pub out: u64,
    /// Weight bytes between groups.
    pub weight: u64,
    /// Scale elements between groups.
    pub scales: u64,
}

impl DenseGroups {
    /// One matrix.
    pub const ONE: Self = Self {
        count: 1,
        a: 0,
        out: 0,
        weight: 0,
        scales: 0,
    };
}

/// The dense format route's entries for one stored class, one a row form pair.
#[derive(Debug, Clone, Copy)]
pub struct DenseFormat {
    /// `dense_format_<io>_<class>_sm121`, in [DenseIo::ALL] order; `None` for a rows-only route.
    pub entries: Option<[Kernel; 4]>,
    /// `dense_rows_<io>_bf16_sm121` (BF16 classes only), in [DenseIo::ALL] order: launched in
    /// place of the tile for at most [ROWS_MAX] rows.
    pub rows: Option<[Kernel; 4]>,
    /// The square scale grid a scaled class's entries index, values a side (`None` for an
    /// unscaled class). A scale row holds `inner / block` scales, so an inner it does not divide
    /// is refused rather than read off the wrong row.
    pub scale_block: Option<usize>,
}

impl DenseFormat {
    /// The side of the scale grid every scaled entry indexes (`col >> 7`, `k >> 7`).
    pub const SCALE_BLOCK: usize = 128;
    /// The image every dense format entry lives in.
    pub const CUBIN: &str = "dense_format_sm121.cubin";

    /// A class's four row-form entries from the dense format image `cubin` ([Self::CUBIN]'s
    /// bytes), by the catalogue symbols that decode the class, in [DenseIo::ALL] order. Their
    /// modules stay loaded for the process, as every by-name load of the route's image does.
    ///
    /// # Errors
    /// An entry the image does not export.
    pub fn load(
        cuda: &Cuda,
        cubin: &[u8],
        symbols: [&'static str; 4],
        scale_block: Option<usize>,
    ) -> Result<Self, String> {
        let mut entries = Vec::with_capacity(symbols.len());
        for symbol in symbols {
            let (_module, kernel) = cuda
                .load_named(cubin, symbol)
                .map_err(|error| format!("load {symbol}: {error}"))?;
            entries.push(kernel);
        }
        Ok(Self {
            entries: Some(
                entries
                    .try_into()
                    .map_err(|_| "the route has four row forms".to_owned())?,
            ),
            rows: None,
            scale_block,
        })
    }

    /// The image the decode rows entries live in.
    pub const ROWS_CUBIN: &str = "dense_rows_sm121.cubin";

    /// The decode rows entries, in [DenseIo::ALL] order.
    pub const ROWS_SYMBOLS: [&'static str; 4] = [
        "dense_rows_f32a_f32o_bf16_sm121",
        "dense_rows_f32a_bf16o_bf16_sm121",
        "dense_rows_bf16a_f32o_bf16_sm121",
        "dense_rows_bf16a_bf16o_bf16_sm121",
    ];

    fn load_rows(cuda: &Cuda, cubin: &[u8]) -> Result<[Kernel; 4], String> {
        let mut rows = Vec::with_capacity(Self::ROWS_SYMBOLS.len());
        for symbol in Self::ROWS_SYMBOLS {
            let (_module, kernel) = cuda
                .load_named(cubin, symbol)
                .map_err(|error| format!("load {symbol}: {error}"))?;
            rows.push(kernel);
        }
        rows.try_into()
            .map_err(|_| "the rows entries have four row forms".to_owned())
    }

    /// This route with the decode rows entries from `cubin` ([Self::ROWS_CUBIN]'s bytes).
    ///
    /// # Errors
    /// A scaled class (the rows entries read BF16 weights only), or an entry the image does not
    /// export.
    pub fn with_rows(mut self, cuda: &Cuda, cubin: &[u8]) -> Result<Self, String> {
        if self.scale_block.is_some() {
            return Err("dense format: the decode rows entries read BF16 weights only".to_owned());
        }
        self.rows = Some(Self::load_rows(cuda, cubin)?);
        Ok(self)
    }

    /// A BF16 route of decode rows only ([ROWS_MAX] rows a launch at most).
    ///
    /// # Errors
    /// An entry the image does not export.
    pub fn rows_only(cuda: &Cuda, cubin: &[u8]) -> Result<Self, String> {
        Ok(Self {
            entries: None,
            rows: Some(Self::load_rows(cuda, cubin)?),
            scale_block: None,
        })
    }
}

impl DenseFormat {
    /// `out[t][c] = sum_k a[t][k] * W[c][k]` for every row, through the class's `io` entry.
    ///
    /// # Errors
    /// A geometry the tile cannot cut (columns or inner not a multiple of 32, a scaled class's
    /// inner not a whole number of scale blocks, a stride shorter than its row or not a whole
    /// 16-byte load), or the launch fails.
    pub fn project(
        &self,
        cuda: &Cuda,
        io: DenseIo,
        matrix: &DenseMatrix,
        rows: &DenseRows,
        groups: DenseGroups,
    ) -> Result<(), String> {
        if rows.tokens == 0 || groups.count == 0 {
            return Ok(());
        }
        if matrix.cols == 0
            || !matrix.cols.is_multiple_of(STEP)
            || matrix.inner == 0
            || !matrix.inner.is_multiple_of(STEP)
        {
            return Err(format!(
                "dense format: a {}x{} matrix is not cut by the tile's 32-wide steps",
                matrix.cols, matrix.inner
            ));
        }
        if let Some(block) = self.scale_block
            && !matrix.inner.is_multiple_of(block)
        {
            return Err(format!(
                "dense format: a {}x{} matrix's inner is not a whole number of its {block}-wide scale blocks",
                matrix.cols, matrix.inner
            ));
        }
        if rows.a_stride < matrix.inner || rows.out_stride < matrix.cols {
            return Err(format!(
                "dense format: row strides {} in / {} out are shorter than the {}x{} matrix's rows",
                rows.a_stride, rows.out_stride, matrix.cols, matrix.inner
            ));
        }
        // The tile reads an input row four values a load and stores two outputs at a time.
        let a_unit = 16 / io.input.bytes();
        if !(rows.a_stride as u64).is_multiple_of(a_unit) || !groups.a.is_multiple_of(a_unit) {
            return Err(format!(
                "dense format: input stride {} / group stride {} is not a whole {a_unit}-value load",
                rows.a_stride, groups.a
            ));
        }
        if !rows.out_stride.is_multiple_of(2) || !groups.out.is_multiple_of(2) {
            return Err(format!(
                "dense format: output stride {} / group stride {} splits a stored pair",
                rows.out_stride, groups.out
            ));
        }
        let (kernel, grid, threads) = match (self.rows, self.entries) {
            (Some(rows_entries), _) if rows.tokens <= ROWS_MAX => (
                rows_entries[io.index()],
                (
                    matrix.cols.div_ceil(ROWS_COLS) as u32,
                    1,
                    groups.count as u32,
                ),
                ROWS_THREADS,
            ),
            (_, Some(entries)) => (
                entries[io.index()],
                (
                    matrix.cols.div_ceil(TILE_COLS) as u32,
                    rows.tokens.div_ceil(TILE_ROWS) as u32,
                    groups.count as u32,
                ),
                TILE_THREADS,
            ),
            (_, None) => {
                return Err(format!(
                    "dense format: {} rows exceed the rows-only route's {ROWS_MAX}",
                    rows.tokens
                ));
            }
        };
        cuda.launch(
            kernel,
            grid,
            (threads, 1, 1),
            &[
                rows.a,
                matrix.weight,
                matrix.scales,
                rows.out,
                matrix.cols as u64,
                matrix.inner as u64,
                rows.tokens as u64,
                rows.a_stride as u64,
                rows.out_stride as u64,
                groups.a,
                groups.out,
                groups.weight,
                groups.scales,
            ],
        )
        .map_err(|error| {
            format!(
                "dense format: {}x{} projection ({:?} -> {:?}): {error}",
                matrix.cols, matrix.inner, io.input, io.output
            )
        })
    }
}
