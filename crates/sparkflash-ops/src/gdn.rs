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

//! The Gated DeltaNet and Kimi Delta Attention scan constants, launch shape and typed calls.
//!
//! The chunk kernels of the scan image (`kernels/bulk_scan_sm121.cu`) are one Gated DeltaNet
//! layer's recurrence for any number of rows: the causal conv over every row at once
//! ([conv_rows]), the history advanced past them ([conv_history]), the normalised queries and keys
//! and each row's decay and beta ([GdnGeometry::prep]), the scan with the state in registers
//! ([GdnGeometry::scan_args], on the grid [crate::scan::ScanPlan] resolves) and the gated norm
//! ([gated_norm]). Qwen's, GLM's and the shared dense arm's launches are built here, so each
//! spells the kernels' argument order once.

use sparkflash_kernels::cuda_driver::Deviceptr;
use sparkflash_model::backend::BackendError;

use crate::calls::{BLOCK, Call, flat_blocks};
use crate::moe::Launch;
use crate::roles::{Bound, Launcher, runs};

/// The key head width the scan is compiled for.
pub const GDN_KEY: usize = 128;

/// The value head width the scan is compiled for.
pub const GDN_VALUE: usize = 128;

/// Floats per staged (token, key head): q then k, padded.
pub const GDN_QK_ROW: usize = 288;

/// The conv history the scan carries in registers.
pub const CONV_HISTORY: usize = 8;

/// Blocks the scan aims for: one an SM on GB10's forty-eight.
const GDN_SCAN_TARGET_BLOCKS: usize = 48;

/// The most a head's value columns split.
const GDN_SCAN_MAX_SPLITS: usize = 16;

/// The scan grid and block width for heads heads.
#[must_use]
pub fn gdn_scan_shape(heads: usize) -> ((u32, u32, u32), u32) {
    gdn_scan_shape_for(heads, GDN_VALUE)
}

/// [gdn_scan_shape] for one value-head width.
///
/// The block is `4 * value_dim / splits` threads, a multiple of 32 and at most the entry's
/// launch bound; `V_DIM` 64 caps the splits at 8 (32 threads) and `V_DIM` 128/256 at 16. The
/// lower split bound is the launch bound: with every head accounted for, a `V_DIM` 256 entry
/// still needs two splits to stay inside its 512 threads.
#[must_use]
pub fn gdn_scan_shape_for(heads: usize, value_dim: usize) -> ((u32, u32, u32), u32) {
    // bulk_gdn_scan_64_64 is launched with a 256-thread bound and the two 128-value entries
    // with 512; a block past its entry's bound fails the launch.
    let bound = if value_dim == 64 { 256 } else { 512 };
    let max_splits = (4 * value_dim / 32).max(1);
    let mut splits = 1;
    while 4 * value_dim / splits.max(1) > bound && splits < max_splits {
        splits *= 2;
    }
    while heads * splits < GDN_SCAN_TARGET_BLOCKS
        && splits < GDN_SCAN_MAX_SPLITS
        && splits < max_splits
    {
        splits *= 2;
    }
    (
        (heads as u32, splits as u32, 1),
        (4 * value_dim / splits) as u32,
    )
}

/// The floats `bulk_gdn_prep` stages for one (token, key head): q then k, each `key_dim` wide with
/// four padding floats after every 32 (`BULK_GDN_ROW`).
#[must_use]
pub const fn gdn_qk_row(key_dim: usize) -> usize {
    2 * (key_dim + key_dim / 8)
}

/// One rank's Gated DeltaNet geometry, as the chunk kernels take it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnGeometry {
    /// Key heads.
    pub key_heads: usize,
    /// Value heads: the scan's heads.
    pub heads: usize,
    /// Key head width.
    pub key_dim: usize,
    /// Value head width.
    pub value_dim: usize,
    /// The causal convolution's taps.
    pub taps: usize,
}

impl GdnGeometry {
    /// Every query and key head's floats.
    #[must_use]
    pub const fn key_width(&self) -> usize {
        self.key_heads * self.key_dim
    }

    /// Every value head's floats.
    #[must_use]
    pub const fn value_width(&self) -> usize {
        self.heads * self.value_dim
    }

    /// A convolved row: q, k and v.
    #[must_use]
    pub const fn conv_width(&self) -> usize {
        2 * self.key_width() + self.value_width()
    }

    /// The value heads that share a key head (repeat-interleave order).
    #[must_use]
    pub const fn groups(&self) -> usize {
        match self.heads.checked_div(self.key_heads) {
            Some(groups) => groups,
            None => 0,
        }
    }

    /// The conv history's bytes: `max(taps - 1, 1)` f32 rows of [Self::conv_width], oldest first.
    #[must_use]
    pub const fn conv_bytes(&self) -> usize {
        let rows = if self.taps > 1 { self.taps - 1 } else { 1 };
        rows * self.conv_width() * 4
    }

    /// The delta-rule state's bytes: f32 `[heads][key_dim][value_dim]`.
    #[must_use]
    pub const fn state_bytes(&self) -> usize {
        self.heads * self.key_dim * self.value_dim * 4
    }

    /// The staged queries and keys of `rows` rows, floats.
    #[must_use]
    pub const fn qk_floats(&self, rows: usize) -> usize {
        rows * self.key_heads * gdn_qk_row(self.key_dim)
    }

    /// `bulk_gdn_prep` over `rows` convolved rows of `mixed` and their `a` and `b` logits: the
    /// normalised q (times `1 / sqrt(key_dim)`) and k into `qk`, and each row's (decay, beta) per
    /// value head into `decay_beta`. Grid (key heads, rows), a thread a key.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn prep(
        &self,
        mixed: u64,
        a: u64,
        b: u64,
        a_log: u64,
        dt_bias: u64,
        qk: u64,
        decay_beta: u64,
        rows: usize,
    ) -> Call<12> {
        Call {
            grid: (self.key_heads as u32, rows as u32, 1),
            block: (self.key_dim as u32, 1, 1),
            args: [
                mixed,
                a,
                b,
                a_log,
                dt_bias,
                qk,
                decay_beta,
                self.key_width() as u64,
                self.key_heads as u64,
                self.heads as u64,
                self.value_dim as u64,
                self.groups() as u64,
            ],
        }
    }

    /// The scan's arguments over `rows` rows (`bulk_gdn_scan` and its other geometries, launched on
    /// the [crate::scan::ScanPlan]'s grid): from the state in `from` to the state in `to` (which
    /// may be `from`), the raw head outputs into `out`. A verify's `snapshot` is (states, rows,
    /// region stride in floats): region r receives the state after row r, for the first `rows`
    /// rows; (0, 0, 0) keeps none.
    #[must_use]
    pub const fn scan_args(
        &self,
        (qk, decay_beta, mixed): (u64, u64, u64),
        (from, to): (u64, u64),
        out: u64,
        rows: usize,
        (snapshot, snapshot_rows, region_stride): (u64, usize, u64),
    ) -> [u64; 15] {
        [
            qk,
            decay_beta,
            mixed,
            from,
            to,
            out,
            self.key_width() as u64,
            self.key_heads as u64,
            self.heads as u64,
            self.value_dim as u64,
            self.groups() as u64,
            rows as u64,
            snapshot,
            snapshot_rows as u64,
            region_stride,
        ]
    }
}

/// `bulk_gdn_conv`: the causal depthwise conv with SiLU over `rows` raw rows of `width` floats,
/// the rows before them read from `history`, into `out`. Grid (width / 256, rows).
#[must_use]
pub const fn conv_rows(
    raw: u64,
    history: u64,
    weight: u64,
    out: u64,
    (width, taps): (usize, usize),
    rows: usize,
) -> Call<6> {
    Call {
        grid: (flat_blocks(width), rows as u32, 1),
        block: (BLOCK, 1, 1),
        args: [raw, history, weight, out, width as u64, taps as u64],
    }
}

/// `bulk_residual_conv_dynamic`: the dynamic residual convolution over `rows` raw rows of
/// `width` floats, each row's taps the static `[taps][width]` BF16 ones (lag 0 the current row)
/// plus its own projected `dynamic` taps (`[rows][width / head_dim][taps]` f32), the rows before
/// them read from `history`, into `out`. Grid (width / 256, rows). The static residual form,
/// `bulk_residual_conv`, takes [conv_rows]' arguments.
#[must_use]
pub const fn dynamic_conv_rows(
    (raw, history, weight, dynamic, out): (u64, u64, u64, u64, u64),
    (width, taps, head_dim): (usize, usize, usize),
    rows: usize,
) -> Call<8> {
    Call {
        grid: (flat_blocks(width), rows as u32, 1),
        block: (BLOCK, 1, 1),
        args: [
            raw,
            history,
            weight,
            dynamic,
            out,
            width as u64,
            taps as u64,
            head_dim as u64,
        ],
    }
}

/// `bulk_gdn_conv_state`: `history` advanced past `rows` raw rows of `width` floats. A verify's
/// `snapshot` is (windows, rows, region stride): region r receives the history after row r, for
/// the first `rows` rows; (0, 0, 0) keeps none.
#[must_use]
pub const fn conv_history(
    raw: u64,
    history: u64,
    (width, taps): (usize, usize),
    rows: usize,
    (snapshot, snapshot_rows, region_stride): (u64, usize, u64),
) -> Call<8> {
    Call {
        grid: (flat_blocks(width), 1, 1),
        block: (BLOCK, 1, 1),
        args: [
            raw,
            history,
            width as u64,
            taps as u64,
            rows as u64,
            snapshot,
            snapshot_rows as u64,
            region_stride,
        ],
    }
}

/// `bulk_gdn_gate`: the gated RMSNorm of `rows` rows of `heads` raw head outputs `value_dim` wide,
/// `raw * rsqrt(mean(raw²) + eps) * norm * gate(z)` with a sigmoid or SiLU gate, into `out` (which
/// may be `raw`). Grid (heads, rows), a thread a value.
#[must_use]
pub fn gated_norm(
    (raw, z, norm, out): (u64, u64, u64, u64),
    (heads, value_dim): (usize, usize),
    eps: f32,
    sigmoid: bool,
    rows: usize,
) -> Call<8> {
    Call {
        grid: (heads as u32, rows as u32, 1),
        block: (value_dim as u32, 1, 1),
        args: [
            raw,
            z,
            norm,
            out,
            heads as u64,
            value_dim as u64,
            u64::from(eps.to_bits()),
            u64::from(sigmoid),
        ],
    }
}

/// Four device rows a conv reads and writes: the raw rows, the history before them, the depthwise
/// weights and the convolved rows.
#[derive(Clone, Copy, Debug)]
pub struct ConvRows {
    /// The raw rows, `[rows][width]` f32.
    pub raw: Deviceptr,
    /// The history before them, advanced past them in place.
    pub history: Deviceptr,
    /// The depthwise weights, `[width][taps]`.
    pub weight: Deviceptr,
    /// The convolved rows (the form's epilogue applied), `[rows][width]` f32.
    pub out: Deviceptr,
}

/// The chunk path's causal conv: one depthwise-causal body over the rows from the history
/// ([conv_rows]), then `bulk_gdn_conv_state` advancing it past them ([conv_history]). The body's
/// form is the kernel it is opened on: `bulk_gdn_conv` (SiLU, Gated DeltaNet's and Kimi Delta
/// Attention's chunks: dense, Qwen, GLM), `bulk_residual_conv` (the static residual convolution)
/// or `bulk_residual_conv_dynamic` (the dynamic one, [Self::run_dynamic]). Every form keeps the
/// raw rows' history in the same row form, so a verify's snapshots and a rewind are one path.
#[derive(Clone, Copy, Debug)]
pub struct ChunkConv {
    rows: Bound,
    history: Bound,
}

impl ChunkConv {
    /// The kernels in the order [Self::new] takes them.
    pub const SYMBOLS: [&'static str; 2] = ["bulk_gdn_conv", "bulk_gdn_conv_state"];

    /// The SiLU body with each value held to BF16 on its store, which [Self::held] takes.
    pub const HELD: &'static str = "bulk_gdn_conv_held";

    /// The SiLU body in the producer's types, its sum and its SiLU each rounded to BF16, which
    /// [Self::typed] takes (Gated DeltaNet's on a BF16 stream).
    pub const TYPED: &'static str = "bulk_gdn_conv_typed";

    /// The residual forms' bodies, either of which [Self::new] takes in `SYMBOLS[0]`'s place.
    pub const RESIDUAL_SYMBOLS: [&'static str; 2] =
        ["bulk_residual_conv", "bulk_residual_conv_dynamic"];

    /// The static residual form with each output held to BF16 on its store, which [Self::new]
    /// also takes in `SYMBOLS[0]`'s place: the static form followed by a separate rounding pass,
    /// bit for bit.
    pub const RESIDUAL_HELD: &'static str = "bulk_residual_conv_held";

    /// The loaded body (any of the three forms) and `SYMBOLS[1]`.
    ///
    /// # Errors
    /// Another kernel in a place, by name.
    pub fn new(rows: Bound, history: Bound) -> Result<Self, String> {
        let name = rows.kernel().name();
        if name != Self::SYMBOLS[0]
            && !Self::RESIDUAL_SYMBOLS.contains(&name)
            && name != Self::RESIDUAL_HELD
        {
            runs(rows, Self::SYMBOLS[0], "the chunk conv").map_err(|error| error.to_string())?;
        }
        runs(history, Self::SYMBOLS[1], "the chunk conv").map_err(|error| error.to_string())?;
        Ok(Self { rows, history })
    }

    /// The SiLU conv whose values are held to BF16 on their store: `rows` the loaded
    /// [Self::HELD], `history` `SYMBOLS[1]`. The same values as [Self::new]'s SiLU body followed
    /// by a separate rounding pass, bit for bit.
    ///
    /// # Errors
    /// Another kernel in a place, by name.
    pub fn held(rows: Bound, history: Bound) -> Result<Self, String> {
        runs(rows, Self::HELD, "the held chunk conv").map_err(|error| error.to_string())?;
        runs(history, Self::SYMBOLS[1], "the chunk conv").map_err(|error| error.to_string())?;
        Ok(Self { rows, history })
    }

    /// The SiLU conv in the producer's types: `rows` the loaded [Self::TYPED], `history`
    /// `SYMBOLS[1]`.
    ///
    /// # Errors
    /// Another kernel in a place, by name.
    pub fn typed(rows: Bound, history: Bound) -> Result<Self, String> {
        runs(rows, Self::TYPED, "the typed chunk conv").map_err(|error| error.to_string())?;
        runs(history, Self::SYMBOLS[1], "the chunk conv").map_err(|error| error.to_string())?;
        Ok(Self { rows, history })
    }

    fn name(&self) -> &'static str {
        self.rows.kernel().name()
    }

    fn dynamic(&self) -> bool {
        self.rows.kernel().name() == Self::RESIDUAL_SYMBOLS[1]
    }

    /// `rows` rows `(width, taps)` wide, then the history past them, a verify's `snapshot` kept
    /// as [conv_history] keeps it.
    ///
    /// # Errors
    /// A dynamic conv (it takes its rows' taps: [Self::run_dynamic]), or the driver's refusal.
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        conv: &ConvRows,
        shape: (usize, usize),
        rows: usize,
        snapshot: (u64, usize, u64),
    ) -> Result<(), BackendError> {
        if self.dynamic() {
            return Err(BackendError::new(
                "chunk conv",
                "the dynamic residual convolution takes its rows' own taps (run_dynamic)",
            ));
        }
        let ConvRows {
            raw,
            history,
            weight,
            out,
        } = *conv;
        cx.call(
            self.rows,
            conv_rows(raw.0, history.0, weight.0, out.0, shape, rows),
        )?;
        cx.call(
            self.history,
            conv_history(raw.0, history.0, shape, rows, snapshot),
        )
    }

    /// The dynamic residual convolution: [Self::run] with each row's projected taps at `dynamic`
    /// (`[rows][width / head_dim][taps]` f32).
    ///
    /// # Errors
    /// A conv opened on another form, a head width that does not divide the rows, or the
    /// driver's refusal.
    pub fn run_dynamic<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        conv: &ConvRows,
        (dynamic, head_dim): (Deviceptr, usize),
        (width, taps): (usize, usize),
        rows: usize,
        snapshot: (u64, usize, u64),
    ) -> Result<(), BackendError> {
        if !self.dynamic() {
            return Err(BackendError::new(
                "chunk conv",
                format!(
                    "{} is not the dynamic residual convolution",
                    self.rows.kernel().name()
                ),
            ));
        }
        if head_dim == 0 || !width.is_multiple_of(head_dim) {
            return Err(BackendError::new(
                "chunk conv",
                format!("dynamic taps a head of {head_dim} over {width} channels"),
            ));
        }
        let ConvRows {
            raw,
            history,
            weight,
            out,
        } = *conv;
        cx.call(
            self.rows,
            dynamic_conv_rows(
                (raw.0, history.0, weight.0, dynamic.0, out.0),
                (width, taps, head_dim),
                rows,
            ),
        )?;
        cx.call(
            self.history,
            conv_history(raw.0, history.0, (width, taps), rows, snapshot),
        )
    }
}

/// The static residual convolution from the BF16 wire straight into the stream
/// (`bulk_residual_conv_stream`), its history advanced from the same BF16 rows
/// (`bulk_residual_conv_state_bf16`): [ChunkConv]'s static residual form over the rows' exact
/// widening, then the leave's add (or a block start's restart), bit for bit, with no widened copy
/// or separate output between them.
#[derive(Clone, Copy, Debug)]
pub struct StreamConv {
    rows: Bound,
    history: Bound,
}

/// How [StreamConv::run] stores a convolved value into the stream.
#[derive(Clone, Copy, Debug, Default)]
pub struct StreamStore {
    /// The value held to BF16 first (a BF16 stream's output convolution).
    pub hold: bool,
    /// Added to the stream (a leave) rather than restarting it (a block start).
    pub add: bool,
    /// The sum held to BF16 after (a BF16 stream's FFN leave).
    pub hold_sum: bool,
}

impl StreamStore {
    const fn mode(self) -> u64 {
        (self.hold as u64) | ((self.add as u64) << 1) | ((self.hold_sum as u64) << 2)
    }
}

impl StreamConv {
    /// The kernels in the order [Self::new] takes them.
    pub const SYMBOLS: [&'static str; 2] =
        ["bulk_residual_conv_stream", "bulk_residual_conv_state_bf16"];

    /// The loaded [Self::SYMBOLS].
    ///
    /// # Errors
    /// Another kernel in a place, by name.
    pub fn new(rows: Bound, history: Bound) -> Result<Self, String> {
        runs(rows, Self::SYMBOLS[0], "the stream conv").map_err(|error| error.to_string())?;
        runs(history, Self::SYMBOLS[1], "the stream conv").map_err(|error| error.to_string())?;
        Ok(Self { rows, history })
    }

    /// `rows` BF16 rows at `conv.raw` (`[rows][width]`) convolved `(width, taps)` from
    /// `conv.history` into the f32 stream at `conv.out` as `store` says, then the history past
    /// them, a verify's `snapshot` kept as [conv_history] keeps it.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        conv: &ConvRows,
        (width, taps): (usize, usize),
        rows: usize,
        snapshot: (u64, usize, u64),
        store: StreamStore,
    ) -> Result<(), BackendError> {
        let ConvRows {
            raw,
            history,
            weight,
            out,
        } = *conv;
        cx.call(
            self.rows,
            Call {
                grid: (flat_blocks(width), rows as u32, 1),
                block: (BLOCK, 1, 1),
                args: [
                    raw.0,
                    history.0,
                    weight.0,
                    out.0,
                    width as u64,
                    taps as u64,
                    store.mode(),
                ],
            },
        )?;
        cx.call(
            self.history,
            conv_history(raw.0, history.0, (width, taps), rows, snapshot),
        )
    }
}

/// The token path's causal conv, `token_gdn_conv`: the rows convolved and the history advanced in
/// one launch, a block a 256-float slice of the width, a verify's windows after each of its first
/// rows kept. Qwen's Gated DeltaNet steps and GLM's KDA steps take it.
#[derive(Clone, Copy, Debug)]
pub struct TokenConv {
    kernel: Bound,
}

impl TokenConv {
    /// The kernel.
    pub const SYMBOL: &'static str = "token_gdn_conv";

    /// The loaded [Self::SYMBOL].
    ///
    /// # Errors
    /// Another kernel, by name.
    pub fn new(kernel: Bound) -> Result<Self, String> {
        runs(kernel, Self::SYMBOL, "the token conv").map_err(|error| error.to_string())?;
        Ok(Self { kernel })
    }

    /// `rows` rows `(width, taps)` wide; `snapshot` is (windows, rows, window stride): window r
    /// receives the history after row r for the first `rows` rows, (0, 0, 0) keeps none.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        conv: &ConvRows,
        (width, taps): (usize, usize),
        rows: usize,
        (windows, kept, stride): (u64, usize, u64),
    ) -> Result<(), BackendError> {
        cx.launch(
            self.kernel,
            ((flat_blocks(width), 1, 1), (BLOCK, 1, 1)),
            &[
                conv.raw.0,
                conv.history.0,
                conv.weight.0,
                conv.out.0,
                width as u64,
                taps as u64,
                rows as u64,
                windows,
                kept as u64,
                stride,
            ],
        )
    }
}

/// The gated RMSNorm after a chunk's scan, `bulk_gdn_gate` ([gated_norm]): Gated DeltaNet's
/// (sigmoid or SiLU gate) and KDA's (sigmoid).
#[derive(Clone, Copy, Debug)]
pub struct GatedNorm {
    kernel: Bound,
}

impl GatedNorm {
    /// The kernel.
    pub const SYMBOL: &'static str = "bulk_gdn_gate";
    /// The kernel that reads the scan's output and stores the norm's as BF16 ([Self::held]).
    pub const HELD: &'static str = "bulk_gdn_gate_held";
    /// [Self::HELD] with the normed value and its product with the gain also rounded to BF16
    /// ([Self::typed]).
    pub const TYPED: &'static str = "bulk_gdn_gate_typed";

    /// The loaded [Self::SYMBOL].
    ///
    /// # Errors
    /// Another kernel, by name.
    pub fn new(kernel: Bound) -> Result<Self, String> {
        runs(kernel, Self::SYMBOL, "the gated norm").map_err(|error| error.to_string())?;
        Ok(Self { kernel })
    }

    /// The loaded [Self::HELD]: [Self::new]'s norm with its input and its output each rounded
    /// to BF16, the same bits as separate rounding passes before and after it.
    ///
    /// # Errors
    /// Another kernel, by name.
    pub fn held(kernel: Bound) -> Result<Self, String> {
        runs(kernel, Self::HELD, "the held gated norm").map_err(|error| error.to_string())?;
        Ok(Self { kernel })
    }

    /// The loaded [Self::TYPED]: the producer's gated RMSNorm on a BF16 stream, every value it
    /// returns rounded to BF16 (`sparkflash_weights::linear_attention::rms_norm_gated_rounded`).
    ///
    /// # Errors
    /// Another kernel, by name.
    pub fn typed(kernel: Bound) -> Result<Self, String> {
        runs(kernel, Self::TYPED, "the typed gated norm").map_err(|error| error.to_string())?;
        Ok(Self { kernel })
    }

    /// [gated_norm] over `rows` rows.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        rows_in: (Deviceptr, Deviceptr, Deviceptr, Deviceptr),
        (heads, value_dim): (usize, usize),
        (eps, sigmoid): (f32, bool),
        rows: usize,
    ) -> Result<(), BackendError> {
        let (raw, z, norm, out) = rows_in;
        cx.call(
            self.kernel,
            gated_norm(
                (raw.0, z.0, norm.0, out.0),
                (heads, value_dim),
                eps,
                sigmoid,
                rows,
            ),
        )
    }
}

/// The scan image's Gated DeltaNet scans a [crate::scan::ScanPlan] names, by head widths.
pub const GDN_SCANS: [&str; 3] = [
    "bulk_gdn_scan",
    "bulk_gdn_scan_64_64",
    "bulk_gdn_scan_128_256",
];

/// A Gated DeltaNet layer's chunk path after its projections, in its step order: the conv
/// ([ChunkConv]); the prep over the convolved rows ([Self::prep]); the scan with the state in
/// registers on the plan's kernel and grid ([Self::scan]); and the gated norm ([GatedNorm]). Each
/// arm runs the steps over the rows it holds a sequence at a time where a step reads a state.
#[derive(Clone, Copy, Debug)]
pub struct GdnChunk {
    /// The conv and the history advanced past it.
    pub conv: ChunkConv,
    prep: Bound,
    /// The gated norm after the scan.
    pub gate: GatedNorm,
}

impl GdnChunk {
    /// The prep's kernel.
    pub const PREP: &'static str = "bulk_gdn_prep";
    /// The prep with beta held to BF16 on its store ([Self::typed]).
    pub const PREP_HELD: &'static str = "bulk_gdn_prep_held";

    /// The steps, `prep` the loaded [Self::PREP].
    ///
    /// # Errors
    /// Another prep kernel, by name.
    pub fn new(conv: ChunkConv, prep: Bound, gate: GatedNorm) -> Result<Self, String> {
        runs(prep, Self::PREP, "the Gated DeltaNet prep").map_err(|error| error.to_string())?;
        Ok(Self { conv, prep, gate })
    }

    /// The steps in the producer's types on a BF16 stream (doc 09 N3): the typed conv
    /// ([ChunkConv::typed]), the prep with beta held (the loaded [Self::PREP_HELD]) and the typed
    /// gated norm ([GatedNorm::typed]); the decay, the rule and the state stay f32.
    ///
    /// # Errors
    /// A conv, prep or norm not in its typed form, by name.
    pub fn typed(conv: ChunkConv, prep: Bound, gate: GatedNorm) -> Result<Self, String> {
        if conv.name() != ChunkConv::TYPED {
            return Err(format!(
                "the typed Gated DeltaNet conv is {}, not {}",
                conv.name(),
                ChunkConv::TYPED
            ));
        }
        runs(prep, Self::PREP_HELD, "the typed Gated DeltaNet prep")
            .map_err(|error| error.to_string())?;
        if gate.kernel.kernel().name() != GatedNorm::TYPED {
            return Err(format!(
                "the typed Gated DeltaNet gated norm is {}, not {}",
                gate.kernel.kernel().name(),
                GatedNorm::TYPED
            ));
        }
        Ok(Self { conv, prep, gate })
    }

    /// [GdnGeometry::prep] over `rows` convolved rows and their `a` and `b` logits.
    ///
    /// # Errors
    /// The driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn prep<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        geometry: &GdnGeometry,
        (mixed, a, b): (Deviceptr, Deviceptr, Deviceptr),
        (a_log, dt_bias): (Deviceptr, Deviceptr),
        (qk, decay_beta): (Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<(), BackendError> {
        cx.call(
            self.prep,
            geometry.prep(
                mixed.0,
                a.0,
                b.0,
                a_log.0,
                dt_bias.0,
                qk.0,
                decay_beta.0,
                rows,
            ),
        )
    }

    /// The scan over `rows` prepared rows ([GdnGeometry::scan_args]) on `scan`, one of
    /// [GDN_SCANS], at the plan's `launch`.
    ///
    /// # Errors
    /// Another scan kernel, by name, or the driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn scan<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        (scan, launch): (Bound, Launch),
        geometry: &GdnGeometry,
        staged: (Deviceptr, Deviceptr, Deviceptr),
        (from, to): (Deviceptr, Deviceptr),
        out: Deviceptr,
        rows: usize,
        snapshot: (u64, usize, u64),
    ) -> Result<(), BackendError> {
        let name = scan.kernel().name();
        if !GDN_SCANS.contains(&name) {
            return Err(BackendError::new(
                "role",
                format!("the Gated DeltaNet scan runs one of {GDN_SCANS:?}, not {name}"),
            ));
        }
        let (qk, decay_beta, mixed) = staged;
        cx.launch(
            scan,
            launch,
            &geometry.scan_args(
                (qk.0, decay_beta.0, mixed.0),
                (from.0, to.0),
                out.0,
                rows,
                snapshot,
            ),
        )
    }
}

/// `token_kda_decay`: Kimi Delta Attention's per-channel decay over `rows` rows of the forget
/// logits `forget` (`[rows][heads * key_dim]` f32, after `f_b`), `exp(lower_bound *
/// sigmoid(exp(a_log[head]) * (forget + dt_bias[channel])))` into `decay`, `a_log` (a head's) and
/// `dt_bias` (a channel's) f32. A flat grid over every channel of every row.
#[must_use]
pub fn kda_decay(
    (forget, a_log, dt_bias, decay): (u64, u64, u64, u64),
    (heads, key_dim): (usize, usize),
    lower_bound: f32,
    rows: usize,
) -> Call<8> {
    Call {
        grid: (flat_blocks(rows * heads * key_dim), 1, 1),
        block: (BLOCK, 1, 1),
        args: [
            forget,
            a_log,
            dt_bias,
            decay,
            heads as u64,
            key_dim as u64,
            u64::from(lower_bound.to_bits()),
            rows as u64,
        ],
    }
}

impl GdnGeometry {
    /// A Kimi Delta Attention block's geometry: a value head a key head, both `head_dim` wide,
    /// `heads` of them (the rank's share), the conv over q, k and v `taps` wide.
    #[must_use]
    pub const fn kda(heads: usize, head_dim: usize, taps: usize) -> Self {
        Self {
            key_heads: heads,
            heads,
            key_dim: head_dim,
            value_dim: head_dim,
            taps,
        }
    }

    /// `bulk_kda_prep` over `rows` convolved rows of `mixed` and their beta logits `b`: the
    /// normalised q (times `1 / sqrt(key_dim)`) and k into `qk`, and each row's (1, beta) per head
    /// into `decay_beta` (the decay is a channel's, [kda_decay]). Grid (heads, rows), a thread a
    /// key.
    #[must_use]
    pub const fn kda_prep(
        &self,
        (mixed, b): (u64, u64),
        (qk, decay_beta): (u64, u64),
        rows: usize,
    ) -> Call<9> {
        Call {
            grid: (self.key_heads as u32, rows as u32, 1),
            block: (self.key_dim as u32, 1, 1),
            args: [
                mixed,
                b,
                qk,
                decay_beta,
                self.key_width() as u64,
                self.key_heads as u64,
                self.heads as u64,
                self.value_dim as u64,
                self.groups() as u64,
            ],
        }
    }

    /// `bulk_kda_scan`'s arguments over `rows` prepared rows (launched on the
    /// [crate::scan::ScanPlan]'s grid): the state in `state` stepped in place by each channel's
    /// factor in `channel` ([kda_decay]), the raw head outputs into `out`, a verify's `snapshot`
    /// kept as [Self::scan_args] keeps it.
    #[must_use]
    pub const fn kda_scan_args(
        &self,
        (qk, decay_beta, channel, mixed): (u64, u64, u64, u64),
        state: u64,
        out: u64,
        rows: usize,
        (snapshot, snapshot_rows, region_stride): (u64, usize, u64),
    ) -> [u64; 15] {
        [
            qk,
            decay_beta,
            channel,
            mixed,
            state,
            out,
            self.key_width() as u64,
            self.key_heads as u64,
            self.heads as u64,
            self.value_dim as u64,
            self.groups() as u64,
            rows as u64,
            snapshot,
            snapshot_rows as u64,
            region_stride,
        ]
    }
}

/// The scan image's Kimi Delta Attention scans a [crate::scan::ScanPlan] names, by head widths.
pub const KDA_SCANS: [&str; 3] = [
    "bulk_kda_scan",
    "bulk_kda_scan_64_64",
    "bulk_kda_scan_128_256",
];

/// A Kimi Delta Attention layer's chunk path after its projections, in its step order: the conv
/// over q, k and v ([ChunkConv]); the per-channel decay of the forget logits ([Self::decay]); the
/// prep over the convolved rows ([Self::prep]); the scan with the state in registers on the plan's
/// kernel and grid, each key channel decayed by its own factor ([Self::scan]); and the gated norm
/// with a sigmoid gate ([GatedNorm]). GLM-5.3-Flash's linear-attention blocks
/// (`modeling_glm5_next.py` 357-391 and 476-533 at the layout's revision): the decay, the
/// recurrence and the gated norm in f32, the state kept f32.
#[derive(Clone, Copy, Debug)]
pub struct KdaChunk {
    /// The conv and the history advanced past it.
    pub conv: ChunkConv,
    decay: Bound,
    prep: Bound,
    /// The gated norm after the scan.
    pub gate: GatedNorm,
    held: Option<(ChunkConv, Bound, GatedNorm)>,
}

impl KdaChunk {
    /// The decay's kernel, in the token image.
    pub const DECAY: &'static str = "token_kda_decay";
    /// The prep's kernel, in the scan image.
    pub const PREP: &'static str = "bulk_kda_prep";
    /// The prep with beta held to BF16 on its store, in the scan image ([Self::with_held]).
    pub const PREP_HELD: &'static str = "bulk_kda_prep_held";

    /// The steps, `decay` the loaded [Self::DECAY] and `prep` the loaded [Self::PREP].
    ///
    /// # Errors
    /// Another decay or prep kernel, by name.
    pub fn new(
        conv: ChunkConv,
        decay: Bound,
        prep: Bound,
        gate: GatedNorm,
    ) -> Result<Self, String> {
        runs(decay, Self::DECAY, "the KDA decay").map_err(|error| error.to_string())?;
        runs(prep, Self::PREP, "the KDA prep").map_err(|error| error.to_string())?;
        if conv.name() != ChunkConv::SYMBOLS[0] {
            return Err(format!(
                "the KDA conv is {}, not {}",
                conv.name(),
                ChunkConv::SYMBOLS[0]
            ));
        }
        Ok(Self {
            conv,
            decay,
            prep,
            gate,
            held: None,
        })
    }

    /// The chunk with its held forms beside it: the conv ([ChunkConv::held]), the prep (the
    /// loaded [Self::PREP_HELD]) and the gated norm ([GatedNorm::held]), which [Self::form]
    /// returns for a layer whose producer holds its values in BF16.
    ///
    /// # Errors
    /// A conv, prep or norm not in its held form, by name.
    pub fn with_held(self, conv: ChunkConv, prep: Bound, gate: GatedNorm) -> Result<Self, String> {
        if conv.name() != ChunkConv::HELD {
            return Err(format!(
                "the held KDA conv is {}, not {}",
                conv.name(),
                ChunkConv::HELD
            ));
        }
        runs(prep, Self::PREP_HELD, "the held KDA prep").map_err(|error| error.to_string())?;
        if gate.kernel.kernel().name() != GatedNorm::HELD {
            return Err(format!(
                "the held KDA gated norm is {}, not {}",
                gate.kernel.kernel().name(),
                GatedNorm::HELD
            ));
        }
        Ok(Self {
            held: Some((conv, prep, gate)),
            ..self
        })
    }

    /// The chunk a layer runs: this one, or with `held` its held forms ([Self::with_held]), whose
    /// conv, beta and gated norm (input and output) store the producer's BF16 values.
    ///
    /// # Errors
    /// A held layer on a chunk opened without its held forms.
    pub fn form(&self, held: bool) -> Result<Self, BackendError> {
        if !held {
            return Ok(Self {
                held: None,
                ..*self
            });
        }
        let Some((conv, prep, gate)) = self.held else {
            return Err(BackendError::new(
                "KDA chunk",
                "a held layer needs the chunk's held conv, prep and gated norm (with_held)",
            ));
        };
        Ok(Self {
            conv,
            decay: self.decay,
            prep,
            gate,
            held: None,
        })
    }

    /// [kda_decay] over `rows` rows of forget logits into `decay`.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn decay<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        geometry: &GdnGeometry,
        (forget, a_log, dt_bias): (Deviceptr, Deviceptr, Deviceptr),
        decay: Deviceptr,
        lower_bound: f32,
        rows: usize,
    ) -> Result<(), BackendError> {
        cx.call(
            self.decay,
            kda_decay(
                (forget.0, a_log.0, dt_bias.0, decay.0),
                (geometry.heads, geometry.key_dim),
                lower_bound,
                rows,
            ),
        )
    }

    /// [GdnGeometry::kda_prep] over `rows` convolved rows and their beta logits.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn prep<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        geometry: &GdnGeometry,
        (mixed, b): (Deviceptr, Deviceptr),
        (qk, decay_beta): (Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<(), BackendError> {
        cx.call(
            self.prep,
            geometry.kda_prep((mixed.0, b.0), (qk.0, decay_beta.0), rows),
        )
    }

    /// The scan over `rows` prepared rows ([GdnGeometry::kda_scan_args]) on `scan`, one of
    /// [KDA_SCANS], at the plan's `launch`.
    ///
    /// # Errors
    /// Another scan kernel, by name, or the driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn scan<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        (scan, launch): (Bound, Launch),
        geometry: &GdnGeometry,
        staged: (Deviceptr, Deviceptr, Deviceptr, Deviceptr),
        state: Deviceptr,
        out: Deviceptr,
        rows: usize,
        snapshot: (u64, usize, u64),
    ) -> Result<(), BackendError> {
        let name = scan.kernel().name();
        if !KDA_SCANS.contains(&name) {
            return Err(BackendError::new(
                "role",
                format!("the KDA scan runs one of {KDA_SCANS:?}, not {name}"),
            ));
        }
        let (qk, decay_beta, channel, mixed) = staged;
        cx.launch(
            scan,
            launch,
            &geometry.kda_scan_args(
                (qk.0, decay_beta.0, channel.0, mixed.0),
                state.0,
                out.0,
                rows,
                snapshot,
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The calls keep the kernels' argument order, as Qwen's and GLM's launches spelled it.
    #[test]
    fn the_chunk_calls_keep_the_kernels_argument_order() {
        let geometry = GdnGeometry {
            key_heads: 2,
            heads: 4,
            key_dim: 128,
            value_dim: 128,
            taps: 4,
        };
        assert_eq!(geometry.conv_width(), 1024);
        assert_eq!(geometry.groups(), 2);
        assert_eq!(geometry.conv_bytes(), 3 * 1024 * 4);
        assert_eq!(gdn_qk_row(GDN_KEY), GDN_QK_ROW);
        let conv = conv_rows(1, 2, 3, 4, (1024, 4), 7);
        assert_eq!((conv.grid, conv.args), ((4, 7, 1), [1, 2, 3, 4, 1024, 4]));
        let history = conv_history(1, 2, (1000, 4), 7, (0, 0, 0));
        assert_eq!(
            (history.grid, history.args),
            ((4, 1, 1), [1, 2, 1000, 4, 7, 0, 0, 0])
        );
        let prep = geometry.prep(1, 2, 3, 4, 5, 6, 7, 9);
        assert_eq!((prep.grid, prep.block), ((2, 9, 1), (128, 1, 1)));
        assert_eq!(prep.args, [1, 2, 3, 4, 5, 6, 7, 256, 2, 4, 128, 2]);
        assert_eq!(
            geometry.scan_args((1, 2, 3), (4, 5), 6, 9, (0, 0, 0)),
            [1, 2, 3, 4, 5, 6, 256, 2, 4, 128, 2, 9, 0, 0, 0]
        );
        assert_eq!(
            geometry.scan_args((1, 2, 3), (4, 5), 6, 9, (7, 3, 8)),
            [1, 2, 3, 4, 5, 6, 256, 2, 4, 128, 2, 9, 7, 3, 8]
        );
        let gate = gated_norm((1, 2, 3, 1), (4, 128), 1e-6, true, 9);
        assert_eq!((gate.grid, gate.block), ((4, 9, 1), (128, 1, 1)));
        assert_eq!(
            gate.args,
            [1, 2, 3, 1, 4, 128, u64::from(1e-6f32.to_bits()), 1]
        );
    }

    /// The KDA calls keep the argument order GLM-5.3's host spelled (its `kda`, `scan` and
    /// `recur`): 16 heads of 128 at a rank of four.
    #[test]
    fn the_kda_calls_keep_the_kernels_argument_order() {
        let geometry = GdnGeometry::kda(16, 128, 4);
        let width = 16 * 128;
        assert_eq!(geometry.conv_width(), 3 * width);
        assert_eq!(geometry.groups(), 1);
        assert_eq!(geometry.conv_bytes(), 3 * 3 * width * 4);
        assert_eq!(geometry.state_bytes(), 16 * 128 * 128 * 4);
        let decay = kda_decay((1, 2, 3, 4), (16, 128), -5.0, 9);
        assert_eq!(
            (decay.grid, decay.block),
            ((flat_blocks(9 * width), 1, 1), (256, 1, 1))
        );
        assert_eq!(
            decay.args,
            [1, 2, 3, 4, 16, 128, u64::from((-5.0f32).to_bits()), 9]
        );
        let prep = geometry.kda_prep((1, 2), (3, 4), 9);
        assert_eq!((prep.grid, prep.block), ((16, 9, 1), (128, 1, 1)));
        assert_eq!(prep.args, [1, 2, 3, 4, width as u64, 16, 16, 128, 1]);
        assert_eq!(
            geometry.kda_scan_args((1, 2, 3, 4), 5, 6, 9, (0, 0, 0)),
            [1, 2, 3, 4, 5, 6, width as u64, 16, 16, 128, 1, 9, 0, 0, 0]
        );
        assert_eq!(
            geometry.kda_scan_args((1, 2, 3, 4), 5, 6, 9, (7, 3, 8)),
            [1, 2, 3, 4, 5, 6, width as u64, 16, 16, 128, 1, 9, 7, 3, 8]
        );
    }

    #[test]
    fn a_four_rank_share_still_fills_the_part() {
        let ((heads, splits, _), threads) = gdn_scan_shape(8);
        assert_eq!(heads, 8);
        assert!(8 * splits as usize >= 48);
        assert_eq!(threads as usize * splits as usize, 4 * GDN_VALUE);
    }
}
