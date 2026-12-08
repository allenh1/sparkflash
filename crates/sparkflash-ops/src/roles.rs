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

//! The role bodies a host composes around a layer's token mixer and feed-forward, and the device
//! capabilities they run on.
//!
//! A body takes explicit device buffers and a kernel table resolved when it is opened. It never
//! picks a projection kernel or a row path itself: [DeviceCx::project] is the arm's own GEMV or
//! GEMM dispatch, [DeviceCx::sum] its collective in rank order, and a fused or unfused path is an
//! argument the host passes. An arm calls a body through a small adapter, so the launches, their
//! order and their arguments stay the arm's.
//!
//! The bodies here include the shared shapes of three roles: [ManifoldMixer] (the residual's
//! hyper-connection streams, a frame around each branch), [PooledIndexer] (the selection a token
//! mixer holds) and [EngramSide] (a lookup that lands on the layer input). Each carries its
//! geometry, the bounds of the kernels it launches and its kernel table. The mix and the indexer
//! are GLM's passes, moved in with a `stated` switch that takes the producer's BF16 types; the
//! Engram side refuses by name until DeepSeek's gate and write move in.

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, Kernel};
use sparkflash_kernels::images::Image;
use sparkflash_model::TpPlan;
use sparkflash_model::architecture::{
    Activation, EngramGeometry, HyperConnection, Indexer, Switch,
};
use sparkflash_model::backend::BackendError;
use sparkflash_weights::mhc::HcGeometry;

use crate::calls::{self, BLOCK, Call};
use crate::indexer::{MAX_BUDGET_BLOCKS, MAX_SELECTED_TOKENS};
use crate::moe::Launch;
use crate::parts::CATALOGUE;
use crate::plan::Precision;

/// The error code of a role body's refusals.
const ROLE: &str = "role";

/// TOKEN_MHC_MAX_HC: the most streams `token_mhc_in` and `token_mhc_post` hold.
pub const MAX_STREAMS: usize = 5;
/// TOKEN_MHC_COLUMNS: the columns of every stream copy a thread of `token_mhc_in` holds, so the hidden
/// width is a multiple of [BLOCK] of at most this many.
pub const MIX_COLUMNS: usize = 16;
/// TOKEN_SPARSE_MAX_POOL: the most keys `token_sparse_pool` pools into one.
pub const MAX_POOL: usize = 16;
/// TOKEN_SPARSE_MAX_INDEX_HEADS: the most indexer heads `token_sparse_index_scores` scores.
pub const MAX_INDEX_HEADS: usize = 32;
/// TOKEN_SPARSE_MAX_INDEX_DIM: the widest indexer head `token_sparse_index_scores` reads.
pub const MAX_INDEX_DIM: usize = 128;
/// TOKEN_QSA_MAX_HEADS: the most index heads `token_qsa_scores` scores.
pub const MAX_MEAN_POOL_HEADS: usize = 8;

/// One loaded kernel and the catalogue entry it was resolved from: the image's symbol list and
/// the catalogue's precision mask are checked at load, so a launch site holds a handle rather
/// than a name it looked up.
#[derive(Clone, Copy, Debug)]
pub struct Bound {
    kernel: Kernel,
    precision: Precision,
}

impl Bound {
    /// Whether `image` exports `symbol` and the catalogue carries it at `precision`.
    ///
    /// # Errors
    /// The symbol the image does not export, or the precision the catalogue does not carry it at.
    pub fn carried(image: Image, symbol: &'static str, precision: Precision) -> Result<(), String> {
        if !image.exported_symbols().contains(&symbol) {
            return Err(format!("{} does not export {symbol}", image.name()));
        }
        let carried = CATALOGUE.iter().any(|entry| {
            entry.image == image
                && entry
                    .symbols
                    .iter()
                    .any(|candidate| candidate.name == symbol && candidate.accepts(precision))
        });
        if !carried {
            return Err(format!(
                "the catalogue carries no {symbol} in {} accepting {}",
                image.name(),
                precision.name()
            ));
        }
        Ok(())
    }

    /// Resolve `symbol` in `image` at `precision` and load it from `cubin`.
    ///
    /// # Errors
    /// A symbol the image does not export, one the catalogue does not carry at this precision,
    /// or the driver's load refusal.
    pub fn new(
        cuda: &Cuda,
        image: Image,
        cubin: &'static [u8],
        symbol: &'static str,
        precision: Precision,
    ) -> Result<Self, String> {
        Self::carried(image, symbol, precision)?;
        let (_, kernel) = cuda.load_named(cubin, symbol)?;
        Ok(Self { kernel, precision })
    }

    /// [Self::new] for a body loaded with a dynamic shared-memory reservation.
    ///
    /// # Errors
    /// As [Self::new], or the driver's attribute call.
    pub fn shared(
        cuda: &Cuda,
        image: Image,
        cubin: &'static [u8],
        symbol: &'static str,
        precision: Precision,
        shared_bytes: u32,
    ) -> Result<Self, String> {
        Self::carried(image, symbol, precision)?;
        let (_, kernel) = cuda.load_named_shared(cubin, symbol, shared_bytes)?;
        Ok(Self { kernel, precision })
    }

    /// The loaded driver function.
    #[must_use]
    pub const fn kernel(self) -> Kernel {
        self.kernel
    }

    /// The arithmetic the catalogue entry accepts this body at.
    #[must_use]
    pub const fn precision(self) -> Precision {
        self.precision
    }

    /// The dynamic shared-memory reservation the handle was loaded with, 0 for none.
    #[must_use]
    pub fn shared_bytes(self) -> u32 {
        self.kernel.shared_bytes()
    }
}

// SAFETY: a Kernel is an opaque driver function word, and the handle only names it. The context
// that owns the module outlives every body that holds one.
unsafe impl Send for Bound {}
unsafe impl Sync for Bound {}

impl From<Bound> for Kernel {
    fn from(bound: Bound) -> Self {
        bound.kernel
    }
}

/// A role body's kernels: the image they live in and each symbol at the arithmetic it runs at.
///
/// [Self::check] resolves the table against the catalogue and the image's export list without
/// loading anything, so a host can refuse a checkpoint before it opens a body; [Self::load]
/// loads every symbol from the image this build embeds. A body loads its table when it is opened,
/// so a host that frames no such role loads none of its kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelTable<const N: usize> {
    /// The image every symbol is in.
    pub image: Image,
    /// The symbols and the arithmetic each runs at, in the order [Self::load] returns them.
    pub symbols: [(&'static str, Precision); N],
}

impl<const N: usize> KernelTable<N> {
    /// Whether every symbol is exported by the image and carried by the catalogue at its
    /// precision.
    ///
    /// # Errors
    /// The first symbol [Bound::carried] refuses.
    pub fn check(&self) -> Result<(), String> {
        self.symbols
            .iter()
            .try_for_each(|&(symbol, precision)| Bound::carried(self.image, symbol, precision))
    }

    /// Loads every symbol from the image this build embeds.
    ///
    /// # Errors
    /// An image this build does not embed, or as [Bound::new].
    pub fn load(&self, cuda: &Cuda) -> Result<[Bound; N], String> {
        let cubin = self.image.bytes();
        if cubin.is_empty() {
            return Err(format!(
                "this build embeds no {} image to load {:?} from",
                self.image.name(),
                self.symbols
            ));
        }
        let mut loaded = Vec::with_capacity(N);
        for (symbol, precision) in self.symbols {
            loaded.push(Bound::new(cuda, self.image, cubin, symbol, precision)?);
        }
        loaded
            .try_into()
            .map_err(|_| "a kernel table loaded the wrong count".to_owned())
    }
}

/// One segment of a pass: a run of rows that belong to one sequence.
#[derive(Debug, Clone, Copy)]
pub struct SegmentRows<'a> {
    /// The segment's first row in the pass.
    pub first: usize,
    /// Its rows.
    pub rows: usize,
    /// The sequence's position before the pass: the segment's first row is this position.
    pub position: usize,
    /// The part's regions in this sequence's lane, in the order the part declares them. A
    /// positional region is backed up to `position + rows` rows.
    pub regions: &'a [Deviceptr],
    /// A verify pass's snapshot slabs, one for each of the part's recurrent regions in their
    /// order: slab r holds `rows` copies of its region a region's bytes apart, copy t the region
    /// as it stood after the segment's row t. Empty when the pass keeps none.
    pub snapshots: &'a [Deviceptr],
    /// The sequence's multimodal rotary table when its prompt holds images (Qwen's mRoPE): a
    /// grouped-query body turns its rows through [GqaAttention::with_mrope]'s kernel, and one
    /// opened without it refuses the segment. `None`: every axis at the row's slot.
    pub rotary: Option<calls::MropeTable>,
}

/// The launch half of a body's host: every launch on the host's stream, in the order the body
/// makes it. A body that only launches (the embedding, a norm) asks for this alone, so a host
/// whose passes are not a [DeviceCx] runs it too.
pub trait Launcher {
    /// Launches `kernel` over `launch` with `args`, pointers as device addresses.
    ///
    /// # Errors
    /// The driver's refusal.
    fn launch(
        &self,
        kernel: impl Into<Kernel>,
        launch: Launch,
        args: &[u64],
    ) -> Result<(), BackendError>;

    /// Launches a typed call of the shared token kernels ([crate::calls]).
    ///
    /// # Errors
    /// The driver's refusal.
    fn call<const N: usize>(
        &self,
        kernel: impl Into<Kernel>,
        call: Call<N>,
    ) -> Result<(), BackendError> {
        self.launch(kernel, (call.grid, call.block), &call.args)
    }
}

/// What a role body asks of the host it runs in, for one pass: its launches ([Launcher]), its
/// rows, its share, the arm's projection and its sums.
pub trait DeviceCx: Launcher {
    /// The arm's projection: a weight [Self::project] multiplies by, in the arm's own format.
    type Linear: ?Sized;

    /// The rows of the pass.
    fn rows(&self) -> usize;

    /// The segments, in row order.
    fn segments(&self) -> impl Iterator<Item = SegmentRows<'_>> + '_;

    /// The rank's share of a sharded group, `None` at one rank.
    fn share(&self) -> Option<TpPlan>;

    /// `output[rows][linear's rows] = input[rows][linear's columns] x linearᵀ` on the arm's
    /// own projection dispatch, for `rows` rows.
    ///
    /// # Errors
    /// A format the arm does not project, or the driver's refusal.
    fn project(
        &self,
        linear: &Self::Linear,
        input: Deviceptr,
        output: Deviceptr,
        rows: usize,
    ) -> Result<(), BackendError>;

    /// [Self::project] into rows `stride` floats apart, a row's first `linear's rows` values
    /// written: a body that lays several projections side by side in one row (KDA's q, k and v
    /// before their conv). A host whose dispatch takes no output stride refuses by name.
    ///
    /// # Errors
    /// A host with no strided projection, a format the arm does not project, or the driver's
    /// refusal.
    fn project_strided(
        &self,
        linear: &Self::Linear,
        input: Deviceptr,
        (output, stride): (Deviceptr, usize),
        rows: usize,
    ) -> Result<(), BackendError> {
        let _ = (linear, input, output);
        Err(BackendError::new(
            ROLE,
            format!(
                "a body asked for {rows} projected rows {stride} floats apart, and this host's projection writes packed rows only"
            ),
        ))
    }

    /// The low-rank mix's up projection fused with its typed mix
    /// ([crate::tiled::TiledProjection::project_mix]): `linear` the up weight with each column's
    /// four streams' rows interleaved, `input` the bottleneck rows, `normed` the streams' normed
    /// rows, the mix into `mixed`. Returns false, launching nothing, where the host does not fuse
    /// them for these rows, and the body projects and mixes apart.
    ///
    /// # Errors
    /// The driver's refusal.
    fn project_mix(
        &self,
        linear: &Self::Linear,
        (input, normed, mixed): (Deviceptr, Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<bool, BackendError> {
        let _ = (linear, input, normed, mixed, rows);
        Ok(false)
    }

    /// Whether [Self::project_bf16_rows] takes `linear` over `rows` rows.
    fn takes_bf16_rows(&self, linear: &Self::Linear, rows: usize) -> bool {
        let _ = (linear, rows);
        false
    }

    /// Whether [Self::project_mix16] takes `linear` over `rows` rows.
    fn takes_mix16(&self, linear: &Self::Linear, rows: usize) -> bool {
        let _ = (linear, rows);
        false
    }

    /// [Self::project] over input rows stored as BF16 words, the bits of f32 rows holding the
    /// same (BF16) values, where [Self::takes_bf16_rows] says the host reads them.
    ///
    /// # Errors
    /// A projection the host does not read BF16 rows into, or the driver's refusal.
    fn project_bf16_rows(
        &self,
        linear: &Self::Linear,
        input: Deviceptr,
        output: Deviceptr,
        rows: usize,
    ) -> Result<(), BackendError> {
        let _ = (linear, input, output);
        Err(BackendError::new(
            ROLE,
            format!("this host does not project {rows} rows of BF16 words"),
        ))
    }

    /// [Self::project_mix] over normed rows stored as BF16 words, where [Self::takes_mix16]
    /// says the host fuses it.
    ///
    /// # Errors
    /// A projection the host does not fuse so, or the driver's refusal.
    fn project_mix16(
        &self,
        linear: &Self::Linear,
        mix: (Deviceptr, Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<(), BackendError> {
        let _ = (linear, mix);
        Err(BackendError::new(
            ROLE,
            format!("this host does not fuse the mix over {rows} BF16 normed rows"),
        ))
    }

    /// Sums `rows` rows of `width` partial floats at `partial` over the group in rank order, in
    /// place: nothing at one rank.
    ///
    /// # Errors
    /// More floats than the collective holds, or a collective failure.
    fn sum(&self, partial: Deviceptr, rows: usize, width: usize) -> Result<(), BackendError>;

    /// Copies `bytes` to `to`, ahead of the pass's next launch.
    ///
    /// # Errors
    /// The driver's refusal.
    fn upload(&self, to: Deviceptr, bytes: &[u8]) -> Result<(), BackendError>;
}

/// The token embedding: `token_embed` widening a token's BF16 row of the table to f32, `streams`
/// copies of it a row (the residual's hyper-connection streams, one for a plain residual).
///
/// Which rows a rank holds (a vocabulary share), where the ids are staged and what a row the
/// rank does not hold gets are the host's: the body launches the rows it is handed.
#[derive(Debug, Clone, Copy)]
pub struct Embed {
    kernel: Bound,
    table: Deviceptr,
    hidden: usize,
    width: usize,
}

impl Embed {
    /// The embedding's kernel.
    pub const TABLE: KernelTable<1> = KernelTable {
        image: Image::Token,
        symbols: [("token_embed", Precision::Bf16)],
    };

    /// `kernel` (the loaded `token_embed`) over `table`'s `hidden`-wide rows, `streams` copies a
    /// row.
    ///
    /// # Errors
    /// Another kernel, or no row or stream, by name.
    pub fn new(
        kernel: Bound,
        table: Deviceptr,
        hidden: usize,
        streams: usize,
    ) -> Result<Self, BackendError> {
        let [(symbol, _)] = Self::TABLE.symbols;
        runs(kernel, symbol, "the embedding")?;
        if hidden == 0 || streams == 0 {
            return Err(BackendError::new(
                ROLE,
                format!("an embedding of {hidden}-wide rows in {streams} streams"),
            ));
        }
        Ok(Self {
            kernel,
            table,
            hidden,
            width: hidden * streams,
        })
    }

    /// The floats a row takes in `out`.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// `rows` rows into `out`, row `t` the table row of the id at `tokens[t]` (`[rows]` u32 the
    /// device reads), in one launch.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn rows<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        out: Deviceptr,
        tokens: Deviceptr,
        rows: usize,
    ) -> Result<(), BackendError> {
        cx.call(
            self.kernel,
            calls::embed_rows(
                self.table.0,
                out.0,
                tokens.0,
                (self.hidden, self.width),
                rows,
            ),
        )
    }

    /// Table row `row` into the row at `out`, one launch.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn row<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        out: Deviceptr,
        row: u32,
    ) -> Result<(), BackendError> {
        cx.call(
            self.kernel,
            calls::embed(self.table.0, out.0, row, (self.hidden, self.width)),
        )
    }

    /// Each of `rows` into the next row from `out`, a launch a row.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn each<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        out: Deviceptr,
        rows: &[u32],
    ) -> Result<(), BackendError> {
        rows.iter()
            .enumerate()
            .try_for_each(|(at, &row)| self.row(cx, out.offset(at * self.width * 4), row))
    }
}

/// Whether `kernel` is `symbol`, the kernel `role` runs.
pub(crate) fn runs(kernel: Bound, symbol: &str, role: &str) -> Result<(), BackendError> {
    let name = kernel.kernel().name();
    if name == symbol {
        Ok(())
    } else {
        Err(BackendError::new(
            ROLE,
            format!("{role} runs {symbol}, not {name}"),
        ))
    }
}

/// RMSNorm: `token_rmsnorm` over contiguous rows, a block a group, and `token_rmsnorm_rows` over
/// rows a stride apart, a block a row's group. The plan ([calls::RmsNorm]) carries the buffers,
/// the epsilon and the flags: zero-centred gains, and per-head groups each taking the same gains.
#[derive(Clone, Copy, Debug)]
pub struct Norm {
    contiguous: Bound,
    strided: Option<Bound>,
}

impl Norm {
    /// The contiguous norm and the strided one.
    pub const TABLE: KernelTable<2> = KernelTable {
        image: Image::Token,
        symbols: [
            ("token_rmsnorm", Precision::Bf16),
            ("token_rmsnorm_rows", Precision::Bf16),
        ],
    };

    /// `contiguous` (the loaded `token_rmsnorm`) and, when the arm loads it, `strided`
    /// (`token_rmsnorm_rows`).
    ///
    /// # Errors
    /// Another kernel in either place, by name.
    pub fn new(contiguous: Bound, strided: Option<Bound>) -> Result<Self, String> {
        let [(rows, _), (rows_strided, _)] = Self::TABLE.symbols;
        runs(contiguous, rows, "the norm").map_err(|error| error.to_string())?;
        if let Some(strided) = strided {
            runs(strided, rows_strided, "the strided norm").map_err(|error| error.to_string())?;
        }
        Ok(Self {
            contiguous,
            strided,
        })
    }

    /// The contiguous norm's kernel.
    #[must_use]
    pub const fn contiguous(&self) -> Bound {
        self.contiguous
    }

    /// `plan` over `rows` contiguous rows, one launch.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        plan: calls::RmsNorm,
        rows: usize,
    ) -> Result<(), BackendError> {
        cx.call(self.contiguous, plan.call(rows))
    }

    /// `plan` over `rows` rows, `src_stride` floats apart in the input and `dst_stride` in the
    /// output, one launch.
    ///
    /// # Errors
    /// An arm that loaded no strided norm, by name, or the driver's refusal.
    pub fn strided<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        plan: calls::RmsNorm,
        rows: usize,
        (src_stride, dst_stride): (usize, usize),
    ) -> Result<(), BackendError> {
        let Some(strided) = self.strided else {
            return Err(BackendError::new(
                ROLE,
                "this arm loaded no token_rmsnorm_rows for a strided norm",
            ));
        };
        cx.call(strided, plan.rows_call(rows, src_stride, dst_stride))
    }
}

/// LayerNorm with gains and biases (`token_layer_norm`): a block a row, `width` floats a row.
#[derive(Clone, Copy, Debug)]
pub struct LayerNorm {
    kernel: Bound,
}

impl LayerNorm {
    /// The layer norm's kernel.
    pub const TABLE: KernelTable<1> = KernelTable {
        image: Image::Decode,
        symbols: [("token_layer_norm", Precision::Bf16)],
    };

    /// `kernel`, the loaded `token_layer_norm`.
    ///
    /// # Errors
    /// Another kernel, by name.
    pub fn new(kernel: Bound) -> Result<Self, String> {
        let [(symbol, _)] = Self::TABLE.symbols;
        runs(kernel, symbol, "the layer norm").map_err(|error| error.to_string())?;
        Ok(Self { kernel })
    }

    /// `rows` rows of `width` floats from `input`, normed by `(gains, biases)` (BF16) at `eps`
    /// into `output`, one launch. With `stated` the input is read and the output written as the
    /// producer's BF16 values.
    ///
    /// # Errors
    /// The driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        input: Deviceptr,
        (gains, biases): (Deviceptr, Deviceptr),
        output: Deviceptr,
        width: usize,
        (eps, stated): (f32, bool),
        rows: usize,
    ) -> Result<(), BackendError> {
        cx.launch(
            self.kernel,
            ((rows as u32, 1, 1), (BLOCK, 1, 1)),
            &[
                input.0,
                gains.0,
                biases.0,
                output.0,
                width as u64,
                u64::from(eps.to_bits()),
                u64::from(stated),
            ],
        )
    }
}

/// nGPT's norm (`dory_justnorm`): every row of `width` floats scaled to unit length in place, a
/// block a row.
#[derive(Clone, Copy, Debug)]
pub struct NgptNorm {
    kernel: Bound,
}

impl NgptNorm {
    /// The nGPT norm's kernel.
    pub const TABLE: KernelTable<1> = KernelTable {
        image: Image::Dory,
        symbols: [("dory_justnorm", Precision::Bf16)],
    };

    /// `kernel`, the loaded `dory_justnorm`.
    ///
    /// # Errors
    /// Another kernel, by name.
    pub fn new(kernel: Bound) -> Result<Self, String> {
        let [(symbol, _)] = Self::TABLE.symbols;
        runs(kernel, symbol, "the nGPT norm").map_err(|error| error.to_string())?;
        Ok(Self { kernel })
    }

    /// `rows` rows of `width` floats at `values`, each to unit length in place, one launch.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        values: Deviceptr,
        width: usize,
        rows: usize,
    ) -> Result<(), BackendError> {
        cx.launch(
            self.kernel,
            ((1, rows as u32, 1), (BLOCK, 1, 1)),
            &[values.0, width as u64],
        )
    }
}

/// The device rows the token expert passes read and write.
#[derive(Clone, Copy, Debug)]
pub struct ExpertRows {
    /// The chosen experts, `[rows][top_k]` i32.
    pub indices: Deviceptr,
    /// The routing weights, `[rows][weight_stride]` f32.
    pub weights: Deviceptr,
    /// The rows the experts read, `[rows][hidden]` f32.
    pub input: Deviceptr,
    /// The plan's run order, `[rows * top_k]` i32.
    pub sorted: Deviceptr,
    /// The plan's run bounds.
    pub runs: Deviceptr,
    /// The activations between gate/up and down, `[rows * top_k][intermediate]` f32.
    pub activated: Deviceptr,
    /// The weighted down rows, `[rows * top_k][hidden]` f32, which the combine sums.
    pub partials: Deviceptr,
}

/// The routed experts' shape the token passes take.
#[derive(Clone, Copy, Debug)]
pub struct ExpertShape {
    /// The experts the table holds.
    pub experts: usize,
    /// The slots a row routes to.
    pub top_k: usize,
    /// A row's floats.
    pub hidden: usize,
    /// An expert's intermediate width.
    pub intermediate: usize,
    /// The floats between one row's routing weights and the next's.
    pub weight_stride: usize,
}

/// The routed experts on the token kernels: the shared plan's runs of one expert's slots
/// ([crate::moe::MoePlanCall::runs]), then a gate/up and a down pass a run in one table format.
/// A format is its named bodies; one arm's pairing of another's never runs.
#[derive(Clone, Copy, Debug)]
pub struct TokenExperts {
    plan: Bound,
    gate_up: Bound,
    gate_up_clamped: Option<Bound>,
    down: Bound,
    scaled: bool,
    held: bool,
}

/// A layer's static activation rule on the token passes' inputs (ModelOpt's W4A4 recipe, doc 09
/// N3, `epilogue_quantize_nvfp4_static_rows`): the gate/up input quantised once a row under the
/// layer's gate/up input scale into `staged`, and the activations in place under its down scale.
/// Every expert of a layer shares each scale (the release calibrates one a projection a layer;
/// the attach refuses a layer whose experts differ), so a row is quantised once, not once a slot.
#[derive(Clone, Copy, Debug)]
pub struct StaticInputs {
    /// The loaded `epilogue_quantize_nvfp4_static_rows`.
    pub kernel: Bound,
    /// The gate/up input scale, one f32 on the device.
    pub gate_up: Deviceptr,
    /// The down input scale, one f32 on the device.
    pub down: Deviceptr,
    /// `[rows][hidden]` f32 the gate/up input is quantised into.
    pub staged: Deviceptr,
}

impl StaticInputs {
    /// The rule's kernel.
    pub const TABLE: KernelTable<1> = KernelTable {
        image: Image::RelativeStack,
        symbols: [("epilogue_quantize_nvfp4_static_rows", Precision::NvFp4)],
    };
    /// The rule's block (`EPILOGUE_QUANT_BLOCK`).
    const BLOCK: u32 = 256;
    /// The rule's element block.
    const GROUP: usize = 16;

    /// The rule over `rows` f32 rows of `width` from `x` into `y` (which may be `x`) under the
    /// scale at `scale`, each value rounded to BF16 when `typed`.
    fn quantize<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        (x, y): (Deviceptr, Deviceptr),
        scale: Deviceptr,
        (rows, width): (usize, usize),
        typed: bool,
    ) -> Result<(), BackendError> {
        self.quantize_forms(cx, ((x, 1), (y, 1)), scale, (rows, width), typed)
    }

    /// [Self::quantize] with `x` read and `y` written in their forms (the kernel's `planes`: 1
    /// f32, 3 one BF16 plane).
    fn quantize_forms<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        ((x, in_planes), (y, out_planes)): ((Deviceptr, u64), (Deviceptr, u64)),
        scale: Deviceptr,
        (rows, width): (usize, usize),
        typed: bool,
    ) -> Result<(), BackendError> {
        if !width.is_multiple_of(Self::GROUP) {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "the static NVFP4 activation rule reads rows of whole {}-element blocks; \
                     this rank's rows are {width} wide",
                    Self::GROUP
                ),
            ));
        }
        cx.launch(
            self.kernel,
            (
                (u32::try_from(rows).unwrap_or(u32::MAX), 1, 1),
                (Self::BLOCK, 1, 1),
            ),
            &[
                x.0,
                0,
                y.0,
                0,
                scale.0,
                rows as u64,
                width as u64,
                in_planes,
                out_planes,
                u64::from(typed),
            ],
        )
    }
}

/// The rows [HeldGroupedExperts::run] reads and writes over `count` rows of `top_k` slots.
#[derive(Clone, Copy, Debug)]
pub struct HeldGroupedRows {
    /// `[slots]` i32, the router's choice.
    pub indices: Deviceptr,
    /// `[count][hidden]` f32, the normed rows.
    pub input: Deviceptr,
    /// `[count][hidden]` BF16, the gate/up input after the static rule.
    pub staged: Deviceptr,
    /// `[slots]` i32, the plan's slot order.
    pub sorted: Deviceptr,
    /// `[4 * items]` i32, the plan's items.
    pub items: Deviceptr,
    /// One i32, the plan's item count.
    pub item_count: Deviceptr,
    /// `[slots][intermediate]` BF16, the held SwiGLU, then the down input after its rule.
    pub activated: Deviceptr,
    /// `[slots][hidden]` f32, each slot's down row, unweighted (`token_combine_held` holds and
    /// weighs it).
    pub partials: Deviceptr,
    /// At least `top_k` f32 ones, the routing weight the down pass reads for every slot.
    pub ones: Deviceptr,
}

/// The held routed experts over a prompt chunk on the tensor cores (doc 09 N3): [TokenExperts]'
/// held NVFP4 form under the static activation rule ([StaticInputs]), as the grouped MMA
/// (`bulk_moe_gate_up_held_head` / `bulk_moe_down_head_tail`). The shared plan cuts the chunk's
/// slots into items of [crate::moe::grouped::ITEM_ROWS] an expert, so each expert's weights are
/// read once a chunk, where the token passes read them once a [TokenExperts] run. The rule's
/// values are BF16 values, so the activations are the MMA's head plane alone and exact; the
/// weights are exact in BF16 (E2M1 x E4M3); each projection's sum is f32 in the tile's order, a
/// different order from the token passes' (`token-experts-typed-gate` holds both to the host).
#[derive(Clone, Copy, Debug)]
pub struct HeldGroupedExperts {
    plan: Bound,
    gate_up: Bound,
    down: Bound,
}

impl HeldGroupedExperts {
    /// The passes.
    pub const TABLE: KernelTable<2> = KernelTable {
        image: Image::BulkPrefill,
        symbols: [
            ("bulk_moe_gate_up_held_head", Precision::NvFp4),
            ("bulk_moe_down_head_tail", Precision::NvFp4),
        ],
    };
    /// The intermediate the tail form takes: whole halves of a K stage.
    const HALF_STAGE: usize = crate::moe::grouped::K_STAGE / 2;
    /// The rule's one-BF16-plane form (`epilogue_quant_read`'s `planes` 3).
    const BF16_ROWS: u64 = 3;

    /// Opens the plan and the passes.
    ///
    /// # Errors
    /// As [KernelTable::load].
    pub fn open(cuda: &Cuda) -> Result<Self, String> {
        let [plan] = ScaledExperts::PLAN.load(cuda)?;
        let [gate_up, down] = Self::TABLE.load(cuda)?;
        Ok(Self {
            plan,
            gate_up,
            down,
        })
    }

    /// Whether the tiles cover an expert of `hidden` and `intermediate` on this rank, at most
    /// [crate::moe::MAX_EXPERTS] of them.
    #[must_use]
    pub const fn fits(hidden: usize, intermediate: usize, experts: usize) -> bool {
        use crate::moe::grouped::{DOWN_COLUMNS, K_STAGE};
        hidden.is_multiple_of(DOWN_COLUMNS)
            && hidden.is_multiple_of(K_STAGE)
            && intermediate.is_multiple_of(Self::HALF_STAGE)
            && intermediate > 0
            && experts <= crate::moe::MAX_EXPERTS
    }

    /// The plan, the gate/up input's rule, gate/up with the held SwiGLU, the down input's rule
    /// and down over `count` rows of `table` (`[experts][6]` gate, up and down codes and scales)
    /// and `scales` (`[experts][3]` weight globals). `rows.partials` gets each slot's row.
    ///
    /// # Errors
    /// A shape the tiles do not cover, by name, or the driver's refusal.
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        (table, scales): (Deviceptr, Deviceptr),
        rows: &HeldGroupedRows,
        shape: ExpertShape,
        count: usize,
        rule: &StaticInputs,
    ) -> Result<(), BackendError> {
        use crate::moe::grouped;
        let ExpertShape {
            experts,
            top_k,
            hidden,
            intermediate,
            ..
        } = shape;
        if !Self::fits(hidden, intermediate, experts) {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "the held grouped experts' tiles do not cover hidden {hidden}, intermediate \
                     {intermediate} and {experts} experts; {EXPERT_WALK_ENV}=items walks them on \
                     the token passes"
                ),
            ));
        }
        let slots = count * top_k;
        let items = grouped::items(slots, experts);
        let grid_items =
            u32::try_from(items).map_err(|error| BackendError::new(ROLE, error.to_string()))?;
        let plan = crate::moe::MoePlanCall::items(
            rows.indices.0,
            rows.sorted.0,
            (rows.items.0, rows.item_count.0),
            (slots, experts, top_k),
            grouped::ITEM_ROWS,
            items,
        );
        cx.launch(self.plan, crate::moe::MoePlanCall::launch(), &plan.args())?;
        rule.quantize_forms(
            cx,
            ((rows.input, 1), (rows.staged, Self::BF16_ROWS)),
            rule.gate_up,
            (count, hidden),
            true,
        )?;
        let block = (grouped::THREADS, 1, 1);
        cx.launch(
            self.gate_up,
            (
                (
                    intermediate.div_ceil(grouped::GATE_UP_COLUMNS) as u32,
                    grid_items,
                    1,
                ),
                block,
            ),
            &[
                table.0,
                scales.0,
                rows.sorted.0,
                rows.items.0,
                rows.item_count.0,
                rows.staged.0,
                0,
                rows.activated.0,
                0,
                top_k as u64,
                hidden as u64,
                intermediate as u64,
            ],
        )?;
        rule.quantize_forms(
            cx,
            (
                (rows.activated, Self::BF16_ROWS),
                (rows.activated, Self::BF16_ROWS),
            ),
            rule.down,
            (slots, intermediate),
            true,
        )?;
        cx.launch(
            self.down,
            (
                ((hidden / grouped::DOWN_COLUMNS) as u32, grid_items, 1),
                block,
            ),
            &[
                table.0,
                scales.0,
                rows.sorted.0,
                rows.items.0,
                rows.item_count.0,
                rows.activated.0,
                0,
                rows.ones.0,
                rows.partials.0,
                top_k as u64,
                hidden as u64,
                intermediate as u64,
                // Every slot reads the same ones.
                0,
            ],
        )
    }
}

/// The rows [GroupedTokenExperts::run] reads and writes over `count` rows of `top_k` slots.
#[derive(Clone, Copy, Debug)]
pub struct GroupedTokenRows {
    /// `[slots]` i32, the router's choice.
    pub indices: Deviceptr,
    /// `[count][weight_stride]` f32, each row's routing weights in its first `top_k` entries
    /// (unread by the held form, whose combine weighs the rows).
    pub weights: Deviceptr,
    /// `[count][hidden]` f32, the normed rows.
    pub input: Deviceptr,
    /// `[slots]` i32, the plan's slot order.
    pub sorted: Deviceptr,
    /// `[4 * items]` i32, the plan's items.
    pub items: Deviceptr,
    /// One i32, the plan's item count.
    pub item_count: Deviceptr,
    /// The gate's and the up's f32 sums: `[slots][intermediate]` each, or for the BF16 form one
    /// such plane a K slice ([GroupedTokenExperts::gate_up_floats] floats each).
    pub gate: Deviceptr,
    /// See [Self::gate].
    pub up: Deviceptr,
    /// `[slots][intermediate]` f32, the SwiGLU.
    pub activated: Deviceptr,
    /// `[slots][hidden]` f32, each slot's down row as [TokenExperts]' pass of the same form
    /// writes it for the combine: under its routing weight (FP8), or held and unweighted (BF16).
    pub partials: Deviceptr,
}

/// The forms [GroupedTokenExperts] runs: the arithmetic of one of [TokenExperts]' forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupedTokenForm {
    /// The plain FP8 form: E4M3 weights with one BF16 inverse scale a 128 x 128 tile, the
    /// SwiGLU in f32 and each slot's down row weighted.
    Fp8,
    /// The held BF16 form (doc 12 L4, D243: one expert arithmetic at every row count): BF16 weights, `token_swiglu_held` over the gate's
    /// and the up's sums (held on the read, clamped where the release clamps) and each slot's
    /// down row rounded to BF16 and unweighted, for the held combine to weigh.
    Bf16Held,
}

/// Routed experts on the tensor cores at any row count: one of [TokenExperts]' forms as the
/// grouped MMA on the shared prefill tile. The shared plan cuts the slots into items of
/// [crate::moe::grouped::ITEM_ROWS] an expert, so each expert's weights are read once a pass.
/// The plain FP8 form (carried from the Qwen crate onto the base by doc 11 C2) runs
/// `bulk_moe_gate_up_fp8` / `bulk_moe_swiglu_fp8` / `bulk_moe_down_fp8`; the held BF16 form
/// (Laguna's token route) `bulk_moe_gate_up_bf16` / `token_swiglu_held_parts` /
/// `bulk_moe_down_bf16`, its gate and up in one launch over the layer's K slices
/// ([Self::slices]), which `token_swiglu_held_parts` adds in order.
/// Gate and up read the f32 activation as the tile's two BF16 planes (head and remainder) and
/// E4M3 or BF16 weights, exact in BF16; each projection's sum is f32 in the tile's order, a
/// different order from the token passes' (a numerics note under the numerics policy, D67). The tile computes each row
/// from its own activation alone, so a decode lane's rows do not change with the rows beside it.
#[derive(Clone, Copy, Debug)]
pub struct GroupedTokenExperts {
    plan: Bound,
    gate_up: Bound,
    swiglu: Bound,
    down: Bound,
    form: GroupedTokenForm,
    /// The held BF16 form's few-row passes, `[gate/up, down]` at 16 and at 32 rows an item
    /// ([Self::FEW_ROWS]).
    few: Option<[[Bound; 2]; 2]>,
    /// The most rows a step takes on [Self::few] ([Self::with_few_rows]).
    few_rows: usize,
}

impl GroupedTokenExperts {
    /// The plain FP8 passes.
    pub const FP8: KernelTable<3> = KernelTable {
        image: Image::BulkPrefill,
        symbols: [
            ("bulk_moe_gate_up_fp8", Precision::Fp8E4M3),
            ("bulk_moe_swiglu_fp8", Precision::Fp8E4M3),
            ("bulk_moe_down_fp8", Precision::Fp8E4M3),
        ],
    };
    /// The held BF16 form's gate/up and down passes.
    pub const BF16_HELD: KernelTable<2> = KernelTable {
        image: Image::BulkPrefill,
        symbols: [
            ("bulk_moe_gate_up_bf16", Precision::Bf16),
            ("bulk_moe_down_bf16", Precision::Bf16),
        ],
    };
    /// The held BF16 form's few-row passes (doc 12 L5): the tile's chain a warp eight columns,
    /// gate/up and down for items of at most 16 rows, then of at most 32.
    pub const FEW_ROWS: KernelTable<4> = KernelTable {
        image: Image::BulkPrefill,
        symbols: [
            ("bulk_moe_gate_up_bf16_rows16", Precision::Bf16),
            ("bulk_moe_down_bf16_rows16", Precision::Bf16),
            ("bulk_moe_gate_up_bf16_rows32", Precision::Bf16),
            ("bulk_moe_down_bf16_rows32", Precision::Bf16),
        ],
    };
    /// The most rows a step takes on the few-row passes: an item holds at most a step's rows (a
    /// row routes to an expert once), and the widest few-row pass holds 32.
    pub const FEW_ROWS_MOST: usize = 32;
    /// The held BF16 form's SwiGLU: the stated stacks' held activation over the K slices' sums.
    pub const HELD_SWIGLU: KernelTable<1> = KernelTable {
        image: Image::Token,
        symbols: [("token_swiglu_held_parts", Precision::Bf16)],
    };
    /// The most K slices a BF16 gate/up takes.
    const MAX_SLICES: usize = 4;
    /// The fewest 32-column K stages a slice keeps.
    const MIN_SLICE_STAGES: usize = 16;
    /// An FP8 width's unit: every width a 128 x 128 scale tile covers whole.
    const FP8_TILE: usize = 128;
    /// A BF16 width's unit: the tile's 32-column K stage and column tile.
    const BF16_STAGE: usize = 32;

    /// Opens the plan and `form`'s passes.
    ///
    /// # Errors
    /// As [KernelTable::load].
    pub fn open(cuda: &Cuda, form: GroupedTokenForm) -> Result<Self, String> {
        let [plan] = ScaledExperts::PLAN.load(cuda)?;
        let (gate_up, swiglu, down, few) = match form {
            GroupedTokenForm::Fp8 => {
                let [gate_up, swiglu, down] = Self::FP8.load(cuda)?;
                (gate_up, swiglu, down, None)
            }
            GroupedTokenForm::Bf16Held => {
                let [gate_up, down] = Self::BF16_HELD.load(cuda)?;
                let [swiglu] = Self::HELD_SWIGLU.load(cuda)?;
                let [up16, down16, up32, down32] = Self::FEW_ROWS.load(cuda)?;
                (
                    gate_up,
                    swiglu,
                    down,
                    Some([[up16, down16], [up32, down32]]),
                )
            }
        };
        Ok(Self {
            plan,
            gate_up,
            swiglu,
            down,
            form,
            few,
            few_rows: Self::FEW_ROWS_MOST,
        })
    }

    /// The same passes with steps of at most `rows` rows on the few-row passes (capped at
    /// [Self::FEW_ROWS_MOST]; 0 puts every step on the tile): a measurement's hook, since both
    /// give a row the same bits.
    #[must_use]
    pub const fn with_few_rows(self, rows: usize) -> Self {
        Self {
            few_rows: if rows < Self::FEW_ROWS_MOST {
                rows
            } else {
                Self::FEW_ROWS_MOST
            },
            ..self
        }
    }

    /// The form the passes run.
    #[must_use]
    pub const fn form(&self) -> GroupedTokenForm {
        self.form
    }

    /// Whether `form`'s tile covers an expert of `hidden` and `intermediate` on this rank, at
    /// most [crate::moe::MAX_EXPERTS] of them.
    #[must_use]
    pub const fn fits(
        form: GroupedTokenForm,
        hidden: usize,
        intermediate: usize,
        experts: usize,
    ) -> bool {
        let unit = match form {
            GroupedTokenForm::Fp8 => Self::FP8_TILE,
            GroupedTokenForm::Bf16Held => Self::BF16_STAGE,
        };
        hidden.is_multiple_of(unit)
            && intermediate.is_multiple_of(unit)
            && intermediate > 0
            && experts <= crate::moe::MAX_EXPERTS
    }

    /// The K slices the BF16 form's gate and up split a `hidden`-wide sum into: the most, up to
    /// [Self::MAX_SLICES], that cut the 32-column stages evenly and leave each slice at least
    /// [Self::MIN_SLICE_STAGES]. Fixed by the shape and never by the rows, so a value sums the
    /// same way in a prompt chunk, a verify block and a decode step, and a lane's rows stay its
    /// own. The FP8 form takes one.
    #[must_use]
    pub const fn slices(&self, hidden: usize) -> usize {
        if matches!(self.form, GroupedTokenForm::Fp8) {
            return 1;
        }
        let stages = hidden / Self::BF16_STAGE;
        let mut slices = Self::MAX_SLICES;
        while slices > 1
            && !(stages.is_multiple_of(slices) && stages / slices >= Self::MIN_SLICE_STAGES)
        {
            slices /= 2;
        }
        slices
    }

    /// The floats [GroupedTokenRows::gate] and [GroupedTokenRows::up] each hold for `slots`
    /// slots: a `[slots][intermediate]` plane a K slice.
    #[must_use]
    pub const fn gate_up_floats(&self, slots: usize, hidden: usize, intermediate: usize) -> usize {
        slots * intermediate * self.slices(hidden)
    }

    /// The rows an item holds and the most items `slots` slots over `experts` experts cut into
    /// (the item list [GroupedTokenRows::items] holds four words each). The FP8 form cuts the
    /// FP8 item walk's 32-row items; the BF16 form the tile's whole 128 rows
    /// ([crate::tiled::ITEM_ROWS]), so a prompt chunk reads an expert's weights once a 128 of its
    /// slots.
    #[must_use]
    pub const fn items(&self, slots: usize, experts: usize) -> (usize, usize) {
        match self.form {
            GroupedTokenForm::Fp8 => (
                crate::moe::grouped::ITEM_ROWS,
                crate::moe::grouped::items(slots, experts),
            ),
            GroupedTokenForm::Bf16Held => (
                crate::tiled::ITEM_ROWS,
                crate::tiled::grouped_items(slots, experts),
            ),
        }
    }

    /// The plan, gate and up, the SwiGLU and down over `count` rows of `table` (`[experts][6]`
    /// gate, up and down weights and their tile scales, zero words for BF16), the SwiGLU clamped
    /// at `limit` where the release declares one. `rows.partials` gets each slot's row as the
    /// form writes it; a slot the plan drops is zeroed.
    ///
    /// # Errors
    /// A shape the tile does not cover or a clamp on the FP8 form (whose SwiGLU has none), by
    /// name, or the driver's refusal.
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        table: Deviceptr,
        rows: &GroupedTokenRows,
        shape: ExpertShape,
        count: usize,
        limit: Option<f32>,
    ) -> Result<(), BackendError> {
        let slices = self.slices(shape.hidden);
        self.run_sliced(cx, table, rows, shape, count, limit, slices)
    }

    /// [Self::run] over `slices` K slices of the BF16 form's gate and up instead of the layer's
    /// own: a measurement's hook (the slices change the sums' order, so a serve takes
    /// [Self::slices]). `rows.gate` and `rows.up` hold `slices` planes.
    ///
    /// # Errors
    /// As [Self::run], and a slice count that does not cut the K stages evenly, or other than one
    /// on the FP8 form, by name.
    #[allow(clippy::too_many_arguments)]
    pub fn run_sliced<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        table: Deviceptr,
        rows: &GroupedTokenRows,
        shape: ExpertShape,
        count: usize,
        limit: Option<f32>,
        slices: usize,
    ) -> Result<(), BackendError> {
        use crate::moe::grouped;
        let ExpertShape {
            experts,
            top_k,
            hidden,
            intermediate,
            weight_stride,
        } = shape;
        if !Self::fits(self.form, hidden, intermediate, experts) {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "the grouped {:?} experts' tile does not cover hidden {hidden}, intermediate \
                     {intermediate} and {experts} experts; {EXPERT_WALK_ENV}=items walks them on \
                     the token passes",
                    self.form
                ),
            ));
        }
        if self.form == GroupedTokenForm::Fp8 && limit.is_some() {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "the grouped FP8 experts' SwiGLU has no clamp; {EXPERT_WALK_ENV}=items walks a \
                     clamped release on the token passes"
                ),
            ));
        }
        let stages = hidden / Self::BF16_STAGE;
        let sliced = match self.form {
            GroupedTokenForm::Fp8 => slices == 1,
            GroupedTokenForm::Bf16Held => slices >= 1 && stages.is_multiple_of(slices),
        };
        if !sliced {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "the grouped {:?} experts' gate and up cannot sum hidden {hidden} in {slices} \
                     K slices",
                    self.form
                ),
            ));
        }
        let slots = count * top_k;
        let (item_rows, items) = self.items(slots, experts);
        let grid_items =
            u32::try_from(items).map_err(|error| BackendError::new(ROLE, error.to_string()))?;
        let slot_rows =
            u32::try_from(slots).map_err(|error| BackendError::new(ROLE, error.to_string()))?;
        let plan = crate::moe::MoePlanCall::items(
            rows.indices.0,
            rows.sorted.0,
            (rows.items.0, rows.item_count.0),
            (slots, experts, top_k),
            item_rows,
            items,
        )
        .zeroing(rows.partials.0, hidden);
        cx.launch(self.plan, crate::moe::MoePlanCall::launch(), &plan.args())?;
        let block = (grouped::THREADS, 1, 1);
        let columns = |width: usize| width.div_ceil(Self::FP8_TILE) as u32;
        // A step of at most [Self::few_rows] rows takes the few-row passes (an item holds at
        // most the step's rows): four warps a block, eight columns a warp.
        const FEW_BLOCK: (u32, u32, u32) = (128, 1, 1);
        let few_columns = |width: usize| width.div_ceil(32) as u32;
        let few = match self.few {
            Some([narrow, wide]) if count <= self.few_rows => {
                Some(if count <= 16 { narrow } else { wide })
            }
            _ => None,
        };
        // A K slice's plane of gate or up.
        let plane = slots * intermediate;
        match self.form {
            GroupedTokenForm::Fp8 => {
                for (matrix, out) in [(0u64, rows.gate), (2, rows.up)] {
                    cx.launch(
                        self.gate_up,
                        ((columns(intermediate), 1, grid_items), block),
                        &[
                            table.0,
                            rows.items.0,
                            rows.input.0,
                            out.0,
                            intermediate as u64,
                            hidden as u64,
                            rows.sorted.0,
                            top_k as u64,
                            matrix,
                            // The slot-row stride.
                            intermediate as u64,
                        ],
                    )?;
                }
            }
            GroupedTokenForm::Bf16Held => cx.launch(
                few.map_or(self.gate_up, |[gate_up, _]| gate_up),
                (
                    (
                        few.map_or(columns(intermediate), |_| few_columns(intermediate)),
                        2 * slices as u32,
                        grid_items,
                    ),
                    few.map_or(block, |_| FEW_BLOCK),
                ),
                &[
                    table.0,
                    rows.items.0,
                    rows.input.0,
                    rows.gate.0,
                    rows.up.0,
                    intermediate as u64,
                    hidden as u64,
                    rows.sorted.0,
                    top_k as u64,
                    slices as u64,
                    plane as u64,
                ],
            )?,
        }
        match self.form {
            GroupedTokenForm::Fp8 => cx.launch(
                self.swiglu,
                (
                    (intermediate.div_ceil(256).max(1) as u32, slot_rows, 1),
                    (256, 1, 1),
                ),
                &[
                    rows.gate.0,
                    rows.up.0,
                    rows.activated.0,
                    slots as u64,
                    intermediate as u64,
                ],
            )?,
            GroupedTokenForm::Bf16Held => cx.call(
                self.swiglu,
                crate::calls::swiglu_held_parts(
                    (rows.gate.0, rows.up.0),
                    rows.activated.0,
                    plane,
                    limit.unwrap_or(0.0),
                    slices,
                ),
            )?,
        }
        let down = match few {
            Some(_) => ((few_columns(hidden), 1, grid_items), FEW_BLOCK),
            None => ((columns(hidden), 1, grid_items), block),
        };
        match self.form {
            GroupedTokenForm::Fp8 => cx.launch(
                self.down,
                down,
                &[
                    table.0,
                    rows.items.0,
                    rows.activated.0,
                    rows.weights.0,
                    rows.partials.0,
                    hidden as u64,
                    intermediate as u64,
                    rows.sorted.0,
                    top_k as u64,
                    weight_stride as u64,
                ],
            ),
            GroupedTokenForm::Bf16Held => cx.launch(
                few.map_or(self.down, |[_, down]| down),
                down,
                &[
                    table.0,
                    rows.items.0,
                    rows.activated.0,
                    rows.partials.0,
                    hidden as u64,
                    intermediate as u64,
                    rows.sorted.0,
                    top_k as u64,
                ],
            ),
        }
    }
}

impl TokenExperts {
    /// The formats: gate/up, its clamped form under a `swiglu_limit`, down, whether the bodies
    /// read the NVFP4 scale table, and whether they are held (a BF16 producer's types: the down
    /// rows unweighted, which `token_combine_held` weighs).
    pub const FORMS: [(&'static str, Option<&'static str>, &'static str, bool, bool); 6] = [
        (
            "token_expert_gate_up",
            None,
            "token_expert_down",
            true,
            false,
        ),
        (
            "token_expert_gate_up_fp8",
            Some("token_expert_gate_up_fp8_clamped"),
            "token_expert_down_fp8",
            false,
            false,
        ),
        (
            "token_expert_gate_up_bf16",
            Some("token_expert_gate_up_bf16_clamped"),
            "token_expert_down_bf16",
            false,
            false,
        ),
        (
            "token_expert_gate_up_held",
            None,
            "token_expert_down_held",
            true,
            true,
        ),
        (
            "token_expert_gate_up_fp8_held",
            Some("token_expert_gate_up_fp8_held_clamped"),
            "token_expert_down_fp8_held",
            false,
            true,
        ),
        (
            "token_expert_gate_up_bf16_held",
            Some("token_expert_gate_up_bf16_held_clamped"),
            "token_expert_down_bf16_held",
            false,
            true,
        ),
    ];

    /// `plan` (the loaded `moe_plan`) and one format's bodies; `gate_up_clamped` is the arm's
    /// clamped body when it loads one.
    ///
    /// # Errors
    /// A plan that is not `moe_plan`, or bodies of no one format, by name.
    pub fn new(
        plan: Bound,
        gate_up: Bound,
        gate_up_clamped: Option<Bound>,
        down: Bound,
    ) -> Result<Self, String> {
        runs(plan, "moe_plan", "the expert plan").map_err(|error| error.to_string())?;
        let name = gate_up.kernel().name();
        let Some(&(_, clamped, down_symbol, scaled, held)) =
            Self::FORMS.iter().find(|(symbol, ..)| *symbol == name)
        else {
            return Err(format!(
                "no token expert format has the gate/up body {name}"
            ));
        };
        runs(down, down_symbol, "this format's down pass").map_err(|error| error.to_string())?;
        if let Some(kernel) = gate_up_clamped {
            let Some(symbol) = clamped else {
                return Err(format!(
                    "{name} has no clamped form, not {}",
                    kernel.kernel().name()
                ));
            };
            runs(kernel, symbol, "this format's clamped gate/up")
                .map_err(|error| error.to_string())?;
        }
        Ok(Self {
            plan,
            gate_up,
            gate_up_clamped,
            down,
            scaled,
            held,
        })
    }

    /// Whether the bodies read the NVFP4 scale table.
    #[must_use]
    pub const fn scaled(&self) -> bool {
        self.scaled
    }

    /// Whether the bodies are held: each slot's down row written unweighted and BF16, for
    /// `token_combine_held` to weigh.
    #[must_use]
    pub const fn held(&self) -> bool {
        self.held
    }

    /// The plan, gate/up and down over `count` rows of `table` (and, for the scaled format,
    /// `scales`), the gate/up clamped at `limit` when one is given, and the inputs under a
    /// static activation rule when `inputs` gives one.
    ///
    /// # Errors
    /// A limit on a format with no clamped body, by name, or the driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        (table, scales): (Deviceptr, Deviceptr),
        rows: &ExpertRows,
        shape: ExpertShape,
        count: usize,
        (limit, inputs): (Option<f32>, Option<&StaticInputs>),
    ) -> Result<(), BackendError> {
        let ExpertShape {
            experts,
            top_k,
            hidden,
            intermediate,
            weight_stride,
        } = shape;
        let plan = crate::moe::MoePlanCall::runs(
            rows.indices.0,
            rows.sorted.0,
            rows.runs.0,
            (count * top_k, experts, top_k),
        );
        cx.launch(self.plan, crate::moe::MoePlanCall::launch(), &plan.args())?;
        let input = match inputs {
            Some(rule) => {
                rule.quantize(
                    cx,
                    (rows.input, rule.staged),
                    rule.gate_up,
                    (count, hidden),
                    self.held,
                )?;
                rule.staged
            }
            None => rows.input,
        };
        let mut gate_up = Vec::with_capacity(11);
        gate_up.push(table.0);
        if self.scaled {
            gate_up.push(scales.0);
        }
        gate_up.extend([
            rows.indices.0,
            rows.sorted.0,
            rows.runs.0,
            input.0,
            rows.activated.0,
            top_k as u64,
            hidden as u64,
            intermediate as u64,
        ]);
        let grid = crate::moe::token::gate_up_grid(intermediate, top_k, count);
        match limit {
            None => cx.launch(self.gate_up, grid, &gate_up)?,
            Some(limit) => {
                let Some(clamped) = self.gate_up_clamped else {
                    return Err(BackendError::new(
                        ROLE,
                        format!(
                            "a token expert pass under a swiglu_limit: {} has no clamped form",
                            self.gate_up.kernel().name()
                        ),
                    ));
                };
                gate_up.push(u64::from(limit.to_bits()));
                cx.launch(clamped, grid, &gate_up)?;
            }
        }
        if let Some(rule) = inputs {
            rule.quantize(
                cx,
                (rows.activated, rows.activated),
                rule.down,
                (count * top_k, intermediate),
                self.held,
            )?;
        }
        let mut down = Vec::with_capacity(12);
        down.push(table.0);
        if self.scaled {
            down.push(scales.0);
        }
        down.extend([
            rows.indices.0,
            rows.sorted.0,
            rows.runs.0,
            rows.weights.0,
            rows.activated.0,
            rows.partials.0,
            top_k as u64,
            hidden as u64,
            intermediate as u64,
            weight_stride as u64,
        ]);
        cx.launch(
            self.down,
            crate::moe::token::down_grid(hidden, top_k, count),
            &down,
        )
    }
}

/// Where a combined MoE row also lands: the widened residual's streams, each by its injection
/// weight, or nowhere (the combine writes the branch only).
#[derive(Clone, Copy, Debug)]
pub struct Injection {
    /// The widened residual the row is injected into; `None` writes the branch only.
    pub hyper: Option<Deviceptr>,
    /// The streams' injection weights.
    pub weights: Deviceptr,
    /// The streams.
    pub streams: usize,
}

impl Injection {
    /// No streams: the combine writes the branch only.
    pub const NONE: Self = Self {
        hyper: None,
        weights: Deviceptr(0),
        streams: 0,
    };
}

/// The MoE combine (`token_moe_combine`): a row's weighted expert partials plus its shared expert's
/// row, the latter under its sigmoid gate when the layer has one.
#[derive(Clone, Copy, Debug)]
pub struct Combine {
    kernel: Bound,
}

impl Combine {
    /// The combine's kernel.
    pub const TABLE: KernelTable<1> = KernelTable {
        image: Image::TokenExperts,
        symbols: [("token_moe_combine", Precision::Bf16)],
    };

    /// `kernel`, the loaded `token_moe_combine`.
    ///
    /// # Errors
    /// Another kernel, by name.
    pub fn new(kernel: Bound) -> Result<Self, String> {
        let [(symbol, _)] = Self::TABLE.symbols;
        runs(kernel, symbol, "the MoE combine").map_err(|error| error.to_string())?;
        Ok(Self { kernel })
    }

    /// `rows` combined rows into `out` from `partials` (`[rows * top_k][hidden]`) and `shared`
    /// (`[rows][hidden]`), gated by `shared_gate`'s logits when given, and injected per
    /// `injection`.
    ///
    /// # Errors
    /// The driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        out: Deviceptr,
        (partials, shared, shared_gate): (Deviceptr, Deviceptr, Option<Deviceptr>),
        injection: Injection,
        (top_k, hidden): (usize, usize),
        rows: usize,
    ) -> Result<(), BackendError> {
        cx.launch(
            self.kernel,
            crate::moe::combine_grid(hidden, rows),
            &[
                out.0,
                partials.0,
                shared.0,
                shared_gate.map_or(0, |gate| gate.0),
                injection.hyper.map_or(0, |hyper| hyper.0),
                injection.weights.0,
                top_k as u64,
                hidden as u64,
                injection.streams as u64,
            ],
        )
    }
}

/// A scaled expert matrix: its codes and block scales, `[experts][rows][...]` each, expert `e`
/// `e * stride` bytes past the first (a stride of zero is the dense stack's, one expert's bytes;
/// an arena holds each expert as its own aligned tensor, a uniform stride apart).
#[derive(Clone, Copy, Debug)]
pub struct ScaledMatrix {
    /// Packed E2M1 nibbles (NVFP4) or E4M3 bytes (MXFP8).
    pub codes: Deviceptr,
    /// E4M3 multipliers a 16 columns (NVFP4) or ue8m0 codes a 32 (MXFP8).
    pub scales: Deviceptr,
    /// The bytes from one expert's codes to the next's; zero for the dense stack.
    pub code_stride: u64,
    /// The bytes from one expert's scales to the next's; zero for the dense stack.
    pub scale_stride: u64,
}

/// A layer's routed experts in one of the scaled forms: NVFP4 with each expert's tensor-wide
/// factor (`amax / outer denominator`, [sparkflash_model::format::NvFp4Wide::Outer]) applied to
/// its output, a `[experts]` f32 vector a matrix; or MXFP8 with no per-expert factor. The gate/up
/// matrix keeps the checkpoint's interleaved rows (row `2c` the gate of column `c`, `2c + 1` its
/// up), `[experts][2 * intermediate][hidden]`; the down is `[experts][hidden][intermediate]`.
#[derive(Clone, Copy, Debug)]
pub enum ScaledForm {
    /// NVFP4 under the outer convention.
    Nvfp4 {
        /// The gate/up matrices' factors.
        gate_up: Deviceptr,
        /// The down matrices' factors.
        down: Deviceptr,
    },
    /// MXFP8 with 32-column ue8m0 blocks.
    Mxfp8,
}

/// One layer's scaled experts on this rank.
#[derive(Clone, Copy, Debug)]
pub struct ScaledLayer {
    /// The form and its factors.
    pub form: ScaledForm,
    /// The interleaved gate/up matrices.
    pub gate_up: ScaledMatrix,
    /// The down matrices.
    pub down: ScaledMatrix,
    /// The grouped MMA's table, laid out when a prompt's experts walk the tensor cores
    /// ([ExpertWalk::mma]).
    pub mma: Option<ScaledTable>,
    /// The release's rule for both projections' inputs (D127: activations follow the release's recipe), `None` for wide inputs.
    pub activation: Option<sparkflash_model::format::ActivationRule>,
}

/// Folds each of `rows` f32 row maxima at a device address over the ranks that each hold a run
/// of the row's columns, so the four-over-six rule's row global is the whole row's (D127: activations follow the release's recipe).
/// `None` where this rank holds whole rows.
pub type RowMaxFold<'f> = &'f dyn Fn(Deviceptr, usize) -> Result<(), BackendError>;

/// A layer's experts as the grouped MMA (`bulk_moe_gate_up_capped` / `bulk_moe_down` and their
/// `_mx8` forms) reads them: [Self::ENTRIES] pointers an expert (the interleaved gate/up's codes
/// and block scales, the same two one row on for the up rows, the down's codes and block scales),
/// [Self::SCALES] f32 outer scales an expert (the gate/up factor twice and the down's; ones for
/// MXFP8, which stores none), and ones the down pass reads as every slot's routing weight (the
/// mix applies the shares).
#[derive(Clone, Copy, Debug)]
pub struct ScaledTable {
    /// `[experts][ENTRIES]` u64 device addresses.
    pub table: Deviceptr,
    /// `[experts][SCALES]` f32.
    pub scales: Deviceptr,
    /// At least `top_k` f32 ones.
    pub ones: Deviceptr,
}

impl ScaledTable {
    /// The pointers an expert's row of the table holds.
    pub const ENTRIES: usize = 6;
    /// The outer scales an expert's row holds.
    pub const SCALES: usize = 3;
}

/// `SPARKFLASH_EXPERT_WALK`: how a prompt pass's scaled experts run.
pub const EXPERT_WALK_ENV: &str = "SPARKFLASH_EXPERT_WALK";

/// How a prompt pass walks its scaled experts. Decode and verify rows always take the band and
/// item walks, so a row's bits there do not depend on how many lanes share the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertWalk {
    /// The grouped MMA ([ScaledExperts::run_mma]) on the block-scaled tensor cores wherever the
    /// layer states its activation rule: the activation's own codes and block
    /// scales times the weight's (`kind::mxf4nvf4` for NVFP4, `kind::mxf8f6f4` for MXFP8), the
    /// outer scales on the f32 sum. A layer with wide inputs (no rule) takes [Self::Planes]'
    /// body, the one that multiplies an unquantized activation. The default.
    Mma,
    /// The grouped MMA with every weight exact in BF16 (E2M1 x E4M3, and MXFP8 under codes the
    /// open admits) and the activation's 16 significant bits in two BF16 planes, f32 sums in the
    /// tile's order: the release crate's served prompt walk, and [Self::Mma]'s before the prompt experts moved to the block-scaled tensor cores.
    Planes,
    /// The item walk ([ScaledExperts::run]), the decode rows' arithmetic.
    Items,
    /// Both: the item walk's mix is kept and the MMA's is compared with it, per layer and pass.
    Check,
}

impl ExpertWalk {
    /// The walk [EXPERT_WALK_ENV] names.
    ///
    /// # Errors
    /// A value that names no walk.
    pub fn from_env() -> Result<Self, String> {
        Self::choose(std::env::var(EXPERT_WALK_ENV).ok().as_deref())
    }

    /// The walk `value` names: unset or empty is [Self::Mma].
    ///
    /// # Errors
    /// A value that names no walk.
    pub fn choose(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None | Some("" | "mma") => Ok(Self::Mma),
            Some("planes") => Ok(Self::Planes),
            Some("items") => Ok(Self::Items),
            Some("check") => Ok(Self::Check),
            Some(other) => Err(format!(
                "{EXPERT_WALK_ENV}={other}: the scaled experts walk mma, planes, items or check"
            )),
        }
    }

    /// Whether a prompt pass runs the grouped MMA.
    #[must_use]
    pub const fn mma(self) -> bool {
        !matches!(self, Self::Items)
    }

    /// Whether the MMA multiplies a stated rule's quantized activation as its codes.
    #[must_use]
    pub const fn native(self) -> bool {
        matches!(self, Self::Mma | Self::Check)
    }
}

/// The rows a scaled expert pass reads and writes. `slots` is `rows * top_k`.
#[derive(Clone, Copy, Debug)]
pub struct ScaledRows {
    /// `[rows][hidden]` f32, the normed stream.
    pub input: Deviceptr,
    /// `[slots]` i32, the router's choice.
    pub indices: Deviceptr,
    /// `[slots]` f32, the router's shares.
    pub shares: Deviceptr,
    /// `[slots]` f32, each slot's share in the mix.
    pub mix_shares: Deviceptr,
    /// `[slots]` i32, each slot's expert as the plan sorts it.
    pub local: Deviceptr,
    /// `[slots]` i32, the plan's slot order.
    pub sorted: Deviceptr,
    /// `[4 * min(experts, slots)]` i32, the plan's items.
    pub items: Deviceptr,
    /// One i32, the plan's item count.
    pub item_count: Deviceptr,
    /// `[slots][2 * intermediate]` f32, the interleaved gate/up rows.
    pub band: Deviceptr,
    /// `[slots][intermediate]` f32, the softcapped SwiGLU (BF16 in the same span under
    /// [ScaledExperts::slot_rows]' BF16 rows).
    pub activated: Deviceptr,
    /// `[slots][down_columns]` f32, each slot's down row, or a band of its columns (BF16 in the
    /// same span under [ScaledExperts::slot_rows]' BF16 rows).
    pub down: Deviceptr,
    /// The columns `down` holds a slot: `hidden`, or a band of them (a divisor of `hidden` and a
    /// multiple of [crate::moe::grouped::DOWN_COLUMNS]) that the block-scaled walk
    /// ([ScaledExperts::run_mma] under a layer's activation rule) runs its down pass and mix
    /// over in turn, each output column's arithmetic the whole row's. The other walks refuse a
    /// band.
    pub down_columns: usize,
    /// `[rows][hidden]` f32, the shared mix of the slots' rows; [ScaledExperts::run] stages the
    /// gate/up input's activation rule here before the mix is written.
    pub mix: Deviceptr,
    /// `[slots]` f32, the down input's row maxima a group folds.
    pub amax: Deviceptr,
    /// `[rows][hidden]` bf16, or null: the tensor-core walks ([ScaledExperts::run_mma]) round
    /// the mix once onto this wire (`epilogue_expert_mix_wire`, the narrow's bits) and leave
    /// `mix` unwritten. The other walks refuse a wire.
    pub wire: Deviceptr,
}

/// The scaled experts' shape on this rank.
#[derive(Clone, Copy, Debug)]
pub struct ScaledShape {
    /// The experts this rank holds a run of (every expert, under the intermediate split).
    pub experts: usize,
    /// The slots a row routes to.
    pub top_k: usize,
    /// A row's floats.
    pub hidden: usize,
    /// An expert's intermediate columns on this rank.
    pub intermediate: usize,
    /// The SwiGLU's gate and up softcaps, 0 for an uncapped side.
    pub caps: (f32, f32),
}

/// The routed experts in their release's scaled forms (`kernels/scaled_experts_sm121.cu`), over
/// the router's choice left on the device: each slot's gate/up and down, `scale_2 * (W x)` with
/// the factor on the output, the softcapped SwiGLU between them (`epilogue_softcapped_swiglu`,
/// the sigmoid over the uncapped gate), and the mix of a row's slots by their shares in slot
/// order (`epilogue_expert_mix`). Below [Self::PLANNED_ROWS] rows each slot reads its expert on
/// its own (the band walk); from there the shared plan groups the slots by expert and each
/// expert is read once for all of its slots (the item walk). The two walks' rows are the same
/// arithmetic in the same order. Under the intermediate split every rank holds every expert's
/// run of columns, so the mix is this rank's partial and the group's sum completes it.
///
/// Typed ([Self::open_typed]): the gate/up projection's outputs and the activation are each
/// rounded to BF16, as a producer whose projections and activation return BF16 rounds them; the
/// down projection's per-slot outputs stay f32 (a rank's partial under the split, so the wire is
/// where the sum rounds).
///
/// BF16 slot rows ([Self::open_rows], D160: no value wider than the producer's): a bulk prompt pass's block-scaled walk carries the
/// activation and each slot's down row as BF16, half the bytes the passes write and read back
/// (a slot's down row is `hidden` floats, eight of them a prompt row). The typed activation is a
/// BF16 value already; each slot's down row is rounded once before the mix, which the f32 rows
/// are not. Decode and verify rows, and a layer with no activation rule, keep f32 rows.
#[derive(Clone, Copy, Debug)]
pub struct ScaledExperts {
    kernels: [Bound; 7],
    wire_mix: Bound,
    quantize: [Bound; 4],
    plan: Bound,
    walk: ExpertWalk,
    mma: Option<[Bound; 5]>,
    native: Option<Native>,
    typed: Option<Bound>,
}

/// The block-scaled passes: the activation packers, then the NVFP4 and the MXFP8
/// gate/up and down passes.
#[derive(Clone, Copy, Debug)]
struct Native {
    pack: [Bound; 2],
    passes: [Bound; 4],
    /// Under BF16 slot rows: the mix over them, and `passes` their `_narrow` forms.
    narrow_mix: Option<Bound>,
}

/// The grouped MMA's K stage (`BULK_BK`): a packed row is whole stages.
const BULK_K: usize = 64;

/// The quantizers' `planes` for BF16 rows read whole (`epilogue_quant_read`).
const BF16_ROWS: u64 = 3;

impl ScaledExperts {
    /// The bodies.
    pub const TABLE: KernelTable<7> = KernelTable {
        image: Image::RelativeStack,
        symbols: [
            ("expert_nvfp4_band", Precision::NvFp4),
            ("expert_nvfp4_items", Precision::NvFp4),
            ("expert_mxfp8_band", Precision::MxFp8),
            ("expert_mxfp8_items", Precision::MxFp8),
            ("expert_band_shares", Precision::F32),
            ("epilogue_softcapped_swiglu", Precision::F32),
            ("epilogue_expert_mix", Precision::F32),
        ],
    };
    /// The mix rounded onto the BF16 wire ([ScaledRows::wire]).
    pub const WIRE: KernelTable<1> = KernelTable {
        image: Image::RelativeStack,
        symbols: [("epilogue_expert_mix_wire", Precision::Bf16)],
    };
    /// The release's activation rules as fake quantization (D127: activations follow the release's recipe), and the row maxima a
    /// group folds.
    pub const QUANTIZE: KernelTable<4> = KernelTable {
        image: Image::RelativeStack,
        symbols: [
            ("epilogue_quantize_nvfp4_rows", Precision::NvFp4),
            ("epilogue_quantize_mxfp8_rows", Precision::MxFp8),
            ("epilogue_row_amax", Precision::F32),
            ("epilogue_amax_fold", Precision::F32),
        ],
    };
    /// The quantizers' block.
    const QUANTIZE_BLOCK: u32 = 256;
    /// The shared plan the item walk reads.
    pub const PLAN: KernelTable<1> = KernelTable {
        image: Image::MoePlan,
        symbols: [("moe_plan", Precision::Bf16)],
    };
    /// The grouped MMA's bodies: the activation's two BF16 planes, then the NVFP4 and the MXFP8
    /// gate/up (the softcapped SwiGLU on the interleaved rows) and down passes.
    pub const MMA: KernelTable<5> = KernelTable {
        image: Image::BulkPrefill,
        symbols: [
            ("bulk_split_bf16", Precision::Bf16),
            ("bulk_moe_gate_up_capped", Precision::NvFp4),
            ("bulk_moe_down", Precision::NvFp4),
            ("bulk_moe_gate_up_capped_mx8", Precision::MxFp8),
            ("bulk_moe_down_mx8", Precision::MxFp8),
        ],
    };
    /// The activation rules written as their codes, block scales and row outer scales.
    pub const PACK: KernelTable<2> = KernelTable {
        image: Image::RelativeStack,
        symbols: [
            ("epilogue_pack_nvfp4_rows", Precision::NvFp4),
            ("epilogue_pack_mxfp8_rows", Precision::MxFp8),
        ],
    };
    /// The block-scaled passes: NVFP4 gate/up and down, MXFP8 gate/up and down.
    pub const NATIVE: KernelTable<4> = KernelTable {
        image: Image::BulkPrefill,
        symbols: [
            ("bulk_moe_gate_up_capped_nvf4", Precision::NvFp4),
            ("bulk_moe_down_nvf4", Precision::NvFp4),
            ("bulk_moe_gate_up_capped_mxf8", Precision::MxFp8),
            ("bulk_moe_down_mxf8", Precision::MxFp8),
        ],
    };
    /// The block-scaled typed gate/up passes (NVFP4, MXFP8), in place of [Self::NATIVE]'s.
    pub const NATIVE_TYPED: KernelTable<2> = KernelTable {
        image: Image::BulkPrefill,
        symbols: [
            ("bulk_moe_gate_up_capped_typed_nvf4", Precision::NvFp4),
            ("bulk_moe_gate_up_capped_typed_mxf8", Precision::MxFp8),
        ],
    };
    /// The block-scaled passes with BF16 slot rows, in [Self::NATIVE]'s order (typed gate/up).
    pub const NATIVE_NARROW: KernelTable<4> = KernelTable {
        image: Image::BulkPrefill,
        symbols: [
            (
                "bulk_moe_gate_up_capped_typed_nvf4_narrow",
                Precision::NvFp4,
            ),
            ("bulk_moe_down_nvf4_narrow", Precision::NvFp4),
            (
                "bulk_moe_gate_up_capped_typed_mxf8_narrow",
                Precision::MxFp8,
            ),
            ("bulk_moe_down_mxf8_narrow", Precision::MxFp8),
        ],
    };
    /// The mix of BF16 slot rows onto the BF16 wire.
    pub const WIRE_NARROW: KernelTable<1> = KernelTable {
        image: Image::RelativeStack,
        symbols: [("epilogue_expert_mix_wire_narrow", Precision::Bf16)],
    };
    /// The grouped MMA's typed gate/up passes (NVFP4, MXFP8), in place of [Self::MMA]'s.
    pub const MMA_TYPED: KernelTable<2> = KernelTable {
        image: Image::BulkPrefill,
        symbols: [
            ("bulk_moe_gate_up_capped_typed", Precision::NvFp4),
            ("bulk_moe_gate_up_capped_mx8_typed", Precision::MxFp8),
        ],
    };
    /// The rows from which the item walk runs.
    pub const PLANNED_ROWS: usize = 5;
    /// The rows one block of a projection computes (`EXPERT_GROUP_ROWS`, `PAIR_ROWS`).
    const GROUP_ROWS: usize = 16;
    /// The columns a thread reads a step (`EXPERT_GROUP`): a row and an MXFP8 block are whole
    /// runs of it.
    const RUN: usize = 16;
    /// The MXFP8 block.
    const MXFP8_BLOCK: usize = 32;
    /// `expert_band_shares`' block.
    const SHARES_BLOCK: u32 = 64;

    /// Opens the bodies.
    ///
    /// # Errors
    /// As [KernelTable::load].
    pub fn open(cuda: &Cuda) -> Result<Self, String> {
        Self::open_typed(cuda, false)
    }

    /// [Self::open], typed when `typed` (see the type's note).
    ///
    /// # Errors
    /// As [KernelTable::load].
    pub fn open_typed(cuda: &Cuda, typed: bool) -> Result<Self, String> {
        Self::open_rows(cuda, typed, sparkflash_model::profile::SlotRows::F32)
    }

    /// [Self::open_typed] with the block-scaled walk's per-slot rows in `slot_rows` (see the
    /// type's note).
    ///
    /// # Errors
    /// As [KernelTable::load]; BF16 slot rows on experts that are not typed (an activation that
    /// is no BF16 value would be rounded), or under a walk with no block-scaled pass.
    pub fn open_rows(
        cuda: &Cuda,
        typed: bool,
        slot_rows: sparkflash_model::profile::SlotRows,
    ) -> Result<Self, String> {
        use sparkflash_model::profile::SlotRows;
        let [plan] = Self::PLAN.load(cuda)?;
        let walk = ExpertWalk::from_env()?;
        if slot_rows == SlotRows::Bf16 && !(typed && walk.native()) {
            return Err(format!(
                "prefill.expert_slot_rows = bf16 (SPARKFLASH_EXPERT_SLOT_ROWS): BF16 slot rows                  are the block-scaled walk's over typed experts, and {}; set it to f32",
                if typed {
                    format!("{EXPERT_WALK_ENV} names a walk without that pass")
                } else {
                    "this stack's experts are not typed".to_owned()
                }
            ));
        }
        let mma = if walk.mma() {
            let mut mma = Self::MMA.load(cuda)?;
            if typed {
                [mma[1], mma[3]] = Self::MMA_TYPED.load(cuda)?;
            }
            Some(mma)
        } else {
            None
        };
        let native = if walk.native() {
            let mut passes = Self::NATIVE.load(cuda)?;
            if typed {
                [passes[0], passes[2]] = Self::NATIVE_TYPED.load(cuda)?;
            }
            let narrow_mix = if slot_rows == SlotRows::Bf16 {
                passes = Self::NATIVE_NARROW.load(cuda)?;
                let [mix] = Self::WIRE_NARROW.load(cuda)?;
                Some(mix)
            } else {
                None
            };
            Some(Native {
                pack: Self::PACK.load(cuda)?,
                passes,
                narrow_mix,
            })
        } else {
            None
        };
        let typed = if typed {
            let [hold] = crate::tiled::TiledProjection::HOLD.load(cuda)?;
            Some(hold)
        } else {
            None
        };
        let [wire_mix] = Self::WIRE.load(cuda)?;
        Ok(Self {
            kernels: Self::TABLE.load(cuda)?,
            wire_mix,
            quantize: Self::QUANTIZE.load(cuda)?,
            plan,
            walk,
            mma,
            native,
            typed,
        })
    }

    /// The type a bulk prompt pass's block-scaled walk carries its per-slot rows in.
    #[must_use]
    pub fn slot_rows(&self) -> sparkflash_model::profile::SlotRows {
        match self.native {
            Some(Native {
                narrow_mix: Some(_),
                ..
            }) => sparkflash_model::profile::SlotRows::Bf16,
            _ => sparkflash_model::profile::SlotRows::F32,
        }
    }

    /// Whether the experts are typed ([Self::open_typed]).
    #[must_use]
    pub const fn typed(&self) -> bool {
        self.typed.is_some()
    }

    /// Typed: `count` f32 values at `values` rounded to BF16 in place. Not typed, nothing.
    fn held<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        values: Deviceptr,
        count: usize,
    ) -> Result<(), BackendError> {
        match self.typed {
            Some(hold) => round_bf16(cx, hold, values, count),
            None => Ok(()),
        }
    }

    /// The prompt walk this body was opened under.
    #[must_use]
    pub const fn walk(&self) -> ExpertWalk {
        self.walk
    }

    /// Whether the grouped MMA's tile covers `shape`'s experts.
    #[must_use]
    pub const fn mma_fits(shape: &ScaledShape) -> bool {
        crate::moe::grouped::fits(
            shape.hidden,
            shape.intermediate,
            (shape.hidden, shape.intermediate),
            shape.experts,
        )
    }

    /// `rule` over `rows` rows of `width` (D127: activations follow the release's recipe): `x` read and `y` written in their forms,
    /// f32 (`planes` 1) or the MMA's BF16 head and remainder `plane` elements apart (2); `y` may
    /// be `x`. An NVFP4 row's global is `amax`'s, or the row's own without one.
    ///
    /// # Errors
    /// A width that is not whole blocks of the rule, or the driver's refusal.
    #[allow(clippy::too_many_arguments)] // the two sides' forms, the maxima and the shape
    fn quantize_rows<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        rule: sparkflash_model::format::ActivationRule,
        (x, x_plane, in_planes): (Deviceptr, usize, usize),
        (y, y_plane, out_planes): (Deviceptr, usize, usize),
        amax: Option<Deviceptr>,
        (rows, width): (usize, usize),
    ) -> Result<(), BackendError> {
        use sparkflash_model::format::ActivationRule;
        let [nvfp4, mxfp8, _, _] = self.quantize;
        let unbuilt = || {
            BackendError::new(
                ROLE,
                format!(
                    "the {} activation rule divides by each projection's calibrated input scale, \
                     which this role's kernels do not read yet",
                    rule.name()
                ),
            )
        };
        let (kernel, block) = match rule {
            ActivationRule::Nvfp4FourOverSix => (nvfp4, 16),
            ActivationRule::Mxfp8 => (mxfp8, 32),
            ActivationRule::Nvfp4Static => return Err(unbuilt()),
        };
        if !width.is_multiple_of(block) {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "the {} activation rule reads rows of whole {block}-element blocks; this \
                     rank's rows are {width} wide",
                    rule.name()
                ),
            ));
        }
        let grid = (
            (u32::try_from(rows).unwrap_or(u32::MAX), 1, 1),
            (Self::QUANTIZE_BLOCK, 1, 1),
        );
        match rule {
            ActivationRule::Nvfp4FourOverSix => cx.launch(
                kernel,
                grid,
                &[
                    x.0,
                    x_plane as u64,
                    y.0,
                    y_plane as u64,
                    amax.map_or(0, |amax| amax.0),
                    rows as u64,
                    width as u64,
                    in_planes as u64,
                    out_planes as u64,
                ],
            ),
            ActivationRule::Mxfp8 => cx.launch(
                kernel,
                grid,
                &[
                    x.0,
                    x_plane as u64,
                    y.0,
                    y_plane as u64,
                    rows as u64,
                    width as u64,
                    in_planes as u64,
                    out_planes as u64,
                ],
            ),
            ActivationRule::Nvfp4Static => Err(unbuilt()),
        }
    }

    /// The down input's activation rule over `slots` rows of `intermediate`, in place: an NVFP4
    /// row's global folded over the group first when `group` is given.
    fn quantize_down<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        rule: sparkflash_model::format::ActivationRule,
        (activated, plane, planes): (Deviceptr, usize, usize),
        (amax, group): (Deviceptr, Option<RowMaxFold<'_>>),
        (slots, intermediate): (usize, usize),
    ) -> Result<(), BackendError> {
        let maxima = match (rule, group) {
            (sparkflash_model::format::ActivationRule::Nvfp4FourOverSix, Some(fold)) => {
                let [_, _, row_amax, _] = self.quantize;
                cx.launch(
                    row_amax,
                    (
                        (u32::try_from(slots).unwrap_or(u32::MAX), 1, 1),
                        (Self::QUANTIZE_BLOCK, 1, 1),
                    ),
                    &[
                        activated.0,
                        plane as u64,
                        amax.0,
                        slots as u64,
                        intermediate as u64,
                        planes as u64,
                    ],
                )?;
                fold(amax, slots)?;
                Some(amax)
            }
            _ => None,
        };
        self.quantize_rows(
            cx,
            rule,
            (activated, plane, planes),
            (activated, plane, planes),
            maxima,
            (slots, intermediate),
        )
    }

    /// The group's row maxima: `local` (`[count]` f32, this rank's) and every other rank's at its
    /// slot of `gather` (`[world][count]` f32), folded by maximum into `amax` (may be `local`).
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn fold_maxima<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        (local, gather, amax): (Deviceptr, Deviceptr, Deviceptr),
        count: usize,
        (rank, world): (usize, usize),
    ) -> Result<(), BackendError> {
        let [_, _, _, fold] = self.quantize;
        cx.launch(
            fold,
            (
                (
                    u32::try_from(count.div_ceil(Self::QUANTIZE_BLOCK as usize).max(1))
                        .unwrap_or(u32::MAX),
                    1,
                    1,
                ),
                (Self::QUANTIZE_BLOCK, 1, 1),
            ),
            &[
                local.0,
                gather.0,
                amax.0,
                count as u64,
                rank as u64,
                world as u64,
            ],
        )
    }

    /// The scale bytes a packed row of `width` keeps for blocks of `block`: whole words, so a
    /// stage's scales are one aligned word (NVFP4) or half of one (MXFP8).
    #[must_use]
    pub const fn scale_stride(width: usize, block: usize) -> usize {
        (width / block).next_multiple_of(4)
    }

    /// `rule` over `rows` rows of `width` at `x` (f32, or BF16 when `narrow`), written as its
    /// codes, block scales and (NVFP4) row outer scales into `at`, laid out as the block-scaled
    /// passes read them: codes, then scales, then outer scales. Returns the three addresses and
    /// the scale stride.
    #[allow(clippy::too_many_arguments)] // the rule, both sides and the shape
    fn pack_rows<L: Launcher + ?Sized>(
        cx: &L,
        native: Native,
        rule: sparkflash_model::format::ActivationRule,
        (x, narrow): (Deviceptr, bool),
        amax: Option<Deviceptr>,
        at: Deviceptr,
        (rows, width): (usize, usize),
    ) -> Result<(Deviceptr, Deviceptr, Deviceptr, usize), BackendError> {
        use sparkflash_model::format::ActivationRule;
        // The quantizers' row forms: f32, or BF16 rows read whole (`planes == 3`).
        let planes = if narrow { BF16_ROWS } else { 1 };
        let grid = (
            (u32::try_from(rows).unwrap_or(u32::MAX), 1, 1),
            (Self::QUANTIZE_BLOCK, 1, 1),
        );
        let [nvfp4, mxfp8] = native.pack;
        let offset = |p: Deviceptr, bytes: usize| Deviceptr(p.0 + bytes as u64);
        match rule {
            ActivationRule::Nvfp4FourOverSix => {
                if !width.is_multiple_of(BULK_K) {
                    return Err(BackendError::new(
                        ROLE,
                        format!("NVFP4 rows {width} wide are not whole {BULK_K}-column stages"),
                    ));
                }
                let stride = Self::scale_stride(width, 16);
                let codes = at;
                let scales = offset(codes, rows * width / 2);
                let outer = offset(scales, rows * stride);
                cx.launch(
                    nvfp4,
                    grid,
                    &[
                        x.0,
                        0,
                        planes,
                        amax.map_or(0, |amax| amax.0),
                        codes.0,
                        scales.0,
                        outer.0,
                        rows as u64,
                        width as u64,
                        stride as u64,
                    ],
                )?;
                Ok((codes, scales, outer, stride))
            }
            ActivationRule::Mxfp8 => {
                if !width.is_multiple_of(BULK_K) {
                    return Err(BackendError::new(
                        ROLE,
                        format!("MXFP8 rows {width} wide are not whole {BULK_K}-column stages"),
                    ));
                }
                let stride = Self::scale_stride(width, 32);
                let codes = at;
                let scales = offset(codes, rows * width);
                cx.launch(
                    mxfp8,
                    grid,
                    &[
                        x.0,
                        0,
                        planes,
                        codes.0,
                        scales.0,
                        rows as u64,
                        width as u64,
                        stride as u64,
                    ],
                )?;
                Ok((codes, scales, Deviceptr(0), stride))
            }
            ActivationRule::Nvfp4Static => Err(BackendError::new(
                ROLE,
                "the static NVFP4 rule divides by each projection's calibrated input scale, which \
                 the block-scaled passes do not read yet",
            )),
        }
    }

    /// [Self::run_mma] on the block-scaled tensor cores, the shares already
    /// written: the input packed by `rule` into `band`, the plan, gate/up into `activated` as
    /// f32, the down input's row maxima folded over the group, packed into `band`, down, mix.
    /// Under BF16 slot rows `activated` and `down` hold BF16 and the mix needs the wire.
    #[allow(clippy::too_many_arguments)] // the layer, the rows and the group
    fn run_native<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        native: Native,
        (layer, rule, table): (
            &ScaledLayer,
            sparkflash_model::format::ActivationRule,
            ScaledTable,
        ),
        buffers: &ScaledRows,
        shape: ScaledShape,
        rows: usize,
        group: Option<RowMaxFold<'_>>,
    ) -> Result<(), BackendError> {
        use crate::moe::grouped;
        let ScaledShape {
            experts,
            top_k,
            hidden,
            intermediate,
            caps,
        } = shape;
        let band = buffers.down_columns;
        if band == 0 || !hidden.is_multiple_of(band) || !band.is_multiple_of(grouped::DOWN_COLUMNS)
        {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "a down band of {band} columns: use a divisor of hidden {hidden} that is \
                     whole panels of {}",
                    grouped::DOWN_COLUMNS
                ),
            ));
        }
        let slots = rows * top_k;
        let items = grouped::native_items(slots, experts);
        let grid_items =
            u32::try_from(items).map_err(|error| BackendError::new(ROLE, error.to_string()))?;
        let [gate_up_nvf4, down_nvf4, gate_up_mxf8, down_mxf8] = native.passes;
        let (gate_up, down) = match layer.form {
            ScaledForm::Nvfp4 { .. } => (gate_up_nvf4, down_nvf4),
            ScaledForm::Mxfp8 => (gate_up_mxf8, down_mxf8),
        };
        let narrow = native.narrow_mix.is_some();
        if narrow && buffers.wire.0 == 0 {
            return Err(BackendError::new(
                ROLE,
                "BF16 slot rows mix onto the BF16 wire, and this pass has none",
            ));
        }
        let (codes, scales, outer, stride) = Self::pack_rows(
            cx,
            native,
            rule,
            (buffers.input, false),
            None,
            buffers.band,
            (rows, hidden),
        )?;
        let plan = crate::moe::MoePlanCall::items(
            buffers.local.0,
            buffers.sorted.0,
            (buffers.items.0, buffers.item_count.0),
            (slots, experts, top_k),
            grouped::NATIVE_ITEM_ROWS,
            items,
        );
        cx.launch(self.plan, crate::moe::MoePlanCall::launch(), &plan.args())?;
        let (gate_up_grid, down_grid) = grouped::grids(intermediate, band, grid_items, false);
        cx.launch(
            gate_up,
            gate_up_grid,
            &[
                table.table.0,
                table.scales.0,
                buffers.sorted.0,
                buffers.items.0,
                buffers.item_count.0,
                codes.0,
                scales.0,
                outer.0,
                stride as u64,
                buffers.activated.0,
                top_k as u64,
                hidden as u64,
                intermediate as u64,
                u64::from(caps.0.to_bits()),
                u64::from(caps.1.to_bits()),
            ],
        )?;
        // The down input's global is the whole row's: each rank's maxima folded over the group.
        let maxima = match (rule, group) {
            (sparkflash_model::format::ActivationRule::Nvfp4FourOverSix, Some(fold)) => {
                let [_, _, row_amax, _] = self.quantize;
                cx.launch(
                    row_amax,
                    (
                        (u32::try_from(slots).unwrap_or(u32::MAX), 1, 1),
                        (Self::QUANTIZE_BLOCK, 1, 1),
                    ),
                    &[
                        buffers.activated.0,
                        0,
                        buffers.amax.0,
                        slots as u64,
                        intermediate as u64,
                        if narrow { BF16_ROWS } else { 1 },
                    ],
                )?;
                fold(buffers.amax, slots)?;
                Some(buffers.amax)
            }
            _ => None,
        };
        // The gate/up pass has read the input's codes: the down input's take their place.
        let (codes, scales, outer, stride) = Self::pack_rows(
            cx,
            native,
            rule,
            (buffers.activated, narrow),
            maxima,
            buffers.band,
            (slots, intermediate),
        )?;
        // The down pass and the mix over each band of columns in turn: every output column is
        // the same sum of the same products, so the bands are the whole row's bits.
        let [_, _, _, _, _, _, mix] = self.kernels;
        for base in (0..hidden).step_by(band) {
            cx.launch(
                down,
                down_grid,
                &[
                    table.table.0,
                    table.scales.0,
                    buffers.sorted.0,
                    buffers.items.0,
                    buffers.item_count.0,
                    codes.0,
                    scales.0,
                    outer.0,
                    stride as u64,
                    table.ones.0,
                    buffers.down.0,
                    top_k as u64,
                    hidden as u64,
                    intermediate as u64,
                    // Every slot reads the same ones.
                    0,
                    base as u64,
                    band as u64,
                ],
            )?;
            self.mix_rows(
                cx,
                (mix, native.narrow_mix),
                buffers,
                (rows, top_k, hidden),
                (base, band),
            )?;
        }
        Ok(())
    }

    /// The tensor-core walks' mix of each row's slots over the columns `[base, base + band)`
    /// that `buffers.down` holds: into `buffers.mix` (f32), or, with a [ScaledRows::wire],
    /// rounded once onto it (`narrow`: the wire's mix over BF16 down rows).
    fn mix_rows<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        (mix, narrow): (Bound, Option<Bound>),
        buffers: &ScaledRows,
        (rows, top_k, hidden): (usize, usize, usize),
        (base, band): (usize, usize),
    ) -> Result<(), BackendError> {
        let (kernel, out) = if buffers.wire.0 == 0 {
            (mix, Deviceptr(buffers.mix.0 + (base * 4) as u64))
        } else {
            (
                narrow.unwrap_or(self.wire_mix),
                Deviceptr(buffers.wire.0 + (base * 2) as u64),
            )
        };
        cx.launch(
            kernel,
            ((calls::flat_blocks(band), rows as u32, 1), (BLOCK, 1, 1)),
            &[
                out.0,
                buffers.down.0,
                buffers.mix_shares.0,
                rows as u64,
                top_k as u64,
                band as u64,
                0,
                0,
                0,
                hidden as u64,
            ],
        )
    }

    /// The routed experts over `rows` prompt rows on the tensor cores ([ExpertWalk::Mma]):
    /// `bulk_split_bf16` puts the input's two BF16 planes in `band`, the shared plan cuts the
    /// slots into items of [crate::moe::grouped::ITEM_ROWS] an expert, the gate/up pass writes
    /// the softcapped SwiGLU's two planes into `activated`, the down pass each slot's row into
    /// `down` at a routing weight of one, and the mix applies the shares as [Self::run]'s does.
    /// `buffers.items` holds [crate::moe::grouped::items] items and `band` the input's planes.
    ///
    /// # Errors
    /// A body opened without the MMA, a layer with no table, a shape the tile does not cover, or
    /// the driver's refusal.
    pub fn run_mma<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        layer: &ScaledLayer,
        buffers: &ScaledRows,
        shape: ScaledShape,
        rows: usize,
        group: Option<RowMaxFold<'_>>,
    ) -> Result<(), BackendError> {
        use crate::moe::grouped;
        let ScaledShape {
            experts,
            top_k,
            hidden,
            intermediate,
            caps,
        } = shape;
        let [split, gate_up_nvfp4, down_nvfp4, gate_up_mxfp8, down_mxfp8] =
            self.mma.ok_or_else(|| {
                BackendError::new(
                    ROLE,
                    format!("the scaled experts opened under {EXPERT_WALK_ENV}=items run no MMA"),
                )
            })?;
        let table = layer.mma.ok_or_else(|| {
            BackendError::new(ROLE, "a prompt pass's grouped MMA on a layer with no table")
        })?;
        if !Self::mma_fits(&shape) {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "the grouped MMA's tiles do not cover hidden {hidden}, intermediate \
                     {intermediate} and {experts} experts; {EXPERT_WALK_ENV}=items walks them"
                ),
            ));
        }
        let (gate_up, down) = match layer.form {
            ScaledForm::Nvfp4 { .. } => (gate_up_nvfp4, down_nvfp4),
            ScaledForm::Mxfp8 => (gate_up_mxfp8, down_mxfp8),
        };
        let slots = rows * top_k;
        let elements = rows * hidden;
        let items = grouped::items(slots, experts);
        let grid_items =
            u32::try_from(items).map_err(|error| BackendError::new(ROLE, error.to_string()))?;
        let [_, _, _, _, shares, _, mix] = self.kernels;
        cx.launch(
            shares,
            (
                (
                    u32::try_from(slots.div_ceil(Self::SHARES_BLOCK as usize)).unwrap_or(u32::MAX),
                    1,
                    1,
                ),
                (Self::SHARES_BLOCK, 1, 1),
            ),
            &[
                buffers.indices.0,
                buffers.shares.0,
                buffers.mix_shares.0,
                slots as u64,
                0,
                experts as u64,
                buffers.local.0,
            ],
        )?;
        if let (Some(native), Some(rule)) = (self.native, layer.activation) {
            return self.run_native(
                cx,
                native,
                (layer, rule, table),
                buffers,
                shape,
                rows,
                group,
            );
        }
        if buffers.down_columns != hidden {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "a down band of {} columns is the block-scaled walk's; this layer's walk \
                     ({}) writes whole rows of {hidden}",
                    buffers.down_columns,
                    if self.native.is_some() {
                        "no activation rule, the BF16 planes"
                    } else {
                        "the BF16 planes"
                    }
                ),
            ));
        }
        // The input's two BF16 planes, through the release's rule when the layer states one.
        match layer.activation {
            Some(rule) => self.quantize_rows(
                cx,
                rule,
                (buffers.input, 0, 1),
                (buffers.band, elements, 2),
                None,
                (rows, hidden),
            )?,
            None => cx.launch(
                split,
                (
                    (
                        (elements / 2)
                            .div_ceil(grouped::THREADS as usize)
                            .clamp(1, 4096) as u32,
                        1,
                        1,
                    ),
                    (grouped::THREADS, 1, 1),
                ),
                &[buffers.input.0, buffers.band.0, elements as u64],
            )?,
        }
        let plan = crate::moe::MoePlanCall::items(
            buffers.local.0,
            buffers.sorted.0,
            (buffers.items.0, buffers.item_count.0),
            (slots, experts, top_k),
            grouped::ITEM_ROWS,
            items,
        );
        cx.launch(self.plan, crate::moe::MoePlanCall::launch(), &plan.args())?;
        let (gate_up_grid, down_grid) = grouped::grids(intermediate, hidden, grid_items, false);
        cx.launch(
            gate_up,
            gate_up_grid,
            &[
                table.table.0,
                table.scales.0,
                buffers.sorted.0,
                buffers.items.0,
                buffers.item_count.0,
                buffers.band.0,
                elements as u64,
                buffers.activated.0,
                (slots * intermediate) as u64,
                top_k as u64,
                hidden as u64,
                intermediate as u64,
                u64::from(caps.0.to_bits()),
                u64::from(caps.1.to_bits()),
            ],
        )?;
        if let Some(rule) = layer.activation {
            self.quantize_down(
                cx,
                rule,
                (buffers.activated, slots * intermediate, 2),
                (buffers.amax, group),
                (slots, intermediate),
            )?;
        }
        cx.launch(
            down,
            down_grid,
            &[
                table.table.0,
                table.scales.0,
                buffers.sorted.0,
                buffers.items.0,
                buffers.item_count.0,
                buffers.activated.0,
                (slots * intermediate) as u64,
                table.ones.0,
                buffers.down.0,
                top_k as u64,
                hidden as u64,
                intermediate as u64,
                // Every slot reads the same ones.
                0,
            ],
        )?;
        self.mix_rows(cx, (mix, None), buffers, (rows, top_k, hidden), (0, hidden))
    }

    /// The routed experts over `rows` rows: `rows.mix` gets each row's mix of its slots.
    ///
    /// # Errors
    /// A width that is not whole runs of a thread's columns, or the driver's refusal.
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        layer: &ScaledLayer,
        buffers: &ScaledRows,
        shape: ScaledShape,
        rows: usize,
        group: Option<RowMaxFold<'_>>,
    ) -> Result<(), BackendError> {
        let ScaledShape {
            experts,
            top_k,
            hidden,
            intermediate,
            caps,
        } = shape;
        if buffers.wire.0 != 0 {
            return Err(BackendError::new(
                ROLE,
                "the scaled experts' band and item walks write the f32 mix only; a BF16 wire is \
                 the tensor-core walks' (run_mma)",
            ));
        }
        if buffers.down_columns != hidden {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "the scaled experts' band and item walks write whole down rows ({hidden} \
                     columns); a band of {} is the block-scaled walk's (run_mma)",
                    buffers.down_columns
                ),
            ));
        }
        if !hidden.is_multiple_of(Self::RUN) || !intermediate.is_multiple_of(Self::RUN) {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "scaled experts of {hidden} by {intermediate}: a row is whole runs of the {} \
                     columns a thread reads",
                    Self::RUN
                ),
            ));
        }
        let slots = rows * top_k;
        let planned = rows >= Self::PLANNED_ROWS;
        let max_items = experts.min(slots);
        let [
            nvfp4_band,
            nvfp4_items,
            mxfp8_band,
            mxfp8_items,
            shares,
            swiglu,
            mix,
        ] = self.kernels;
        let shares_call = |local: u64, grid: u32| {
            cx.launch(
                shares,
                ((grid, 1, 1), (Self::SHARES_BLOCK, 1, 1)),
                &[
                    buffers.indices.0,
                    buffers.shares.0,
                    buffers.mix_shares.0,
                    slots as u64,
                    0,
                    experts as u64,
                    local,
                ],
            )
        };
        if planned {
            shares_call(
                buffers.local.0,
                u32::try_from(slots.div_ceil(Self::SHARES_BLOCK as usize)).unwrap_or(u32::MAX),
            )?;
            let plan = crate::moe::MoePlanCall::items(
                buffers.local.0,
                buffers.sorted.0,
                (buffers.items.0, buffers.item_count.0),
                (slots, experts, top_k),
                0,
                max_items,
            );
            cx.launch(self.plan, crate::moe::MoePlanCall::launch(), &plan.args())?;
        }
        let projection = |matrix: ScaledMatrix,
                          (input, out): (Deviceptr, Deviceptr),
                          (outputs, columns, row_slots): (usize, usize, usize),
                          factors: u64|
         -> Result<(), BackendError> {
            let (band, items, tail) = match layer.form {
                ScaledForm::Nvfp4 { .. } => (nvfp4_band, nvfp4_items, factors),
                ScaledForm::Mxfp8 => (mxfp8_band, mxfp8_items, Self::MXFP8_BLOCK as u64),
            };
            let blocks = u32::try_from(outputs.div_ceil(Self::GROUP_ROWS)).unwrap_or(u32::MAX);
            let block = (BLOCK, 1, 1);
            if planned {
                cx.launch(
                    items,
                    (
                        (blocks, u32::try_from(max_items).unwrap_or(u32::MAX), 1),
                        block,
                    ),
                    &[
                        matrix.codes.0,
                        matrix.scales.0,
                        input.0,
                        out.0,
                        outputs as u64,
                        columns as u64,
                        tail,
                        buffers.sorted.0,
                        buffers.items.0,
                        buffers.item_count.0,
                        row_slots as u64,
                        matrix.code_stride,
                        matrix.scale_stride,
                    ],
                )
            } else {
                cx.launch(
                    band,
                    ((blocks, u32::try_from(slots).unwrap_or(u32::MAX), 1), block),
                    &[
                        matrix.codes.0,
                        matrix.scales.0,
                        input.0,
                        out.0,
                        outputs as u64,
                        columns as u64,
                        tail,
                        buffers.indices.0,
                        0,
                        experts as u64,
                        row_slots as u64,
                        matrix.code_stride,
                        matrix.scale_stride,
                    ],
                )
            }
        };
        let (gate_up_factors, down_factors) = match layer.form {
            ScaledForm::Nvfp4 { gate_up, down } => (gate_up.0, down.0),
            ScaledForm::Mxfp8 => (0, 0),
        };
        // The gate/up input through the release's rule, staged in the mix rows (written last).
        let gate_up_input = match layer.activation {
            Some(rule) => {
                self.quantize_rows(
                    cx,
                    rule,
                    (buffers.input, 0, 1),
                    (buffers.mix, 0, 1),
                    None,
                    (rows, hidden),
                )?;
                buffers.mix
            }
            None => buffers.input,
        };
        projection(
            layer.gate_up,
            (gate_up_input, buffers.band),
            (2 * intermediate, hidden, top_k),
            gate_up_factors,
        )?;
        self.held(cx, buffers.band, slots * 2 * intermediate)?;
        cx.launch(
            swiglu,
            (
                (
                    calls::flat_blocks(intermediate),
                    u32::try_from(slots).unwrap_or(u32::MAX),
                    1,
                ),
                (BLOCK, 1, 1),
            ),
            &[
                buffers.band.0,
                buffers.activated.0,
                intermediate as u64,
                u64::from(caps.0.to_bits()),
                u64::from(caps.1.to_bits()),
            ],
        )?;
        self.held(cx, buffers.activated, slots * intermediate)?;
        if let Some(rule) = layer.activation {
            self.quantize_down(
                cx,
                rule,
                (buffers.activated, 0, 1),
                (buffers.amax, group),
                (slots, intermediate),
            )?;
        }
        projection(
            layer.down,
            (buffers.activated, buffers.down),
            (hidden, intermediate, 1),
            down_factors,
        )?;
        if !planned {
            shares_call(0, 1)?;
        }
        cx.launch(
            mix,
            ((calls::flat_blocks(hidden), rows as u32, 1), (BLOCK, 1, 1)),
            &[
                buffers.mix.0,
                buffers.down.0,
                buffers.mix_shares.0,
                rows as u64,
                top_k as u64,
                hidden as u64,
                0,
                0,
                0,
                hidden as u64,
            ],
        )
    }
}

/// A router's rule: the kernel it names and the arguments that kernel takes. Each router keeps
/// its own scoring, its own pick order and its own weights; a rule runs only on its own kernel, so
/// no arm's routing takes another's arithmetic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RouterRule {
    /// `token_route` (the dense arm): the score [crate::moe::router_score] names, the bias where the
    /// layer has one, the picked weights renormalised when `renormalise` and times `scaling`;
    /// `top_k` weights a row. A 256-thread block a row.
    Route {
        /// The score's code.
        score: u64,
        /// The selection bias.
        bias: Option<Deviceptr>,
        /// The picked weights sum to one.
        renormalise: bool,
        /// The routed scaling factor.
        scaling: f32,
    },
    /// `token_router` (Qwen): a row's probabilities over every expert into the weights (which may
    /// be the logits), and its top-k indices. A 256-thread block a row.
    Softmax,
    /// `token_noaux_router` (GLM): the biased choice, its weights renormalised when `renormalise`
    /// and times `scaling`. A warp a row.
    NoauxAscending {
        /// The selection bias.
        bias: Deviceptr,
        /// The picked weights sum to one.
        renormalise: bool,
        /// The routed scaling factor.
        scaling: f32,
    },
    /// `expert_router_topk` (Inkling): the sigmoid router, its shares times `scale`. A
    /// 128-thread block a row shares the walk over the experts and keeps the sequential scan's
    /// choice.
    InklingTopk {
        /// The selection bias.
        bias: Deviceptr,
        /// The route scale.
        scale: f32,
    },
}

impl RouterRule {
    /// The kernel the rule runs on.
    #[must_use]
    pub const fn symbol(&self) -> &'static str {
        match self {
            Self::Route { .. } => "token_route",
            Self::Softmax => "token_router",
            Self::NoauxAscending { .. } => "token_noaux_router",
            Self::InklingTopk { .. } => "expert_router_topk",
        }
    }
}

/// The rows a router reads and writes: the logits, the picked experts' indices and their weights.
#[derive(Clone, Copy, Debug)]
pub struct RouterRows {
    /// The router logits, `[rows][experts]` f32.
    pub logits: Deviceptr,
    /// The picked experts, `[rows][top_k]`.
    pub indices: Deviceptr,
    /// The routing weights (a rule's own stride).
    pub weights: Deviceptr,
}

/// A loaded router, one of the [RouterRule]s' kernels.
#[derive(Clone, Copy, Debug)]
pub struct Router {
    kernel: Bound,
}

impl Router {
    /// The routers a rule names.
    pub const SYMBOLS: [&'static str; 4] = [
        "token_route",
        "token_router",
        "token_noaux_router",
        "expert_router_topk",
    ];

    /// `kernel`, one of [Self::SYMBOLS].
    ///
    /// # Errors
    /// Another kernel, by name.
    pub fn new(kernel: Bound) -> Result<Self, String> {
        let name = kernel.kernel().name();
        if Self::SYMBOLS.contains(&name) {
            Ok(Self { kernel })
        } else {
            Err(format!(
                "a router runs one of {:?}, not {name}",
                Self::SYMBOLS
            ))
        }
    }

    /// `rows` rows of `experts` logits routed to `top_k` experts under `rule`.
    ///
    /// # Errors
    /// A rule for another router, by name, or the driver's refusal.
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        rule: RouterRule,
        rows_in: &RouterRows,
        (experts, top_k): (usize, usize),
        rows: usize,
    ) -> Result<(), BackendError> {
        let name = self.kernel.kernel().name();
        if name != rule.symbol() {
            return Err(BackendError::new(
                ROLE,
                format!("{name} takes its own routing rule, not {}'s", rule.symbol()),
            ));
        }
        let RouterRows {
            logits,
            indices,
            weights,
        } = *rows_in;
        let grid = (rows as u32, 1, 1);
        let (experts, top_k) = (experts as u64, top_k as u64);
        match rule {
            RouterRule::Route {
                score,
                bias,
                renormalise,
                scaling,
            } => cx.launch(
                self.kernel,
                (grid, (256, 1, 1)),
                &[
                    logits.0,
                    bias.map_or(0, |bias| bias.0),
                    indices.0,
                    weights.0,
                    experts,
                    top_k,
                    score,
                    u64::from(renormalise),
                    u64::from(scaling.to_bits()),
                ],
            ),
            RouterRule::Softmax => cx.launch(
                self.kernel,
                (grid, (256, 1, 1)),
                &[logits.0, weights.0, indices.0, experts, top_k],
            ),
            RouterRule::NoauxAscending {
                bias,
                renormalise,
                scaling,
            } => cx.launch(
                self.kernel,
                (grid, (32, 1, 1)),
                &[
                    logits.0,
                    bias.0,
                    indices.0,
                    weights.0,
                    experts,
                    top_k,
                    u64::from(renormalise),
                    u64::from(scaling.to_bits()),
                ],
            ),
            RouterRule::InklingTopk { bias, scale } => cx.launch(
                self.kernel,
                (grid, (128, 1, 1)),
                &[
                    logits.0,
                    bias.0,
                    indices.0,
                    weights.0,
                    experts,
                    top_k,
                    u64::from(scale.to_bits()),
                ],
            ),
        }
    }
}

/// SwiGLU over split gate and up rows: `token_swiglu`, and under a release's `swiglu_limit`
/// `token_swiglu_clamped` ([calls::swiglu_clamped]) where the arm loads it. A limit on an arm
/// without the clamped body is refused by name.
#[derive(Clone, Copy, Debug)]
pub struct SplitSwiGlu {
    plain: Bound,
    clamped: Option<Bound>,
}

impl SplitSwiGlu {
    /// The plain body and the clamped one.
    pub const SYMBOLS: [&'static str; 2] = ["token_swiglu", "token_swiglu_clamped"];

    /// The loaded [Self::SYMBOLS], the clamped one where the arm takes a limit.
    ///
    /// # Errors
    /// Another kernel in a place, by name.
    pub fn new(plain: Bound, clamped: Option<Bound>) -> Result<Self, String> {
        let [plain_symbol, clamped_symbol] = Self::SYMBOLS;
        runs(plain, plain_symbol, "the SwiGLU").map_err(|error| error.to_string())?;
        if let Some(clamped) = clamped {
            runs(clamped, clamped_symbol, "the clamped SwiGLU")
                .map_err(|error| error.to_string())?;
        }
        Ok(Self { plain, clamped })
    }

    /// `out = silu(gate) * up` over `count` floats, the gate and up clamped to `limit` first when
    /// given.
    ///
    /// # Errors
    /// A limit without the clamped body, by name, or the driver's refusal.
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        (gate, up, out): (Deviceptr, Deviceptr, Deviceptr),
        count: usize,
        limit: Option<f32>,
    ) -> Result<(), BackendError> {
        match (limit, self.clamped) {
            (None, _) => cx.call(self.plain, calls::swiglu(gate.0, up.0, out.0, count)),
            (Some(limit), Some(clamped)) => cx.call(
                clamped,
                calls::swiglu_clamped(gate.0, up.0, out.0, count, limit),
            ),
            (Some(_), None) => Err(BackendError::new(
                ROLE,
                "a swiglu_limit needs token_swiglu_clamped, which this arm does not load",
            )),
        }
    }
}

/// The SwiGLU a [GatedMlp] runs between its projections: `out = silu(gate) * up` over `count`
/// f32 elements, the gate clamped above and the up both ways at `limit` first when it is set.
///
/// The role's own body is [SplitSwiGlu]; a host that loads another kernel of the same
/// arithmetic (DeepSeek's `opt_rows_shared_swiglu`) brings that instead.
pub trait SwiGluBody {
    /// The SwiGLU on `cx`'s stream.
    ///
    /// # Errors
    /// A limit the body has no clamped form for, or the driver's refusal.
    fn swiglu<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        io: (Deviceptr, Deviceptr, Deviceptr),
        count: usize,
        limit: Option<f32>,
    ) -> Result<(), BackendError>;
}

impl SwiGluBody for SplitSwiGlu {
    fn swiglu<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        io: (Deviceptr, Deviceptr, Deviceptr),
        count: usize,
        limit: Option<f32>,
    ) -> Result<(), BackendError> {
        self.run(cx, io, count, limit)
    }
}

/// A gated MLP's three projections in the arm's own format, `width` the gate's (and the up's)
/// rows as the rank holds them: `down(silu(gate(x)) * up(x))`.
///
/// The dense arm's MLPs and shared experts and DeepSeek's dense-MLP blocks and shared experts on
/// its dense format route run this one body: each host brings its projection dispatch
/// ([DeviceCx::project]) and its SwiGLU ([SwiGluBody]).
#[derive(Debug, Clone, Copy)]
pub struct GatedMlp<'a, L: ?Sized> {
    /// The gate projection.
    pub gate: &'a L,
    /// The up projection.
    pub up: &'a L,
    /// The down projection.
    pub down: &'a L,
    /// The gate's rows as the rank holds them.
    pub width: usize,
}

/// Where a [GatedMlp] pass reads and writes: the normed rows, the gate's and the up's scratch
/// (the up's also takes the SwiGLU's product) and the down's output.
#[derive(Debug, Clone, Copy)]
pub struct MlpRows {
    /// The normed rows the gate and the up read.
    pub input: Deviceptr,
    /// The gate's scratch, `[rows][width]` f32.
    pub gate: Deviceptr,
    /// The up's scratch, `[rows][width]` f32, then the SwiGLU's product the down reads.
    pub up: Deviceptr,
    /// The down's output.
    pub output: Deviceptr,
}

impl<L: ?Sized> GatedMlp<'_, L> {
    /// The MLP over `rows` rows on `cx`, the gate and up clamped to `limit` first when given.
    ///
    /// # Errors
    /// A projection the arm does not run, a limit without the clamped body, or the driver's
    /// refusal.
    pub fn run<C: DeviceCx<Linear = L>, S: SwiGluBody + ?Sized>(
        &self,
        cx: &C,
        swiglu: &S,
        at: &MlpRows,
        rows: usize,
        limit: Option<f32>,
    ) -> Result<(), BackendError> {
        cx.project(self.gate, at.input, at.gate, rows)?;
        cx.project(self.up, at.input, at.up, rows)?;
        swiglu.swiglu(cx, (at.gate, at.up, at.up), rows * self.width, limit)?;
        cx.project(self.down, at.up, at.output, rows)
    }
}

/// SwiGLU over fused gate-up rows under a limit, `token_swiglu_limited` (GLM's MLPs and experts):
/// each `[2 * width]` row's halves into a `[width]` row, a block a 256-float slice of a row.
#[derive(Clone, Copy, Debug)]
pub struct FusedSwiGlu {
    kernel: Bound,
}

impl FusedSwiGlu {
    /// The kernel.
    pub const SYMBOL: &'static str = "token_swiglu_limited";

    /// The loaded [Self::SYMBOL].
    ///
    /// # Errors
    /// Another kernel, by name.
    pub fn new(kernel: Bound) -> Result<Self, String> {
        runs(kernel, Self::SYMBOL, "the fused SwiGLU").map_err(|error| error.to_string())?;
        Ok(Self { kernel })
    }

    /// `rows` fused rows of `gate_up` into `out`, `width` wide, under `limit`.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn run<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        (gate_up, out): (Deviceptr, Deviceptr),
        width: usize,
        limit: f32,
        rows: usize,
    ) -> Result<(), BackendError> {
        cx.launch(
            self.kernel,
            ((calls::flat_blocks(width), rows as u32, 1), (BLOCK, 1, 1)),
            &[gate_up.0, out.0, width as u64, u64::from(limit.to_bits())],
        )
    }
}

/// Which channels one value of an own-projection output gate multiplies ([GqaShape::own_gate]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OwnGate {
    /// One value a query head (`attn.wg` is hidden to heads; Laguna's).
    Heads,
    /// One value a channel (`attn.wg` is hidden to the query width).
    Channels,
}

/// A grouped-query attention layer's shape on this rank: its query and key/value heads, a head's
/// floats, whether the query projection interleaves a sigmoid output gate with each head, the
/// rotary's rotated floats and base, and a layer's own window, frequency table and output gate
/// (doc 12 L3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GqaShape {
    /// The query heads.
    pub heads: usize,
    /// The key/value heads.
    pub kv_heads: usize,
    /// A head's floats.
    pub head_dim: usize,
    /// The query projection interleaves a gate head with each query head.
    pub gated: bool,
    /// The floats of a head that rotate (none below two).
    pub rotary: usize,
    /// The rotary base.
    pub theta: f32,
    /// The keys a row sees through its own, 0 for every causal key: a sliding layer's window.
    pub window: usize,
    /// A rotary whose pairs turn at a table's frequencies with the cosine and sine scaled
    /// (YaRN's), in place of `theta`'s.
    pub table: Option<calls::RopeTable>,
    /// An output gate from its own projection: the softplus of its value multiplies the
    /// attended head or channel.
    pub own_gate: Option<OwnGate>,
}

impl GqaShape {
    /// The floats a row of the own gate's projection holds (0 without one).
    #[must_use]
    pub const fn gate_width(&self) -> usize {
        match self.own_gate {
            None => 0,
            Some(OwnGate::Heads) => self.heads,
            Some(OwnGate::Channels) => self.query_width(),
        }
    }

    /// Whether the layer needs the tensor-core body ([GqaAttention::with_tensor_cores]): a
    /// window or an own gate, which the split bodies do not take.
    #[must_use]
    pub const fn needs_tensor_cores(&self) -> bool {
        self.window > 0 || self.own_gate.is_some()
    }

    /// A query row's floats.
    #[must_use]
    pub const fn query_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// A key (or value) row's floats.
    #[must_use]
    pub const fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

/// The f32 rows a grouped-query attention reads and writes, a row a token.
#[derive(Clone, Copy, Debug)]
pub struct GqaRows {
    /// A gated layer's interleaved query-and-gate projection, which [GqaAttention::heads] splits.
    pub interleaved: Deviceptr,
    /// The queries, `[rows][query_width]`.
    pub query: Deviceptr,
    /// A gated layer's gates, `[rows][query_width]`, or an own gate's projection,
    /// `[rows][gate_width]`.
    pub gate: Deviceptr,
    /// The keys, `[rows][kv_width]`.
    pub key: Deviceptr,
    /// The values, `[rows][kv_width]`.
    pub value: Deviceptr,
    /// The split partials of one launch's rows ([calls::FullAttention::partial_floats]), and a
    /// tensor-core decode or verify block's split key chunks
    /// ([calls::GroupedMma::partial_floats]).
    pub partials: Deviceptr,
    /// The floats [Self::partials] holds.
    pub partial_floats: usize,
    /// The attended heads, `[rows][query_width]`.
    pub attended: Deviceptr,
}

/// Grouped-query attention after its projections: the gate deinterleave and the per-head q/k
/// RMSNorms over every row ([Self::heads]); then a sequence at a time the rotary and the BF16
/// cache append ([Self::append]), and the causal attention over the cache with its combine
/// (`token_attn_full`, `token_attn_full_combine`, [Self::attend]).
///
/// The attention takes a sequence's rows in one launch, or, configured with a chunk, `chunk` rows
/// a launch: a launch's split count follows its own last row, so the two differ in bits, and
/// each arm keeps the one its records hold.
#[derive(Clone, Copy, Debug)]
pub struct GqaAttention {
    deinterleave: Bound,
    rope: Bound,
    cache: Bound,
    attention: Bound,
    combine: Bound,
    chunk: Option<usize>,
    typed: bool,
    /// The typed causal attention's stats, value and combine passes ([Self::with_typed_full]).
    typed_full: Option<[Bound; 3]>,
    /// Whether the head norms' gains multiply the BF16-rounded normalised row
    /// ([Self::norm_typed_input]).
    norm_typed_input: bool,
    /// The multimodal rotary's kernel and sections ([Self::with_mrope]).
    mrope: Option<(Bound, calls::MropeSections)>,
    /// The frequency-table rotary ([Self::with_rope_table]).
    rope_table: Option<Bound>,
    /// The tensor-core causal attention and its split combine ([Self::with_tensor_cores]).
    tensor_cores: Option<(Bound, Bound)>,
}

impl GqaAttention {
    /// The typed causal attention's kernels in the order [Self::with_typed_full] takes them.
    pub const TYPED_FULL_SYMBOLS: [&'static str; 3] = [
        "token_attn_full_stats",
        "token_attn_full_typed",
        "token_attn_full_typed_combine",
    ];

    /// The kernels in the order [Self::new] takes them.
    pub const SYMBOLS: [&'static str; 5] = [
        "token_deinterleave",
        "token_rope",
        "token_cache_bf16",
        "token_attn_full",
        "token_attn_full_combine",
    ];

    /// The loaded [Self::SYMBOLS], the attention taking `chunk` rows a launch when given.
    ///
    /// # Errors
    /// Another kernel in a place, by name, or a zero chunk.
    pub fn new(kernels: [Bound; 5], chunk: Option<usize>) -> Result<Self, String> {
        for (kernel, symbol) in kernels.iter().zip(Self::SYMBOLS) {
            runs(*kernel, symbol, "grouped-query attention").map_err(|error| error.to_string())?;
        }
        if chunk == Some(0) {
            return Err("grouped-query attention takes no zero-row chunk".to_owned());
        }
        let [deinterleave, rope, cache, attention, combine] = kernels;
        Ok(Self {
            deinterleave,
            rope,
            cache,
            attention,
            combine,
            chunk,
            typed: false,
            typed_full: None,
            norm_typed_input: false,
            mrope: None,
            rope_table: None,
            tensor_cores: None,
        })
    }

    /// The frequency-table rotary's kernel ([Self::with_rope_table]).
    pub const ROPE_TABLE_SYMBOL: &'static str = "token_rope_table";

    /// The same body turning a layer whose shape carries a frequency table ([GqaShape::table])
    /// through the loaded [Self::ROPE_TABLE_SYMBOL].
    ///
    /// # Errors
    /// Another kernel in its place, by name.
    pub fn with_rope_table(self, kernel: Bound) -> Result<Self, String> {
        runs(
            kernel,
            Self::ROPE_TABLE_SYMBOL,
            "the frequency-table rotary",
        )
        .map_err(|error| error.to_string())?;
        Ok(Self {
            rope_table: Some(kernel),
            ..self
        })
    }

    /// The same body attending on the tensor cores in a BF16 producer's types through the loaded
    /// `gqa_attn_mma` for the layers' head width ([calls::grouped_mma_symbol]), loaded with the
    /// shared memory of the widest group it runs ([calls::grouped_mma_shared_bytes]): every
    /// pass's rows, with a layer's window and its own gate (doc 12 L3, D242: Laguna's attention held to its FlashAttention arithmetic). A
    /// [Self::typed] body only: its weights and queries are one BF16 plane. `combine` is the
    /// same width's `gqa_attn_mma_combine` ([calls::grouped_mma_combine_symbol]), which merges
    /// a decode or verify block's split key chunks (doc 12 L5).
    ///
    /// # Errors
    /// An untyped body, a kernel that is no `gqa_attn_mma` or a combine of another width, by
    /// name.
    pub fn with_tensor_cores(self, kernel: Bound, combine: Bound) -> Result<Self, String> {
        if !self.typed {
            return Err(
                "the tensor-core grouped-query attention runs a BF16 producer's types, and this \
                 body is not typed"
                    .to_owned(),
            );
        }
        if ![16, 64, 128, 256]
            .iter()
            .filter_map(|&width| calls::grouped_mma_symbol(width))
            .any(|symbol| runs(kernel, symbol, "tensor-core attention").is_ok())
        {
            return Err(
                "the tensor-core grouped-query attention takes a gqa_attn_mma kernel".to_owned(),
            );
        }
        let width = [16, 64, 128, 256]
            .into_iter()
            .find(|&width| calls::grouped_mma_symbol(width) == Some(kernel.kernel().name()));
        let wanted = width.and_then(calls::grouped_mma_combine_symbol);
        if wanted
            .is_none_or(|symbol| runs(combine, symbol, "tensor-core attention combine").is_err())
        {
            return Err(format!(
                "the tensor-core grouped-query attention {} takes {} as its combine, not {}",
                kernel.kernel().name(),
                wanted.unwrap_or("no combine"),
                combine.kernel().name()
            ));
        }
        Ok(Self {
            tensor_cores: Some((kernel, combine)),
            ..self
        })
    }

    /// The multimodal rotary's kernel ([Self::MROPE_SYMBOL]).
    pub const MROPE_SYMBOL: &'static str = "token_rope_mrope";

    /// The same body turning a segment that carries a rotary table
    /// ([SegmentRows::rotary]) through the loaded [Self::MROPE_SYMBOL], its frequencies split
    /// among the axes by `sections` (Qwen's interleaved mRoPE).
    ///
    /// # Errors
    /// Another kernel in its place, by name.
    pub fn with_mrope(self, kernel: Bound, sections: calls::MropeSections) -> Result<Self, String> {
        runs(kernel, Self::MROPE_SYMBOL, "the multimodal rotary")
            .map_err(|error| error.to_string())?;
        Ok(Self {
            mrope: Some((kernel, sections)),
            ..self
        })
    }

    /// The multimodal rotary's kernel and sections, which an arm's indexer also turns through.
    #[must_use]
    pub const fn mrope(&self) -> Option<(Bound, calls::MropeSections)> {
        self.mrope
    }

    /// The rotary's launch for `rope` under the segment's `rotary` table: `token_rope` without
    /// one, the multimodal kernel with one.
    ///
    /// # Errors
    /// A table on a body opened without the multimodal kernel, by name, or the driver's refusal.
    pub fn turn<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        rope: &calls::Rope,
        rotary: Option<calls::MropeTable>,
    ) -> Result<(), BackendError> {
        self.turn_at(cx, rope, rotary, None)
    }

    /// [Self::turn] for a layer whose shape carries a frequency table: `token_rope_table` at
    /// `table`'s frequencies and factor.
    ///
    /// # Errors
    /// A table on a body opened without the table kernel, a frequency table with a multimodal
    /// one, by name, or the driver's refusal.
    pub fn turn_at<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        rope: &calls::Rope,
        rotary: Option<calls::MropeTable>,
        table: Option<calls::RopeTable>,
    ) -> Result<(), BackendError> {
        if let Some(table) = table {
            return match (rotary, self.rope_table) {
                (None, Some(kernel)) => cx.call(kernel, rope.table_call(self.typed, table)),
                (Some(_), _) => Err(BackendError::new(
                    ROLE,
                    "a layer whose rotary turns at a frequency table (YaRN's) does not also turn \
                     at an image grid's positions",
                )),
                (None, None) => Err(BackendError::new(
                    ROLE,
                    format!(
                        "a layer's rotary turns at a frequency table (YaRN's), and this \
                         grouped-query body was not opened with its kernel ({})",
                        Self::ROPE_TABLE_SYMBOL
                    ),
                )),
            };
        }
        match (rotary, self.mrope) {
            (None, _) => cx.call(self.rope, rope.typed_call(self.typed)),
            (Some(table), Some((kernel, sections))) => {
                cx.call(kernel, rope.mrope_call(self.typed, table, sections))
            }
            (Some(table), None) => Err(BackendError::new(
                ROLE,
                format!(
                    "a sequence's prompt holds {} images, whose rows turn at their grid's \
                     positions (the multimodal rotary), and this grouped-query body was not \
                     opened with its kernel ({})",
                    table.images,
                    Self::MROPE_SYMBOL
                ),
            )),
        }
    }

    /// The same body with its q/k head norms' gains multiplying the BF16-rounded normalised row
    /// when `typed_input`: a producer whose norm is `weight * hidden.to(input_dtype)` (the
    /// Hugging Face decoders' RMSNorm), where a [Self::typed] body otherwise rounds the f32
    /// product once.
    #[must_use]
    pub const fn norm_typed_input(self, typed_input: bool) -> Self {
        Self {
            norm_typed_input: typed_input,
            ..self
        }
    }

    /// The same body with the typed causal attention's loaded [Self::TYPED_FULL_SYMBOLS]: a
    /// [Self::typed] body attends over every causal position in a BF16 producer's types
    /// (`sparkflash_weights::gqa::attend_rounded`), each probability rounded against its row's
    /// whole softmax, the attended value rounded and gated as `token_attn`'s typed form.
    ///
    /// # Errors
    /// Another kernel in a place, by name.
    pub fn with_typed_full(self, kernels: [Bound; 3]) -> Result<Self, String> {
        for (kernel, symbol) in kernels.iter().zip(Self::TYPED_FULL_SYMBOLS) {
            runs(*kernel, symbol, "typed causal attention").map_err(|error| error.to_string())?;
        }
        Ok(Self {
            typed_full: Some(kernels),
            ..self
        })
    }

    /// The same body in a BF16 producer's types when `typed` (Qwen's, doc 09 N3): the head norms
    /// round each normed value and the rotary rounds as `rotate_half_rounded` does. The causal
    /// attention's typed form needs [Self::with_typed_full]; without it a typed stack attends
    /// through [MeanPoolIndexer].
    #[must_use]
    pub const fn typed(self, typed: bool) -> Self {
        Self { typed, ..self }
    }

    /// Whether the body runs in a BF16 producer's types ([Self::typed]).
    #[must_use]
    pub const fn is_typed(&self) -> bool {
        self.typed
    }

    /// The rotary's kernel, which an arm's other heads (an indexer's) also take.
    #[must_use]
    pub const fn rope(&self) -> Bound {
        self.rope
    }

    /// Over `count` rows: a gated layer's deinterleave of `rows.interleaved` into the queries and
    /// gates, then the query heads' RMSNorm and the key heads' (each where the layer has its
    /// gains) in place, a head a group under the same gains, zero-centred when `zero_centred`.
    ///
    /// # Errors
    /// The driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn heads<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        norm: &Norm,
        shape: GqaShape,
        rows: &GqaRows,
        (q_norm, k_norm): (Option<Deviceptr>, Option<Deviceptr>),
        (eps, zero_centred): (f32, bool),
        count: usize,
    ) -> Result<(), BackendError> {
        if shape.gated {
            cx.call(
                self.deinterleave,
                calls::deinterleave(
                    rows.interleaved.0,
                    (rows.query.0, rows.gate.0),
                    (shape.heads, shape.head_dim),
                    count,
                ),
            )?;
        }
        for (gains, values, width) in [
            (q_norm, rows.query, shape.query_width()),
            (k_norm, rows.key, shape.kv_width()),
        ] {
            if let Some(gains) = gains {
                norm.run(
                    cx,
                    calls::RmsNorm::new(values.0, gains.0, values.0, width, eps)
                        .zero_centred(zero_centred)
                        .groups(shape.head_dim, true)
                        .rounded(self.typed)
                        .typed_input(self.typed && self.norm_typed_input),
                    count,
                )?;
            }
        }
        Ok(())
    }

    /// One sequence's `count` rows from row `first`, at `position` on: the queries' and keys'
    /// rotary (when two floats or more rotate; under the sequence's `rotary` table when its
    /// prompt holds images, [Self::turn]), then the keys and values narrowed to BF16 into
    /// `keys` and `values` (`[capacity][kv_width]`) at `position`.
    ///
    /// # Errors
    /// A table this body cannot turn, or the driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn append<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        shape: GqaShape,
        rows: &GqaRows,
        (keys, values): (Deviceptr, Deviceptr),
        position: usize,
        (first, count): (usize, usize),
        rotary: Option<calls::MropeTable>,
    ) -> Result<(), BackendError> {
        let (query_width, kv_width) = (shape.query_width(), shape.kv_width());
        let row = |base: Deviceptr, width: usize| base.0 + (first * width * 4) as u64;
        if shape.rotary >= 2 {
            for (values, heads, width) in [
                (rows.query, shape.heads, query_width),
                (rows.key, shape.kv_heads, kv_width),
            ] {
                let rope = calls::Rope {
                    rows: row(values, width),
                    heads,
                    head_dim: shape.head_dim,
                    rotary: shape.rotary,
                    position,
                    theta: shape.theta,
                    row_stride: width,
                    tokens: count,
                };
                self.turn_at(cx, &rope, rotary, shape.table)?;
            }
        }
        let at = (position * kv_width * 2) as u64;
        cx.call(
            self.cache,
            calls::cache_bf16(keys.0 + at, row(rows.key, kv_width), count * kv_width),
        )?;
        cx.call(
            self.cache,
            calls::cache_bf16(values.0 + at, row(rows.value, kv_width), count * kv_width),
        )
    }

    /// One sequence's `count` rows from row `first`, at `position` on, attending over the
    /// `keys` and `values` cache through its own row, combined into `rows.attended` (times the
    /// sigmoid of the gates on a gated layer); `each` runs after every launch's combine. The
    /// partials are a launch's: its combine reads them before the next launch writes them.
    ///
    /// # Errors
    /// The driver's refusal, or `each`'s.
    #[allow(clippy::too_many_arguments)]
    pub fn attend<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        shape: GqaShape,
        rows: &GqaRows,
        (keys, values): (Deviceptr, Deviceptr),
        position: usize,
        (first, count): (usize, usize),
        mut each: impl FnMut() -> Result<(), BackendError>,
    ) -> Result<(), BackendError> {
        if let Some(kernels) = self.tensor_cores {
            return self.attend_tensor_cores(
                cx,
                kernels,
                shape,
                rows,
                (keys, values),
                position,
                (first, count),
                each,
            );
        }
        if shape.needs_tensor_cores() {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "a grouped-query layer with {} attends on the tensor cores, and this body was \
                     not opened with them (with_tensor_cores)",
                    match (shape.window, shape.own_gate) {
                        (0, _) => "an own output gate".to_owned(),
                        (window, None) => format!("a window of {window}"),
                        (window, Some(_)) => format!("a window of {window} and an own output gate"),
                    }
                ),
            ));
        }
        let typed_full = match (self.typed, self.typed_full) {
            (false, _) => None,
            (true, Some(kernels)) => Some(kernels),
            (true, None) => {
                return Err(BackendError::new(
                    ROLE,
                    "a typed causal attention (BF16 probabilities over every position) was not \
                     opened with its kernels; a typed stack attends through the mean-pooled \
                     indexer or opens them (with_typed_full)",
                ));
            }
        };
        let width = shape.query_width();
        let row = |base: Deviceptr, at: usize| base.0 + ((first + at) * width * 4) as u64;
        let mut piece = |at: usize, count: usize| {
            let attention = calls::FullAttention {
                query: row(rows.query, at),
                keys: keys.0,
                values: values.0,
                partials: rows.partials.0,
                position: position + at,
                rows: count,
                heads: shape.heads,
                kv_heads: shape.kv_heads,
                head_dim: shape.head_dim,
            };
            let gate = if shape.gated { row(rows.gate, at) } else { 0 };
            match typed_full {
                None => {
                    cx.call(self.attention, attention.call())?;
                    cx.call(
                        self.combine,
                        attention.combine(gate, row(rows.attended, at)),
                    )?;
                }
                Some([stats, values, combine]) => {
                    cx.call(stats, attention.stats())?;
                    cx.call(values, attention.call())?;
                    cx.call(combine, attention.combine(gate, row(rows.attended, at)))?;
                }
            }
            each()
        };
        match self.chunk {
            None => piece(0, count),
            Some(chunk) => {
                let mut at = 0usize;
                while at < count {
                    let rows = chunk.min(count - at);
                    piece(at, rows)?;
                    at += rows;
                }
                Ok(())
            }
        }
    }
}

impl GqaAttention {
    /// [Self::attend] on the tensor cores: one launch over the segment's rows, each row seeing
    /// its window, the own gate's softplus applied in the store. A decode or verify block (at
    /// most [calls::GROUPED_MMA_Q] rows) whose keys span more than one chunk takes a block a
    /// chunk and the combine where the partials hold them; the bits are the same either way
    /// (doc 12 L5).
    #[allow(clippy::too_many_arguments)]
    fn attend_tensor_cores<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        (kernel, combine): (Bound, Bound),
        shape: GqaShape,
        rows: &GqaRows,
        (keys, values): (Deviceptr, Deviceptr),
        position: usize,
        (first, count): (usize, usize),
        mut each: impl FnMut() -> Result<(), BackendError>,
    ) -> Result<(), BackendError> {
        let group = shape.heads.checked_div(shape.kv_heads).unwrap_or(0);
        if calls::grouped_mma_symbol(shape.head_dim) != Some(kernel.kernel().name())
            || group == 0
            || group > calls::GROUPED_MMA_GROUPS
            || !shape.heads.is_multiple_of(shape.kv_heads)
            || calls::grouped_mma_shared_bytes(group, shape.head_dim) > kernel.shared_bytes()
        {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "the tensor-core grouped-query attention was opened as {} ({} bytes of shared \
                     memory), and a layer of {} query heads over {} key/value heads of {} needs \
                     {} with {} bytes, at most {} heads a group",
                    kernel.kernel().name(),
                    kernel.shared_bytes(),
                    shape.heads,
                    shape.kv_heads,
                    shape.head_dim,
                    calls::grouped_mma_symbol(shape.head_dim).unwrap_or("no gqa_attn_mma"),
                    calls::grouped_mma_shared_bytes(group, shape.head_dim),
                    calls::GROUPED_MMA_GROUPS
                ),
            ));
        }
        if shape.gated {
            return Err(BackendError::new(
                ROLE,
                "the tensor-core grouped-query attention takes an own output gate, not the \
                 sigmoid gate a query projection carries",
            ));
        }
        let (width, gate_width) = (shape.query_width(), shape.gate_width());
        let gate = match shape.own_gate {
            Some(OwnGate::Heads) => (
                rows.gate.0 + (first * gate_width * 4) as u64,
                shape.head_dim,
            ),
            Some(OwnGate::Channels) => (rows.gate.0 + (first * gate_width * 4) as u64, 1),
            None => (0, 1),
        };
        let at = |base: Deviceptr| base.0 + (first * width * 4) as u64;
        let chunks = calls::GroupedMma::chunks(position, count, shape.window);
        let splits = if count <= calls::GROUPED_MMA_Q
            && chunks > 1
            && calls::GroupedMma::partial_floats(count, shape.heads, shape.head_dim, chunks)
                <= rows.partial_floats
        {
            chunks
        } else {
            0
        };
        let attention = calls::GroupedMma {
            query: at(rows.query),
            keys: keys.0,
            values: values.0,
            gate: gate.0,
            out: at(rows.attended),
            position,
            tokens: count,
            heads: shape.heads,
            kv_heads: shape.kv_heads,
            window: shape.window,
            q_stride: width,
            out_stride: width,
            gate_stride: gate_width.max(1),
            gate_span: gate.1,
            partials: if splits > 0 { rows.partials.0 } else { 0 },
            splits,
        };
        cx.call(kernel, attention.call())?;
        if splits > 0 {
            cx.call(combine, attention.combine(shape.head_dim))?;
        }
        each()
    }
}

/// A grouped-query attention layer's four projections in the arm's own format and its q/k
/// RMSNorm gains (each where the layer has them): the query, key and value projections of the
/// normed rows, [GqaAttention]'s heads over every row, then a segment at a time the rotary, the
/// cache append and the attention over the segment's `[keys, values]` regions, and the output
/// projection of the attended heads.
///
/// The dense arm's grouped-query layers and DeepSeek's grouped-query blocks on its dense format
/// route run this one body: each host brings its projection dispatch ([DeviceCx::project]) and
/// its segments' cache regions ([DeviceCx::segments]).
#[derive(Debug, Clone, Copy)]
pub struct GqaLayer<'a, L: ?Sized> {
    /// The query projection (the interleaved query-and-gate one on a gated layer).
    pub q: &'a L,
    /// The key projection.
    pub k: &'a L,
    /// The value projection.
    pub v: &'a L,
    /// The output projection.
    pub o: &'a L,
    /// An own output gate's projection ([GqaShape::own_gate]), into the rows' gates.
    pub g: Option<&'a L>,
    /// The query heads' and the key heads' RMSNorm gains.
    pub norms: (Option<Deviceptr>, Option<Deviceptr>),
    /// A sparse layer's mean-pooled indexer: its projection runs with the others, and its pick
    /// replaces the causal attention ([MeanPoolIndexer::attend]). `None`: every causal position.
    pub index: Option<GqaIndex<'a, L>>,
}

/// The mean-pooled indexer a sparse [GqaLayer] carries: the shared body, its weights in the arm's
/// format and the pass's scratch.
#[derive(Debug, Clone, Copy)]
pub struct GqaIndex<'a, L: ?Sized> {
    /// The loaded indexer.
    pub indexer: &'a MeanPoolIndexer,
    /// Its projection and gains.
    pub weights: MeanPoolWeights<'a, L>,
    /// The pass's scratch.
    pub rows: MeanPoolRows,
}

impl<L: ?Sized> GqaLayer<'_, L> {
    /// The layer over the pass's rows on `cx`: `input`'s normed rows into `output`'s projected
    /// ones, through `rows`' scratch, the norms at `eps` (zero-centred when `zero_centred`). A
    /// sparse layer's segments hand its index-key cache after the key and value ones.
    ///
    /// # Errors
    /// A segment whose regions are not one key and one value cache (and, on a sparse layer, one
    /// index-key cache), a projection the arm does not run, or the driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn run<C: DeviceCx<Linear = L>>(
        &self,
        cx: &C,
        (attention, norm): (&GqaAttention, &Norm),
        shape: GqaShape,
        rows: &GqaRows,
        (input, output): (Deviceptr, Deviceptr),
        (eps, zero_centred): (f32, bool),
    ) -> Result<(), BackendError> {
        let count = cx.rows();
        let projected = if shape.gated {
            rows.interleaved
        } else {
            rows.query
        };
        cx.project(self.q, input, projected, count)?;
        cx.project(self.k, input, rows.key, count)?;
        cx.project(self.v, input, rows.value, count)?;
        match (self.g, shape.own_gate) {
            (Some(g), Some(_)) => cx.project(g, input, rows.gate, count)?,
            (None, None) => {}
            (g, own) => {
                return Err(BackendError::new(
                    ROLE,
                    format!(
                        "a grouped-query layer {} an own output gate and {} its projection",
                        if own.is_some() { "has" } else { "has no" },
                        if g.is_some() {
                            "carries"
                        } else {
                            "does not carry"
                        }
                    ),
                ));
            }
        }
        if let Some(index) = &self.index {
            cx.project(index.weights.projection, input, index.rows.row, count)?;
        }
        attention.heads(
            cx,
            norm,
            shape,
            rows,
            self.norms,
            (eps, zero_centred),
            count,
        )?;
        for segment in cx.segments() {
            let (keys, values, index_keys) = match (segment.regions, &self.index) {
                (&[keys, values], None) => (keys, values, None),
                (&[keys, values, index_keys], Some(_)) => (keys, values, Some(index_keys)),
                (regions, index) => {
                    return Err(BackendError::new(
                        ROLE,
                        format!(
                            "a grouped-query segment holds {} cache regions, not a key and a value \
                             one{}",
                            regions.len(),
                            if index.is_some() {
                                " and the sparse layer's index keys"
                            } else {
                                ""
                            }
                        ),
                    ));
                }
            };
            let span = (segment.first, segment.rows);
            attention.append(
                cx,
                shape,
                rows,
                (keys, values),
                segment.position,
                span,
                segment.rotary,
            )?;
            if let (Some(index), Some(index_keys)) = (&self.index, index_keys) {
                index.indexer.attend(
                    cx,
                    (attention, norm),
                    (&index.weights, &index.rows),
                    (shape, rows),
                    (keys, values, index_keys),
                    segment.position,
                    span,
                    (eps, zero_centred),
                    segment.rotary,
                )?;
                continue;
            }
            // The partials are one segment's: the combine reads them before the next segment's
            // attention writes them, both on the one stream.
            attention.attend(
                cx,
                shape,
                rows,
                (keys, values),
                segment.position,
                span,
                || Ok(()),
            )?;
        }
        cx.project(self.o, rows.attended, output, count)
    }
}

/// The f32 rows a Gated DeltaNet layer works in, a row a token, at the rank's share of its heads.
#[derive(Clone, Copy, Debug)]
pub struct GdnRows {
    /// The fused q/k/v projection, `[rows][conv_width]`.
    pub raw: Deviceptr,
    /// The output gate's projection, `[rows][value_width]`.
    pub z: Deviceptr,
    /// The beta logits, `[rows][heads]`.
    pub b: Deviceptr,
    /// The decay logits, `[rows][heads]`.
    pub a: Deviceptr,
    /// The convolved rows, `[rows][conv_width]`.
    pub mixed: Deviceptr,
    /// The normalised q and k ([crate::gdn::GdnGeometry::qk_floats]).
    pub qk: Deviceptr,
    /// Each row's (decay, beta) per value head.
    pub decay: Deviceptr,
    /// The raw head outputs and, in place, their gated norm, `[rows][value_width]`.
    pub attended: Deviceptr,
}

/// A Gated DeltaNet layer's projections in the arm's own format and its other weights: the
/// fused q/k/v, output gate, beta and decay projections of the normed rows; then a segment at a
/// time the conv over its rows from its history and the history advanced past them; the prep
/// over every row; a segment at a time the scan from its state, in place; the gated norm over
/// every row; and `out_proj` of the normed heads.
///
/// Every row count takes these kernels, so a row's bits do not depend on what it shares a pass
/// with. A segment's regions are its conv history and its delta-rule state; a verify pass's
/// segment hands a snapshot slab for each ([SegmentRows::snapshots]), and the conv and the scan
/// leave the state after each of its rows there.
///
/// The dense arm's Gated DeltaNet layers and DeepSeek's recurrent blocks on its dense format
/// route run this one body: each host brings its projection dispatch ([DeviceCx::project]) and
/// its segments' state regions ([DeviceCx::segments]).
#[derive(Debug, Clone, Copy)]
pub struct GdnLayer<'a, L: ?Sized> {
    /// The fused q/k/v projection.
    pub qkv: &'a L,
    /// The output gate's projection.
    pub z: &'a L,
    /// The beta logits' projection.
    pub b: &'a L,
    /// The decay logits' projection.
    pub a: &'a L,
    /// `out_proj`.
    pub out: &'a L,
    /// The conv weights, BF16 `[conv_width][taps]`.
    pub conv: Deviceptr,
    /// The decay vectors, `A_log` and `dt_bias`.
    pub decay: (Deviceptr, Deviceptr),
    /// The gated norm's gains, BF16 a value head's width.
    pub norm: Deviceptr,
}

impl<L: ?Sized> GdnLayer<'_, L> {
    /// The layer over the pass's rows on `cx`: `input`'s normed rows into `output`'s projected
    /// ones, through `rows`' scratch, the scan on `scan` at its launch, the gated norm at `eps`
    /// with a sigmoid gate when `sigmoid` (else SiLU).
    ///
    /// # Errors
    /// A segment whose regions are not one conv history and one state, or whose snapshots are
    /// neither none nor one for each; a projection the arm does not run; or the driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn run<C: DeviceCx<Linear = L>>(
        &self,
        cx: &C,
        (chunk, scan): (&crate::gdn::GdnChunk, (Bound, Launch)),
        geometry: &crate::gdn::GdnGeometry,
        rows: &GdnRows,
        (input, output): (Deviceptr, Deviceptr),
        (eps, sigmoid): (f32, bool),
    ) -> Result<(), BackendError> {
        let count = cx.rows();
        let width = geometry.conv_width();
        let conv = (width, geometry.taps);
        cx.project(self.qkv, input, rows.raw, count)?;
        cx.project(self.z, input, rows.z, count)?;
        cx.project(self.b, input, rows.b, count)?;
        cx.project(self.a, input, rows.a, count)?;
        let state =
            |segment: &SegmentRows<'_>| recurrent_regions(segment, geometry, "a Gated DeltaNet");
        for segment in cx.segments() {
            let (history, _, (windows, _)) = state(&segment)?;
            let at = segment.first * width * 4;
            let rows_in = crate::gdn::ConvRows {
                raw: rows.raw.offset(at),
                history,
                weight: self.conv,
                out: rows.mixed.offset(at),
            };
            chunk.conv.run(cx, &rows_in, conv, segment.rows, windows)?;
        }
        chunk.prep(
            cx,
            geometry,
            (rows.mixed, rows.a, rows.b),
            self.decay,
            (rows.qk, rows.decay),
            count,
        )?;
        let qk_row = geometry.key_heads * crate::gdn::gdn_qk_row(geometry.key_dim) * 4;
        for segment in cx.segments() {
            let (_, state, (_, states)) = state(&segment)?;
            let first = segment.first;
            chunk.scan(
                cx,
                scan,
                geometry,
                (
                    rows.qk.offset(first * qk_row),
                    rows.decay.offset(first * geometry.heads * 8),
                    rows.mixed.offset(first * width * 4),
                ),
                (state, state),
                rows.attended.offset(first * geometry.value_width() * 4),
                segment.rows,
                states,
            )?;
        }
        chunk.gate.run(
            cx,
            (rows.attended, rows.z, self.norm, rows.attended),
            (geometry.heads, geometry.value_dim),
            (eps, sigmoid),
            count,
        )?;
        cx.project(self.out, rows.attended, output, count)
    }
}

/// One recurrent region as the kernels take it: the slab's address, the segment's rows and the
/// region's stride in floats. `(0, 0, 0)` is no region.
type RecurrentRegion = (u64, usize, u64);

/// A recurrent segment's two regions, its conv history and its state, and the snapshot each
/// keeps on a verify pass. `what` names the layer kind in a refusal.
fn recurrent_regions(
    segment: &SegmentRows<'_>,
    geometry: &crate::gdn::GdnGeometry,
    what: &str,
) -> Result<(Deviceptr, Deviceptr, (RecurrentRegion, RecurrentRegion)), BackendError> {
    let &[history, state] = segment.regions else {
        return Err(BackendError::new(
            ROLE,
            format!(
                "{what} segment holds {} state regions, not a conv history and a state",
                segment.regions.len()
            ),
        ));
    };
    let keep = |slab: Deviceptr, bytes: usize| (slab.0, segment.rows, (bytes / 4) as u64);
    let snapshots = match *segment.snapshots {
        [] => ((0, 0, 0), (0, 0, 0)),
        [windows, states] => (
            keep(windows, geometry.conv_bytes()),
            keep(states, geometry.state_bytes()),
        ),
        ref other => {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "{what} segment hands {} snapshot slabs, not none or one for each of its two regions",
                    other.len()
                ),
            ));
        }
    };
    Ok((history, state, snapshots))
}

/// The per-layer n-gram embedding's geometry (PLE, doc 09 P1): the residual's `streams` copies of
/// `dim`, the looked-up embedding's width and the convolution's taps and dilation (the n-gram
/// size).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleGeometry {
    /// The widened residual's streams.
    pub streams: usize,
    /// One stream's width.
    pub dim: usize,
    /// The embedding a row looks up (every head's row, concatenated).
    pub embed: usize,
    /// The convolution's taps.
    pub taps: usize,
    /// The convolution's dilation.
    pub dilation: usize,
}

impl PleGeometry {
    /// A widened row's floats.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.streams * self.dim
    }

    /// The convolution history's rows: `(taps - 1) * dilation` normed rows.
    #[must_use]
    pub const fn history_rows(&self) -> usize {
        self.taps.saturating_sub(1) * self.dilation
    }

    /// The bytes of one sequence's convolution history, f32.
    #[must_use]
    pub const fn history_bytes(&self) -> usize {
        self.history_rows() * self.width() * 4
    }
}

/// The f32 rows a PLE branch works in, a row a token, none aliased (the gate and the
/// convolution read their inputs through restricted pointers).
#[derive(Clone, Copy, Debug)]
pub struct PleRows {
    /// The looked-up rows widened to f32, `[rows][embed]`.
    pub embedding: Deviceptr,
    /// The key projection, normed in place, `[rows][width]`.
    pub key: Deviceptr,
    /// The shared value projection, `[rows][dim]`.
    pub value: Deviceptr,
    /// The residual under the query norm, `[rows][width]`.
    pub query: Deviceptr,
    /// The gated rows, `[rows][width]`, which gain the convolution and then join the residual.
    pub gated: Deviceptr,
    /// The gated rows under the convolution's norm, `[rows][width]`.
    pub normed: Deviceptr,
    /// The convolution's output, `[rows][width]`.
    pub out: Deviceptr,
}

/// The PLE branch's kernels: the table rows' widening (`token_decode_f8e4m3`), the gate
/// (`token_ple_gate`), the convolution (`token_ple_conv`), the shared norm, `token_add` and a
/// typed branch's `token_add_held`.
#[derive(Clone, Copy, Debug)]
pub struct PleKernels {
    widen: Bound,
    gate: Bound,
    conv: Bound,
    norm: Norm,
    add: Bound,
    add_held: Bound,
}

impl PleKernels {
    /// The widening, the gate, the convolution and the sums.
    pub const TABLE: KernelTable<5> = KernelTable {
        image: Image::Token,
        symbols: [
            ("token_decode_f8e4m3", Precision::F32),
            ("token_ple_gate", Precision::F32),
            ("token_ple_conv", Precision::F32),
            ("token_add", Precision::F32),
            ("token_add_held", Precision::F32),
        ],
    };

    /// The loaded [Self::TABLE] and the norm.
    ///
    /// # Errors
    /// Another kernel in a place, by name.
    pub fn new([widen, gate, conv, add, add_held]: [Bound; 5], norm: Norm) -> Result<Self, String> {
        let [
            (widen_symbol, _),
            (gate_symbol, _),
            (conv_symbol, _),
            (add_symbol, _),
            (held_symbol, _),
        ] = Self::TABLE.symbols;
        for (bound, symbol, what) in [
            (widen, widen_symbol, "the PLE table rows' widening"),
            (gate, gate_symbol, "the PLE gate"),
            (conv, conv_symbol, "the PLE convolution"),
            (add, add_symbol, "the PLE sum"),
            (add_held, held_symbol, "the typed PLE sum"),
        ] {
            runs(bound, symbol, what).map_err(|error| error.to_string())?;
        }
        Ok(Self {
            widen,
            gate,
            conv,
            norm,
            add,
            add_held,
        })
    }
}

/// One PLE layer's weights (doc 09 P1): the key projection (`[width, embed]`, one key a stream),
/// the shared value's (`[dim, embed]`), the key, query and convolution norms' zero-centred BF16
/// gains (`[width]` each) and the BF16 depthwise convolution (`[width][taps]`).
///
/// The host walk ([sparkflash_weights::ple::ple_branch]) and every device arm run this order: the
/// branch is added to the widened residual entering the layer, before its first mix.
#[derive(Debug, Clone, Copy)]
pub struct PleLayer<'a, L: ?Sized> {
    /// The key projection.
    pub key: &'a L,
    /// The value projection.
    pub value: &'a L,
    /// The key norm's gains.
    pub norm_key: Deviceptr,
    /// The query norm's gains.
    pub norm_query: Deviceptr,
    /// The convolution norm's gains.
    pub norm_conv: Deviceptr,
    /// The convolution's weights.
    pub conv: Deviceptr,
    /// Whether the branch runs in a BF16 producer's types (doc 09 N3,
    /// `sparkflash_weights::ple::ple_branch_rounded`): the table rows, the norms, the gate, the
    /// convolution and both sums rounded where the producer returns BF16. The projections' own
    /// rounding is the linear's (`key` and `value` held).
    pub typed: bool,
}

impl<L: ?Sized> PleLayer<'_, L> {
    /// The branch over the pass's rows on `cx`: `codes` (`[rows][embed]` E4M3, each row's
    /// looked-up table rows, widened times the table's one `scale`) and the widened residual
    /// `stream` (`[rows][width]` f32), which gains the branch in place. Each segment convolves its rows over its sequence's history, its one
    /// region; a verify pass's one snapshot slab keeps the history after each row.
    ///
    /// # Errors
    /// A segment that holds other than one region, or hands other than none or one snapshot
    /// slab; a projection the arm does not run; or the driver's refusal.
    pub fn run<C: DeviceCx<Linear = L>>(
        &self,
        cx: &C,
        kernels: &PleKernels,
        geometry: &PleGeometry,
        rows: &PleRows,
        (codes, scale, stream): (Deviceptr, f32, Deviceptr),
        eps: f32,
    ) -> Result<(), BackendError> {
        let count = cx.rows();
        let PleGeometry {
            streams,
            dim,
            embed,
            taps,
            dilation,
        } = *geometry;
        let width = geometry.width();
        cx.call(
            kernels.widen,
            calls::decode_e4m3(codes.0, rows.embedding.0, count * embed, scale, self.typed),
        )?;
        cx.project(self.key, rows.embedding, rows.key, count)?;
        cx.project(self.value, rows.embedding, rows.value, count)?;
        let norm = |input: Deviceptr, weight: Deviceptr, output: Deviceptr| {
            calls::RmsNorm::new(input.0, weight.0, output.0, width, eps)
                .zero_centred(true)
                .groups(dim, false)
                .rounded(self.typed)
        };
        kernels
            .norm
            .run(cx, norm(rows.key, self.norm_key, rows.key), count)?;
        kernels
            .norm
            .run(cx, norm(stream, self.norm_query, rows.query), count)?;
        cx.call(
            kernels.gate,
            calls::ple_gate(
                (rows.key.0, rows.value.0, rows.query.0),
                self.norm_conv.0,
                (rows.gated.0, rows.normed.0),
                (streams, dim),
                count,
                (eps, self.typed),
            ),
        )?;
        for segment in cx.segments() {
            let &[history] = segment.regions else {
                return Err(BackendError::new(
                    ROLE,
                    format!(
                        "a PLE segment holds {} state regions, not its convolution history",
                        segment.regions.len()
                    ),
                ));
            };
            let snapshot = match *segment.snapshots {
                [] => (0, 0, 0),
                [slab] => (slab.0, segment.rows, (geometry.history_bytes() / 4) as u64),
                ref other => {
                    return Err(BackendError::new(
                        ROLE,
                        format!(
                            "a PLE segment hands {} snapshot slabs, not none or one for its history",
                            other.len()
                        ),
                    ));
                }
            };
            let at = (segment.first * width * 4) as u64;
            cx.call(
                kernels.conv,
                calls::ple_conv(
                    (rows.normed.0 + at, history.0, self.conv.0, rows.out.0 + at),
                    (width, taps, dilation),
                    segment.rows,
                    snapshot,
                    self.typed,
                ),
            )?;
        }
        let (add, sum): (_, fn(u64, u64, usize) -> calls::Call<3>) = if self.typed {
            (kernels.add_held, calls::add_held)
        } else {
            (kernels.add, calls::add)
        };
        cx.call(add, sum(rows.gated.0, rows.out.0, count * width))?;
        cx.call(add, sum(stream.0, rows.gated.0, count * width))
    }
}

/// The f32 rows a Kimi Delta Attention layer works in, a row a token, at the rank's share of its
/// heads (`width` = the share's heads times the head width).
#[derive(Clone, Copy, Debug)]
pub struct KdaRows {
    /// q, k and v side by side, `[rows][3 width]`.
    pub raw: Deviceptr,
    /// The forget gate's low-rank half, `[rows][f_a's rows]`.
    pub f_a: Deviceptr,
    /// The output gate's low-rank half, `[rows][g_a's rows]`.
    pub g_a: Deviceptr,
    /// The beta logits, `[rows][heads]`.
    pub b: Deviceptr,
    /// The convolved rows, `[rows][3 width]`.
    pub mixed: Deviceptr,
    /// The forget logits, `[rows][width]`.
    pub forget: Deviceptr,
    /// The output gate's logits, `[rows][width]`.
    pub gate: Deviceptr,
    /// Each channel's decay factor ([crate::gdn::kda_decay]), `[rows][width]`.
    pub decay: Deviceptr,
    /// The normalised q and k ([crate::gdn::GdnGeometry::qk_floats]).
    pub qk: Deviceptr,
    /// Each row's (1, beta) per head.
    pub decay_beta: Deviceptr,
    /// The raw head outputs and, in place, their gated norm, `[rows][width]`.
    pub attended: Deviceptr,
}

/// A Kimi Delta Attention layer (GLM-5.3-Flash's linear-attention blocks) in the arm's own
/// projection format and its other weights: q, k and v of the normed rows side by side, and the
/// low-rank forget and output gates' first halves and the beta logits; a segment at a time the
/// conv over its rows from its history and the history advanced past them; the gates' second
/// halves; each channel's decay; the prep over every row; a segment at a time the scan from its
/// state, in place, each key channel decayed by its own factor; the gated norm with a sigmoid
/// gate over every row; and `o_proj` of the normed heads, this rank's partial when the heads are
/// split.
///
/// As for [GdnLayer], every row count takes these kernels, so a row's bits do not depend on what
/// it shares a pass with, and a verify pass's segment hands a snapshot slab for each region.
/// The arithmetic is the one GLM's own host ran on its bulk chunks (`device.rs` `kda` and
/// `scan`), which matches its token recurrence to f32 rounding.
#[derive(Debug, Clone, Copy)]
pub struct KdaLayer<'a, L: ?Sized> {
    /// q, k and v, each the share's heads, written side by side into a row
    /// ([DeviceCx::project_strided]).
    pub qkv: [&'a L; 3],
    /// The forget gate's low-rank halves, `f_a` whole and `f_b` the share's channels.
    pub forget: (&'a L, &'a L),
    /// The output gate's low-rank halves, `g_a` whole and `g_b` the share's channels.
    pub gate: (&'a L, &'a L),
    /// The beta logits' projection.
    pub b: &'a L,
    /// `o_proj`.
    pub out: &'a L,
    /// The q, k and v convs, one BF16 `[3 width][taps]` buffer.
    pub conv: Deviceptr,
    /// The decay vectors, f32: `A_log` a head's and `dt_bias` a channel's.
    pub decay: (Deviceptr, Deviceptr),
    /// The gated norm's gains, BF16 a head's width.
    pub norm: Deviceptr,
    /// Whether the producer holds the layer's values in BF16: held, the conv's SiLU, beta, the
    /// delta rule's output and the gated norm's output are each rounded to BF16 where the
    /// producer returns them in that type (`modeling_glm5_next.py` 357-391), on the stores of
    /// the chunk's held forms ([crate::gdn::KdaChunk::form]); the decay and the state stay f32.
    pub held: bool,
}

/// Rounds `count` f32 values at `values` to BF16 in place on `kernel`
/// ([crate::tiled::TiledProjection::rounding]), round to nearest even.
///
/// # Errors
/// The driver's refusal.
pub fn round_bf16<C: Launcher + ?Sized>(
    cx: &C,
    kernel: Bound,
    values: Deviceptr,
    count: usize,
) -> Result<(), BackendError> {
    let blocks = count.div_ceil(BLOCK as usize).clamp(1, 65_535) as u32;
    cx.launch(
        kernel,
        ((blocks, 1, 1), (BLOCK, 1, 1)),
        &[values.0, count as u64],
    )
}

impl<L: ?Sized> KdaLayer<'_, L> {
    /// The layer over the pass's rows on `cx`: `input`'s normed rows into `output`'s projected
    /// ones (the rank's partial when the heads are split; the host sums it), through `rows`'
    /// scratch, the scan on `scan` at its launch, the decay's `lower_bound` and the gated norm at
    /// `eps`.
    ///
    /// # Errors
    /// A segment whose regions are not one conv history and one state, or whose snapshots are
    /// neither none nor one for each; a projection the arm does not run; or the driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn run<C: DeviceCx<Linear = L>>(
        &self,
        cx: &C,
        (chunk, scan): (&crate::gdn::KdaChunk, (Bound, Launch)),
        geometry: &crate::gdn::GdnGeometry,
        rows: &KdaRows,
        (input, output): (Deviceptr, Deviceptr),
        (eps, lower_bound): (f32, f32),
    ) -> Result<(), BackendError> {
        let count = cx.rows();
        let width = geometry.conv_width();
        let part = geometry.key_width();
        let conv = (width, geometry.taps);
        let chunk = &chunk.form(self.held)?;
        for (index, linear) in self.qkv.into_iter().enumerate() {
            cx.project_strided(
                linear,
                input,
                (rows.raw.offset(index * part * 4), width),
                count,
            )?;
        }
        cx.project(self.forget.0, input, rows.f_a, count)?;
        cx.project(self.gate.0, input, rows.g_a, count)?;
        cx.project(self.b, input, rows.b, count)?;
        let state = |segment: &SegmentRows<'_>| recurrent_regions(segment, geometry, "a KDA");
        for segment in cx.segments() {
            let (history, _, (windows, _)) = state(&segment)?;
            let at = segment.first * width * 4;
            let rows_in = crate::gdn::ConvRows {
                raw: rows.raw.offset(at),
                history,
                weight: self.conv,
                out: rows.mixed.offset(at),
            };
            chunk.conv.run(cx, &rows_in, conv, segment.rows, windows)?;
        }
        cx.project(self.forget.1, rows.f_a, rows.forget, count)?;
        cx.project(self.gate.1, rows.g_a, rows.gate, count)?;
        chunk.decay(
            cx,
            geometry,
            (rows.forget, self.decay.0, self.decay.1),
            rows.decay,
            lower_bound,
            count,
        )?;
        chunk.prep(
            cx,
            geometry,
            (rows.mixed, rows.b),
            (rows.qk, rows.decay_beta),
            count,
        )?;
        let qk_row = geometry.key_heads * crate::gdn::gdn_qk_row(geometry.key_dim) * 4;
        for segment in cx.segments() {
            let (_, state, (_, states)) = state(&segment)?;
            let first = segment.first;
            chunk.scan(
                cx,
                scan,
                geometry,
                (
                    rows.qk.offset(first * qk_row),
                    rows.decay_beta.offset(first * geometry.heads * 8),
                    rows.decay.offset(first * part * 4),
                    rows.mixed.offset(first * width * 4),
                ),
                state,
                rows.attended.offset(first * geometry.value_width() * 4),
                segment.rows,
                states,
            )?;
        }
        chunk.gate.run(
            cx,
            (rows.attended, rows.gate, self.norm, rows.attended),
            (geometry.heads, geometry.value_dim),
            (eps, true),
            count,
        )?;
        cx.project(self.out, rows.attended, output, count)
    }
}

/// A manifold mix's weights: the `fn` projection of a row's flattened streams, `[(2 + hc) hc]`
/// outputs over `hc hidden` inputs in the arm's projection format, and the mix's f32 scale (three
/// floats: pre, post, comb) and base (`(2 + hc) hc` floats).
#[derive(Debug, Clone, Copy)]
pub struct ManifoldWeights<'a, L: ?Sized> {
    /// The `fn` projection.
    pub projection: &'a L,
    /// The mix's scale.
    pub scale: Deviceptr,
    /// The mix's base.
    pub base: Deviceptr,
}

/// A mix's rows: the projection's `[rows][(2 + hc) hc]` f32 outputs, and the coefficients the
/// mix works out from them in the same width (pre, post, comb a row), which the branch's
/// [ManifoldMixer::leave] reads.
#[derive(Debug, Clone, Copy)]
pub struct ManifoldRows {
    /// The projection's outputs.
    pub raw: Deviceptr,
    /// The coefficients.
    pub coeffs: Deviceptr,
}

/// The manifold-constrained mix (mHC) around each branch of a widened residual, its streams f32
/// `[rows][hc][hidden]`: `token_mhc_in` before a branch (the coefficients from the streams, and the
/// branch's normed input collapsed through the mix's own pre coefficients), `token_mhc_post` after
/// it (the branch's rows mixed back into the streams), and `token_mhc_head` at the head (the mean of
/// the streams, normed). A mixer is replicated: every rank mixes the same rows.
///
/// With `stated` each body takes its producer's BF16 types (GLM-5.3-Flash's
/// `modeling_glm5_next.py`): the collapse and the fold narrowed to BF16, the norm's two rounds,
/// and the stream update's BF16 expression. Without it the values stay f32.
#[derive(Debug, Clone, Copy)]
pub struct ManifoldMixer {
    geometry: HcGeometry,
    kernels: [Bound; 3],
}

impl ManifoldMixer {
    /// The mix's kernels at the host's `precision`.
    #[must_use]
    pub const fn table(precision: Precision) -> KernelTable<3> {
        KernelTable {
            image: Image::Decode,
            symbols: [
                ("token_mhc_in", precision),
                ("token_mhc_post", precision),
                ("token_mhc_head", precision),
            ],
        }
    }

    /// The geometry of `hyper` over a `hidden`-wide residual whose stream norm takes `norm_eps`,
    /// when the mix's kernels take it.
    ///
    /// # Errors
    /// A hyper-connection that is not the manifold mix, a low-rank or iHC variant, a declared
    /// magnitude, or a stream count or width past the kernels' bounds, each by name.
    pub fn geometry(
        hyper: &HyperConnection,
        hidden: usize,
        norm_eps: f32,
    ) -> Result<HcGeometry, String> {
        let HyperConnection {
            streams,
            lowrank,
            manifold,
            sinkhorn_iters,
            epsilon,
            ihc,
            magnitude,
        } = *hyper;
        if !manifold {
            return Err("the hyper-connection is not the manifold mix (mhc)".to_owned());
        }
        if let Some(rank) = lowrank {
            return Err(format!(
                "hc_lowrank {rank}: the manifold mix's projection is full rank"
            ));
        }
        for (on, switch) in [
            (ihc, Switch::Ihc),
            (magnitude.is_some(), Switch::HcMagnitude),
        ] {
            if on {
                return Err(format!("{switch} is not the manifold mix's arithmetic"));
            }
        }
        if !(2..=MAX_STREAMS).contains(&streams) {
            return Err(format!(
                "{streams} streams; the mix's kernels hold 2..={MAX_STREAMS}"
            ));
        }
        let block = BLOCK as usize;
        if hidden == 0 || !hidden.is_multiple_of(block) || hidden / block > MIX_COLUMNS {
            return Err(format!(
                "hidden_size = {hidden} is not a multiple of {block} of at most {MIX_COLUMNS}, the \
                 columns of every stream a thread of the mixer holds"
            ));
        }
        Ok(HcGeometry {
            hc_mult: streams,
            dim: hidden,
            hc_sinkhorn_iters: sinkhorn_iters,
            hc_eps: epsilon as f32,
            norm_eps,
        })
    }

    /// Opens the mix over `geometry`, its kernels loaded at `precision`.
    ///
    /// # Errors
    /// As [KernelTable::load].
    pub fn open(cuda: &Cuda, geometry: HcGeometry, precision: Precision) -> Result<Self, String> {
        Ok(Self {
            geometry,
            kernels: Self::table(precision).load(cuda)?,
        })
    }

    /// The mix's geometry.
    #[must_use]
    pub const fn geometry_of(&self) -> HcGeometry {
        self.geometry
    }

    /// The loaded `token_mhc_in`, `token_mhc_post` and `token_mhc_head`.
    #[must_use]
    pub const fn kernels(&self) -> [Bound; 3] {
        self.kernels
    }

    /// The `(2 + hc) hc` floats a row's coefficients take.
    #[must_use]
    pub const fn mixes(&self) -> usize {
        (2 + self.geometry.hc_mult) * self.geometry.hc_mult
    }

    /// Before a branch: the `fn` projection of the pass's `streams` into `rows.raw`, then each
    /// row's coefficients into `rows.coeffs` and its normed input into `out`, f32
    /// `[rows][hidden]`, under the BF16 gains at `norm` and the branch norm's `eps`.
    ///
    /// # Errors
    /// A projection the arm does not run, or the driver's refusal.
    pub fn enter<C: DeviceCx>(
        &self,
        cx: &C,
        weights: &ManifoldWeights<'_, C::Linear>,
        rows: ManifoldRows,
        (streams, norm, out): (Deviceptr, Deviceptr, Deviceptr),
        (eps, stated): (f32, bool),
    ) -> Result<(), BackendError> {
        let count = cx.rows();
        let geometry = self.geometry;
        cx.project(weights.projection, streams, rows.raw, count)?;
        cx.launch(
            self.kernels[0],
            ((2, count as u32, 1), (BLOCK, 1, 1)),
            &[
                rows.raw.0,
                streams.0,
                weights.scale.0,
                weights.base.0,
                rows.coeffs.0,
                norm.0,
                out.0,
                geometry.dim as u64,
                geometry.hc_mult as u64,
                geometry.hc_sinkhorn_iters as u64,
                u64::from(geometry.hc_eps.to_bits()),
                u64::from(geometry.norm_eps.to_bits()),
                u64::from(eps.to_bits()),
                0,
                u64::from(stated),
            ],
        )
    }

    /// After a branch: each row's `branch` rows (whole, summed over the group; f32, or BF16
    /// words when `wire_bf16`) mixed into its `streams` in place by the coefficients
    /// [Self::enter] left at `coeffs`.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn leave<C: DeviceCx>(
        &self,
        cx: &C,
        (streams, branch, coeffs): (Deviceptr, Deviceptr, Deviceptr),
        (stated, wire_bf16): (bool, bool),
    ) -> Result<(), BackendError> {
        let geometry = self.geometry;
        cx.launch(
            self.kernels[1],
            (
                (
                    geometry.dim.div_ceil(BLOCK as usize) as u32,
                    cx.rows() as u32,
                    1,
                ),
                (BLOCK, 1, 1),
            ),
            &[
                streams.0,
                branch.0,
                coeffs.0,
                geometry.dim as u64,
                geometry.hc_mult as u64,
                0,
                0,
                1,
                0,
                0,
                0,
                u64::from(stated) | (u64::from(wire_bf16) << 1),
            ],
        )
    }

    /// At the head: each row's streams folded to their mean and normed into `out`, f32
    /// `[rows][hidden]`, under the BF16 gains at `norm` and the final norm's `eps`.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn head<C: DeviceCx>(
        &self,
        cx: &C,
        (streams, norm, out): (Deviceptr, Deviceptr, Deviceptr),
        (eps, stated): (f32, bool),
    ) -> Result<(), BackendError> {
        let geometry = self.geometry;
        cx.launch(
            self.kernels[2],
            ((cx.rows() as u32, 1, 1), (BLOCK, 1, 1)),
            &[
                streams.0,
                norm.0,
                out.0,
                geometry.dim as u64,
                geometry.hc_mult as u64,
                u64::from(eps.to_bits()),
                u64::from(stated),
            ],
        )
    }
}

/// A low-rank hyper-connection's geometry: `streams` rows of `hidden` floats a residual row, a
/// bottleneck `lowrank` wide (zero on a plain residual), and the stream norm's `norm_eps`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LowRankGeometry {
    /// Residual streams.
    pub streams: usize,
    /// A stream's width.
    pub hidden: usize,
    /// The bottleneck's width; zero on a plain residual.
    pub lowrank: usize,
    /// The stream norm's epsilon.
    pub norm_eps: f32,
}

/// A low-rank hyper-connection's weights: the zero-centred BF16 stream norm gains
/// (`[streams * hidden]`), the bottleneck's `down` (`[lowrank, streams * hidden]`) and `up`
/// (`[streams * hidden, lowrank]`) in the arm's projection format (absent on a plain residual),
/// and the injection rows (`[streams, streams * hidden]`; absent at the head's fold and on a
/// plain residual).
#[derive(Debug, Clone, Copy)]
pub struct LowRankWeights<'a, L: ?Sized> {
    /// The stream norm's gains.
    pub norm: Deviceptr,
    /// The bottleneck's down and up projections.
    pub mix: Option<(&'a L, &'a L)>,
    /// The injection rows.
    pub inject: Option<&'a L>,
    /// The up projection's rows with each column's four streams together (row
    /// `4 * column + stream`), for a host that fuses the typed mix into it
    /// ([DeviceCx::project_mix]); `None` projects and mixes apart.
    pub up_interleaved: Option<&'a L>,
    /// On a typed four-stream mix with `up_interleaved`, store the normed rows as BF16 words
    /// (the same values in half the bytes) where the host's down, injection and fused up
    /// projections all read them ([DeviceCx::takes_bf16_rows], [DeviceCx::takes_mix16]).
    pub bf16_normed: bool,
}

/// A low-rank mix's rows, f32: the normed streams and the up projection's raw sums
/// (`[rows][streams * hidden]` each), the bottleneck (`[rows][lowrank]`) and the injection
/// weights (`[rows][streams]`), which the branch's [LowRankMixer::leave] reads.
#[derive(Debug, Clone, Copy)]
pub struct LowRankRows {
    /// The normed streams.
    pub normed: Deviceptr,
    /// The up projection's raw sums.
    pub raw: Deviceptr,
    /// The bottleneck.
    pub low: Deviceptr,
    /// The injection weights.
    pub injection: Deviceptr,
}

/// The low-rank hyper-connection around each branch of a widened residual, its streams f32
/// `[rows][streams][hidden]`, held to `sparkflash_weights::lowrank_hyper`: before a branch the
/// streams are normed a stream at a time (zero-centred gains) and mixed through the bottleneck,
/// `mean_s sigmoid(up(silu(down(normed) / streams)))_s * normed_s`, with the injection weights
/// `2 sigmoid(inject(normed) / streams)` beside them; after it the branch's rows go back into
/// every stream scaled by its weight. The head's fold is the same mix with no injection. One
/// stream with no bottleneck is the plain residual: the branch reads the stream's pre-norm and
/// its output is added with weight one.
///
/// The values are f32, the arithmetic of the hyper arm's own kernels: the norm is
/// `token_rmsnorm`, the bottleneck's gates `token_hyper_gates` (`token_hyper_down`'s expressions
/// after the arm's projection), the mix `token_hyper_mix` and the write-back `token_inject`. A
/// typed mixer ([Self::open]'s `typed`) holds the producer's BF16 stream: each value its modules
/// return is rounded to BF16 where they return it, the mean over the streams summed in f32 and
/// rounded once (`sparkflash_weights::lowrank_hyper::mix_rounded` and `inject_rounded`). A
/// mixer is replicated: every rank mixes the same rows.
#[derive(Debug, Clone, Copy)]
pub struct LowRankMixer {
    geometry: LowRankGeometry,
    typed: bool,
    /// The stream norm's gains: zero-centred (`1 + w`, the low-rank mixer's own) or plain, and
    /// whether a plain residual's gain multiplies the BF16-rounded normalised row
    /// ([Self::with_gains]).
    gains: (bool, bool),
    kernels: [Bound; 5],
}

impl LowRankMixer {
    /// The mix's kernels: `token_rmsnorm`, `token_hyper_gates`, `token_hyper_mix`,
    /// `token_inject` and the norm storing BF16 words, `token_rmsnorm_bf16o`.
    pub const TABLE: KernelTable<5> = KernelTable {
        image: Image::Token,
        symbols: [
            ("token_rmsnorm", Precision::Bf16),
            ("token_hyper_gates", Precision::F32),
            ("token_hyper_mix", Precision::Bf16),
            ("token_inject", Precision::F32),
            ("token_rmsnorm_bf16o", Precision::Bf16),
        ],
    };

    /// The geometry of `hyper` over a `hidden`-wide residual whose stream norm takes `norm_eps`;
    /// `None` is the plain residual, one stream with no bottleneck.
    ///
    /// # Errors
    /// The manifold mix, an iHC variant, a declared magnitude, a widened residual with no
    /// bottleneck, or a zero width, each by name.
    pub fn geometry(
        hyper: Option<&HyperConnection>,
        hidden: usize,
        norm_eps: f32,
    ) -> Result<LowRankGeometry, String> {
        if hidden == 0 {
            return Err("hidden_size = 0".to_owned());
        }
        let Some(hyper) = hyper else {
            return Ok(LowRankGeometry {
                streams: 1,
                hidden,
                lowrank: 0,
                norm_eps,
            });
        };
        let HyperConnection {
            streams,
            lowrank,
            manifold,
            sinkhorn_iters: _,
            epsilon: _,
            ihc,
            magnitude,
        } = *hyper;
        if manifold {
            return Err(
                "the hyper-connection is the manifold mix (mhc), not the low-rank one".to_owned(),
            );
        }
        for (on, switch) in [
            (ihc, Switch::Ihc),
            (magnitude.is_some(), Switch::HcMagnitude),
        ] {
            if on {
                return Err(format!("{switch} is not the low-rank mix's arithmetic"));
            }
        }
        let lowrank = lowrank.unwrap_or(0);
        if streams > 1 && lowrank == 0 {
            return Err(format!(
                "{streams} streams with no hc_lowrank: the low-rank mix reads its streams through a bottleneck"
            ));
        }
        if streams == 0 {
            return Err("0 streams".to_owned());
        }
        Ok(LowRankGeometry {
            streams,
            hidden,
            lowrank,
            norm_eps,
        })
    }

    /// Opens the mix over `geometry`, holding the producer's BF16 stream when `typed`.
    ///
    /// # Errors
    /// As [KernelTable::load].
    pub fn open(cuda: &Cuda, geometry: LowRankGeometry, typed: bool) -> Result<Self, String> {
        Ok(Self {
            geometry,
            typed,
            gains: (true, false),
            kernels: Self::TABLE.load(cuda)?,
        })
    }

    /// The same mix with its stream norm's gains `zero_centred` (`1 + w`) or plain, and with
    /// `typed_input` the normalised row rounded to BF16 before the gain multiplies it (a producer
    /// whose norm multiplies the input-typed row, `weight * hidden.to(input_dtype)`). A mix
    /// through a bottleneck keeps its zero-centred gains.
    ///
    /// # Errors
    /// Plain gains or a typed input on a mix through a bottleneck.
    pub fn with_gains(self, zero_centred: bool, typed_input: bool) -> Result<Self, String> {
        if !self.plain() && (!zero_centred || typed_input) {
            return Err(
                "the low-rank mix through a bottleneck norms with zero-centred gains on the f32 normalised row"
                    .to_owned(),
            );
        }
        Ok(Self {
            gains: (zero_centred, typed_input),
            ..self
        })
    }

    /// Whether the mix holds the producer's BF16 stream.
    #[must_use]
    pub const fn typed(&self) -> bool {
        self.typed
    }

    /// The mix's geometry.
    #[must_use]
    pub const fn geometry_of(&self) -> LowRankGeometry {
        self.geometry
    }

    /// Whether this is the plain residual (one stream, no bottleneck).
    #[must_use]
    pub const fn plain(&self) -> bool {
        self.geometry.lowrank == 0
    }

    /// The norm of the pass's `streams` into `out` under the gains at `norm`, a stream at a time.
    fn norm<C: DeviceCx>(
        &self,
        cx: &C,
        (streams, norm, out): (Deviceptr, Deviceptr, Deviceptr),
    ) -> Result<(), BackendError> {
        self.norm_with(cx, self.kernels[0], (streams, norm, out))
    }

    /// [Self::norm] through `kernel` (`token_rmsnorm` or its BF16-word store).
    fn norm_with<C: DeviceCx>(
        &self,
        cx: &C,
        kernel: Bound,
        (streams, norm, out): (Deviceptr, Deviceptr, Deviceptr),
    ) -> Result<(), BackendError> {
        let LowRankGeometry {
            streams: count,
            hidden,
            norm_eps,
            ..
        } = self.geometry;
        cx.launch(
            kernel,
            (((cx.rows() * count) as u32, 1, 1), (BLOCK, 1, 1)),
            &[
                streams.0,
                norm.0,
                out.0,
                (count * hidden) as u64,
                hidden as u64,
                u64::from(norm_eps.to_bits()),
                // The gains' form, on a typed mix the norm's BF16 output, and the normalised
                // row's BF16 rounding before the gain where the producer multiplies it typed.
                u64::from(self.gains.0)
                    | (u64::from(self.typed) << 1)
                    | (u64::from(self.gains.1) << 2),
                0,
            ],
        )
    }

    /// Before a branch (and, with no injection, at the head): the pass's `streams` normed into
    /// `rows.normed` and mixed into `out`, f32 `[rows][hidden]`, with each row's injection
    /// weights in `rows.injection` when `weights.inject` is present. On a plain residual the
    /// stream's norm is written straight to `out`.
    ///
    /// # Errors
    /// An injection asked of a weightless mix, a bottleneck on a plain residual or its absence on
    /// a widened one, a projection the arm does not run, or the driver's refusal.
    pub fn enter<C: DeviceCx>(
        &self,
        cx: &C,
        weights: &LowRankWeights<'_, C::Linear>,
        rows: LowRankRows,
        (streams, out): (Deviceptr, Deviceptr),
    ) -> Result<(), BackendError> {
        let LowRankGeometry {
            streams: count,
            hidden,
            lowrank,
            ..
        } = self.geometry;
        let n = cx.rows();
        let Some((down, up)) = weights.mix else {
            if !self.plain() {
                return Err(BackendError::new(
                    ROLE,
                    format!("a {count}-stream low-rank mix was given no bottleneck"),
                ));
            }
            return self.norm(cx, (streams, weights.norm, out));
        };
        if self.plain() {
            return Err(BackendError::new(
                ROLE,
                "a plain residual was given a bottleneck",
            ));
        }
        // A typed norm's values are BF16 already: stored as words where every reader takes them.
        let normed16 = weights.bf16_normed
            && self.typed
            && count == 4
            && weights
                .up_interleaved
                .is_some_and(|interleaved| cx.takes_mix16(interleaved, n))
            && cx.takes_bf16_rows(down, n)
            && weights
                .inject
                .is_none_or(|inject| cx.takes_bf16_rows(inject, n));
        if normed16 {
            self.norm_with(cx, self.kernels[4], (streams, weights.norm, rows.normed))?;
            cx.project_bf16_rows(down, rows.normed, rows.low, n)?;
        } else {
            self.norm(cx, (streams, weights.norm, rows.normed))?;
            cx.project(down, rows.normed, rows.low, n)?;
        }
        let injected = match weights.inject {
            Some(inject) => {
                if normed16 {
                    cx.project_bf16_rows(inject, rows.normed, rows.injection, n)?;
                } else {
                    cx.project(inject, rows.normed, rows.injection, n)?;
                }
                n * count
            }
            None => 0,
        };
        let gates = n * lowrank + injected;
        cx.launch(
            self.kernels[1],
            ((gates.div_ceil(BLOCK as usize) as u32, 1, 1), (BLOCK, 1, 1)),
            &[
                rows.low.0,
                (n * lowrank) as u64,
                rows.injection.0,
                injected as u64,
                count as u64,
                u64::from(self.typed),
            ],
        )?;
        if normed16 && let Some(interleaved) = weights.up_interleaved {
            return cx.project_mix16(interleaved, (rows.low, rows.normed, out), n);
        }
        if self.typed
            && count == 4
            && let Some(interleaved) = weights.up_interleaved
            && cx.project_mix(interleaved, (rows.low, rows.normed, out), n)?
        {
            return Ok(());
        }
        cx.project(up, rows.low, rows.raw, n)?;
        cx.launch(
            self.kernels[2],
            (
                ((n * hidden).div_ceil(BLOCK as usize).max(1) as u32, 1, 1),
                (BLOCK, 1, 1),
            ),
            &[
                rows.raw.0,
                rows.normed.0,
                out.0,
                hidden as u64,
                count as u64,
                n as u64,
                u64::from(self.typed),
            ],
        )
    }

    /// After a branch: each row's `branch` rows (whole, summed over the group; f32, or BF16 words
    /// when `wire_bf16`) added into its `streams` in place, scaled by the weights [Self::enter]
    /// left at `injection` (a plain residual's weight of one when it is `None`).
    ///
    /// # Errors
    /// A widened residual with no injection weights, or the driver's refusal.
    pub fn leave<C: DeviceCx>(
        &self,
        cx: &C,
        (streams, branch, injection): (Deviceptr, Deviceptr, Option<Deviceptr>),
        wire_bf16: bool,
    ) -> Result<(), BackendError> {
        let LowRankGeometry {
            streams: count,
            hidden,
            ..
        } = self.geometry;
        if injection.is_none() && !self.plain() {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "a {count}-stream low-rank mix's branch came back with no injection weights"
                ),
            ));
        }
        cx.launch(
            self.kernels[3],
            (
                (hidden.div_ceil(BLOCK as usize) as u32, cx.rows() as u32, 1),
                (BLOCK, 1, 1),
            ),
            &[
                streams.0,
                branch.0,
                injection.map_or(0, |weights| weights.0),
                count as u64,
                hidden as u64,
                0,
                0,
                1,
                u64::from(wire_bf16),
                u64::from(self.typed),
            ],
        )
    }
}

/// A draft stage's entry weights: the zero-centred BF16 norm gains of the hidden row it reads
/// (`[streams * hidden]`) and of the token's embedding (`[hidden]`), the two `[hidden, hidden]`
/// projections that mix them in the arm's projection format, and the embedding table (BF16
/// `[vocab, hidden]`).
#[derive(Debug, Clone, Copy)]
pub struct StreamEntryWeights<'a, L: ?Sized> {
    /// The hidden row's norm gains.
    pub hidden_norm: Deviceptr,
    /// The embedding's norm gains.
    pub embed_norm: Deviceptr,
    /// The projection of the normed embedding.
    pub embedding: &'a L,
    /// The projection of the folded hidden row, or of each of its streams.
    pub hidden: &'a L,
    /// The embedding table.
    pub table: Deviceptr,
}

/// A draft stage's entry rows, f32: the normed hidden rows (`[rows][streams * hidden]`), and the
/// folded row, the embedding and the mix (`[rows][hidden]` each).
#[derive(Debug, Clone, Copy)]
pub struct StreamEntryRows {
    /// The normed hidden rows.
    pub normed: Deviceptr,
    /// The folded rows.
    pub folded: Deviceptr,
    /// The token's embedding, normed in place and then the folded row's projection.
    pub embed: Deviceptr,
    /// The mix, before it is widened.
    pub mixed: Deviceptr,
}

/// How a draft stage's entry carries the streams of the row it reads into its hidden projection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StreamFold {
    /// Folded to one stream, `scale * sum_s normed_s`, projected once; the sum with the
    /// embedding's projection is widened onto every stream.
    Scaled(f32),
    /// Not folded: the projection runs over each stream on its own, and the embedding's
    /// projection is added to every one (the Qwen4 release's entry: vLLM's
    /// `Qwen4ExpMultiTokenPredictor.forward`, where `fc_hidden` is shared by the streams and the
    /// embedding enters as a pending block output combined with unit weight).
    Each,
}

/// The entry of a draft stage over a widened residual: the hidden row the stage reads (a main
/// row's streams, f32 `[streams][hidden]`) normed over its whole width under zero-centred gains,
/// the next token's embedding normed under its own zero-centred gains, and the two projected and
/// summed onto every stream as the stage's residual. Under [StreamFold::Scaled] the normed
/// streams fold to one first (`embedding(norm(embed)) + hidden(fold)`, widened); under
/// [StreamFold::Each] stream `s` is `hidden(normed_s) + embedding(norm(embed))`. The arithmetic
/// is the hyper arm's own kernels: `token_rmsnorm`, `token_fold_streams`, `token_embed`,
/// `token_add` and `token_widen_streams`, f32 throughout. An entry is replicated: every rank
/// enters the same rows.
#[derive(Debug, Clone, Copy)]
pub struct StreamEntry {
    geometry: LowRankGeometry,
    fold: StreamFold,
    kernels: [Bound; 5],
}

impl StreamEntry {
    /// The entry's kernels: `token_rmsnorm`, `token_fold_streams`, `token_embed`, `token_add`
    /// and `token_widen_streams`.
    pub const TABLE: KernelTable<5> = KernelTable {
        image: Image::Token,
        symbols: [
            ("token_rmsnorm", Precision::Bf16),
            ("token_fold_streams", Precision::F32),
            ("token_embed", Precision::Bf16),
            ("token_add", Precision::F32),
            ("token_widen_streams", Precision::F32),
        ],
    };

    /// Opens the entry over a residual of `geometry` (its `norm_eps` the entry norms'), carrying
    /// the streams as `fold` says.
    ///
    /// # Errors
    /// A plain residual (a stage over one stream enters through its own projection, not a
    /// fold), a non-finite or zero fold scale, each by name; or as [KernelTable::load].
    pub fn open(cuda: &Cuda, geometry: LowRankGeometry, fold: StreamFold) -> Result<Self, String> {
        if geometry.streams < 2 {
            return Err(format!(
                "a draft stage's stream entry folds a widened residual, and this one has {} stream",
                geometry.streams
            ));
        }
        if let StreamFold::Scaled(scale) = fold
            && (!scale.is_finite() || scale == 0.0)
        {
            return Err(format!("the stream entry's fold scale {scale}"));
        }
        Ok(Self {
            geometry,
            fold,
            kernels: Self::TABLE.load(cuda)?,
        })
    }

    /// Enters the pass's rows: `hidden_rows` (f32 `[rows][streams * hidden]`) and the ids at
    /// `tokens` (`[rows]` u32 on the device) into `out`, f32 `[rows][streams * hidden]`.
    ///
    /// # Errors
    /// A projection the arm does not run, or the driver's refusal.
    pub fn enter<C: DeviceCx>(
        &self,
        cx: &C,
        weights: &StreamEntryWeights<'_, C::Linear>,
        rows: StreamEntryRows,
        (hidden_rows, tokens, out): (Deviceptr, Deviceptr, Deviceptr),
    ) -> Result<(), BackendError> {
        let LowRankGeometry {
            streams,
            hidden,
            norm_eps,
            ..
        } = self.geometry;
        let n = cx.rows();
        let width = streams * hidden;
        cx.call(
            self.kernels[0],
            calls::RmsNorm::new(
                hidden_rows.0,
                weights.hidden_norm.0,
                rows.normed.0,
                width,
                norm_eps,
            )
            .zero_centred(true)
            .call(n),
        )?;
        if let StreamFold::Scaled(scale) = self.fold {
            cx.launch(
                self.kernels[1],
                ((calls::flat_blocks(n * hidden), 1, 1), (BLOCK, 1, 1)),
                &[
                    rows.normed.0,
                    rows.folded.0,
                    hidden as u64,
                    streams as u64,
                    n as u64,
                    u64::from(scale.to_bits()),
                ],
            )?;
        }
        cx.call(
            self.kernels[2],
            calls::embed_rows(weights.table.0, rows.embed.0, tokens.0, (hidden, hidden), n),
        )?;
        cx.call(
            self.kernels[0],
            calls::RmsNorm::new(
                rows.embed.0,
                weights.embed_norm.0,
                rows.embed.0,
                hidden,
                norm_eps,
            )
            .zero_centred(true)
            .call(n),
        )?;
        cx.project(weights.embedding, rows.embed, rows.mixed, n)?;
        let widen = |to: Deviceptr| {
            cx.launch(
                self.kernels[4],
                ((calls::flat_blocks(width), n as u32, 1), (BLOCK, 1, 1)),
                &[rows.mixed.0, to.0, hidden as u64, streams as u64],
            )
        };
        match self.fold {
            StreamFold::Scaled(_) => {
                cx.project(weights.hidden, rows.folded, rows.embed, n)?;
                cx.call(
                    self.kernels[3],
                    calls::add(rows.mixed.0, rows.embed.0, n * hidden),
                )?;
                widen(out)
            }
            StreamFold::Each => {
                // The normed rows are `n * streams` packed rows of the projection's input.
                // They go a pass's row count at a time, so the linear meets no more rows than a
                // pass holds. The normed rows are free once projected and take the embedding's
                // projection, widened, for the add onto every stream.
                for part in 0..streams {
                    let at = part * n * hidden * 4;
                    cx.project(weights.hidden, rows.normed.offset(at), out.offset(at), n)?;
                }
                widen(rows.normed)?;
                cx.call(self.kernels[3], calls::add(out.0, rows.normed.0, n * width))
            }
        }
    }
}

/// The entry of a draft stage over a plain residual (Qwen3.6's MTP stage, `Qwen3_5MoeMTP`
/// in transformers): the next token's embedding and the hidden row the stage reads, each normed
/// under its own gains (zero-centred where the stack's norms are), laid side by side as
/// `[embedding, hidden]` and projected once through the stage's `[hidden][2 * hidden]`
/// projection (`fc`, the layout's `eh_proj`) into the stage's one-stream residual. The norms
/// are `token_rmsnorm_rows` into the two halves of each joined row and the embedding is
/// `token_embed`, f32 throughout. An entry is replicated: every rank enters the same rows.
#[derive(Debug, Clone, Copy)]
pub struct JoinedEntry {
    hidden: usize,
    norm_eps: f32,
    zero_centred: bool,
    kernels: [Bound; 2],
}

/// A joined entry's rows, f32: the token's embedding (`[rows][hidden]`) and the joined rows the
/// projection reads (`[rows][2 * hidden]`).
#[derive(Debug, Clone, Copy)]
pub struct JoinedEntryRows {
    /// The token's embedding.
    pub embed: Deviceptr,
    /// The normed embedding and hidden row, side by side.
    pub joined: Deviceptr,
}

impl JoinedEntry {
    /// The entry's kernels: `token_rmsnorm_rows` and `token_embed`.
    pub const TABLE: KernelTable<2> = KernelTable {
        image: Image::Token,
        symbols: [
            ("token_rmsnorm_rows", Precision::Bf16),
            ("token_embed", Precision::Bf16),
        ],
    };

    /// Opens the entry over rows of `hidden`, its norms under `norm_eps` and, where
    /// `zero_centred`, gains read as `1 + w`.
    ///
    /// # Errors
    /// As [KernelTable::load].
    pub fn open(
        cuda: &Cuda,
        hidden: usize,
        norm_eps: f32,
        zero_centred: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            hidden,
            norm_eps,
            zero_centred,
            kernels: Self::TABLE.load(cuda)?,
        })
    }

    /// Enters the pass's rows: `hidden_rows` (f32 `[rows][hidden]`) and the ids at `tokens`
    /// (`[rows]` u32 on the device) into `out`, f32 `[rows][hidden]`, through `weights`'
    /// projection, its `embedding` the joined `[hidden][2 * hidden]` one (`hidden` unread).
    ///
    /// # Errors
    /// A projection the arm does not run, or the driver's refusal.
    pub fn enter<C: DeviceCx>(
        &self,
        cx: &C,
        weights: &StreamEntryWeights<'_, C::Linear>,
        rows: JoinedEntryRows,
        (hidden_rows, tokens, out): (Deviceptr, Deviceptr, Deviceptr),
    ) -> Result<(), BackendError> {
        let (n, hidden) = (cx.rows(), self.hidden);
        cx.call(
            self.kernels[1],
            calls::embed_rows(weights.table.0, rows.embed.0, tokens.0, (hidden, hidden), n),
        )?;
        for (input, gains, half) in [
            (rows.embed, weights.embed_norm, 0),
            (hidden_rows, weights.hidden_norm, 1),
        ] {
            cx.call(
                self.kernels[0],
                calls::RmsNorm::new(
                    input.0,
                    gains.0,
                    rows.joined.offset(half * hidden * 4).0,
                    hidden,
                    self.norm_eps,
                )
                .zero_centred(self.zero_centred)
                .rows_call(n, hidden, 2 * hidden),
            )?;
        }
        cx.project(weights.embedding, rows.joined, out, n)
    }
}

/// The refusal of a body whose passes have not moved in from its arm.
fn not_moved(body: &str, from: &str) -> BackendError {
    BackendError::new(
        ROLE,
        format!("the shared {body} does not run yet: its passes are still {from}"),
    )
}

/// The pooled indexer a token mixer holds: keys pooled `pool` to one by a learned gate, scored by
/// the indexer heads, and the best positions picked into the selection the mixer attends over.
#[derive(Debug, Clone, Copy)]
pub struct PooledIndexer {
    geometry: PooledGeometry,
    kernels: [Bound; 3],
    /// `token_layer_norm` (the keys' norm), `sparse_mla_index_scores` (a long run's scores) and
    /// `token_copy_flat` (the gates into their cache).
    helpers: [Bound; 3],
}

/// The linears and tensors one pooled indexer reads, the host's own projections among them.
#[derive(Debug, Clone, Copy)]
pub struct PooledWeights<'a, L: ?Sized> {
    /// `wk`: the hidden into a key a position.
    pub keys: &'a L,
    /// The pool gate: the hidden into a gate a key channel.
    pub gates: &'a L,
    /// `weights_proj`: the hidden into a weight a head.
    pub head_weights: &'a L,
    /// `wq_b`: the query latent into the heads' queries.
    pub queries: &'a L,
    /// The keys' LayerNorm gains and biases, BF16.
    pub key_norm: (Deviceptr, Deviceptr),
    /// The pool's position table, BF16 `[pool][head_dim]`.
    pub ape: Deviceptr,
}

/// The pass's indexer scratch, f32 row-major a pass row each.
#[derive(Debug, Clone, Copy)]
pub struct PooledRows {
    /// The projected keys, `head_dim` a row.
    pub keys: Deviceptr,
    /// The projected gates, `head_dim` a row.
    pub gates: Deviceptr,
    /// The heads' weights, `heads` a row.
    pub head_weights: Deviceptr,
    /// The heads' queries, `heads x head_dim` a row.
    pub queries: Deviceptr,
    /// Each row's pool scores, [PooledIndexer::score_stride] a row.
    pub scores: Deviceptr,
    /// Each row's picked positions, [MAX_SELECTED_TOKENS] a row (i32).
    pub selected: Deviceptr,
    /// Each row's picked count (i32).
    pub count: Deviceptr,
}

/// The shape of a [PooledIndexer].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PooledGeometry {
    /// The indexer's query heads.
    pub heads: usize,
    /// Their width.
    pub head_dim: usize,
    /// Keys pooled into one scored key.
    pub pool: usize,
    /// Tokens a query keeps.
    pub topk: usize,
    /// Whether the pool holding the newest key is always kept.
    pub always_select_tail: bool,
}

impl PooledIndexer {
    /// The indexer's kernels at the host's `precision`.
    #[must_use]
    pub const fn table(precision: Precision) -> KernelTable<3> {
        KernelTable {
            image: Image::Decode,
            symbols: [
                ("token_sparse_pool", precision),
                ("token_sparse_index_scores", precision),
                ("token_sparse_pick", precision),
            ],
        }
    }

    /// The geometry of `indexer`, when the pooled indexer's kernels take it.
    ///
    /// # Errors
    /// A compressed stage, another activation, a candidate pool, or a shape past the kernels'
    /// bounds, each by name.
    pub fn geometry(indexer: &Indexer) -> Result<PooledGeometry, String> {
        if indexer.compressed.is_some() {
            return Err(format!(
                "{} is not the pooled indexer",
                Switch::CompressedIndexer
            ));
        }
        if indexer.activation != Activation::Relu {
            return Err(format!(
                "the indexer's {:?} scores are not the pooled indexer's ReLU",
                indexer.activation
            ));
        }
        if indexer.candidate_pool.is_some() {
            return Err("a hierarchical candidate pool is not the pooled indexer's".to_owned());
        }
        if !indexer.always_select_tail {
            return Err(
                "an indexer that drops the incomplete pool is not the pooled indexer's: \
                 token_sparse_pick always keeps it"
                    .to_owned(),
            );
        }
        let checks = |checks: &[(&str, usize, usize)]| {
            checks.iter().try_for_each(|&(what, value, bound)| {
                if value == 0 || value > bound {
                    Err(format!(
                        "{what} = {value} is outside the kernels' 1..={bound}"
                    ))
                } else {
                    Ok(())
                }
            })
        };
        // The pool comes first: the budget divides by it.
        checks(&[
            ("the indexer's heads", indexer.heads, MAX_INDEX_HEADS),
            ("the indexer's head width", indexer.head_dim, MAX_INDEX_DIM),
            ("the indexer's pool", indexer.pool, MAX_POOL),
        ])?;
        checks(&[
            (
                "the indexer's pool budget",
                indexer.topk / indexer.pool,
                MAX_BUDGET_BLOCKS,
            ),
            (
                "the tokens a query selects",
                indexer.max_selected(),
                MAX_SELECTED_TOKENS,
            ),
        ])?;
        Ok(PooledGeometry {
            heads: indexer.heads,
            head_dim: indexer.head_dim,
            pool: indexer.pool,
            topk: indexer.topk,
            always_select_tail: indexer.always_select_tail,
        })
    }

    /// Opens the indexer over `geometry`, its kernels loaded at `precision`.
    ///
    /// # Errors
    /// As [KernelTable::load].
    pub fn open(
        cuda: &Cuda,
        geometry: PooledGeometry,
        precision: Precision,
    ) -> Result<Self, String> {
        let [norm] = LayerNorm::TABLE.load(cuda)?;
        let [run_scores] = Self::RUN_SCORES.load(cuda)?;
        let [copy] = Self::COPY.load(cuda)?;
        Ok(Self {
            geometry,
            kernels: Self::table(precision).load(cuda)?,
            helpers: [norm, run_scores, copy],
        })
    }

    /// The long run's score body, which keeps a tile of pooled keys while it walks the rows.
    pub const RUN_SCORES: KernelTable<1> = KernelTable {
        image: Image::SparseMla,
        symbols: [("sparse_mla_index_scores", Precision::F32)],
    };

    /// The copy of a pass's gates into each sequence's cache.
    pub const COPY: KernelTable<1> = KernelTable {
        image: Image::Token,
        symbols: [("token_copy_flat", Precision::F32)],
    };

    /// The floats a row's pool scores take at a window of `positions`: one a pool.
    #[must_use]
    pub const fn score_stride(&self, positions: usize) -> usize {
        positions / self.geometry.pool
    }

    /// The indexer's geometry.
    #[must_use]
    pub const fn geometry_of(&self) -> PooledGeometry {
        self.geometry
    }

    /// The loaded `token_sparse_pool`, `token_sparse_index_scores` and `token_sparse_pick`.
    #[must_use]
    pub const fn kernels(&self) -> [Bound; 3] {
        self.kernels
    }

    /// The caching half: the pass's keys and gates projected from `input` (the layer's normed
    /// hidden, f32 `[rows][hidden]`) into `rows`, each segment's normed keys and gates appended
    /// to its caches, and every pool a row completes pooled. A segment's regions are its keys,
    /// its gates and its pooled keys, `head_dim` floats a position or a pool. The heads' weights
    /// are projected here too and wait in `rows` for [Self::pick]. With `stated` the norm, the
    /// pool and the scores take the producer's BF16 values, else the f32 ones.
    ///
    /// A pool reads only cached keys and gates, and a row scores only pools at or before its own,
    /// so every pool a row scores is in by [Self::pick].
    ///
    /// # Errors
    /// A segment whose regions are not three, a projection the arm does not run, or the driver's
    /// refusal.
    pub fn cache<C: DeviceCx>(
        &self,
        cx: &C,
        weights: &PooledWeights<'_, C::Linear>,
        rows: &PooledRows,
        input: Deviceptr,
        (key_eps, stated): (f32, bool),
    ) -> Result<(), BackendError> {
        let count = cx.rows();
        let PooledGeometry { head_dim, pool, .. } = self.geometry;
        let floats = |values: usize| values * 4;
        cx.project(weights.keys, input, rows.keys, count)?;
        cx.project(weights.gates, input, rows.gates, count)?;
        cx.project(weights.head_weights, input, rows.head_weights, count)?;
        let [norm, _, copy] = self.helpers;
        for segment in cx.segments() {
            let &[keys, gates, pooled] = segment.regions else {
                return Err(pooled_regions(segment.regions.len()));
            };
            let cached = floats(segment.position * head_dim);
            let at = floats(segment.first * head_dim);
            cx.launch(
                norm,
                ((segment.rows as u32, 1, 1), (BLOCK, 1, 1)),
                &[
                    rows.keys.offset(at).0,
                    weights.key_norm.0.0,
                    weights.key_norm.1.0,
                    keys.offset(cached).0,
                    head_dim as u64,
                    u64::from(key_eps.to_bits()),
                    u64::from(stated),
                ],
            )?;
            cx.call(
                copy,
                calls::copy(
                    gates.offset(cached).0,
                    rows.gates.offset(at).0,
                    segment.rows * head_dim,
                ),
            )?;
            let pass = crate::indexer::IndexerPass::new(segment.position, segment.rows, pool);
            cx.launch(
                self.kernels[0],
                pass.per_row(),
                &[
                    keys.0,
                    gates.0,
                    weights.ape.0,
                    pooled.0,
                    head_dim as u64,
                    pool as u64,
                    segment.position as u64,
                    u64::from(stated),
                ],
            )?;
        }
        Ok(())
    }

    /// The heads' queries projected from `query` (the normed query latent, f32
    /// `[rows][q_lora]`) into `rows.queries`. A prompt chunk projects every row's at once and
    /// then picks a few rows at a time with `query: None`; the projection is row by row, so the
    /// bits are the same as projecting each pick's rows.
    ///
    /// # Errors
    /// A projection the arm does not run, or the driver's refusal.
    pub fn project_queries<C: DeviceCx>(
        &self,
        cx: &C,
        weights: &PooledWeights<'_, C::Linear>,
        rows: &PooledRows,
        query: Deviceptr,
    ) -> Result<(), BackendError> {
        cx.project(weights.queries, query, rows.queries, cx.rows())
    }

    /// The picking half: the heads' queries projected from `query` (the normed query latent,
    /// f32 `[rows][q_lora]`; `None` when [Self::project_queries] already wrote them to
    /// `rows.queries`), each row's scores over every whole pool it sees, and the picks it
    /// attends over into `rows.selected` and `rows.count`. A run longer than `token_rows` (the
    /// host's token-path rows) takes the run body, which computes the token kernel's floats. The
    /// scores are `rows.scores`, `score_stride` floats a row ([Self::score_stride]).
    ///
    /// # Errors
    /// A segment whose regions are not three, a projection the arm does not run, or the driver's
    /// refusal.
    pub fn pick<C: DeviceCx>(
        &self,
        cx: &C,
        weights: &PooledWeights<'_, C::Linear>,
        rows: &PooledRows,
        query: Option<Deviceptr>,
        (score_stride, token_rows, stated): (usize, usize, bool),
    ) -> Result<(), BackendError> {
        let PooledGeometry {
            heads,
            head_dim,
            pool,
            topk,
            ..
        } = self.geometry;
        let floats = |values: usize| values * 4;
        let float = |value: f32| u64::from(value.to_bits());
        let inverse_sqrt = |value: usize| (1.0 / (value as f64).sqrt()) as f32;
        if let Some(query) = query {
            self.project_queries(cx, weights, rows, query)?;
        }
        let [_, run_scores, _] = self.helpers;
        for segment in cx.segments() {
            let &[_, _, pooled] = segment.regions else {
                return Err(pooled_regions(segment.regions.len()));
            };
            let (row, position) = (segment.first, segment.position);
            let pass = crate::indexer::IndexerPass::new(position, segment.rows, pool);
            let queries = rows.queries.offset(floats(row * heads * head_dim)).0;
            let head_weights = rows.head_weights.offset(floats(row * heads)).0;
            let scores = rows.scores.offset(floats(row * score_stride)).0;
            if let Some(launch) = pass.run_scores(heads, head_dim, token_rows) {
                cx.launch(
                    run_scores,
                    launch,
                    &[
                        queries,
                        head_weights,
                        pooled.0,
                        scores,
                        position as u64,
                        pool as u64,
                        float(inverse_sqrt(head_dim)),
                        float(inverse_sqrt(heads)),
                        score_stride as u64,
                        segment.rows as u64,
                        u64::from(stated),
                    ],
                )?;
            } else {
                cx.launch(
                    self.kernels[1],
                    pass.scores(),
                    &[
                        queries,
                        head_weights,
                        pooled.0,
                        scores,
                        position as u64,
                        heads as u64,
                        head_dim as u64,
                        pool as u64,
                        float(inverse_sqrt(head_dim)),
                        float(inverse_sqrt(heads)),
                        score_stride as u64,
                        u64::from(stated),
                    ],
                )?;
            }
            pick_pools(
                cx,
                self.kernels[2],
                pass,
                (
                    scores,
                    rows.selected.offset(floats(row * MAX_SELECTED_TOKENS)).0,
                    rows.count.offset(floats(row)).0,
                ),
                (topk / pool, score_stride),
            )?;
        }
        Ok(())
    }
}

/// The pick both pooled indexers launch (GLM's `token_sparse_pick`, Qwen's `token_qsa_pick`, one
/// `token_pick_pools` body): each of `pass`'s rows keeps its `budget` best whole pools from its
/// `scores` (`score_stride` floats a row) and the tail, into `selected` ([MAX_SELECTED_TOKENS]
/// i32 a row) and `count`.
fn pick_pools<L: Launcher + ?Sized>(
    cx: &L,
    kernel: Bound,
    pass: crate::indexer::IndexerPass,
    (scores, selected, count): (u64, u64, u64),
    (budget, score_stride): (usize, usize),
) -> Result<(), BackendError> {
    cx.launch(
        kernel,
        pass.per_row(),
        &[
            scores,
            selected,
            count,
            pass.position as u64,
            pass.ratio as u64,
            budget as u64,
            score_stride as u64,
            MAX_SELECTED_TOKENS as u64,
        ],
    )
}

/// Qwen's sparse indexer (QSA) and the grouped-query attention over its pick: each index head's
/// query normed by its gains and turned at its position; the raw index key narrowed to BF16 into
/// the sequence's index-key cache; every whole pool of `pool` keys the pass's last row sees
/// pooled (the f32 mean of its keys, normed, turned at its first position, `token_qsa_pool`);
/// each row's pools scored (the sum over heads of `relu(q . k)` over `sqrt(head_dim)`,
/// `token_qsa_scores`); the best `budget` pools and the tail picked ([pick_pools]); and the
/// attention over the picked positions with the layer's output gate (`token_attn`, or a grouped
/// body [crate::attention::GqaBody::choose] names).
///
/// Every row's pool, score, pick and attention reads only the cache and its own row, so a pass's
/// bits do not depend on how it is cut. Before its first whole pool a row picks nothing (the
/// body's `tail_alone` is off for this family).
#[derive(Debug, Clone, Copy)]
pub struct MeanPoolIndexer {
    geometry: MeanPoolGeometry,
    kernels: [Bound; 5],
    groups: [Option<(usize, Bound)>; 2],
    /// The typed body on tensor cores ([crate::attention::GQA_MMA_KERNEL]), when loaded.
    tensor_cores: Option<Bound>,
    /// The typed scores on tensor cores ([crate::indexer::QSA_MMA_KERNEL]), when loaded.
    score_cores: Option<Bound>,
    typed: bool,
    /// The pool turning each block's key at its first slot's axes' positions
    /// ([Self::with_mrope]).
    mrope_pool: Option<Bound>,
}

/// The shape of a [MeanPoolIndexer].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeanPoolGeometry {
    /// The index query heads.
    pub heads: usize,
    /// Their width, the index key's too.
    pub head_dim: usize,
    /// Keys a pool holds.
    pub pool: usize,
    /// Pools a row keeps.
    pub budget: usize,
    /// The floats of an index head that rotate.
    pub rotary: usize,
    /// The rotary base.
    pub theta: f32,
}

impl MeanPoolGeometry {
    /// The index queries' floats a row.
    #[must_use]
    pub const fn query_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// The projection's floats a row: the queries, then the one raw key.
    #[must_use]
    pub const fn row_width(&self) -> usize {
        (self.heads + 1) * self.head_dim
    }

    /// The most positions a row picks: its budget's pools and the incomplete one it sits in.
    #[must_use]
    pub const fn selected(&self) -> usize {
        self.budget * self.pool + self.pool - 1
    }

    /// The floats a row's pool scores take over `positions` positions.
    #[must_use]
    pub const fn score_stride(&self, positions: usize) -> usize {
        positions.div_ceil(self.pool) + 1
    }
}

/// A [MeanPoolIndexer]'s projection in the arm's format and its query and key gains (BF16, one
/// index head wide).
#[derive(Debug, Clone, Copy)]
pub struct MeanPoolWeights<'a, L: ?Sized> {
    /// The fused index projection: the heads' queries, then the raw key.
    pub projection: &'a L,
    /// The index queries' and the pooled keys' RMSNorm gains.
    pub norms: (Deviceptr, Deviceptr),
}

/// A [MeanPoolIndexer]'s scratch for one pass.
#[derive(Debug, Clone, Copy)]
pub struct MeanPoolRows {
    /// The projection, `[rows][row_width]` f32.
    pub row: Deviceptr,
    /// The normed and turned queries, `[rows][query_width]` f32.
    pub query: Deviceptr,
    /// One sequence's pooled keys, `[positions / pool][head_dim]` f32.
    pub pooled: Deviceptr,
    /// `chunk` rows' pool scores, [MeanPoolGeometry::score_stride] a row.
    pub scores: Deviceptr,
    /// `chunk` rows' picks, [MAX_SELECTED_TOKENS] i32 a row.
    pub selected: Deviceptr,
    /// `chunk` rows' pick counts (i32).
    pub count: Deviceptr,
    /// The rows a score, pick and attention launch takes.
    pub chunk: usize,
    /// The positions the scratch covers.
    pub positions: usize,
}

impl MeanPoolIndexer {
    /// The kernels in the order [Self::new] takes them, all in the token-attention image: the
    /// cache, the pool, the score, the pick and the per-head attention. The queries' norm is the
    /// host's [Norm], loaded with its strided body.
    pub const SYMBOLS: [&'static str; 5] = [
        "token_cache_rows_bf16",
        "token_qsa_pool",
        "token_qsa_scores",
        "token_qsa_pick",
        "token_attn",
    ];

    /// The indexer over `geometry` with the loaded [Self::SYMBOLS] and the grouped attention
    /// bodies the device granted (`(heads, body)` of [crate::attention::GQA_GROUP_KERNELS]).
    ///
    /// # Errors
    /// Another kernel in a place, or a shape past the kernels' bounds, each by name.
    pub fn new(
        geometry: MeanPoolGeometry,
        kernels: [Bound; 5],
        groups: [Option<(usize, Bound)>; 2],
    ) -> Result<Self, String> {
        for (kernel, symbol) in kernels.iter().zip(Self::SYMBOLS) {
            runs(*kernel, symbol, "the mean-pooled indexer").map_err(|error| error.to_string())?;
        }
        for (heads, body) in groups.iter().flatten() {
            let symbol = crate::attention::GQA_GROUP_KERNELS
                .iter()
                .find(|&&(group, _)| group == *heads)
                .map(|&(_, symbol)| symbol)
                .ok_or_else(|| format!("no grouped attention body computes {heads} heads"))?;
            runs(*body, symbol, "the mean-pooled indexer's grouped attention")
                .map_err(|error| error.to_string())?;
        }
        let checks: [(&str, usize, usize); 4] = [
            ("the index heads", geometry.heads, MAX_MEAN_POOL_HEADS),
            ("the index head width", geometry.head_dim, MAX_INDEX_DIM),
            ("the pools a row keeps", geometry.budget, MAX_BUDGET_BLOCKS),
            (
                "the positions a row picks",
                geometry.selected(),
                MAX_SELECTED_TOKENS,
            ),
        ];
        for (what, value, bound) in checks {
            if value == 0 || value > bound {
                return Err(format!(
                    "{what} = {value} is outside the mean-pooled indexer's 1..={bound}"
                ));
            }
        }
        if geometry.pool < 2 {
            return Err(format!(
                "a mean pool of {} key pools nothing",
                geometry.pool
            ));
        }
        Ok(Self {
            geometry,
            kernels,
            groups,
            tensor_cores: None,
            score_cores: None,
            typed: false,
            mrope_pool: None,
        })
    }

    /// The pool a sequence whose prompt holds images takes ([Self::with_mrope]).
    pub const MROPE_POOL_SYMBOL: &'static str = "token_qsa_pool_mrope";

    /// The same indexer pooling a segment that carries a rotary table ([SegmentRows::rotary])
    /// through the loaded [Self::MROPE_POOL_SYMBOL]: each pool's key turns at its first slot's
    /// axes' positions, under the grouped-query body's sections ([GqaAttention::with_mrope]),
    /// which also turns the index queries.
    ///
    /// # Errors
    /// Another kernel in its place, by name.
    pub fn with_mrope(self, pool: Bound) -> Result<Self, String> {
        runs(pool, Self::MROPE_POOL_SYMBOL, "the multimodal mean pool")
            .map_err(|error| error.to_string())?;
        Ok(Self {
            mrope_pool: Some(pool),
            ..self
        })
    }

    /// The same indexer in a BF16 producer's types when `typed` (Qwen's, doc 09 N3): the index
    /// queries' and pooled keys' norms round each value, the rotaries round as
    /// `rotate_half_rounded` does, the pool rounds its mean, and the attention rounds its
    /// probabilities, its output and the gate's sigmoid (`token_attn`'s `typed`).
    #[must_use]
    pub const fn typed(self, typed: bool) -> Self {
        Self { typed, ..self }
    }

    /// The typed body on tensor cores ([crate::attention::GQA_MMA_KERNEL]) a typed configuration
    /// it takes ([crate::attention::gqa_mma_takes]) attends through, every row count alike; `None`
    /// keeps the scalar bodies.
    #[must_use]
    pub const fn tensor_cores(self, tensor_cores: Option<Bound>) -> Self {
        Self {
            tensor_cores,
            ..self
        }
    }

    /// The same indexer scoring its pools on tensor cores ([crate::indexer::QSA_MMA_KERNEL])
    /// where [crate::indexer::qsa_mma_takes] holds; `None` keeps the scalar score body.
    #[must_use]
    pub const fn score_cores(self, score_cores: Option<Bound>) -> Self {
        Self {
            score_cores,
            ..self
        }
    }

    /// The indexer's geometry.
    #[must_use]
    pub const fn geometry(&self) -> MeanPoolGeometry {
        self.geometry
    }

    /// One sequence's `count` rows from row `first` at `position` on, after [GqaAttention::append]
    /// turned and cached its keys: the index queries normed and turned, the raw index keys cached
    /// in `index_keys` (BF16 `[positions][head_dim]`), the sequence's pools, and `rows.chunk` rows
    /// at a time the scores, the pick and the attention over `keys` and `values` into the
    /// grouped rows' attended heads, gated on a gated layer.
    ///
    /// # Errors
    /// A sequence past the scratch's positions, or the driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn attend<L: Launcher + ?Sized, W: ?Sized>(
        &self,
        cx: &L,
        (attention, norm): (&GqaAttention, &Norm),
        (weights, scratch): (&MeanPoolWeights<'_, W>, &MeanPoolRows),
        (shape, rows): (GqaShape, &GqaRows),
        (keys, values, index_keys): (Deviceptr, Deviceptr, Deviceptr),
        position: usize,
        (first, count): (usize, usize),
        (eps, zero_centred): (f32, bool),
        rotary_table: Option<calls::MropeTable>,
    ) -> Result<(), BackendError> {
        let MeanPoolGeometry {
            heads,
            head_dim,
            pool,
            budget,
            rotary,
            theta,
        } = self.geometry;
        if position + count > scratch.positions || scratch.chunk == 0 {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "the mean-pooled indexer's scratch covers {} positions {} rows a launch, and \
                     a sequence reaches {}",
                    scratch.positions,
                    scratch.chunk,
                    position + count
                ),
            ));
        }
        if self.typed && !zero_centred {
            return Err(BackendError::new(
                ROLE,
                "a typed mean-pooled indexer takes zero-centred norm gains (its pool's norm is \
                 zero-centred); the layer states plain ones",
            ));
        }
        let [cache, pool_body, scores_body, pick, per_head] = self.kernels;
        let (query_width, row_width) = (self.geometry.query_width(), self.geometry.row_width());
        let floats = |values: usize| values * 4;
        let float = |value: f32| u64::from(value.to_bits());
        let source = scratch.row.offset(floats(first * row_width));
        let queries = scratch.query.offset(floats(first * query_width));
        let (q_gains, k_gains) = weights.norms;
        norm.strided(
            cx,
            calls::RmsNorm::new(source.0, q_gains.0, queries.0, query_width, eps)
                .zero_centred(zero_centred)
                .groups(head_dim, true)
                .rounded(self.typed),
            count,
            (row_width, query_width),
        )?;
        if rotary >= 2 {
            let rope = calls::Rope {
                rows: queries.0,
                heads,
                head_dim,
                rotary,
                position,
                theta,
                row_stride: query_width,
                tokens: count,
            };
            attention.turn(cx, &rope, rotary_table)?;
        }
        cx.call(
            cache,
            calls::cache_rows_bf16(
                (index_keys.offset(position * head_dim * 2).0, head_dim),
                (source.offset(floats(query_width)).0, row_width),
                head_dim,
                count,
            ),
        )?;
        if let Some(launch) = crate::indexer::IndexerPass::new(position, count, pool).qsa_pool() {
            let args = [
                index_keys.0,
                k_gains.0,
                scratch.pooled.0,
                head_dim as u64,
                pool as u64,
                rotary as u64,
                float(theta),
                float(eps),
                u64::from(self.typed),
            ];
            match (rotary_table, self.mrope_pool, attention.mrope()) {
                (None, _, _) => cx.launch(pool_body, launch, &args)?,
                (Some(table), Some(kernel), Some((_, sections))) => {
                    let mut mrope = [0u64; 13];
                    mrope[..9].copy_from_slice(&args);
                    mrope[9..].copy_from_slice(&[
                        table.spans,
                        table.images as u64,
                        sections.h_pairs as u64,
                        sections.w_pairs as u64,
                    ]);
                    cx.launch(kernel, launch, &mrope)?;
                }
                (Some(table), _, _) => {
                    return Err(BackendError::new(
                        ROLE,
                        format!(
                            "a sequence's prompt holds {} images, whose pooled index keys turn at \
                             their grid's positions, and this mean-pooled indexer was not opened \
                             with the multimodal pool ({}) and its body's sections",
                            table.images,
                            Self::MROPE_POOL_SYMBOL
                        ),
                    ));
                }
            }
        }
        let score_stride = self.geometry.score_stride(scratch.positions);
        let groups = shape.heads / shape.kv_heads.max(1);
        let body = crate::attention::GqaBody::choose(groups, self.geometry.selected(), |heads| {
            self.groups
                .iter()
                .flatten()
                .any(|&(group, _)| group == heads)
        });
        let attend = self
            .groups
            .iter()
            .flatten()
            .find(|&&(group, _)| group == body.heads)
            .map_or(per_head, |&(_, kernel)| kernel);
        let tensor_cores = self.tensor_cores.filter(|_| {
            crate::attention::gqa_mma_takes(
                self.typed,
                groups,
                shape.head_dim,
                self.geometry.selected(),
            )
        });
        let (attend, grid) = match tensor_cores {
            Some(kernel) => (
                kernel,
                crate::attention::GqaBody {
                    heads: crate::attention::GQA_MMA_HEADS,
                    symbol: crate::attention::GQA_MMA_KERNEL,
                    shared_bytes: crate::attention::gqa_mma_shared_bytes(),
                },
            ),
            None => (attend, body),
        };
        let score_cores = self
            .score_cores
            .filter(|_| crate::indexer::qsa_mma_takes(self.typed, heads, head_dim));
        let width = shape.query_width();
        let mut base = 0usize;
        while base < count {
            let chunk = scratch.chunk.min(count - base);
            let pass = crate::indexer::IndexerPass::new(position + base, chunk, pool);
            let pass_queries = queries.offset(floats(base * query_width)).0;
            match score_cores {
                Some(kernel) => cx.launch(
                    kernel,
                    pass.scores_mma(),
                    &[
                        pass_queries,
                        scratch.pooled.0,
                        scratch.scores.0,
                        pass.position as u64,
                        chunk as u64,
                        pool as u64,
                        score_stride as u64,
                    ],
                )?,
                None => cx.launch(
                    scores_body,
                    pass.scores(),
                    &[
                        pass_queries,
                        scratch.pooled.0,
                        scratch.scores.0,
                        pass.position as u64,
                        heads as u64,
                        head_dim as u64,
                        pool as u64,
                        score_stride as u64,
                    ],
                )?,
            }
            pick_pools(
                cx,
                pick,
                pass,
                (scratch.scores.0, scratch.selected.0, scratch.count.0),
                (budget, score_stride),
            )?;
            let row = |base_ptr: Deviceptr| base_ptr.offset(floats((first + base) * width)).0;
            cx.launch(
                attend,
                grid.grid(shape.heads, chunk),
                &[
                    row(rows.query),
                    if shape.gated { row(rows.gate) } else { 0 },
                    keys.0,
                    values.0,
                    scratch.selected.0,
                    scratch.count.0,
                    row(rows.attended),
                    shape.heads as u64,
                    shape.kv_heads as u64,
                    shape.head_dim as u64,
                    groups as u64,
                    MAX_SELECTED_TOKENS as u64,
                    u64::from(self.typed),
                ],
            )?;
            base += chunk;
        }
        Ok(())
    }
}

/// The refusal of a segment whose indexer regions are not its keys, gates and pooled keys.
fn pooled_regions(count: usize) -> BackendError {
    BackendError::new(
        ROLE,
        format!(
            "a pooled indexer's segment holds {count} regions, not its keys, gates and pooled keys"
        ),
    )
}

/// TOKEN_SPARSE_MAX_LATENT: the widest latent the absorbed attention's kernels read.
pub const MAX_LATENT: usize = 512;
/// TOKEN_SPARSE_MLA_HEADS: the heads one block of `token_sparse_mla_scores` stages.
const MLA_HEADS: usize = 16;
/// TOKEN_SPARSE_MLA_SCORE_SLOTS: the selected positions a `token_sparse_mla_scores` block scores.
const MLA_SCORE_SLOTS: usize = 64;
/// TOKEN_SPARSE_MLA_MIX_HEADS: the heads (a warp each) of a `token_sparse_mla_mix` block.
const MLA_MIX_HEADS: usize = 8;
/// The threads of a `token_sparse_mla_project` block: a value column each.
const MLA_PROJECT_THREADS: u32 = 64;
/// TOKEN_FP8_BLOCK: the columns one E4M3 latent scale covers.
const LATENT_BLOCK: usize = 128;

/// The absorbed (V3-form) MLA a token mixer runs over its cached latents: one normed key/value
/// latent a position, the query read into the latent space through `kv_b`'s key rows, the
/// attention over the positions the indexer picked, and the mixed latent out through `kv_b`'s
/// value rows. The expanded keys and values are never built (DeepSeek-V2's absorption,
/// arXiv:2405.04434, in the NoPE form GLM-5.3-Flash releases).
///
/// The bodies are GLM's own (`token_sparse_mla_*`). With `stated` they take the producer's types:
/// the projections and norms BF16, the absorbed query, the logits, the softmax and the mixed
/// latent f32, the probabilities and the head outputs BF16.
/// GMA_HEADS / GMA_LATENT: `sparse_mla_attend`'s head tile and required latent width.
const BULK_MLA_HEADS: usize = 16;
const BULK_MLA_LATENT: usize = 512;

/// Optional bulk prefill attention kernels (`Image::SparseMla`): fused tensor-core attention
/// over E4M3 latents (`sparse_mla_attend`) and per-head BF16 MMA (`sparse_mla_heads_bf16_mma`).
#[derive(Debug, Clone, Copy)]
struct BulkAbsorbed {
    attend: Bound,
    heads_bf16: Bound,
}

/// An absorbed MLA body: the rank's geometry and its eight kernels, plus the bulk prefill
/// attention kernels when the geometry's latent and value widths are the ones they serve.
#[derive(Debug, Clone, Copy)]
pub struct AbsorbedMla {
    geometry: AbsorbedGeometry,
    kernels: [Bound; 8],
    bulk: Option<BulkAbsorbed>,
}

/// The shape of an [AbsorbedMla] on one rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbsorbedGeometry {
    /// The rank's query heads.
    pub heads: usize,
    /// A head's key width, all of it unrotated.
    pub nope: usize,
    /// A head's value width.
    pub value: usize,
    /// The cached latent's width (`kv_lora_rank`).
    pub latent: usize,
    /// The query latent's width (`q_lora_rank`).
    pub q_lora: usize,
}

/// The linears and tensors one absorbed layer reads, the host's own projections among them.
#[derive(Debug, Clone, Copy)]
pub struct AbsorbedWeights<'a, L: ?Sized> {
    /// `q_a`: the hidden into the query latent.
    pub q_a: &'a L,
    /// `kv_a`: the hidden into the key/value latent.
    pub kv_a: &'a L,
    /// `q_b`: the query latent into the rank's heads.
    pub q_b: &'a L,
    /// `o_proj`: the rank's head outputs into the hidden (a partial the host sums).
    pub out: &'a L,
    /// The query and latent norms' BF16 gains.
    pub norms: (Deviceptr, Deviceptr),
    /// The rank's `kv_b` rows widened to f32, `[heads][nope + value][latent]`, the value rows
    /// transposed to `[latent][value]` after a head's key rows.
    pub kv_b: Deviceptr,
    /// Optional raw BF16 `kv_b` (`[heads][nope + value][latent]`) and transposed key rows
    /// (`[heads][latent][nope]`), used by `sparse_mla_heads_bf16_mma` during bulk prefill (A4).
    pub kv_b_bf16: Option<(Deviceptr, Deviceptr)>,
}

/// The pass's attention scratch, f32 row-major a pass row each.
#[derive(Debug, Clone, Copy)]
pub struct AbsorbedRows {
    /// The normed query latent, `q_lora` a row (the indexer's query input too).
    pub q_latent: Deviceptr,
    /// The normed key/value latent, `latent` a row.
    pub latent: Deviceptr,
    /// The heads' queries, `heads x nope` a row.
    pub query: Deviceptr,
    /// The absorbed queries, `heads x latent` a row.
    pub absorbed: Deviceptr,
    /// The logits, then the unnormalised weights, `heads x MAX_SELECTED_TOKENS` a row.
    pub logits: Deviceptr,
    /// The weights' sums, `heads` a row.
    pub total: Deviceptr,
    /// The mixed latents, `heads x latent` a row.
    pub mixed: Deviceptr,
    /// The head outputs, `heads x value` a row.
    pub heads: Deviceptr,
}

impl AbsorbedMla {
    /// The attention's kernels at the host's `precision`.
    #[must_use]
    pub const fn table(precision: Precision) -> KernelTable<8> {
        KernelTable {
            image: Image::Decode,
            symbols: [
                ("token_sparse_mla_cache", precision),
                ("token_sparse_mla_cache_fp8", Precision::Fp8E4M3),
                ("token_sparse_mla_absorb", precision),
                ("token_sparse_mla_scores", precision),
                ("token_sparse_mla_softmax", precision),
                ("token_sparse_mla_mix", precision),
                ("token_sparse_mla_project", precision),
                ("token_mhc_head", precision),
            ],
        }
    }

    /// The geometry, checked against the kernels' bounds.
    ///
    /// # Errors
    /// A latent wider than the kernels read or not whole E4M3 blocks, or no head, by name.
    pub fn geometry(geometry: AbsorbedGeometry) -> Result<AbsorbedGeometry, String> {
        let AbsorbedGeometry {
            heads,
            nope,
            value,
            latent,
            q_lora,
        } = geometry;
        if heads == 0 || nope == 0 || value == 0 || q_lora == 0 {
            return Err(format!(
                "an absorbed MLA of {heads} heads, {nope} key and {value} value columns and a \
                 {q_lora}-wide query latent has nothing to attend with"
            ));
        }
        if latent == 0 || latent > MAX_LATENT || !latent.is_multiple_of(LATENT_BLOCK) {
            return Err(format!(
                "a {latent}-wide latent is outside the absorbed attention's whole \
                 {LATENT_BLOCK}-column blocks up to {MAX_LATENT}"
            ));
        }
        for (what, width) in [("query latent", q_lora), ("latent", latent)] {
            norm_threads(width).ok_or_else(|| {
                format!("the {width}-wide {what} is not a width the stated norm takes")
            })?;
        }
        Ok(geometry)
    }

    /// The bulk prefill attention kernels from [Image::SparseMla].
    #[must_use]
    pub const fn bulk_table() -> KernelTable<2> {
        KernelTable {
            image: Image::SparseMla,
            symbols: [
                ("sparse_mla_attend", Precision::Bf16),
                ("sparse_mla_heads_bf16_mma", Precision::Bf16),
            ],
        }
    }

    /// Opens the attention over `geometry`, its kernels loaded at `precision`.
    ///
    /// # Errors
    /// As [Self::geometry] and [KernelTable::load].
    pub fn open(
        cuda: &Cuda,
        geometry: AbsorbedGeometry,
        precision: Precision,
    ) -> Result<Self, String> {
        let geometry = Self::geometry(geometry)?;
        let kernels = Self::table(precision).load(cuda)?;
        let bulk = if geometry.latent == BULK_MLA_LATENT && geometry.value.is_multiple_of(128) {
            Self::bulk_table()
                .load(cuda)
                .ok()
                .map(|[attend, heads_bf16]| BulkAbsorbed { attend, heads_bf16 })
        } else {
            None
        };
        Ok(Self {
            geometry,
            kernels,
            bulk,
        })
    }

    /// The attention's geometry.
    #[must_use]
    pub const fn geometry_of(&self) -> AbsorbedGeometry {
        self.geometry
    }

    /// The caching half: the query and key/value latents projected from `input` (the layer's
    /// normed hidden, f32 `[rows][hidden]`) and normed in place at `eps`, and each segment's
    /// latents written to its cache. A segment's first two regions are the latent cache (E4M3
    /// codes when `quantise`, else f32) and its block scales. The normed query latent waits in
    /// `rows.q_latent` for [Self::attend] and the indexer.
    ///
    /// # Errors
    /// A segment with fewer than two regions, a projection the arm does not run, or the
    /// driver's refusal.
    pub fn cache<C: DeviceCx>(
        &self,
        cx: &C,
        weights: &AbsorbedWeights<'_, C::Linear>,
        rows: &AbsorbedRows,
        input: Deviceptr,
        (eps, quantise, stated): (f32, bool, bool),
    ) -> Result<(), BackendError> {
        let count = cx.rows();
        let AbsorbedGeometry { latent, q_lora, .. } = self.geometry;
        cx.project(weights.q_a, input, rows.q_latent, count)?;
        cx.project(weights.kv_a, input, rows.latent, count)?;
        for (at, gains, width) in [
            (rows.q_latent, weights.norms.0, q_lora),
            (rows.latent, weights.norms.1, latent),
        ] {
            // A row of one stream is its own mean: the head fold's norm at one copy is the
            // stated RMSNorm, in place (a thread reads its columns before it writes them).
            let threads = norm_threads(width).unwrap_or(BLOCK);
            cx.launch(
                self.kernels[7],
                ((count as u32, 1, 1), (threads, 1, 1)),
                &[
                    at.0,
                    gains.0,
                    at.0,
                    width as u64,
                    1,
                    u64::from(eps.to_bits()),
                    u64::from(stated),
                ],
            )?;
        }
        for segment in cx.segments() {
            let [cache, scales, ..] = *segment.regions else {
                return Err(absorbed_regions(segment.regions.len()));
            };
            let source = rows.latent.offset(segment.first * latent * 4).0;
            let launch = ((segment.rows as u32, 1, 1), (BLOCK, 1, 1));
            let (position, len) = (segment.position as u64, segment.rows as u64);
            if quantise {
                cx.launch(
                    self.kernels[1],
                    launch,
                    &[source, cache.0, scales.0, position, len, latent as u64],
                )?;
            } else {
                cx.launch(
                    self.kernels[0],
                    launch,
                    &[source, cache.0, position, len, latent as u64],
                )?;
            }
        }
        Ok(())
    }

    /// Whether [Self::attend] takes the bulk body over `rows` rows (A4): a multi-row E4M3 prompt
    /// chunk on the 512-wide latent uses `sparse_mla_attend` (and `sparse_mla_heads_bf16_mma`
    /// when BF16 `kv_b` is present), unless SPARKFLASH_ABSORBED_BULK=0 turns it off for A/B
    /// timing. The bulk body needs no logits, so a caller may hand it more rows than the token
    /// body's logits hold.
    #[must_use]
    pub fn bulk_attends(&self, quantise: bool, prompt: bool, rows: usize) -> bool {
        quantise
            && prompt
            && rows > 1
            && self.bulk.is_some()
            && !matches!(
                std::env::var("SPARKFLASH_ABSORBED_BULK").as_deref(),
                Ok("0")
            )
    }

    /// The attending half: the heads' queries from `rows.q_latent`, each row's attention over
    /// the positions at `selection` (`selected`, [MAX_SELECTED_TOKENS] i32 a row, and `count`,
    /// one a row), and the head outputs through `o_proj` into `output` (the rank's partial).
    /// Every position a row reads is in its cache by then ([Self::cache]).
    ///
    /// `prompt` says the rows are one prompt chunk's positions: only then does a chunk of more
    /// than one row take the bulk body (A4). A decode or verify step's rows take the token
    /// kernels at any count, so a row's bits do not depend on how many lanes share its step.
    ///
    /// # Errors
    /// A segment with fewer than two regions, a projection the arm does not run, or the
    /// driver's refusal.
    pub fn attend<C: DeviceCx>(
        &self,
        cx: &C,
        weights: &AbsorbedWeights<'_, C::Linear>,
        rows: &AbsorbedRows,
        selection: (Deviceptr, Deviceptr),
        output: Deviceptr,
        flags: (bool, bool, bool),
    ) -> Result<(), BackendError> {
        self.attend_with(cx, weights, rows, selection, output, flags, None)
    }

    /// [Self::attend] with `mixed`, a hook on the token kernels between the mix and the value
    /// projection: it gets each segment's first row and rows, and may add to their mixed latents
    /// (`rows.mixed`, `heads x latent` f32 a row) before they are projected. The DFly2 drafter's
    /// correction adds its gated block read there. The bulk body mixes and projects in one pass,
    /// so a hook is refused on it.
    ///
    /// # Errors
    /// As [Self::attend], a hook on the bulk body, or the hook's own.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn attend_with<C: DeviceCx>(
        &self,
        cx: &C,
        weights: &AbsorbedWeights<'_, C::Linear>,
        rows: &AbsorbedRows,
        (selected, count): (Deviceptr, Deviceptr),
        output: Deviceptr,
        (quantise, stated, prompt): (bool, bool, bool),
        mixed: Option<&dyn Fn(u64, u32) -> Result<(), BackendError>>,
    ) -> Result<(), BackendError> {
        let AbsorbedGeometry {
            heads,
            nope,
            value,
            latent,
            ..
        } = self.geometry;
        let total_rows = cx.rows();
        cx.project(weights.q_b, rows.q_latent, rows.query, total_rows)?;
        if let Some(bulk) = self
            .bulk
            .filter(|_| self.bulk_attends(quantise, prompt, total_rows))
        {
            if mixed.is_some() {
                return Err(BackendError::new(
                    "absorbed attention",
                    "a hook on the mixed latents runs on the token kernels, and these rows take \
                     the bulk body"
                        .to_owned(),
                ));
            }
            let row_tiles = total_rows.div_ceil(128) as u32;
            match weights.kv_b_bf16 {
                Some((_, key_t)) => cx.launch(
                    bulk.heads_bf16,
                    (
                        ((latent / 128) as u32, row_tiles, heads as u32),
                        (BLOCK, 1, 1),
                    ),
                    &[
                        key_t.0,
                        rows.query.0,
                        rows.absorbed.0,
                        latent as u64,
                        nope as u64,
                        total_rows as u64,
                        (heads * nope) as u64,
                        (heads * latent) as u64,
                        nope as u64,
                        latent as u64,
                        (latent * nope * 2) as u64,
                    ],
                )?,
                None => cx.launch(
                    self.kernels[2],
                    (
                        (
                            heads as u32,
                            total_rows as u32,
                            latent.div_ceil(BLOCK as usize) as u32,
                        ),
                        (BLOCK, 1, 1),
                    ),
                    &[
                        rows.query.0,
                        weights.kv_b.0,
                        rows.absorbed.0,
                        0,
                        nope as u64,
                        value as u64,
                        latent as u64,
                        u64::from(stated),
                    ],
                )?,
            }
            let score_div = u64::from((nope as f32).sqrt().to_bits());
            for segment in cx.segments() {
                let [cache, scales, ..] = *segment.regions else {
                    return Err(absorbed_regions(segment.regions.len()));
                };
                cx.launch(
                    bulk.attend,
                    (
                        (
                            segment.rows as u32,
                            1,
                            heads.div_ceil(BULK_MLA_HEADS) as u32,
                        ),
                        (BLOCK, 1, 1),
                    ),
                    &[
                        rows.absorbed.0,
                        cache.0,
                        scales.0,
                        selected.0,
                        count.0,
                        segment.first as u64,
                        MAX_SELECTED_TOKENS as u64,
                        score_div,
                        heads as u64,
                    ],
                )?;
            }
            match weights.kv_b_bf16 {
                Some((raw_kv_b, _)) => {
                    let per_head = nope + value;
                    let value_weight = raw_kv_b.offset(nope * latent * 2);
                    cx.launch(
                        bulk.heads_bf16,
                        (
                            ((value / 128) as u32, row_tiles, heads as u32),
                            (BLOCK, 1, 1),
                        ),
                        &[
                            value_weight.0,
                            rows.absorbed.0,
                            rows.heads.0,
                            value as u64,
                            latent as u64,
                            total_rows as u64,
                            (heads * latent) as u64,
                            (heads * value) as u64,
                            latent as u64,
                            value as u64,
                            (per_head * latent * 2) as u64,
                        ],
                    )?;
                }
                None => cx.launch(
                    self.kernels[6],
                    (
                        (
                            heads as u32,
                            (value as u32).div_ceil(MLA_PROJECT_THREADS),
                            1,
                        ),
                        (MLA_PROJECT_THREADS, 1, 1),
                    ),
                    &[
                        rows.absorbed.0,
                        weights.kv_b.0,
                        count.0,
                        rows.heads.0,
                        0,
                        total_rows as u64,
                        nope as u64,
                        value as u64,
                        latent as u64,
                        u64::from(stated),
                    ],
                )?,
            }
            return cx.project(weights.out, rows.heads, output, total_rows);
        }
        for segment in cx.segments() {
            let [cache, scales, ..] = *segment.regions else {
                return Err(absorbed_regions(segment.regions.len()));
            };
            let (first, len) = (segment.first as u64, segment.rows as u32);
            cx.launch(
                self.kernels[2],
                (
                    (heads as u32, len, latent.div_ceil(BLOCK as usize) as u32),
                    (BLOCK, 1, 1),
                ),
                &[
                    rows.query.0,
                    weights.kv_b.0,
                    rows.absorbed.0,
                    first,
                    nope as u64,
                    value as u64,
                    latent as u64,
                    u64::from(stated),
                ],
            )?;
            let cache = [cache.0, cache.0, scales.0];
            let selection = [selected.0, count.0];
            cx.launch(
                self.kernels[3],
                (
                    (
                        (MAX_SELECTED_TOKENS / MLA_SCORE_SLOTS) as u32,
                        len,
                        heads.div_ceil(MLA_HEADS) as u32,
                    ),
                    (BLOCK, 1, 1),
                ),
                &[
                    &[rows.absorbed.0][..],
                    &cache,
                    &selection,
                    &[
                        rows.logits.0,
                        first,
                        heads as u64,
                        nope as u64,
                        latent as u64,
                        MAX_SELECTED_TOKENS as u64,
                        u64::from(quantise),
                    ],
                ]
                .concat(),
            )?;
            cx.launch(
                self.kernels[4],
                ((heads as u32, len, 1), (BLOCK, 1, 1)),
                &[rows.logits.0, count.0, rows.total.0, first],
            )?;
            cx.launch(
                self.kernels[5],
                (
                    (
                        latent.div_ceil(32) as u32,
                        heads.div_ceil(MLA_MIX_HEADS) as u32,
                        len,
                    ),
                    ((32 * MLA_MIX_HEADS) as u32, 1, 1),
                ),
                &[
                    &cache[..],
                    &selection,
                    &[
                        rows.logits.0,
                        rows.total.0,
                        rows.mixed.0,
                        first,
                        heads as u64,
                        latent as u64,
                        MAX_SELECTED_TOKENS as u64,
                        u64::from(quantise),
                        u64::from(stated),
                    ],
                ]
                .concat(),
            )?;
            if let Some(hook) = mixed {
                hook(first, len)?;
            }
            cx.launch(
                self.kernels[6],
                (
                    (
                        heads as u32,
                        (value as u32).div_ceil(MLA_PROJECT_THREADS),
                        1,
                    ),
                    (MLA_PROJECT_THREADS, 1, 1),
                ),
                &[
                    rows.mixed.0,
                    weights.kv_b.0,
                    count.0,
                    rows.heads.0,
                    first,
                    u64::from(len),
                    nope as u64,
                    value as u64,
                    latent as u64,
                    u64::from(stated),
                ],
            )?;
        }
        cx.project(weights.out, rows.heads, output, cx.rows())
    }
}

/// The threads `token_mhc_head` normalises a `width`-wide row with: whole warps, each thread at
/// most [MIX_COLUMNS] columns, `None` for a width it does not take.
fn norm_threads(width: usize) -> Option<u32> {
    (1..=MIX_COLUMNS).find_map(|columns| {
        let threads = width / columns;
        (threads * columns == width && threads.is_multiple_of(32) && threads <= BLOCK as usize)
            .then_some(threads as u32)
    })
}

/// The refusal of a segment whose regions do not start with its latent cache and scales.
fn absorbed_regions(count: usize) -> BackendError {
    BackendError::new(
        ROLE,
        format!(
            "an absorbed MLA's segment holds {count} regions, not its latent cache and scales first"
        ),
    )
}

/// An Engram lookup that lands on the layer input: hashed n-gram rows gathered, projected, gated
/// and written into the residual.
#[derive(Debug, Clone)]
pub struct EngramSide {
    geometry: EngramGeometry,
    table: KernelTable<3>,
}

impl EngramSide {
    /// The lookup's kernels: the gate and write at the host's `precision`, and the narrow and
    /// widen between the residual's f32 and the table's BF16 at their own.
    #[must_use]
    pub const fn table(precision: Precision) -> KernelTable<3> {
        KernelTable {
            image: Image::Deepseek,
            symbols: [
                ("engram_gate_write_sm121", precision),
                ("engram_narrow_bf16", Precision::Bf16),
                ("engram_widen_f32", Precision::F32),
            ],
        }
    }

    /// The lookup over `geometry`, its kernel table checked at `precision`. The table is not
    /// loaded: DeepSeek's image is PTX this build does not embed, and the arm loads it.
    ///
    /// # Errors
    /// A geometry with no tables, or a table [KernelTable::check] refuses.
    pub fn new(geometry: EngramGeometry, precision: Precision) -> Result<Self, String> {
        if geometry.tables.is_empty() || geometry.heads == 0 || geometry.head_dim == 0 {
            return Err("an Engram side with no tables, heads or head width".to_owned());
        }
        let table = Self::table(precision);
        table.check()?;
        Ok(Self { geometry, table })
    }

    /// The lookup's geometry.
    #[must_use]
    pub const fn geometry(&self) -> &EngramGeometry {
        &self.geometry
    }

    /// The lookup's kernel table.
    #[must_use]
    pub const fn kernel_table(&self) -> KernelTable<3> {
        self.table
    }

    /// Gathers the rows the pass's n-grams hash to, projects them, and gates and writes them
    /// into the layer input at `residual`.
    ///
    /// # Errors
    /// The driver's refusal, or a body that does not run yet.
    pub fn land<C: DeviceCx>(&self, _cx: &C, _residual: Deviceptr) -> Result<(), BackendError> {
        Err(not_moved("Engram side", "DeepSeek's gate and write"))
    }
}

/// The block-attention residual's rows, a sequence row's own stack each (doc 09 R): the BF16
/// summaries `[rows][depth][hidden]` (a summary is the stream at a block start, which a BF16
/// stream holds, so its BF16 copy is the same value) and the f32 statistics
/// `[rows][queries][calls::BLOCK_RESIDUAL_MAX_BLOCKS + 1][2]` for the most queries an entry
/// takes.
#[derive(Debug, Clone, Copy)]
pub struct BlockResidualRows {
    /// Each row's summary stack.
    pub summaries: Deviceptr,
    /// Each row's RMS inverses and scores of its stack under the entry's queries.
    pub stats: Deviceptr,
    /// The summaries a row's stack holds, at most [calls::BLOCK_RESIDUAL_MAX_BLOCKS]: the
    /// stack's blocks ([Self::depth_of]), so a prompt row carves no slot its stack never pushes.
    pub depth: usize,
}

impl BlockResidualRows {
    /// The summaries a stack of `layers` layers in blocks of `per_block` pushes and its head
    /// reads: one a block.
    #[must_use]
    pub const fn depth_of(layers: usize, per_block: usize) -> usize {
        layers.div_ceil(per_block)
    }

    /// The bytes of `rows` rows' BF16 summary stacks of `depth` summaries `hidden` wide.
    #[must_use]
    pub const fn summary_bytes(rows: usize, hidden: usize, depth: usize) -> usize {
        rows * depth * hidden * 2
    }

    /// The bytes of `rows` rows' statistics for entries of at most `queries` queries.
    #[must_use]
    pub const fn stats_bytes(rows: usize, queries: usize) -> usize {
        rows * queries * (calls::BLOCK_RESIDUAL_MAX_BLOCKS + 1) * 2 * 4
    }
}

/// The block-attention residual (Inkling's), its stream f32 `[rows][hidden]`, held to
/// `sparkflash_weights::block_residual`: a sublayer's entry is, for each of its learned query
/// rows, the softmax mix of the row's summaries and its partial stream, each RMS-normalised
/// without gains, scored by its dot with the query over `sqrt(hidden)`; the leave adds the
/// sublayer's output to the stream, or at a block start pushes the stream onto the summaries and
/// restarts it from the output.
///
/// The stream, entries and statistics are f32 and the summaries BF16, the crate's own kernels:
/// the statistics `block_residual_stats`, the mix `block_residual_mix`, the block start's push
/// `block_residual_retire`, the stream copies `epilogue_summary_push` and the add
/// `epilogue_residual_add`. A summary is the stream at a block start: a BF16 stream's held FFN
/// leave or its held embedding, so storing it in BF16 is exact and halves what every entry
/// reads; the mixer refuses a stream it cannot hold that way. The dots and norms sum in the kernels' thread-strided order, so
/// the device equals the host within its summation order, not bit for bit. A mixer is
/// replicated: every rank mixes the same rows.
///
/// A prompt pass's entries can instead take the chained form ([Self::enter_chained],
/// [CHAIN_ENV]): a block a sequence row for all of an entry's queries, its mix pass also scoring
/// the next entry's queries against the summary rows, so an entry reads its stack once rather
/// than twice for every query. The bits are the two-launch form's.
#[derive(Debug, Clone, Copy)]
pub struct BlockResidualMixer {
    hidden: usize,
    eps: f32,
    kernels: [Bound; 6],
    chain: Option<[Bound; 6]>,
}

/// The switch for the block residual's chained entry: `on` (the default) or `off` (every entry
/// the two-launch form). Either way the bits are the same.
pub const CHAIN_ENV: &str = "SPARKFLASH_BLOCK_RESIDUAL_CHAIN";

/// Whether [CHAIN_ENV]'s `value` chains the entries.
///
/// # Errors
/// A value other than unset, empty, `on` or `off`.
pub fn chain_request(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("" | "on") => Ok(true),
        Some("off") => Ok(false),
        Some(other) => Err(format!(
            "{CHAIN_ENV}={other} is not a switch: use on (the default: a prompt pass's block \
             residual entries each read their summary stack once) or off (each entry reads it \
             twice for every query); the bits are the same"
        )),
    }
}

impl BlockResidualMixer {
    /// The residual's kernels.
    pub const TABLE: KernelTable<6> = KernelTable {
        image: Image::RelativeStack,
        symbols: [
            ("block_residual_stats", Precision::Bf16),
            ("block_residual_mix", Precision::Bf16),
            ("epilogue_summary_push", Precision::Bf16),
            ("epilogue_residual_add", Precision::Bf16),
            ("epilogue_residual_add_held", Precision::Bf16),
            ("block_residual_retire", Precision::Bf16),
        ],
    };

    /// The chained entry's kernels, one a (queries, next queries) pair of [Self::CHAIN_PAIRS].
    pub const CHAIN_TABLE: KernelTable<6> = KernelTable {
        image: Image::RelativeStack,
        symbols: [
            ("block_residual_chain_q1_n0", Precision::Bf16),
            ("block_residual_chain_q1_n1", Precision::Bf16),
            ("block_residual_chain_q1_n3", Precision::Bf16),
            ("block_residual_chain_q3_n0", Precision::Bf16),
            ("block_residual_chain_q3_n1", Precision::Bf16),
            ("block_residual_chain_q3_n3", Precision::Bf16),
        ],
    };

    /// The (queries, next queries) pairs the chained entry is built for, [Self::CHAIN_TABLE]'s
    /// order: Inkling's sliding attention (one query), full attention (three), FFN and head (one).
    pub const CHAIN_PAIRS: [(usize, usize); 6] = [(1, 0), (1, 1), (1, 3), (3, 0), (3, 1), (3, 3)];

    /// The summary rows the chained entry holds (`BLOCK_RESIDUAL_CHAIN_SUMMARIES`): a thread
    /// keeps the next entry's dots a summary row in registers through its whole pass.
    pub const CHAIN_SUMMARIES: usize = 8;

    /// The fewest pass rows the chained entry takes (the catalogue's band): below it, a block a
    /// row leaves the device idle and the two-launch form spreads a row's stack over blocks.
    pub const CHAIN_FIRST_ROWS: usize = crate::parts::INKLING_CHAIN_FIRST_ROWS;

    /// Opens the residual over a `hidden`-wide stream whose entries normalise at `eps`;
    /// `bf16_stream` is the stack's promise that the stream holds BF16 values at every block
    /// start (its FFN leaves and embedding held), which the BF16 summaries store exactly.
    ///
    /// # Errors
    /// A stack that does not normalise its entries (the kernels always do), a stream not held to
    /// BF16, a zero width, or as [KernelTable::load].
    pub fn open(
        cuda: &Cuda,
        hidden: usize,
        normalize: bool,
        bf16_stream: bool,
        eps: f32,
    ) -> Result<Self, String> {
        if !bf16_stream {
            return Err(
                "a block residual over an f32 stream: the device's summaries are BF16 (a BF16 \
                 stream's block-start values, stored exactly), and no body keeps f32 summaries"
                    .to_owned(),
            );
        }
        if !normalize {
            return Err(
                "a block residual whose entries are not RMS-normalised: the device's mix \
                 normalises every entry (block_residual_stats), and no body mixes them raw"
                    .to_owned(),
            );
        }
        if hidden == 0 {
            return Err("a block residual over a zero-wide stream".to_owned());
        }
        let chain = if chain_request(std::env::var(CHAIN_ENV).ok().as_deref())? {
            Some(Self::CHAIN_TABLE.load(cuda)?)
        } else {
            None
        };
        Ok(Self {
            hidden,
            eps,
            kernels: Self::TABLE.load(cuda)?,
            chain,
        })
    }

    /// Whether an entry over `blocks` summaries, `nq` queries and `count` pass rows, scoring
    /// `next` queries for the entry after it (0 for none), takes the chained form.
    #[must_use]
    pub fn chains(&self, blocks: usize, nq: usize, next: usize, count: usize) -> bool {
        self.chain.is_some()
            && count >= Self::CHAIN_FIRST_ROWS
            && blocks <= Self::CHAIN_SUMMARIES
            && Self::CHAIN_PAIRS.contains(&(nq, next))
    }

    /// [Self::enter] in the chained form, the same bits: each row's first `carried` summary
    /// rows take their statistics from the carry (`rows.stats`, carved for three queries) that the
    /// previous entry over these rows scored for these queries; with `next` (the next entry's
    /// `[next][hidden]` f32 queries and their count) this entry scores its summary rows for that
    /// one.
    ///
    /// # Errors
    /// An entry [Self::chains] refuses, more carried rows than summaries, or the driver's refusal.
    pub fn enter_chained<C: Launcher>(
        &self,
        cx: &C,
        rows: BlockResidualRows,
        (stream, queries, out): (Deviceptr, Deviceptr, Deviceptr),
        (blocks, nq, count): (usize, usize, usize),
        (carried, next): (usize, Option<(Deviceptr, usize)>),
    ) -> Result<(), BackendError> {
        let next_count = next.map_or(0, |(_, count)| count);
        let entry = Self::CHAIN_PAIRS
            .iter()
            .position(|&pair| pair == (nq, next_count));
        let (Some(chain), Some(entry), true, true) = (
            self.chain,
            entry,
            self.chains(blocks, nq, next_count, count) && blocks <= rows.depth,
            carried <= blocks,
        ) else {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "a chained block-residual entry over {blocks} summaries ({carried} carried), \
                     {nq} queries scoring {next_count} and {count} rows: the chained kernels hold \
                     {} summaries for the pairs {:?} from {} rows ({CHAIN_ENV}={})",
                    Self::CHAIN_SUMMARIES,
                    Self::CHAIN_PAIRS,
                    Self::CHAIN_FIRST_ROWS,
                    if self.chain.is_some() { "on" } else { "off" }
                ),
            ));
        };
        cx.call(
            chain[entry],
            calls::block_residual_chain(
                (rows.summaries.0, stream.0, queries.0, out.0),
                (rows.stats.0, next.map_or(0, |(queries, _)| queries.0)),
                (blocks, self.hidden, carried),
                (rows.depth * self.hidden, count),
                self.eps,
            ),
        )
    }

    /// A sublayer's entry over the pass's rows: each row's `nq` inputs into `out`
    /// (`[rows][nq][hidden]` f32), the mixes of its first `blocks` summaries and its `stream` row
    /// under the query rows at `queries` (`[nq][hidden]` f32). With no queries (layer 0's
    /// attention entry, which the producer gives no bank) every input is the stream row itself.
    ///
    /// # Errors
    /// More summaries than the stack holds, no inputs, or the driver's refusal.
    pub fn enter<C: Launcher>(
        &self,
        cx: &C,
        rows: BlockResidualRows,
        (stream, queries, out): (Deviceptr, Option<Deviceptr>, Deviceptr),
        (blocks, nq, count): (usize, usize, usize),
    ) -> Result<(), BackendError> {
        let hidden = self.hidden;
        if blocks > rows.depth.min(calls::BLOCK_RESIDUAL_MAX_BLOCKS) || nq == 0 {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "a block-residual entry over {blocks} summaries and {nq} queries: the stack \
                     holds at most {} and an entry takes at least one",
                    rows.depth.min(calls::BLOCK_RESIDUAL_MAX_BLOCKS)
                ),
            ));
        }
        let [stats, mix, push, ..] = self.kernels;
        let Some(queries) = queries else {
            for slot in 0..nq {
                cx.call(
                    push,
                    calls::summary_push((stream.0, out.0), (hidden, slot, nq * hidden), count),
                )?;
            }
            return Ok(());
        };
        let stride = rows.depth * hidden;
        cx.call(
            stats,
            calls::block_residual_stats(
                (rows.summaries.0, stream.0, queries.0, rows.stats.0),
                (blocks, hidden, nq),
                (stride, count),
                self.eps,
            ),
        )?;
        cx.call(
            mix,
            calls::block_residual_mix(
                (rows.summaries.0, stream.0, rows.stats.0, out.0),
                (blocks, hidden, nq),
                (stride, count),
            ),
        )
    }

    /// A sublayer's leave over the pass's rows: `output` (`[rows][hidden]` f32) added into
    /// `stream`, or at a block start the stream pushed as each row's summary `blocks` and then
    /// restarted from `output`. With `held`, the sum is rounded to BF16 on its store (a BF16
    /// stream's FFN leave); a restarted stream is `output` as it came, which a BF16 stream's
    /// caller has already held.
    ///
    /// # Errors
    /// A push past the stack's last summary, or the driver's refusal.
    pub fn leave<C: Launcher>(
        &self,
        cx: &C,
        rows: BlockResidualRows,
        (stream, output): (Deviceptr, Deviceptr),
        (blocks, block_start, count): (usize, bool, usize),
        held: bool,
    ) -> Result<(), BackendError> {
        let hidden = self.hidden;
        let [_, _, push, add, add_held, _] = self.kernels;
        if !block_start {
            return cx.call(
                if held { add_held } else { add },
                calls::residual_add((stream.0, output.0, stream.0), hidden, count),
            );
        }
        self.retire(cx, rows, stream, blocks, count)?;
        cx.call(
            push,
            calls::summary_push((output.0, stream.0), (hidden, 0, hidden), count),
        )
    }

    /// A block start's first half: the stream pushed as each row's summary `blocks`, for a
    /// caller that restarts the stream itself (a convolution storing straight into it).
    ///
    /// # Errors
    /// A push past the stack's last summary, or the driver's refusal.
    pub fn retire<C: Launcher>(
        &self,
        cx: &C,
        rows: BlockResidualRows,
        stream: Deviceptr,
        blocks: usize,
        count: usize,
    ) -> Result<(), BackendError> {
        let hidden = self.hidden;
        let [.., retire] = self.kernels;
        if blocks >= rows.depth.min(calls::BLOCK_RESIDUAL_MAX_BLOCKS) {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "a block start pushes summary {blocks}, past the stack's {}",
                    rows.depth.min(calls::BLOCK_RESIDUAL_MAX_BLOCKS)
                ),
            ));
        }
        cx.call(
            retire,
            calls::summary_push(
                (stream.0, rows.summaries.0),
                (hidden, blocks, rows.depth * hidden),
                count,
            ),
        )
    }
}

/// One relative-attention layer's device tensors: the learned relative bank
/// (`[d_rel][rel_extent]` BF16) and the clips' per-head gains (`[heads][head_dim]` and
/// `[heads][d_rel]` f32, this rank's heads).
#[derive(Debug, Clone, Copy)]
pub struct RelativeLayer {
    /// The relative bank.
    pub bank: Deviceptr,
    /// Distances the bank covers.
    pub rel_extent: usize,
    /// The query clip's gains.
    pub q_scale: Deviceptr,
    /// The relative clip's gains.
    pub rel_scale: Deviceptr,
}

/// A relative-attention layer's BF16 key and value caches (`[slots][kv_heads][head_dim]`): a ring
/// of `cache_rows` slots on a sliding layer, linear (0) on a full one.
#[derive(Debug, Clone, Copy)]
pub struct RelativeCache {
    /// The key cache.
    pub keys: Deviceptr,
    /// The value cache.
    pub values: Deviceptr,
    /// The ring's slots, or 0 for an absolute cache.
    pub cache_rows: usize,
}

/// A pass's relative-attention rows: the projected queries, gates, relative states and sinks
/// (f32), the attention's BF16 output and its exact f32 widening.
#[derive(Debug, Clone, Copy)]
pub struct RelativeRows {
    /// `[rows][heads][head_dim]` f32.
    pub q: Deviceptr,
    /// `[rows][heads][head_dim]` f32, before the sigmoid.
    pub gate: Deviceptr,
    /// `[rows][heads][d_rel]` f32.
    pub rel: Deviceptr,
    /// `[rows][heads]` f32.
    pub sink: Deviceptr,
    /// `[rows][heads][head_dim]` BF16, the body's output.
    pub attended: Deviceptr,
    /// `[rows][heads][head_dim]` f32, its widening (the output projection's input).
    pub out: Deviceptr,
}

/// Relative attention (Inkling's) on the device, held to `sparkflash_weights::relative_attention`:
/// the f32 key and value rows rounded into BF16 caches (`epilogue_kv_store`), the exact walk a
/// warp a (head, row) (`relative_attn_prefill`, the crate's body: the clips, tau, the relative
/// bias, the sink, the value norm and the sigmoid gate, an online softmax in the host's position
/// order) and its BF16 output widened to f32 (`epilogue_widen_f32`). The BF16 cache and output
/// are the release's own types; the device equals the host fed the same BF16 caches within the
/// body's warp-reduction order and the output's rounding.
///
/// The walk is [crate::relative_walk::RelativeWalk::from_env]'s: under the fast walks (the
/// default) [Self::fast] holds their bodies, and the host picks a prompt pass's tensor-core walk
/// or a decode row's split-key walk; [Self::attend] is the exact walk whichever is chosen.
///
/// Typed ([Self::open_typed]): the modules around the attention return BF16, as a stack whose
/// producer runs them in BF16 states (`sparkflash_weights::relative_attention::attention_typed`).
/// The queries and relative states are clipped, rounded, scaled by tau and rounded again
/// ([Self::type_queries]), the keys clipped and the values normed, each rounded, before the
/// store ([Self::type_keys]), and the gate multiplies the BF16 output and rounds
/// ([Self::finish]). Every walk then runs with no clip, gain, tau, value norm or gate
/// ([Self::attending]), each factor exactly 1.
#[derive(Debug, Clone, Copy)]
pub struct RelativeAttention {
    geometry: calls::RelativeGeometry,
    kernels: [Bound; 3],
    walk: crate::relative_walk::RelativeWalk,
    fast: Option<crate::relative_walk::FastWalk>,
    typed: Option<TypedRelative>,
}

/// A typed relative attention's passes and the stated clips they apply.
#[derive(Debug, Clone, Copy)]
struct TypedRelative {
    /// `relative_typed_rows`, `relative_gate_rows`.
    kernels: [Bound; 2],
    /// The stated geometry: its clips, value norm and epsilon.
    stated: calls::RelativeGeometry,
}

impl TypedRelative {
    const TABLE: KernelTable<2> = KernelTable {
        image: Image::RelativeStack,
        symbols: [
            ("relative_typed_rows", Precision::Bf16),
            ("relative_gate_rows", Precision::Bf16),
        ],
    };
}

impl RelativeAttention {
    /// The attention's kernels.
    pub const TABLE: KernelTable<3> = KernelTable {
        image: Image::RelativeStack,
        symbols: [
            ("epilogue_kv_store", Precision::Bf16),
            ("relative_attn_prefill", Precision::Bf16),
            Self::WIDEN,
        ],
    };

    /// The exact BF16-to-f32 widening the output takes, which the stated stacks' width-free
    /// epilogues launch too.
    pub const WIDEN: (&'static str, Precision) = ("epilogue_widen_f32", Precision::F32);

    /// The body's widest head and relative state (`RELATIVE_MAX_HEAD_DIM`, `RELATIVE_MAX_D_REL`).
    pub const MAX_HEAD_DIM: usize = 128;
    /// See [Self::MAX_HEAD_DIM].
    pub const MAX_D_REL: usize = 32;

    /// Opens the attention over `geometry` (this rank's heads).
    ///
    /// # Errors
    /// A head wider than the body's, a relative state wider than a warp's, query heads that are
    /// not whole groups of the key/value heads, or as [KernelTable::load].
    pub fn open(cuda: &Cuda, geometry: calls::RelativeGeometry) -> Result<Self, String> {
        Self::open_typed(
            cuda,
            geometry,
            false,
            crate::relative_walk::PromptPlanes::Split,
        )
    }

    /// [Self::open], typed when `typed` (see the type's note): the walks open over `geometry`
    /// without its clips and value norm, which the typed passes apply. The tensor-core prompt
    /// walk carries q and the softmax weights on `planes`.
    ///
    /// # Errors
    /// As [Self::open].
    pub fn open_typed(
        cuda: &Cuda,
        stated: calls::RelativeGeometry,
        typed: bool,
        planes: crate::relative_walk::PromptPlanes,
    ) -> Result<Self, String> {
        let geometry = if typed {
            calls::RelativeGeometry {
                qk_clip: 0.0,
                rel_clip: 0.0,
                value_norm: false,
                ..stated
            }
        } else {
            stated
        };
        let calls::RelativeGeometry {
            heads,
            kv_heads,
            head_dim,
            d_rel,
            ..
        } = geometry;
        if head_dim == 0 || head_dim > Self::MAX_HEAD_DIM || d_rel > Self::MAX_D_REL {
            return Err(format!(
                "relative attention of heads {head_dim} wide and {d_rel} relative dimensions: the \
                 body holds at most {} and {}",
                Self::MAX_HEAD_DIM,
                Self::MAX_D_REL
            ));
        }
        if kv_heads == 0 || heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(format!(
                "relative attention of {heads} query heads over {kv_heads} key/value heads: the \
                 query heads must be whole groups"
            ));
        }
        let walk = crate::relative_walk::RelativeWalk::from_env(&geometry)?;
        let fast = if walk.fast() {
            Some(crate::relative_walk::FastWalk::open(
                cuda, geometry, planes,
            )?)
        } else {
            None
        };
        let typed = if typed {
            Some(TypedRelative {
                kernels: TypedRelative::TABLE.load(cuda)?,
                stated,
            })
        } else {
            None
        };
        Ok(Self {
            geometry,
            kernels: Self::TABLE.load(cuda)?,
            walk,
            fast,
            typed,
        })
    }

    /// Whether the walk is typed ([Self::open_typed]).
    #[must_use]
    pub const fn typed(&self) -> bool {
        self.typed.is_some()
    }

    /// The layer and rows a walk reads: as given, or typed with no learned gains and no gate
    /// (their factors already applied, or applied by [Self::finish]).
    #[must_use]
    pub const fn attending(
        &self,
        layer: RelativeLayer,
        rows: RelativeRows,
    ) -> (RelativeLayer, RelativeRows) {
        if self.typed.is_none() {
            return (layer, rows);
        }
        (
            RelativeLayer {
                q_scale: Deviceptr(0),
                rel_scale: Deviceptr(0),
                ..layer
            },
            RelativeRows {
                gate: Deviceptr(0),
                ..rows
            },
        )
    }

    /// Typed: the pass's `rows` queries and relative states (`pass.q`, `pass.rel`) in place,
    /// times `layer`'s gains, clipped, rounded, times `tau` or each row's `taus`, rounded. A walk
    /// that is not typed applies these itself and this does nothing.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn type_queries<C: Launcher>(
        &self,
        cx: &C,
        layer: RelativeLayer,
        pass: RelativeRows,
        rows: usize,
        (tau, taus): (f32, Option<Deviceptr>),
    ) -> Result<(), BackendError> {
        let Some(typed) = self.typed else {
            return Ok(());
        };
        let g = typed.stated;
        let taus = taus.map_or(0, |taus| taus.0);
        for (data, scale, width, clip) in [
            (pass.q, layer.q_scale, g.head_dim, g.qk_clip),
            (pass.rel, layer.rel_scale, g.d_rel, g.rel_clip),
        ] {
            cx.call(
                typed.kernels[0],
                calls::relative_typed_rows(
                    (data.0, scale.0, taus),
                    (rows, g.heads, width),
                    (tau, clip, g.eps),
                    (false, false),
                ),
            )?;
        }
        Ok(())
    }

    /// Typed: the pass's `rows` key and value rows (`[rows][kv_heads][head_dim]` f32, the
    /// convolutions' outputs) in place before [Self::store]: each rounded to BF16, the keys then
    /// clipped and the values normed (as stated), each rounded. Not typed, nothing.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn type_keys<C: Launcher>(
        &self,
        cx: &C,
        (key, value): (Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<(), BackendError> {
        let Some(typed) = self.typed else {
            return Ok(());
        };
        let g = typed.stated;
        for (data, clip, norm) in [(key, g.qk_clip, false), (value, 0.0, g.value_norm)] {
            cx.call(
                typed.kernels[0],
                calls::relative_typed_rows(
                    (data.0, 0, 0),
                    (rows, g.kv_heads, g.head_dim),
                    (1.0, clip, g.eps),
                    (true, norm),
                ),
            )?;
        }
        Ok(())
    }

    /// The attention's BF16 output (`rows` rows) into the output projection's f32 input: the
    /// exact widening, or typed, the gate's product rounded to BF16.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn finish<C: Launcher>(
        &self,
        cx: &C,
        pass: RelativeRows,
        rows: usize,
    ) -> Result<(), BackendError> {
        let count = rows * self.geometry.heads * self.geometry.head_dim;
        match self.typed {
            Some(typed) => cx.call(
                typed.kernels[1],
                calls::relative_gate_rows(pass.attended.0, pass.gate.0, pass.out.0, count),
            ),
            None => cx.call(
                self.kernels[2],
                calls::widen_f32(pass.attended.0, pass.out.0, count),
            ),
        }
    }

    /// The walk this body was opened under.
    #[must_use]
    pub const fn walk(&self) -> crate::relative_walk::RelativeWalk {
        self.walk
    }

    /// The fast walks' bodies, under [crate::relative_walk::RelativeWalk::Fast] and `Check`.
    #[must_use]
    pub const fn fast(&self) -> Option<&crate::relative_walk::FastWalk> {
        self.fast.as_ref()
    }

    /// The pass's `rows` key and value rows (`[rows][kv_heads][head_dim]` f32) into the caches
    /// at `position` onward. A pass stores every row before any attends, so a ring must hold the
    /// window plus the widest pass less one.
    ///
    /// # Errors
    /// The driver's refusal.
    pub fn store<C: Launcher>(
        &self,
        cx: &C,
        cache: RelativeCache,
        (key, value): (Deviceptr, Deviceptr),
        (rows, position): (usize, usize),
    ) -> Result<(), BackendError> {
        let width = self.geometry.kv_heads * self.geometry.head_dim;
        cx.call(
            self.kernels[0],
            calls::kv_store(
                (key.0, value.0, cache.keys.0, cache.values.0),
                (rows, position),
                (width, cache.cache_rows),
            ),
        )
    }

    /// The pass's attention: row `r` at `first_position + r`, reading back `window` positions
    /// (0: every one), at `tau` or each row's own `taus` (`[rows]` f32), into `rows.out`.
    ///
    /// # Errors
    /// A window wider than a ring holds, or the driver's refusal.
    pub fn attend<C: Launcher>(
        &self,
        cx: &C,
        (layer, cache): (RelativeLayer, RelativeCache),
        pass: RelativeRows,
        (rows, first_position, window): (usize, usize, usize),
        (tau, taus): (f32, Option<Deviceptr>),
    ) -> Result<(), BackendError> {
        if cache.cache_rows > 0 && (window == 0 || window + rows - 1 > cache.cache_rows) {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "a ring of {} slots under a window of {window} for a pass of {rows} rows",
                    cache.cache_rows
                ),
            ));
        }
        let geometry = self.geometry;
        let (layer, attended) = self.attending(layer, pass);
        // Typed, tau is already in the queries and relative states (Self::type_queries).
        let (tau, taus) = if self.typed() {
            (1.0, None)
        } else {
            (tau, taus)
        };
        cx.call(
            self.kernels[1],
            calls::relative_attention(
                (attended.q.0, attended.gate.0, cache.keys.0, cache.values.0),
                (
                    pass.rel.0,
                    layer.bank.0,
                    pass.sink.0,
                    layer.q_scale.0,
                    layer.rel_scale.0,
                    pass.attended.0,
                ),
                geometry,
                (
                    rows,
                    first_position,
                    window,
                    cache.cache_rows,
                    layer.rel_extent,
                ),
                (tau, taus.map_or(0, |taus| taus.0)),
            ),
        )?;
        self.finish(cx, pass, rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkflash_model::architecture::{CompressedStage, KeyPooling};

    #[test]
    fn the_expert_walk_defaults_to_the_mma_and_refuses_what_it_does_not_know() {
        assert_eq!(ExpertWalk::choose(None), Ok(ExpertWalk::Mma));
        assert_eq!(ExpertWalk::choose(Some("")), Ok(ExpertWalk::Mma));
        assert_eq!(ExpertWalk::choose(Some("items")), Ok(ExpertWalk::Items));
        assert_eq!(ExpertWalk::choose(Some("check")), Ok(ExpertWalk::Check));
        assert_eq!(ExpertWalk::choose(Some("planes")), Ok(ExpertWalk::Planes));
        assert!(ExpertWalk::choose(Some("pairs")).is_err());
        assert!(ExpertWalk::Check.mma() && !ExpertWalk::Items.mma() && ExpertWalk::Planes.mma());
        assert!(ExpertWalk::Mma.native() && ExpertWalk::Check.native());
        assert!(!ExpertWalk::Planes.native() && !ExpertWalk::Items.native());
        assert_eq!(ScaledExperts::scale_stride(4608, 16), 288);
        assert_eq!(ScaledExperts::scale_stride(576, 32), 20);
        // 384 experts of a 4608-wide stack under the intermediate split at TP 4: every expert a
        // rank, 576 columns each.
        let shape = |intermediate: usize| ScaledShape {
            experts: 384,
            top_k: 8,
            hidden: 4608,
            intermediate,
            caps: (0.0, 0.0),
        };
        assert!(ScaledExperts::mma_fits(&shape(576)));
        assert!(!ScaledExperts::mma_fits(&shape(96)));
    }

    #[test]
    fn the_mean_pool_is_the_crates_selection_and_score_rows() {
        // Qwen3.8's indexer: 8 heads of 128, pools of 4, 2,048 kept tokens (512 pools).
        let geometry = MeanPoolGeometry {
            heads: 8,
            head_dim: 128,
            pool: 4,
            budget: 512,
            rotary: 64,
            theta: 1e7,
        };
        // The crate's max_selected_tokens and its score stride at a 262,144 window.
        assert_eq!(geometry.selected(), 2_051);
        assert!(geometry.selected() <= MAX_SELECTED_TOKENS);
        assert_eq!(geometry.score_stride(262_144), 65_537);
        assert_eq!(geometry.row_width(), 9 * 128);
        assert_eq!(geometry.query_width(), 8 * 128);
    }

    fn manifold() -> HyperConnection {
        HyperConnection {
            streams: 4,
            lowrank: None,
            manifold: true,
            sinkhorn_iters: 20,
            epsilon: 1e-6,
            ihc: false,
            magnitude: None,
        }
    }

    fn pooled() -> Indexer {
        Indexer {
            heads: 32,
            head_dim: 128,
            kv_heads: 1,
            topk: 2048,
            owns_keys: true,
            reuse: false,
            pool: 4,
            always_select_tail: true,
            activation: Activation::Relu,
            candidate_pool: None,
            compressed: None,
        }
    }

    /// A pass with nothing on a device: the bodies' refusals make no launch.
    struct NoDevice;

    impl Launcher for NoDevice {
        fn launch(&self, _: impl Into<Kernel>, _: Launch, _: &[u64]) -> Result<(), BackendError> {
            unreachable!("no body launches yet")
        }
    }

    impl DeviceCx for NoDevice {
        type Linear = ();

        fn rows(&self) -> usize {
            1
        }

        fn segments(&self) -> impl Iterator<Item = SegmentRows<'_>> + '_ {
            std::iter::empty()
        }

        fn share(&self) -> Option<TpPlan> {
            None
        }

        fn project(
            &self,
            (): &(),
            _: Deviceptr,
            _: Deviceptr,
            _: usize,
        ) -> Result<(), BackendError> {
            unreachable!("no body projects yet")
        }

        fn sum(&self, _: Deviceptr, _: usize, _: usize) -> Result<(), BackendError> {
            unreachable!("no body sums yet")
        }

        fn upload(&self, _: Deviceptr, _: &[u8]) -> Result<(), BackendError> {
            unreachable!("no body uploads yet")
        }
    }

    #[test]
    fn every_body_table_is_carried_at_the_hosts_precisions() {
        for precision in [Precision::Bf16, Precision::Fp8E4M3] {
            ManifoldMixer::table(precision).check().expect("the mix");
            PooledIndexer::table(precision)
                .check()
                .expect("the indexer");
            EngramSide::table(precision).check().expect("the lookup");
        }
        LayerNorm::TABLE.check().expect("the keys' norm");
        LowRankMixer::TABLE.check().expect("the low-rank mix");
        StreamEntry::TABLE.check().expect("the stream entry");
        JoinedEntry::TABLE.check().expect("the joined entry");
        BlockResidualMixer::TABLE
            .check()
            .expect("the block residual");
        RelativeAttention::TABLE
            .check()
            .expect("the relative attention");
        ScaledExperts::TABLE.check().expect("the scaled experts");
        ScaledExperts::PLAN
            .check()
            .expect("the scaled experts' plan");
        for precision in [Precision::Bf16, Precision::Fp8E4M3] {
            AbsorbedMla::table(precision)
                .check()
                .expect("the absorbed MLA");
        }
        PooledIndexer::RUN_SCORES.check().expect("the run scores");
        PooledIndexer::COPY.check().expect("the gates' copy");
        EngramSide::table(Precision::MxFp8)
            .check()
            .expect("DeepSeek's MXFP8 lookup");
        let error = PooledIndexer::table(Precision::NvFp4)
            .check()
            .expect_err("no NVFP4 indexer");
        assert!(error.contains("token_sparse_pool"), "{error}");
        let error = ManifoldMixer::table(Precision::F32)
            .check()
            .expect_err("no f32 mix");
        assert!(error.contains("token_mhc_in"), "{error}");
    }

    #[test]
    fn the_manifold_geometry_is_the_mixes_and_refuses_another_mix_by_name() {
        let geometry = ManifoldMixer::geometry(&manifold(), 4096, 1e-5).expect("GLM's shape");
        assert_eq!(geometry.hc_mix_count(), 24);
        assert_eq!(geometry.hc_width(), 4 * 4096);
        for (hyper, hidden, named) in [
            (
                HyperConnection {
                    ihc: true,
                    ..manifold()
                },
                4096,
                "enable_ihc",
            ),
            (
                HyperConnection {
                    magnitude: Some(2.0),
                    ..manifold()
                },
                4096,
                "hc_magnitude",
            ),
            (
                HyperConnection {
                    manifold: false,
                    ..manifold()
                },
                4096,
                "not the manifold mix",
            ),
            (
                HyperConnection {
                    lowrank: Some(4),
                    ..manifold()
                },
                4096,
                "hc_lowrank",
            ),
            (
                HyperConnection {
                    streams: 6,
                    ..manifold()
                },
                4096,
                "6 streams",
            ),
            (manifold(), 4096 + 128, "hidden_size"),
            (manifold(), 17 * 256, "hidden_size"),
        ] {
            let error = ManifoldMixer::geometry(&hyper, hidden, 1e-5).expect_err(named);
            assert!(error.contains(named), "{error}");
        }
    }

    #[test]
    fn the_pooled_geometry_refuses_a_compressed_stage_and_a_shape_past_its_bounds() {
        let geometry = PooledIndexer::geometry(&pooled()).expect("GLM's shape");
        assert_eq!((geometry.heads, geometry.pool), (32, 4));
        let compressed = Indexer {
            compressed: Some(CompressedStage {
                heads: 16,
                head_dim: 128,
                ratio: 4,
                pooling: KeyPooling::Gated,
                candidates: 2048,
                group_topk: 512,
                reuse_fine: false,
                skip_fine: true,
            }),
            ..pooled()
        };
        let error = PooledIndexer::geometry(&compressed).expect_err("a compressed stage");
        assert!(error.contains("use_compressed_indexer"), "{error}");
        for (indexer, named) in [
            (
                Indexer {
                    heads: 64,
                    ..pooled()
                },
                "heads = 64",
            ),
            (
                Indexer {
                    pool: 32,
                    ..pooled()
                },
                "pool = 32",
            ),
            (
                Indexer {
                    topk: 4096,
                    ..pooled()
                },
                "selects",
            ),
            (
                Indexer {
                    activation: Activation::Silu,
                    ..pooled()
                },
                "Silu",
            ),
        ] {
            let error = PooledIndexer::geometry(&indexer).expect_err(named);
            assert!(error.contains(named), "{error}");
        }
    }

    #[test]
    fn a_body_whose_passes_have_not_moved_refuses_by_name() {
        let geometry = EngramGeometry {
            tables: vec![1024],
            max_ngram: 3,
            heads: 4,
            head_dim: 64,
            vocab_size: 1024,
            compressed_vocab: 1024,
            pad_id: 0,
            head_rows: Vec::new(),
        };
        let side = EngramSide::new(geometry.clone(), Precision::Bf16).expect("the lookup");
        let error = side.land(&NoDevice, Deviceptr(0)).expect_err("not moved");
        assert!(error.to_string().contains("Engram side"), "{error}");
        let empty = EngramGeometry {
            tables: Vec::new(),
            ..geometry
        };
        let error = EngramSide::new(empty, Precision::Bf16).expect_err("no tables");
        assert!(error.contains("no tables"), "{error}");
    }
}
