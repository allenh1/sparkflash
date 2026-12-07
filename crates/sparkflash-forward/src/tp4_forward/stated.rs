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

//! A stated block on the rows path ([crate::plan::BlockSteps::Stated]): a stack whose layout
//! states its own wiring (GLM-5.3-Flash's), each block walked on the shared role bodies at the
//! producer's types, as the host's whole-model reference walks it
//! (`sparkflash-engine` `forward::stated`).
//!
//! Every sublayer is the residual's entry with its own mix and the stated norm
//! ([ManifoldMixer::enter], or the low-rank gated residual's [LowRankMixer::enter]), the token
//! mixer or the FFN, the base's reduce on the BF16 wire, and the mix's leave in the producer's
//! expression ([ManifoldMixer::leave], [LowRankMixer::leave]). Every projection
//! is the tiled body's ([TiledProjection]) and is held in BF16, as the producer's modules return
//! their outputs; an FP8 linear quantises its input on the stated 128-wide tiles. The router's
//! logits stay f32, as the producer computes them.

use super::rows::{LaneSegment, RecurrentBody, RowsCx, RowsState, TiledLinear, span};
use super::*;
use crate::plan::{StatedBlock, StatedFfn, StatedMixer};
use sparkflash_kernels::cuda_driver::{HostMapped, StreamEvent};
use sparkflash_kernels::images::Image;
use sparkflash_ops::calls;
use sparkflash_ops::indexer::MAX_SELECTED_TOKENS;
use sparkflash_ops::moe::MoePlanCall;
use sparkflash_ops::plan::Precision;
use sparkflash_ops::roles::{
    AbsorbedGeometry, AbsorbedMla, AbsorbedRows, AbsorbedWeights, Bound, Combine, ExpertRows,
    ExpertShape, Injection, KdaLayer, KernelTable, Launcher, LowRankGeometry, LowRankMixer,
    LowRankRows, LowRankWeights, ManifoldMixer, ManifoldRows, ManifoldWeights, Norm, PleGeometry,
    PleKernels, PleLayer, PleRows, PooledGeometry, PooledIndexer, PooledRows, PooledWeights,
    Router, RouterRows, RouterRule, TokenExperts,
};
use sparkflash_ops::tiled::{
    GroupedExperts, ITEM_ROWS, TiledMatrix, TiledProjection, TiledScratch, grouped_items,
};
use std::cell::RefCell;

/// The rows one pass of the absorbed attention and the FFN's expert bodies takes at once: their
/// per-row scratch (the logits over every selectable position, the experts' rows) is carved for
/// this many rows, and a longer pass walks them a chunk at a time.
const CHUNK: usize = 64;

/// The rows one PLE branch pass carves its f32 scratch for; a longer pass (a bulk prompt chunk)
/// walks them a chunk at a time, each piece's convolution resuming from the lane's history.
const PLE_CHUNK: usize = 256;

/// The tiles an FP8 linear's input is quantised on: the tiled body's E4M3 block.
pub(super) const ACTIVATION_TILE: usize = 128;

/// The expert GEMV's tokens a launch: a token picks an expert once, so a launch of this many
/// tokens gives no expert more pairs than the body batches (`TOKEN_MAX_BATCH`).
const EXPERT_TOKENS: usize = 8;

/// The expert GEMV's threads a block (`TOKEN_TG_THREADS`).
const EXPERT_THREADS: u32 = 256;

/// The rows a tile of the expert GEMV's outputs covers (`TOKEN_TG_TILE`).
const EXPERT_TILE: usize = 32;

/// One sublayer's manifold mix: the `fn` projection, its f32 scale and base, and the sublayer
/// norm's BF16 gains.
#[derive(Debug, Clone, Copy)]
pub(super) struct Mix {
    pub(super) projection: TiledMatrix,
    pub(super) scale: Deviceptr,
    pub(super) base: Deviceptr,
    pub(super) norm: Deviceptr,
}

/// One low-rank connection's tensors (`layers.{layer}.hc_attn`, `layers.{layer}.hc_ffn` or the
/// head's `hc_head`): the stream norm's BF16 gains (`[hc * hidden]`), the bottleneck's down
/// (`[lowrank, hc * hidden]`) and up (`[hc * hidden, lowrank]`), and a sublayer's injection rows
/// (`[hc, hc * hidden]`; none at the head's fold). On a plain residual (one stream, doc 09 H2)
/// the connection is the sublayer's own norm (`attn_norm`, `ffn_norm`, or the final `norm` at the
/// head), with no bottleneck and no injection rows.
#[derive(Debug, Clone, Copy)]
pub(super) struct LowRankMix {
    norm: Deviceptr,
    /// The bottleneck's down and up; `None` on a plain residual.
    mix: Option<(TiledMatrix, TiledMatrix)>,
    inject: Option<TiledMatrix>,
    /// `up`'s rows with each column's four streams together (row `4 * column + stream`), which
    /// the bulk rows fuse the typed mix into ([LowRankWeights::up_interleaved]); `None` where the
    /// mix is not four BF16 streams or SPARKFLASH_FUSED_MIX=0 turns the fusion off.
    up_interleaved: Option<TiledMatrix>,
    /// The bottleneck's width, read from `down`'s rows; zero on a plain residual.
    lowrank: usize,
}

impl LowRankMix {
    /// The bottleneck's width; zero on a plain residual.
    pub(super) fn lowrank(&self) -> usize {
        self.lowrank
    }
}

/// A sublayer's mix: the manifold one's or the low-rank one's.
#[derive(Debug, Clone, Copy)]
enum SublayerMix {
    Manifold(Mix),
    LowRank(LowRankMix),
    /// The block residual's entry (doc 09 R, Inkling's).
    Block(super::stated_block::BlockEntry),
}

/// The residual a stated stack's blocks are joined by (doc 09 H).
///
/// One value a stack, so the variants' sizes cost nothing worth a box.
#[allow(clippy::large_enum_variant)]
pub(super) enum StatedResidual {
    /// The manifold mix (mHC): each sublayer's Sinkhorn coefficients from its `fn` projection,
    /// and the head's fold by the streams' mean under the final norm.
    Manifold(ManifoldMixer),
    /// The low-rank gated residual (`hyper_connection.form = low_rank`), and the head's fold
    /// through the stack's own connection, `hc_head`, with no injection and no final norm.
    LowRank {
        mixer: LowRankMixer,
        head: LowRankMix,
    },
    /// The block-attention residual (`block_residual`, doc 09 R): each sublayer reads its mix
    /// over the block summaries and the partial stream, and the head its own entry under the
    /// final norm ([super::stated_block]).
    Block(super::stated_block::BlockStack),
}

impl StatedResidual {
    /// The manifold mix, refused by name for `what` on a low-rank stack.
    ///
    /// # Errors
    /// The stack's residual is the low-rank one.
    pub(super) fn manifold(&self, what: &str) -> Result<&ManifoldMixer, String> {
        match self {
            Self::Manifold(mixer) => Ok(mixer),
            Self::LowRank { .. } => Err(format!(
                "{what}: the stack's residual is the low-rank gated one, and this path folds \
                 through the manifold mix"
            )),
            Self::Block(_) => Err(format!(
                "{what}: the stack's residual is the block-attention one, and this path folds \
                 through the manifold mix"
            )),
        }
    }
}

/// A Kimi Delta Attention block's tensors.
#[derive(Debug, Clone, Copy)]
struct KdaTensors {
    qkv: [TiledMatrix; 3],
    forget: (TiledMatrix, TiledMatrix),
    gate: (TiledMatrix, TiledMatrix),
    b: TiledMatrix,
    out: TiledMatrix,
    conv: [Deviceptr; 3],
    decay: (Deviceptr, Deviceptr),
    norm: Deviceptr,
}

/// A Gated DeltaNet block's tensors, this rank's heads: the fused q/k/v (its share of each run),
/// the output gate, beta and decay projections, `out_proj`'s columns, the conv over the fused
/// rows, the decay vectors and the gated norm's gains (a head's width, whole).
#[derive(Debug, Clone, Copy)]
struct GdnTensors {
    qkv: TiledMatrix,
    z: TiledMatrix,
    b: TiledMatrix,
    a: TiledMatrix,
    out: TiledMatrix,
    conv: Deviceptr,
    decay: (Deviceptr, Deviceptr),
    norm: Deviceptr,
}

/// A grouped-query block's tensors, this rank's heads: the query projection (each query head
/// followed by its gate head on a gated layer), the key and value projections, the output's
/// columns, and the q/k head norms' gains where the layer norms its heads.
#[derive(Debug, Clone, Copy)]
struct GqaTensors {
    q: TiledMatrix,
    k: TiledMatrix,
    v: TiledMatrix,
    o: TiledMatrix,
    /// An own output gate's projection, this rank's heads (or channels) of `attn.wg`.
    g: Option<TiledMatrix>,
    norms: (Option<Deviceptr>, Option<Deviceptr>),
    /// A sparse block's mean-pooled indexer: its fused projection (the index heads' queries,
    /// then the raw key) and its query and key gains, whole on every rank (doc 09 Q3).
    index: Option<(TiledMatrix, (Deviceptr, Deviceptr))>,
}

/// A pooled indexer's tensors.
#[derive(Debug, Clone, Copy)]
pub(super) struct IndexerTensors {
    pub(super) keys: TiledMatrix,
    pub(super) gates: TiledMatrix,
    pub(super) head_weights: TiledMatrix,
    pub(super) queries: TiledMatrix,
    pub(super) key_norm: (Deviceptr, Deviceptr),
    pub(super) ape: Deviceptr,
}

/// An absorbed MLA block's tensors, its own indexer's when it runs one.
#[derive(Debug, Clone, Copy)]
pub(super) struct AbsorbedTensors {
    pub(super) q_a: TiledMatrix,
    pub(super) kv_a: TiledMatrix,
    pub(super) q_b: TiledMatrix,
    pub(super) out: TiledMatrix,
    pub(super) norms: (Deviceptr, Deviceptr),
    pub(super) kv_b: Deviceptr,
    /// Optional raw BF16 `kv_b` and transposed key rows for A4 bulk prefill MMA.
    pub(super) kv_b_bf16: Option<(Deviceptr, Deviceptr)>,
    pub(super) indexer: Option<IndexerTensors>,
}

#[derive(Debug, Clone, Copy)]
enum MixerTensors {
    Kda(KdaTensors),
    Gdn(GdnTensors),
    Gqa(GqaTensors),
    Absorbed(AbsorbedTensors),
    Relative(super::stated_block::RelativeTensors),
}

/// One gated MLP: gate, up and down.
#[derive(Debug, Clone, Copy)]
pub(super) struct Mlp {
    pub(super) gate: TiledMatrix,
    pub(super) up: TiledMatrix,
    pub(super) down: TiledMatrix,
}

// A layer's tensors are copied out of the attach once a block; the routed variant's pointers
// are the point, so it is not boxed.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy)]
pub(super) enum FfnTensors {
    Dense(Mlp),
    Moe {
        router: TiledMatrix,
        route: StatedRoute,
        shared: Option<Mlp>,
    },
}

/// How a routed layer picks its experts and which bodies run them, by the description's router.
#[derive(Debug, Clone, Copy)]
pub(super) enum StatedRoute {
    /// The noaux choice over the selection bias (GLM's), each expert block-scaled E4M3 on the
    /// expert GEMV from its `[experts][2]` (weight, scales) tables: gate, up and down.
    Noaux {
        bias: Deviceptr,
        tables: [Deviceptr; 3],
        /// A drafter's own (experts, top-k) where they are not the stack's (the DFly2 drafter's
        /// 128 experts top-3, [super::stated_dfly2]); `None` routes by the stack's widths.
        widths: Option<(usize, usize)>,
    },
    /// The softmax top-k (`score_func = softmax`, Qwen's), each expert on the shared token
    /// expert passes of its form from one `[experts][6]` table (gate, up and down, each its codes
    /// and scales), and the shared expert under its sigmoid gate, the one `[1, dim]` row.
    Softmax {
        table: Deviceptr,
        form: ExpertForm,
        shared_gate: TiledMatrix,
        /// The experts' rows on this rank as the passes read them: the layer's own, since a
        /// stage's 128-tile FP8 run (2/1/1/1 tiles of 640 rows at TP 4) is not the language
        /// layers' NVFP4 share.
        inter: usize,
        /// The layer's static activation rule (doc 09 N3): its gate/up and down input scales,
        /// one f32 each on the device, which every expert of the layer shares; `None` reads the
        /// experts' inputs wide (W4A16).
        inputs: Option<(Deviceptr, Deviceptr)>,
    },
    /// The softmax top-k over 128-tile E4M3 experts whose inputs the release quantises at run
    /// time (`quantize.activations = dynamic`, a Qwen4 FP8 release's): the experts on the
    /// bodies the noaux route runs them on (the expert GEMV and the grouped q8 tile, from the
    /// same `[experts][2]` tables, each input quantised on the stated tiles), under the softmax
    /// route's weights and its shared expert's sigmoid gate.
    SoftmaxTiled {
        tables: [Deviceptr; 3],
        shared_gate: TiledMatrix,
        /// The experts' rows on this rank, the layer's own (a stage's run of whole tiles).
        inter: usize,
    },
    /// The noaux choice over the selection bias, each expert in its release's scaled form
    /// (NVFP4 under the outer factor, or MXFP8 on 32-column rows) on the scaled bodies, its
    /// interleaved gate/up read as stored (Inkling's, doc 09 M).
    Scaled {
        bias: Deviceptr,
        layer: sparkflash_ops::roles::ScaledLayer,
    },
    /// Any routed layer the routes above do not run (D214): the layer's own rule (its score,
    /// selection bias, renormalisation and scale) on the shared `token_route`, each expert on the
    /// shared token passes of its stored form (BF16, or E4M3 under a BF16 128 x 128 tile grid)
    /// from one `[experts][6]` table with its SwiGLU clamped where the release clamps, and the
    /// shared expert (gated by its sigmoid where the release gates it) summed by the f32 combine,
    /// as the deleted dense arm composed the same bodies.
    Token {
        table: Deviceptr,
        form: ExpertForm,
        bias: Option<Deviceptr>,
        shared_gate: Option<TiledMatrix>,
        /// The experts' rows on this rank, the layer's own.
        inter: usize,
        rule: TokenRule,
    },
}

/// A token route's rule ([StatedRoute::Token]): the layer's routing and its SwiGLU clamp.
#[derive(Debug, Clone, Copy)]
pub(super) struct TokenRule {
    /// The score's code ([sparkflash_ops::moe::router_score]).
    score: u64,
    /// The picked weights sum to one.
    renormalise: bool,
    /// The routed scaling factor on each weight: one where the stack scales the routed sum.
    scaling: f32,
    /// The routed scaling factor on the combined routed row, in BF16 (`moe.route_scale =
    /// routed_sum`, doc 12 L3): one where the stack scales each weight.
    sum_scale: f32,
    /// The SwiGLU clamp, where the release declares one.
    clamp: Option<f32>,
}

/// The token route's bodies ([StatedRoute::Token]): the shared router and the token passes of
/// each form a token-routed layer stores; on a BF16 stream the held passes and the held combine
/// that weighs their rows as the producer does.
pub(super) struct TokenRouteBodies {
    router: Router,
    bf16: Option<TokenExperts>,
    fp8: Option<TokenExperts>,
    /// The held combine (`token_combine_held`, or `token_combine_held_wide` where the release
    /// weighs each choice in f32), opened on a BF16 stream.
    held_combine: Option<Bound>,
    /// The held combine is `token_combine_held_summed` (doc 12 L3): the stack rounds its routed
    /// sum after every add (`moe.combine = bfloat16`) or scales the sum (`moe.route_scale =
    /// routed_sum`), and the call carries the two.
    held_summed: bool,
    /// The held BF16 passes on the grouped MMA (doc 12 L4, D243), at every row count: opened on
    /// a BF16 stream whose token-routed layers store BF16 experts, unless
    /// `SPARKFLASH_EXPERT_WALK=items` keeps the token passes.
    grouped: Option<sparkflash_ops::roles::GroupedTokenExperts>,
}

impl TokenRouteBodies {
    /// The passes that read `form`'s table, refused by name when the stack opened none.
    fn passes(&self, form: ExpertForm) -> Result<&TokenExperts, String> {
        match form {
            ExpertForm::Bf16 => self.bf16.as_ref(),
            ExpertForm::Fp8 => self.fp8.as_ref(),
            ExpertForm::Nvfp4 { .. } => None,
        }
        .ok_or_else(|| format!("a token route's {form:?} experts opened no token passes"))
    }
}

/// Why a routed layer takes the token route (D214), or `None` where a specialised route runs
/// its rule and its experts' form: the softmax route runs Qwen's recipe over NVFP4 experts under
/// the folded global or E4M3 ones under a BF16 tile grid, the noaux route GLM's biased sigmoid
/// choice over 128-tile E4M3 experts beside an ungated shared expert, and the scaled route
/// Inkling's scaled forms. The specialised routes are their releases' tuned walks; the token
/// route is the shared bodies' general one, the order D209 gives kernels: the body made for a
/// shape first, the general one for what it does not take.
fn token_route_reason(layer: usize, softmax: bool) -> Result<Option<String>, String> {
    use sparkflash_model::architecture::Score;
    use sparkflash_model::format::{NvFp4Wide, StoredFormat};
    if super::stated_block::routes_scaled(layer)? {
        return Ok(None);
    }
    let description = crate::plan::description();
    let values = description.values();
    let wiring = values.stated();
    let moe = layer_moe(layer)?;
    let format = super::routed_expert_format(layer)?;
    let tile = format.same_arithmetic(StoredFormat::FP8_E4M3_TILE_128)
        || format.same_arithmetic(StoredFormat::FP8_E4M3_TILE_128_BF16);
    let route = if softmax { "softmax" } else { "noaux" };
    let not = |what: &str| Ok(Some(format!("the {route} route runs a layer that {what}")));
    if softmax {
        for (holds, what) in [
            (
                wiring.unbiased_router,
                "selects on its scores alone (no selection_bias)",
            ),
            (
                values.norm_topk_prob,
                "renormalises its top-k weights (norm_topk_prob)",
            ),
            (
                values.route_scale == 1.0,
                "scales its weights by one (route_scale)",
            ),
            (
                wiring.shared_gate,
                "gates its shared expert by a sigmoid (moe.shared_gate)",
            ),
            (
                values.swiglu_limit == 0.0,
                "leaves its SwiGLU unclamped (swiglu_limit)",
            ),
        ] {
            if !holds {
                return not(what);
            }
        }
        let runs = if wiring.activation_tile != 0 {
            tile
        } else {
            (format.same_arithmetic(StoredFormat::NVFP4_FOLDED_16)
                && format.tensor_wide() == NvFp4Wide::Folded)
                || format.same_arithmetic(StoredFormat::FP8_E4M3_TILE_128_BF16)
        };
        if !runs {
            return Ok(Some(format!(
                "the softmax route runs NVFP4 or BF16-gridded E4M3 experts, and this layer stores {}",
                format.describe()
            )));
        }
        return Ok(None);
    }
    for (holds, what) in [
        (moe.score == Score::Sigmoid, "scores by a sigmoid"),
        (
            !wiring.unbiased_router,
            "adds a selection bias (selection_bias)",
        ),
        (
            !wiring.shared_gate,
            "leaves its shared expert ungated (no moe.shared_gate)",
        ),
    ] {
        if !holds {
            return not(what);
        }
    }
    if !tile {
        return Ok(Some(format!(
            "the noaux route runs 128-tile E4M3 experts, and this layer stores {}",
            format.describe()
        )));
    }
    Ok(None)
}

/// Layer `layer`'s routed experts as the description states them (a stage past the language
/// layers reads the first routed layer's).
fn layer_moe(layer: usize) -> Result<&'static sparkflash_model::architecture::Moe, String> {
    use sparkflash_model::architecture::Ffn;
    let architecture = crate::plan::description().plan().architecture();
    match architecture.layers.get(layer).map(|layer| &layer.ffn) {
        Some(Ffn::Moe(moe)) => Some(moe),
        Some(Ffn::Dense(_)) => None,
        None => architecture.first_moe(),
    }
    .ok_or_else(|| format!("stated layer {layer}: the description states no routed experts"))
}

/// A softmax route's expert form: which token expert passes read its table.
#[derive(Debug, Clone, Copy)]
pub(super) enum ExpertForm {
    /// NVFP4 packed nibbles and E4M3 group scales, with the `[experts][3]` folded weight globals
    /// (the language layers of Qwen3.8's NVFP4 release).
    Nvfp4 { globals: Deviceptr },
    /// E4M3 codes and the BF16 `[rows / 128][columns / 128]` inverse-scale grid (Qwen's FP8
    /// release, and the MTP stage of the NVFP4 one).
    Fp8,
    /// Plain BF16 rows with no scale (the table's scale entries are unread): a BF16 release's
    /// experts, which only the token route runs (D214).
    Bf16,
}

impl ExpertForm {
    /// The scale table the passes read beside the expert table (none for FP8, whose scales are
    /// the table's own grids).
    fn globals(self) -> Deviceptr {
        match self {
            Self::Nvfp4 { globals } => globals,
            Self::Fp8 | Self::Bf16 => Deviceptr(0),
        }
    }
}

/// A softmax-routed stack's expert bodies: the shared plan and token passes of each form its
/// layers store ([TokenExperts]) and the MoE combine, which sums the weighted partials with the
/// gated shared row in f32 ([Combine]).
pub(super) struct StatedExperts {
    pub(super) nvfp4: Option<TokenExperts>,
    pub(super) fp8: Option<TokenExperts>,
    pub(super) combine: Combine,
    /// The static activation rule's kernel (`epilogue_quantize_nvfp4_static_rows`), when a
    /// layer states the rule (doc 09 N3).
    pub(super) static_rule: Option<Bound>,
    /// A prompt chunk's held NVFP4 experts on the grouped MMA and the ones its down pass reads
    /// as every slot's routing weight, opened on the typed walk when a layer states the static
    /// rule and the profile's chunk takes bulk rows (`SPARKFLASH_EXPERT_WALK=items` keeps the
    /// token passes).
    pub(super) grouped: Option<(sparkflash_ops::roles::HeldGroupedExperts, Deviceptr)>,
    /// A prompt chunk's plain FP8 experts on the grouped MMA (D95, doc 11 C2), opened off the
    /// typed walk when a layer's softmax route stores E4M3 experts and the profile's chunk takes
    /// bulk rows (`SPARKFLASH_EXPERT_WALK=items` keeps the token passes).
    pub(super) fp8_grouped: Option<sparkflash_ops::roles::GroupedTokenExperts>,
    /// The token route's bodies, when a layer takes it (D214).
    pub(super) token: Option<TokenRouteBodies>,
}

impl StatedExperts {
    /// The passes that read `form`'s table, refused by name when the stack opened none.
    pub(super) fn passes(&self, form: ExpertForm) -> Result<&TokenExperts, String> {
        match form {
            ExpertForm::Nvfp4 { .. } => self.nvfp4.as_ref(),
            ExpertForm::Fp8 => self.fp8.as_ref(),
            ExpertForm::Bf16 => None,
        }
        .ok_or_else(|| format!("a softmax route's {form:?} experts opened no token passes"))
    }
}

#[derive(Debug, Clone, Copy)]
struct StatedLayer {
    block: StatedBlock,
    mixes: [SublayerMix; 2],
    mixer: MixerTensors,
    ffn: FfnTensors,
    /// The layer's PLE branch (doc 09 P2), when the layout names one at it.
    ple: Option<PleTensors>,
}

/// A PLE layer's tensors in the arena (doc 09 P2): the key (`[width, embed]`) and value
/// (`[dim, embed]`) projections, the key, query and convolution norms' BF16 gains (`[width]`)
/// and the BF16 depthwise convolution (`[width][taps]`). Every rank holds them whole: the branch
/// adds to the widened residual each rank keeps, so no rank sums another's.
#[derive(Debug, Clone, Copy)]
struct PleTensors {
    key: TiledMatrix,
    value: TiledMatrix,
    norm_key: Deviceptr,
    norm_query: Deviceptr,
    norm_conv: Deviceptr,
    conv: Deviceptr,
}

/// A PLE stack's device half (doc 09 P2): the branch's kernels and geometry, each PLE layer's
/// one table scale, and the pinned staging a pass's looked-up rows land in before the run's
/// stream copies them into a rows state's codes ([DeviceLayer::ple_set_rows]).
pub(super) struct StatedPle {
    kernels: PleKernels,
    pub(super) geometry: PleGeometry,
    /// Each PLE layer's table scale, in [super::rows::ple_layers] order, from the arena.
    pub(super) scales: Vec<f32>,
    /// `[layers][staging_rows][embed]` E4M3 codes, indexed by step row.
    pub(super) staging: HostMapped,
    pub(super) staging_rows: usize,
    /// Recorded on the run's stream after each copy out of the staging: a later write into rows
    /// a queued copy still reads waits for it.
    pub(super) fence: StreamEvent,
    /// The staging rows the copies queued since the last fence wait read.
    pub(super) dirty: RefCell<Vec<(usize, usize)>>,
    /// The rows each rows state's codes hold for the pass about to run, `(codes, row0, rows)`:
    /// a pass whose rows were not staged is refused by name, never run over stale codes.
    pub(super) staged: RefCell<Vec<(u64, usize, usize)>>,
    /// A bulk prompt's next chunk's rows, read on the prefill readers under the chunk before it,
    /// alternating between the two ([DeviceLayer::ple_submit]).
    pub(super) ahead: [PleAhead; 2],
}

/// One pinned buffer a bulk chunk's PLE rows land in ahead of the chunk, at rows 0.. of
/// [StatedPle::staging_rows] per layer, and the event recorded after its copy into the codes.
pub(super) struct PleAhead {
    pub(super) staging: HostMapped,
    pub(super) fence: StreamEvent,
}

/// A rows state's PLE rows: every PLE layer's looked-up codes for the state's rows, and a
/// [PLE_CHUNK]'s branch scratch.
#[derive(Debug, Clone, Copy)]
pub(super) struct StatedPleRows {
    /// `[layers][rows][embed]` E4M3.
    pub(super) codes: Deviceptr,
    pub(super) rows: usize,
    chunk: usize,
    scratch: PleRows,
}

/// The widths the rows a stated walk carves are sized by, on this rank.
#[derive(Debug, Clone, Copy)]
pub(super) struct Widths {
    /// The widest input a projection quantises.
    pub(super) columns: usize,
    /// A KDA projection's outputs (the stage its row copy places them from).
    pub(super) kda_part: usize,
    pub(super) experts: usize,
    pub(super) top_k: usize,
    /// A routed expert's intermediate rows on this rank.
    pub(super) routed_inter: usize,
    /// The widest MLP body that is not a routed expert's (dense or shared), on this rank.
    pub(super) mlp: usize,
}

/// A stated stack's device state: the shared bodies, each block's tensors in the arena (with
/// the few the bodies read in another type built here), and the widths its rows are carved by.
pub(super) struct StatedDevice {
    pub(super) residual: StatedResidual,
    pub(super) tiled: TiledProjection,
    pub(super) absorbed: Option<AbsorbedMla>,
    pub(super) indexer: Option<PooledIndexer>,
    pub(super) router: Router,
    /// `token_expert_gemv_e4m3_block`.
    pub(super) expert: Bound,
    /// The softmax route's expert bodies, opened when a layer routes by softmax.
    pub(super) experts: Option<StatedExperts>,
    /// `token_copy_rows`, `token_swiglu_held`, `token_combine_held`, `token_narrow_bf16` and
    /// `token_combine_held_bf16y`.
    pub(super) token: [Bound; 5],
    /// The bulk prefill's routed experts, opened when a stack with routed experts quantises its
    /// activations and the profile's chunk takes bulk rows.
    pub(super) grouped: Option<GroupedBulk>,
    layers: Vec<StatedLayer>,
    pub(super) widths: Widths,
    pub(super) quantise: bool,
    /// Whether the absorbed MLA latent cache stores E4M3 codes with 128-wide f32 block scales
    /// (the serving default; `attention.latent_cache = "f32"` selects f32).
    pub(super) e4m3_latent: bool,
    /// The PLE branch's device half, on a stack whose layout names PLE layers.
    pub(super) ple: Option<StatedPle>,
    /// The scaled experts' bodies, opened when a layer routes in a scaled form.
    pub(super) scaled: Option<sparkflash_ops::roles::ScaledExperts>,
    /// The logits' softcap (`logit_softcap`) and its epilogue, which also masks the padded ids
    /// past the unpadded vocabulary: the head then always scores every id.
    pub(super) head_cap: Option<(Bound, f32)>,
    /// The head's and the embedding's bodies at a hidden the rows family has no build for.
    pub(super) width_free: Option<WidthFree>,
    /// Dynamic VRAM expert cache + streaming DMA state when `runtime.expert_offload` is enabled.
    pub(super) expert_cache: Option<super::expert_cache::ExpertCache>,
    /// Single persistent dual-ended VRAM slab for single-stream staged inference.
    pub(super) phase_arena: std::cell::RefCell<Option<super::phase_arena::VramPhaseArena>>,
    /// Measured top-arena bytes consumed by opening `bulk_owned` `RowsState` in Prefill.
    prefill_bulk_bytes_hint: std::cell::Cell<usize>,
    allocations: Vec<Deviceptr>,
}

/// What a stated stack runs in place of the rows family's width-bound bodies, at a hidden the
/// family has no build for (`rows_family::is_built`): the rows bodies index a row at a compiled
/// stride, and on a stated walk only the LM head and the embedding gather are such bodies (every
/// block, mixer and the head's fold already run on the runtime-dimension images). The head is the
/// stack's own tiled projection over the head weight and the shared logit scores; the embedding is
/// the shared token body over the replicated table. A head stated in BF16 (`lm_head.logits`, N3)
/// takes these bodies at a built width too: the rows family's fused head-and-maxima body returns
/// f32 logits, and only the tiled projection holds the linear's BF16 output. At a built width with
/// f32 logits (the release's, GLM's) the rows bodies stay: nothing changes there.
#[derive(Debug, Clone, Copy)]
pub(super) struct WidthFree {
    /// `epilogue_widen_f32`: the BF16 rows the head reads, widened exactly to the projection's f32.
    widen: Bound,
    /// `epilogue_logit_softcap_scores`: each chunk's best score and entry (cap 0: none).
    scores: Bound,
    /// `token_embed`: a token's BF16 row widened to f32, a copy a stream.
    embed: Bound,
}

impl WidthFree {
    /// The bodies, or `None` at a width the rows family is built at whose head returns f32
    /// logits (`bf16_logits` false).
    ///
    /// # Errors
    /// An image this build does not embed, or a symbol it does not export.
    pub(super) fn open(
        cuda: &Cuda,
        hidden: usize,
        bf16_logits: bool,
    ) -> Result<Option<Self>, String> {
        if !crate::rows_family::head_is_width_free(hidden, bf16_logits) {
            return Ok(None);
        }
        let [widen, scores] = KernelTable {
            image: Image::RelativeStack,
            symbols: [
                sparkflash_ops::roles::RelativeAttention::WIDEN,
                ("epilogue_logit_softcap_scores", Precision::F32),
            ],
        }
        .load(cuda)?;
        let [embed] = sparkflash_ops::roles::Embed::TABLE.load(cuda)?;
        Ok(Some(Self {
            widen,
            scores,
            embed,
        }))
    }
}

/// A bulk chunk's routed experts (doc 08 §1.3, GLM's prefill lever): the grouped plan and E4M3
/// MMA over each expert's slots, and `ones`, the unit route the down projection writes each
/// slot's own row with. The BF16 hold then rounds the expert's output before the combine
/// multiplies it by the router's weight, the producer's order, as the token path does.
pub(super) struct GroupedBulk {
    pub(super) body: GroupedExperts,
    ones: Deviceptr,
    /// The slots `ones` covers: the profile's chunk times the top-k.
    slots: usize,
}

impl StatedDevice {
    /// Frees what the attach built (the arena's own tensors are the arena's).
    pub(super) fn release(self, cuda: &Cuda) {
        if let Some(cache) = self.expert_cache {
            cache.release(cuda);
        }
        if let Some(arena) = self.phase_arena.into_inner() {
            arena.release(cuda);
        }
        let refs: Vec<&Deviceptr> = self.allocations.iter().collect();
        cuda.free_buffers(&refs);
        if let Some(ple) = self.ple {
            cuda.free_host_mapped(&ple.staging);
            cuda.destroy_event(&ple.fence);
            for ahead in &ple.ahead {
                cuda.free_host_mapped(&ahead.staging);
                cuda.destroy_event(&ahead.fence);
            }
        }
    }
}

/// Whether the stated absorbed MLA latent cache stores E4M3 codes with f32 block scales
/// (`true`, the serving default) or unquantised f32 (`false`, the parity form). Chosen by the
/// profile's `attention.latent_cache` (`fp8` / `auto` / unset => E4M3; `f32` => f32), never as a
/// model fact in the layout.
pub(super) fn latent_cache_fp8_for(
    mode: Option<sparkflash_model::profile::LatentCacheMode>,
) -> bool {
    !matches!(mode, Some(sparkflash_model::profile::LatentCacheMode::F32))
}

/// The activation form the stated stack's tensor-core projections take: the profile's
/// `prefill.activation` when set, the release's default otherwise (FP8 for a release with dynamic
/// activations, the two-plane split for a BF16 one). `fp8` on a release without dynamic
/// activations is refused by [TiledProjection::open], never quietly turned into a split.
pub(super) fn tiled_activation(
    quantise: bool,
    mode: Option<sparkflash_model::profile::ActivationMode>,
) -> sparkflash_ops::tiled::TiledActivation {
    use sparkflash_model::profile::ActivationMode;
    use sparkflash_ops::tiled::TiledActivation;
    match mode {
        None => TiledProjection::default_activation(quantise),
        Some(ActivationMode::Fp8) => TiledActivation::Fp8,
        Some(ActivationMode::Split) => TiledActivation::Split,
        Some(ActivationMode::Bf16) => TiledActivation::Bf16,
    }
}

pub(super) fn latent_cache_fp8() -> bool {
    latent_cache_fp8_for(sparkflash_model::active_profile().attention.latent_cache)
}

/// One absorbed MLA block's lane region geometry, in bytes per position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct AbsorbedRegionPlan {
    pub(super) layer: usize,
    /// Bytes a position for the latent cache (`kv_lora_rank` for E4M3, `kv_lora_rank * 4` for f32).
    pub(super) latent_row_bytes: usize,
    /// Bytes a position for the E4M3 block scales, or `None` when the latent cache is f32.
    pub(super) scale_row_bytes: Option<usize>,
    /// `(key_row_bytes, pool)` when the layer owns a pooled indexer; `None` for a shared-indexer
    /// layer, which holds no keys, gates or pooled keys of its own.
    pub(super) indexer: Option<(usize, usize)>,
}

/// The lane region geometry of every absorbed MLA block in `description`, for E4M3 (`e4m3_latent`)
/// or f32 latent caching. Empty for a stack that states no absorbed block.
///
/// # Errors
/// A block that cannot say how it runs, or a stated stack with no absorbed latent.
pub(super) fn absorbed_regions_for(
    description: &crate::plan::Description,
    e4m3_latent: bool,
) -> Result<Vec<AbsorbedRegionPlan>, String> {
    if !description.values().stated().bf16_stream {
        return Ok(Vec::new());
    }
    let values = description.values();
    let pool = values.stated().index_pool.max(1);
    let mut out = Vec::new();
    for layer in 0..values.n_layers {
        let steps = description
            .block_steps(layer)
            .map_err(|error| format!("lanes: {error}"))?;
        let crate::plan::BlockSteps::Stated(StatedBlock {
            mixer: StatedMixer::Absorbed { own_indexer },
            ..
        }) = steps
        else {
            continue;
        };
        let latent = values
            .absorbed_latent
            .ok_or_else(|| {
                format!("lanes: absorbed block {layer} in a stack that states no absorbed latent")
            })?
            .kv_lora_rank;
        let latent_row_bytes = if e4m3_latent { latent } else { latent * 4 };
        let scale_row_bytes = e4m3_latent.then(|| latent.div_ceil(ACTIVATION_TILE) * 4);
        let indexer = own_indexer.then(|| (values.index_head_dim * 4, pool));
        out.push(AbsorbedRegionPlan {
            layer,
            latent_row_bytes,
            scale_row_bytes,
            indexer,
        });
    }
    Ok(out)
}

/// The active stack's absorbed MLA lane regions for the active profile's `attention.latent_cache`.
///
/// # Errors
/// As [absorbed_regions_for].
pub(super) fn absorbed_regions() -> Result<Vec<AbsorbedRegionPlan>, String> {
    if !crate::plan::stated_stack() {
        return Ok(Vec::new());
    }
    absorbed_regions_for(crate::plan::description(), latent_cache_fp8())
}

/// A tensor's arena slice by its claimed name.
pub(super) fn slice<'s>(
    arena: &'s sparkflash_device::arena::ResidentArena,
    name: &str,
) -> Result<&'s sparkflash_device::arena::ArenaSlice, String> {
    arena
        .slice(name)
        .ok_or_else(|| format!("stated: the arena holds no {name}"))
}

/// The rank's `[rows, columns]` matrix `name`: block-scaled E4M3 when the arena holds its
/// `.scale` (f32, one a 128 x 128 block), else BF16.
pub(super) fn matrix(
    arena: &sparkflash_device::arena::ResidentArena,
    name: &str,
    (rows, columns): (usize, usize),
) -> Result<TiledMatrix, String> {
    let weight = slice(arena, name)?;
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    match arena.slice(&format!("{stem}.scale")) {
        Some(scales) => {
            let blocks = rows.div_ceil(ACTIVATION_TILE) * columns.div_ceil(ACTIVATION_TILE);
            if weight.bytes != rows * columns || scales.bytes != blocks * 4 {
                return Err(format!(
                    "stated: {name} holds {} bytes and {} scale bytes, not a [{rows}, {columns}] E4M3 matrix with f32 128 x 128 block scales",
                    weight.bytes, scales.bytes
                ));
            }
            Ok(TiledMatrix::whole(
                weight.ptr,
                Some(scales.ptr),
                rows,
                columns,
            ))
        }
        None => {
            if weight.bytes != rows * columns * 2 {
                return Err(format!(
                    "stated: {name} holds {} bytes, not a [{rows}, {columns}] BF16 matrix",
                    weight.bytes
                ));
            }
            Ok(TiledMatrix::whole(weight.ptr, None, rows, columns))
        }
    }
}

/// The fewest weights a dense BF16 matrix has for [DenseCopies] to copy it: 16 MiB of BF16 rows.
/// The packed tensor-core tile reads 23% fewer bytes with three loads where the BF16 one has
/// one, and a row's escapes wait on its offsets; measured at three rows
/// (`measure_the_tiled_row_gemvs`), it is 5 to 16% quicker than the BF16 tile from 16 MiB up
/// and level or slower on the 2 to 4 MiB matrices (a shared expert's, a residual mixer's).
const DENSE_COPY_WEIGHTS: usize = 1 << 23;

/// The packed copies of a stated stack's dense BF16 matrices ([sparkflash_ops::packed]), in the
/// tiled layout beside the rows: what the tensor-core row GEMV reads at a decode step or a
/// verify, the BF16 rows' bits from three quarters of their bytes, where the step is bound by
/// those bytes. Every other body (the bulk tiles, a host read) keeps the BF16 rows.
///
/// A one-rank group takes the copies unless `SPARKFLASH_WEIGHT_FORM=checkpoint` says not to.
/// A tensor-parallel group never does, whatever the switch says to the arms that pack their own
/// rows: the copies are bytes on top (77% of the copied BF16 bytes a rank), a group's ranks were
/// sized without them, and no group was measured with them (D166). Nor does a run with the
/// decode tensor cores off, whose FMA tile reads the BF16 rows as fast.
pub(super) struct DenseCopies {
    set: sparkflash_ops::packed::PackedSet<sparkflash_ops::packed::Tiled>,
    kernels: Option<sparkflash_ops::packed::Kernels>,
    bf16_sources: Vec<(u64, usize)>,
    prefill_vram_slab: Option<(Deviceptr, bool)>,
    prefill_vram_map: std::collections::HashMap<u64, Deviceptr>,
}

impl DenseCopies {
    /// An empty set for a group of `world` ranks.
    ///
    /// # Errors
    /// A switch that names no form.
    pub(super) fn open(world: usize) -> Result<Self, String> {
        use sparkflash_ops::packed::{Form, PackedSet, Placement};
        let asked = Form::from_env()?;
        let tensor_cores = sparkflash_model::active_profile().decode.tensor_cores != Some(false);
        let form = if world == 1 && tensor_cores {
            asked
        } else {
            Form::Checkpoint
        };
        Ok(Self {
            set: PackedSet::new(form, Placement::Beside).tiled(),
            kernels: None,
            bf16_sources: Vec::new(),
            prefill_vram_slab: None,
            prefill_vram_map: std::collections::HashMap::new(),
        })
    }

    /// `matrix` with its packed copy, made (and checked against the BF16 rows) the first time
    /// the matrix is seen: a BF16 matrix of [DENSE_COPY_WEIGHTS] weights or more in a shape the
    /// form takes. Any other matrix comes back as it is.
    ///
    /// # Errors
    /// A driver failure, or a copy that does not unpack to the BF16 rows.
    pub(super) fn with_copy(
        &mut self,
        cuda: &Cuda,
        mut matrix: TiledMatrix,
    ) -> Result<TiledMatrix, String> {
        if !self.set.packs()
            || matrix.scales.is_some()
            || matrix.rows * matrix.columns < DENSE_COPY_WEIGHTS
            || !sparkflash_ops::packed::packable(matrix.rows, matrix.columns)
        {
            return Ok(matrix);
        }
        if self.set.get(matrix.weight).is_none() {
            let kernels = match self.kernels {
                Some(kernels) => kernels,
                None => *self
                    .kernels
                    .insert(sparkflash_ops::packed::Kernels::load(cuda)?),
            };
            self.set.pack(
                cuda,
                &kernels,
                &[(matrix.weight, matrix.rows, matrix.columns)],
                0,
            )?;
            if self.set.get(matrix.weight).is_some() {
                self.bf16_sources
                    .push((matrix.weight.0, matrix.rows * matrix.columns * 2));
            }
        }
        matrix.packed = self.copy_of(&matrix);
        Ok(matrix)
    }

    /// The planes of the copy made for `matrix`'s rows, if one was: the whole copy's columns
    /// and no more rows than it holds.
    pub(super) fn copy_of(&self, matrix: &TiledMatrix) -> Option<[u64; 4]> {
        if !self.prefill_vram_map.is_empty() {
            return None;
        }
        let copy = self.set.get(matrix.weight)?;
        copy.admits(matrix.rows, matrix.columns, Deviceptr(0))
            .ok()
            .map(|()| copy.tiled_planes())
    }

    /// Resolves `matrix` against the currently active phase (`prefill_vram_map` when BF16 prefill
    /// slab is loaded, or live `PackedSet` planes during Decode).
    pub(super) fn resolve(&self, mut matrix: TiledMatrix) -> TiledMatrix {
        if let Some(&vram_weight) = self.prefill_vram_map.get(&matrix.weight.0) {
            matrix.weight = vram_weight;
            matrix.packed = None;
        } else {
            matrix.packed = self.copy_of(&matrix);
        }
        matrix
    }

    fn prefill_slab_layout(&self) -> (usize, Vec<usize>) {
        let align = 16usize;
        let mut total = 0usize;
        let mut offsets = Vec::with_capacity(self.bf16_sources.len());
        for &(_, bytes) in &self.bf16_sources {
            total = total.next_multiple_of(align);
            offsets.push(total);
            total += bytes;
        }
        (total, offsets)
    }

    pub(super) fn prefill_slab_bytes(&self) -> usize {
        if !self.set.packs() || self.bf16_sources.is_empty() {
            0
        } else {
            self.prefill_slab_layout().0
        }
    }

    pub(super) fn packed_slab_bytes(&self) -> usize {
        if self.set.packs() {
            self.set.host_backup_bytes()
        } else {
            0
        }
    }

    pub(super) fn has_prefill_slab(&self) -> bool {
        self.prefill_vram_slab.is_some()
    }

    pub(super) fn offload_packed_to_host(&mut self, cuda: &Cuda) -> Result<(), String> {
        if !self.set.packs() {
            return Ok(());
        }
        cuda.synchronize()?;
        self.set.offload_to_host(cuda)
    }

    pub(super) fn detach_prefill_slab(&mut self, cuda: &Cuda) {
        if let Some((slab, owns_vram)) = self.prefill_vram_slab.take()
            && owns_vram
        {
            cuda.free_buffers(&[&slab]);
        }
        self.prefill_vram_map.clear();
    }

    fn swap_to_prefill_with(
        &mut self,
        cuda: &Cuda,
        alloc_slab: impl FnOnce(usize) -> Result<(Deviceptr, bool), String>,
    ) -> Result<(), String> {
        if !self.set.packs() || self.prefill_vram_slab.is_some() || self.bf16_sources.is_empty() {
            return Ok(());
        }
        cuda.synchronize()?;
        self.set.offload_to_host(cuda)?;
        let (total, offsets) = self.prefill_slab_layout();
        if total == 0 {
            return Ok(());
        }
        let (slab, owns_vram) = alloc_slab(total)?;
        let mut map = std::collections::HashMap::with_capacity(self.bf16_sources.len());
        for (&(host_ptr, bytes), offset) in self.bf16_sources.iter().zip(offsets) {
            let dst = slab.offset(offset);
            if let Err(err) = cuda.copy_dtod(&dst, &Deviceptr(host_ptr), bytes) {
                if owns_vram {
                    cuda.free_buffers(&[&slab]);
                }
                return Err(err);
            }
            map.insert(host_ptr, dst);
        }
        self.prefill_vram_slab = Some((slab, owns_vram));
        self.prefill_vram_map = map;
        Ok(())
    }

    /// Unloads packed Decode VRAM (stashing to pinned host RAM once) and stages packable BF16
    /// matrices into one contiguous prefill VRAM slab.
    pub(super) fn swap_to_prefill(&mut self, cuda: &Cuda) -> Result<(), String> {
        self.swap_to_prefill_with(cuda, |total| Ok((cuda.alloc(total, &mut 0)?, true)))
    }

    /// [`Self::swap_to_prefill`] backed by an already-allocated caller slab (`VramPhaseArena`).
    pub(super) fn swap_to_prefill_in_arena(
        &mut self,
        cuda: &Cuda,
        slab: Deviceptr,
        slab_bytes: usize,
    ) -> Result<(), String> {
        let needed = self.prefill_slab_bytes();
        if needed > slab_bytes {
            return Err(format!(
                "dense_copies: BF16 slab ({slab_bytes} bytes) is smaller than required {needed} bytes"
            ));
        }
        self.swap_to_prefill_with(cuda, |_| Ok((slab, false)))
    }

    /// Frees the prefill BF16 VRAM slab and restores packed Decode VRAM from pinned host backups.
    pub(super) fn swap_to_decode(&mut self, cuda: &Cuda) -> Result<(), String> {
        if !self.set.packs() {
            return Ok(());
        }
        cuda.synchronize()?;
        self.detach_prefill_slab(cuda);
        self.set.restore_from_host(cuda)
    }

    /// [`Self::swap_to_decode`] restoring `PackedSet` into one caller-owned slab (`VramPhaseArena`).
    pub(super) fn swap_to_decode_in_arena(
        &mut self,
        cuda: &Cuda,
        slab: Deviceptr,
        slab_bytes: usize,
    ) -> Result<(), String> {
        if !self.set.packs() {
            return Ok(());
        }
        cuda.synchronize()?;
        self.detach_prefill_slab(cuda);
        self.set.restore_into_slab(cuda, slab, slab_bytes)
    }

    /// One line for the boot log.
    pub(super) fn summary(&self) -> String {
        self.set.summary()
    }

    /// Frees the copies and any host backups or prefill slabs.
    pub(super) fn release(&mut self, cuda: &Cuda) {
        self.detach_prefill_slab(cuda);
        let held: Vec<Deviceptr> = self.set.allocations().collect();
        cuda.free_buffers(&held.iter().collect::<Vec<_>>());
        self.set.release_host_backups(cuda);
    }
}

/// A `kv_b` (`[heads (nope + value), latent]` values) in the absorbed attention's f32 layout
/// ([AbsorbedWeights::kv_b]): a head's key rows as stored, then its value rows transposed to
/// `[latent][value]`, as little-endian bytes.
pub(super) fn absorbed_kv_b_layout(decoded: &[f32], geometry: AbsorbedGeometry) -> Vec<u8> {
    let AbsorbedGeometry {
        heads,
        nope,
        value,
        latent,
        ..
    } = geometry;
    let mut laid = Vec::with_capacity(heads * (nope + value) * latent);
    for head in 0..heads {
        let first = head * (nope + value);
        laid.extend_from_slice(&decoded[first * latent..(first + nope) * latent]);
        for column in 0..latent {
            for row in 0..value {
                laid.push(decoded[(first + nope + row) * latent + column]);
            }
        }
    }
    laid.iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// The norm tail a sublayer (`attn` or `ffn`) reads its input through, one spelling for every
/// residual.
fn sublayer_norm(sub: &str) -> String {
    format!("{sub}_norm.weight")
}

/// A layer's claimed tensor name by its tail, refused by name when the block claims none.
pub(super) fn claim(layer: usize, tail: &str) -> Result<&'static str, String> {
    crate::plan::layer_claim_if(layer, tail)
        .ok_or_else(|| format!("stated: layer {layer} claims no tensor ending .{tail}"))
}

/// A global tensor's plan name (the head's `hc_head_*`), refused by name when the plan claims
/// none.
pub(super) fn named(name: &str) -> Result<&'static str, String> {
    crate::plan::description()
        .named_tensor(name)
        .map_err(|error| format!("stated: {error}"))
}

impl DeviceLayer<'_> {
    /// The low-rank connection `stem` names (`hc_attn` and `hc_ffn` of `layer`, or the head's
    /// `hc_head` when `layer` is `None`) over `hc` streams of `dim`: the gains, the bottleneck,
    /// whose width `down`'s rows state, and the injection rows a sublayer's connection holds.
    pub(super) fn stated_low_rank(
        &self,
        arena: &sparkflash_device::arena::ResidentArena,
        (layer, stem): (Option<usize>, &str),
        (hc, dim): (usize, usize),
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<LowRankMix, String> {
        let width = hc * dim;
        if crate::plan::description().values().stated().plain_residual {
            let norm = match (layer, stem) {
                (Some(layer), "hc_attn") => claim(layer, &sublayer_norm("attn"))?,
                (Some(layer), "hc_ffn") => claim(layer, &sublayer_norm("ffn"))?,
                (None, "hc_head") => named("norm.weight")?,
                // A draft stage's exit on a plain residual is its own final norm (Qwen3.6's
                // `mtp.norm`), as the stack's is the head's.
                (Some(layer), "hc_head") => claim(layer, "norm.weight")?,
                _ => {
                    return Err(format!(
                        "stated: {stem} is not a plain residual's sublayer or head connection"
                    ));
                }
            };
            if hc != 1 {
                return Err(format!(
                    "stated: a plain residual keeps one stream, and the stack states {hc}"
                ));
            }
            return Ok(LowRankMix {
                norm: self.stated_vector(arena, norm, (width, false), allocations)?,
                mix: None,
                inject: None,
                up_interleaved: None,
                lowrank: 0,
            });
        }
        let name = |tail: &str| {
            let tail = format!("{stem}_{tail}.weight");
            match layer {
                Some(layer) => claim(layer, &tail),
                None => named(&tail),
            }
        };
        let down_name = name("down")?;
        let down_bytes = slice(arena, down_name)?.bytes;
        let lowrank = down_bytes / (width * 2).max(1);
        if lowrank == 0 || down_bytes != lowrank * width * 2 {
            return Err(format!(
                "stated: {down_name} holds {down_bytes} bytes, not a BF16 bottleneck over {hc} \
                 streams of {dim}"
            ));
        }
        let widened = RefCell::new(Vec::new());
        let m =
            |name: &str, shape: (usize, usize)| self.stated_matrix(arena, name, shape, &widened);
        let up_name = name("up")?;
        let up = m(up_name, (width, lowrank))?;
        let up_interleaved = if hc == 4
            && up.scales.is_none()
            && std::env::var("SPARKFLASH_FUSED_MIX").ok().as_deref() != Some("0")
        {
            let mut stored = vec![0u8; width * lowrank * 2];
            self.cuda
                .copy_dtoh(&mut stored, &slice(arena, up_name)?.ptr)?;
            let row = lowrank * 2;
            let mut interleaved = vec![0u8; stored.len()];
            for stream in 0..hc {
                for column in 0..dim {
                    let from = (stream * dim + column) * row;
                    let to = (column * hc + stream) * row;
                    interleaved[to..to + row].copy_from_slice(&stored[from..from + row]);
                }
            }
            let ptr = self.stated_upload(&interleaved, allocations)?;
            Some(TiledMatrix::whole(ptr, None, width, lowrank))
        } else {
            None
        };
        let mix = LowRankMix {
            norm: self.stated_vector(arena, name("norm")?, (width, false), allocations)?,
            mix: Some((m(down_name, (lowrank, width))?, up)),
            up_interleaved,
            // A sublayer's connection injects its branch; the head's (the stack's, or a draft
            // stage's exit fold) folds alone.
            inject: match layer {
                Some(_) if stem != "hc_head" => Some(m(name("inject")?, (hc, width))?),
                _ => None,
            },
            lowrank,
        };
        allocations.extend(widened.into_inner());
        Ok(mix)
    }

    /// A vector of `count` values in the type its body reads: the arena's own slice when it
    /// holds that type; a BF16 tensor a body reads as f32 widened exactly here (and kept).
    /// Narrowing would change a stored value, so an f32 tensor a body reads as BF16 is refused.
    pub(super) fn stated_vector(
        &self,
        arena: &sparkflash_device::arena::ResidentArena,
        name: &str,
        (count, wide): (usize, bool),
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<Deviceptr, String> {
        let tensor = slice(arena, name)?;
        let element = if wide { 4 } else { 2 };
        if tensor.bytes == count * element {
            return Ok(tensor.ptr);
        }
        if wide && tensor.bytes == count * 2 {
            let mut bits = vec![0u8; count * 2];
            self.cuda.copy_dtoh(&mut bits, &tensor.ptr)?;
            let widened: Vec<u8> = bits
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|word| {
                    sparkflash_weights::quant::bf16_to_f32(u16::from_le_bytes([word[0], word[1]]))
                        .to_le_bytes()
                })
                .collect();
            return self.stated_upload(&widened, allocations);
        }
        Err(format!(
            "stated: {name} holds {} bytes, not {count} {} values",
            tensor.bytes,
            if wide {
                "f32 (or BF16 to widen)"
            } else {
                "BF16"
            }
        ))
    }

    /// A softmax-routed layer's route: its experts' `[experts][6]` table from the routed slices
    /// just attached, and the shared expert's sigmoid gate. NVFP4 experts also take the
    /// `[experts][3]` weight globals, the folded convention's weight factor
    /// ([NvFp4Wide::factor]), which the token passes fold into each group scale, as the crate's
    /// table does. 128-tile FP8 experts point each matrix at its BF16 inverse-scale grid, as the
    /// crate's FP8 table does.
    ///
    /// [NvFp4Wide::factor]: sparkflash_model::format::NvFp4Wide::factor
    fn stated_softmax_route(
        &self,
        arena: &sparkflash_device::arena::ResidentArena,
        bind: &crate::tp4_resident::DeviceBind,
        (layer, experts, inter): (usize, &[[crate::resident_weights::MatrixBind; 3]], usize),
        shared_inter: usize,
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<StatedRoute, String> {
        use sparkflash_model::format::{NvFp4Wide, StoredFormat};
        let format = super::routed_expert_format(layer)?;
        if shared_inter == 0 {
            return Err(
                "the softmax route sums a gated shared expert, and this layer has none".to_owned(),
            );
        }
        let shared_gate = |allocations: &mut Vec<Deviceptr>| {
            let widened = RefCell::new(Vec::new());
            let gate = self.stated_matrix(
                arena,
                claim(layer, "ffn.shared_gate.weight")?,
                (1, self.dim),
                &widened,
            )?;
            allocations.extend(widened.into_inner());
            Ok::<_, String>(gate)
        };
        // A release that quantises its FP8 linears' inputs at run time (D127): the experts are
        // the 128-tile E4M3 ones the quantising bodies read, with the scale grid in either
        // stored type (the tables widen a BF16 one exactly).
        if crate::plan::description().values().stated().activation_tile != 0 {
            let tile = format.same_arithmetic(StoredFormat::FP8_E4M3_TILE_128)
                || format.same_arithmetic(StoredFormat::FP8_E4M3_TILE_128_BF16);
            if !tile {
                return Err(format!(
                    "the softmax route under run-time activation tiles runs E4M3 experts with a \
                     128 x 128 tile scale, and this layer stores {}",
                    format.describe()
                ));
            }
            if crate::plan::description()
                .values()
                .expert_activation_at(layer)
                .is_some()
            {
                return Err(
                    "the softmax route's tiled experts quantise their inputs on the stated \
                     tiles, and this layer also states an activation rule of its own"
                        .to_owned(),
                );
            }
            return Ok(StatedRoute::SoftmaxTiled {
                tables: self.tiled_expert_tables((layer, experts, inter), allocations)?,
                shared_gate: shared_gate(allocations)?,
                inter,
            });
        }
        let nvfp4 = format.same_arithmetic(StoredFormat::NVFP4_FOLDED_16)
            && format.tensor_wide() == NvFp4Wide::Folded;
        if !nvfp4 && !format.same_arithmetic(StoredFormat::FP8_E4M3_TILE_128_BF16) {
            return Err(format!(
                "the softmax route's experts run NVFP4 with the folded weight global or E4M3 \
                 with a BF16 128 x 128 tile scale on wide inputs, and this layer stores {}",
                format.describe()
            ));
        }
        // The release's activation rule on the experts' inputs: the static NVFP4 rule (N3) runs
        // on the typed walk, with each projection's calibrated input scale, the second of the
        // folded pair (NvFp4Wide::leaves).
        let typed = crate::plan::description().values().stated().bf16_stream;
        let rule = crate::plan::description()
            .values()
            .expert_activation_at(layer);
        let static_rule = match rule {
            None => false,
            Some(sparkflash_model::format::ActivationRule::Nvfp4Static) if nvfp4 && typed => true,
            Some(rule) => {
                return Err(format!(
                    "the softmax route's experts read the {} activation rule on the typed walk \
                     over NVFP4 experts under the folded global; this layer's experts are {} on \
                     a {} walk",
                    rule.name(),
                    format.describe(),
                    if typed { "typed" } else { "crate-arithmetic" }
                ));
            }
        };
        // Each matrix's input scale over the layer's experts (gate, up, down), and its pointer.
        let mut input_scales: [Option<(u32, Deviceptr)>; 3] = [None; 3];
        let mut table = Vec::with_capacity(experts.len() * 6 * 8);
        let mut globals = Vec::with_capacity(experts.len() * 3 * 4);
        for (expert, matrices) in experts.iter().enumerate() {
            for (bound, matrix) in matrices.iter().zip([
                crate::resident_weights::Matrix::Gate,
                crate::resident_weights::Matrix::Up,
                crate::resident_weights::Matrix::Down,
            ]) {
                table.extend(bound.weight.0.to_le_bytes());
                table.extend(bound.scales.0.to_le_bytes());
                if !nvfp4 {
                    continue;
                }
                let (values, pair) = super::routed_wide_pair(
                    self.cuda,
                    &bind.moe,
                    (layer, expert, matrix),
                    format.tensor_wide(),
                )?
                .ok_or("the folded convention stores its weight global")?;
                globals.extend(
                    format
                        .tensor_wide()
                        .factor(values[0], values[1])
                        .to_le_bytes(),
                );
                if static_rule {
                    let slot = &mut input_scales[matrix as usize];
                    match *slot {
                        None => *slot = Some((values[1].to_bits(), pair[1])),
                        Some((bits, _)) if bits == values[1].to_bits() => {}
                        Some((bits, _)) => {
                            return Err(format!(
                                "the static activation rule quantises a row once for every \
                                 expert of a layer under one input scale a projection; expert \
                                 {expert}'s {matrix:?} input scale is {}, expert 0's {}",
                                values[1],
                                f32::from_bits(bits)
                            ));
                        }
                    }
                }
            }
        }
        let inputs = match input_scales {
            _ if !static_rule => None,
            [Some((gate, gate_ptr)), Some((up, _)), Some((_, down_ptr))] => {
                if gate != up {
                    return Err(format!(
                        "the static activation rule quantises the gate's and the up's shared \
                         input once, and this layer calibrates them apart ({} and {})",
                        f32::from_bits(gate),
                        f32::from_bits(up)
                    ));
                }
                Some((gate_ptr, down_ptr))
            }
            _ => return Err("the static activation rule found a layer with no experts".to_owned()),
        };
        let form = if nvfp4 {
            ExpertForm::Nvfp4 {
                globals: self.stated_upload(&globals, allocations)?,
            }
        } else {
            ExpertForm::Fp8
        };
        Ok(StatedRoute::Softmax {
            table: self.stated_upload(&table, allocations)?,
            form,
            shared_gate: shared_gate(allocations)?,
            inter,
            inputs,
        })
    }

    /// A token-routed layer's route (D214): its experts' `[experts][6]` table from the routed
    /// slices just attached, its selection bias and its shared expert's gate where the release
    /// states them, and its rule.
    fn stated_token_route(
        &self,
        arena: &sparkflash_device::arena::ResidentArena,
        (layer, experts, inter): (usize, &[[crate::resident_weights::MatrixBind; 3]], usize),
        shared_inter: usize,
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<StatedRoute, String> {
        use sparkflash_model::architecture::Activation;
        use sparkflash_model::format::StoredFormat;
        let moe = layer_moe(layer)?;
        let values = crate::plan::description().values();
        // The passes read the experts' inputs wide: a release that quantises them (at run time
        // on stated tiles, or by a calibrated rule of the layer's) runs on the routes made for it.
        if values.stated().activation_tile != 0 {
            return Err(format!(
                "the token route's passes read their inputs wide, and this release quantises \
                 them at run time on {}-value tiles",
                values.stated().activation_tile
            ));
        }
        if values.expert_activation_at(layer).is_some() {
            return Err(
                "the token route's passes read their inputs wide, and this layer states an \
                 activation rule for its experts"
                    .to_owned(),
            );
        }
        if let Some(limit) = moe.group_limit {
            return Err(format!(
                "the token route picks over every expert, and this layer picks from {} of {} \
                 expert groups",
                limit.kept, limit.groups
            ));
        }
        if moe.activation != Activation::Silu {
            return Err(format!(
                "the token route's passes run a SwiGLU, and this layer's experts run {:?}",
                moe.activation
            ));
        }
        let format = super::routed_expert_format(layer)?;
        let form = if format.same_arithmetic(StoredFormat::BF16) {
            ExpertForm::Bf16
        } else if format.same_arithmetic(StoredFormat::FP8_E4M3_TILE_128_BF16) {
            ExpertForm::Fp8
        } else {
            return Err(format!(
                "the token route's passes read BF16 experts or E4M3 ones under a BF16 128 x 128 \
                 tile grid, and this layer stores {}",
                format.describe()
            ));
        };
        // The passes read whole loads of each form (`kernels/token_experts_sm121.cu`): a width
        // they would skip is refused here, not launched to a row of zeros.
        let (columns, rows) = match form {
            ExpertForm::Bf16 => (8, 8),
            _ => (16, 128),
        };
        if !self.dim.is_multiple_of(columns) || inter == 0 || !inter.is_multiple_of(rows) {
            return Err(format!(
                "the token route's {form:?} passes read a hidden width in multiples of {columns} \
                 and an expert width in multiples of {rows}, and this layer is {} by {inter}",
                self.dim
            ));
        }
        let shared_gate = if moe.shared_gated {
            if shared_inter == 0 {
                return Err(
                    "the layer gates a shared expert, and it states none to gate".to_owned(),
                );
            }
            let widened = RefCell::new(Vec::new());
            let gate = self.stated_matrix(
                arena,
                claim(layer, "ffn.shared_gate.weight")?,
                (1, self.dim),
                &widened,
            )?;
            allocations.extend(widened.into_inner());
            Some(gate)
        } else {
            None
        };
        let bias = if moe.selection_bias {
            Some(self.stated_vector(
                arena,
                claim(layer, "ffn.gate.bias")?,
                (self.routed_geometry.experts, true),
                allocations,
            )?)
        } else {
            None
        };
        let mut table = Vec::with_capacity(experts.len() * 6 * 8);
        for matrices in experts {
            for bound in matrices {
                table.extend(bound.weight.0.to_le_bytes());
                table.extend(bound.scales.0.to_le_bytes());
            }
        }
        // A stack that scales the routed sum leaves each weight unscaled (the host's rule).
        let scaling = moe.routed_scaling as f32;
        let (scaling, sum_scale) = if crate::plan::description()
            .values()
            .stated()
            .scale_routed_sum
        {
            (1.0, scaling)
        } else {
            (scaling, 1.0)
        };
        Ok(StatedRoute::Token {
            table: self.stated_upload(&table, allocations)?,
            form,
            bias,
            shared_gate,
            inter,
            rule: TokenRule {
                score: sparkflash_ops::moe::router_score(moe.score),
                renormalise: moe.norm_topk,
                scaling,
                sum_scale,
                clamp: moe.clamp.map(|clamp| clamp as f32),
            },
        })
    }

    /// The held grouped experts a typed softmax route's prompt chunks take (doc 09 N3), when
    /// `wanted` (the typed walk, a layer under the static rule, NVFP4 experts) and the profile's
    /// chunk takes bulk rows: `None` under `SPARKFLASH_EXPERT_WALK=items`, refused by name under
    /// `check` (the route has no item walk to compare with; `token-experts-typed-gate` holds both
    /// walks to the host) and where a layer's experts are a shape the tiles do not cover.
    fn open_held_grouped(
        &self,
        cuda: &Cuda,
        layers: &[StatedLayer],
        wanted: bool,
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<Option<(sparkflash_ops::roles::HeldGroupedExperts, Deviceptr)>, String> {
        use sparkflash_ops::roles::{EXPERT_WALK_ENV, ExpertWalk, HeldGroupedExperts};
        if !wanted || prefill_chunk() <= super::rows::R_MAX {
            return Ok(None);
        }
        match ExpertWalk::from_env()? {
            ExpertWalk::Items => return Ok(None),
            ExpertWalk::Check => {
                return Err(format!(
                    "{EXPERT_WALK_ENV}=check compares the scaled experts' two walks; the softmax \
                     route's prompt walk is held to the host by token-experts-typed-gate (take mma \
                     or items)"
                ));
            }
            // The held grouped walk has one MMA form: planes names it as well.
            ExpertWalk::Mma | ExpertWalk::Planes => {}
        }
        let geometry = self.routed_geometry;
        for (layer, stated) in layers.iter().enumerate() {
            if let FfnTensors::Moe {
                route:
                    StatedRoute::Softmax {
                        form: ExpertForm::Nvfp4 { .. },
                        inter,
                        ..
                    },
                ..
            } = stated.ffn
                && !HeldGroupedExperts::fits(self.dim, inter, geometry.experts)
            {
                return Err(format!(
                    "stated layer {layer}: the held grouped experts' tiles do not cover hidden \
                     {}, intermediate {inter} and {} experts; {EXPERT_WALK_ENV}=items walks a \
                     prompt on the token passes",
                    self.dim, geometry.experts
                ));
            }
        }
        let ones: Vec<u8> = std::iter::repeat_n(1.0f32.to_le_bytes(), geometry.top_k.max(1))
            .flatten()
            .collect();
        Ok(Some((
            HeldGroupedExperts::open(cuda)?,
            self.stated_upload(&ones, allocations)?,
        )))
    }

    /// The token passes' `form` on the grouped MMA, when `wanted`: the plain FP8 experts a
    /// softmax route's prompt chunks take (D95), where the profile's chunk takes bulk rows, or
    /// the held BF16 experts a token route takes at every row count (doc 12 L4, D243). `None`
    /// under `SPARKFLASH_EXPERT_WALK=items`, refused by name under `check` (that compares the
    /// scaled experts' walks) and where a layer's experts are a shape the tile does not cover.
    fn open_grouped(
        &self,
        cuda: &Cuda,
        layers: &[StatedLayer],
        form: sparkflash_ops::roles::GroupedTokenForm,
        wanted: bool,
    ) -> Result<Option<sparkflash_ops::roles::GroupedTokenExperts>, String> {
        use sparkflash_ops::roles::{
            EXPERT_WALK_ENV, ExpertWalk, GroupedTokenExperts, GroupedTokenForm,
        };
        if !wanted || (form == GroupedTokenForm::Fp8 && prefill_chunk() <= super::rows::R_MAX) {
            return Ok(None);
        }
        match ExpertWalk::from_env()? {
            ExpertWalk::Items => return Ok(None),
            ExpertWalk::Check => {
                return Err(format!(
                    "{EXPERT_WALK_ENV}=check compares the scaled experts' two walks; the {form:?} \
                     grouped walk has one MMA form (take mma or items)"
                ));
            }
            ExpertWalk::Mma | ExpertWalk::Planes => {}
        }
        let geometry = self.routed_geometry;
        // A held BF16 layer the tile does not cover keeps the token passes, which take any
        // width (D243): the walk is the engine's choice of body, not a request's.
        let (mut covered, mut narrow) = (0usize, Vec::new());
        for (layer, stated) in layers.iter().enumerate() {
            let inter = match (form, stated.ffn) {
                (
                    GroupedTokenForm::Fp8,
                    FfnTensors::Moe {
                        route:
                            StatedRoute::Softmax {
                                form: ExpertForm::Fp8,
                                inter,
                                ..
                            },
                        ..
                    },
                )
                | (
                    GroupedTokenForm::Bf16Held,
                    FfnTensors::Moe {
                        route:
                            StatedRoute::Token {
                                form: ExpertForm::Bf16,
                                inter,
                                ..
                            },
                        ..
                    },
                ) => inter,
                _ => continue,
            };
            let fits = GroupedTokenExperts::fits(form, self.dim, inter, geometry.experts);
            if form == GroupedTokenForm::Bf16Held {
                if fits {
                    covered += 1;
                } else {
                    narrow.push((layer, inter));
                }
                continue;
            }
            if !fits {
                return Err(format!(
                    "stated layer {layer}: the grouped {form:?} experts' tile does not cover \
                     hidden {}, intermediate {inter} and {} experts; {EXPERT_WALK_ENV}=items \
                     walks them on the token passes",
                    self.dim, geometry.experts
                ));
            }
        }
        if let Some(&(first, inter)) = narrow.first() {
            eprintln!(
                "[stated] held BF16 experts (D243): {} layer(s) from layer {first} keep the token \
                 passes: the grouped tile takes hidden {} and expert widths in steps of 32, and \
                 layer {first}'s is {inter}",
                narrow.len(),
                self.dim
            );
        }
        if form == GroupedTokenForm::Bf16Held && covered == 0 {
            return Ok(None);
        }
        Ok(Some(GroupedTokenExperts::open(cuda, form)?))
    }

    /// Registers one layer's host-resident 128-tile E4M3 experts for dynamic VRAM caching.
    fn offloaded_tiled_registration(
        &self,
        host_slices: &std::collections::HashMap<u64, (usize, usize)>,
        layer: usize,
        experts: &[[crate::resident_weights::MatrixBind; 3]],
        inter: usize,
    ) -> Result<super::expert_cache::LayerRegistration, String> {
        let dim = self.dim;
        let values = crate::plan::description().values();
        let format = super::routed_expert_format(layer)?;
        let bf16_scales = format
            .same_arithmetic(sparkflash_model::format::StoredFormat::FP8_E4M3_TILE_128_BF16);
        let gate_rows = if values.stated().interleaved_gate_up {
            2 * inter
        } else {
            inter
        };
        let shapes = [(gate_rows, dim), (inter, dim), (dim, inter)];
        let blocks = |(rows, columns): (usize, usize)| {
            rows.div_ceil(ACTIVATION_TILE) * columns.div_ceil(ACTIVATION_TILE)
        };
        let mut weight_slices = Vec::with_capacity(experts.len());
        let mut scale_data = Vec::with_capacity(experts.len());
        for (expert_id, pair) in experts.iter().enumerate() {
            let mut w_pair = [super::expert_cache::HostWeightSlice {
                host_ptr: 0,
                bytes: 0,
            }; 3];
            let mut s_pair: [Vec<u8>; 3] = Default::default();
            for (m, (bound, &shape)) in pair.iter().zip(&shapes).enumerate() {
                if bound.weight.0 != 0 {
                    let &(host_ptr, bytes) = host_slices.get(&bound.weight.0).ok_or_else(|| {
                        format!(
                            "expert_offload: layer {layer} expert {expert_id} matrix {m} is not in host-mapped memory"
                        )
                    })?;
                    w_pair[m] = super::expert_cache::HostWeightSlice { host_ptr, bytes };
                }
                if bound.scales.0 != 0 {
                    let &(host_ptr, bytes) = host_slices.get(&bound.scales.0).ok_or_else(|| {
                        format!(
                            "expert_offload: layer {layer} expert {expert_id} scale {m} is not in host-mapped memory"
                        )
                    })?;
                    let count = blocks(shape);
                    if bf16_scales {
                        if bytes < count * 2 {
                            return Err(format!(
                                "expert_offload: layer {layer} expert {expert_id} scale {m} holds {bytes} B, expected >= {} B",
                                count * 2
                            ));
                        }
                        // SAFETY: `host_ptr` points into the live pinned host-mapped arena slab.
                        let raw = unsafe {
                            std::slice::from_raw_parts(host_ptr as *const u8, count * 2)
                        };
                        s_pair[m] = raw
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .flat_map(|w| {
                                sparkflash_weights::quant::bf16_to_f32(u16::from_le_bytes([
                                    w[0], w[1],
                                ]))
                                .to_le_bytes()
                            })
                            .collect();
                    } else {
                        if bytes < count * 4 {
                            return Err(format!(
                                "expert_offload: layer {layer} expert {expert_id} scale {m} holds {bytes} B, expected >= {} B",
                                count * 4
                            ));
                        }
                        // SAFETY: `host_ptr` points into the live pinned host-mapped arena slab.
                        let raw = unsafe {
                            std::slice::from_raw_parts(host_ptr as *const u8, count * 4)
                        };
                        s_pair[m] = raw.to_vec();
                    }
                }
            }
            weight_slices.push(w_pair);
            scale_data.push(s_pair);
        }
        Ok(super::expert_cache::LayerRegistration {
            layer,
            weight_slices,
            scale_data,
        })
    }

    /// A layer's 128-tile E4M3 experts as the expert GEMV and the grouped tile read them: the
    /// gate's, the up's and the down's `[experts][2]` (weight, scales) tables.
    ///
    /// The bodies read f32 block scales: a layer that stores its experts' 128 x 128 scales as
    /// BF16 has them widened once, exactly, into one allocation the tables point into (as
    /// [Self::stated_matrix] widens a matrix's). Read raw, two BF16 scales made one f32 and the
    /// rows past the stored grid's half scaled by whatever followed it.
    fn tiled_expert_tables(
        &self,
        (layer, experts, inter): (usize, &[[crate::resident_weights::MatrixBind; 3]], usize),
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<[Deviceptr; 3], String> {
        let dim = self.dim;
        let values = crate::plan::description().values();
        let format = super::routed_expert_format(layer)?;
        let binds: Vec<[crate::resident_weights::MatrixBind; 3]> = if format
            .same_arithmetic(sparkflash_model::format::StoredFormat::FP8_E4M3_TILE_128_BF16)
        {
            let gate_rows = if values.stated().interleaved_gate_up {
                2 * inter
            } else {
                inter
            };
            let shapes = [(gate_rows, dim), (inter, dim), (dim, inter)];
            let blocks = |(rows, columns): (usize, usize)| {
                rows.div_ceil(ACTIVATION_TILE) * columns.div_ceil(ACTIVATION_TILE)
            };
            let mut wide = Vec::new();
            let mut offsets = Vec::with_capacity(experts.len() * 3);
            for pair in experts {
                for (bound, &shape) in pair.iter().zip(&shapes) {
                    offsets.push(wide.len());
                    if bound.scales.0 != 0 {
                        wide.extend(self.widened_block_scales(bound.scales, blocks(shape))?);
                    }
                }
            }
            let base = self.stated_upload(&wide, allocations)?;
            experts
                .iter()
                .zip(offsets.as_chunks::<3>().0.iter())
                .map(|(pair, offsets)| {
                    std::array::from_fn(|index| {
                        let mut bound = pair[index];
                        if bound.scales.0 != 0 {
                            bound.scales = base.offset(offsets[index]);
                        }
                        bound
                    })
                })
                .collect()
        } else {
            experts.to_vec()
        };
        let mut tables = [Deviceptr(0); 3];
        for (index, table) in tables.iter_mut().enumerate() {
            let words: Vec<u8> = binds
                .iter()
                .flat_map(|pair| {
                    let bind = pair[index];
                    [bind.weight.0, bind.scales.0]
                })
                .flat_map(u64::to_le_bytes)
                .collect();
            *table = self.stated_upload(&words, allocations)?;
        }
        Ok(tables)
    }

    /// The draft stage's routed experts on this rank, bound from the arena by the stage's own
    /// claims, and the rows each holds (its run of whole tiles, which the slice states).
    fn stage_experts(
        &self,
        arena: &sparkflash_device::arena::ResidentArena,
        stage: usize,
        count: usize,
    ) -> Result<(Vec<[crate::resident_weights::MatrixBind; 3]>, usize), String> {
        let dim = self.dim;
        let mut inter = None;
        let mut experts = Vec::with_capacity(count);
        for expert in 0..count {
            let mut pair = [crate::resident_weights::MatrixBind {
                weight: Deviceptr(0),
                scales: Deviceptr(0),
            }; 3];
            for (bound, leaf) in pair.iter_mut().zip(["w1", "w3", "w2"]) {
                let tail = format!("ffn.experts.{expert}.{leaf}.weight");
                let weight = slice(arena, claim(stage, &tail)?)?;
                let scale = slice(arena, crate::plan::layer_scale_claim(stage, &tail))?;
                // One E4M3 byte an element: the gate and up hold [rows, dim], the down [dim, rows].
                let rows = weight.bytes / dim.max(1);
                if rows == 0 || rows * dim != weight.bytes || *inter.get_or_insert(rows) != rows {
                    return Err(format!(
                        "the draft stage's expert {expert} {leaf} holds {} bytes, not one E4M3 \
                         share of {dim} by the stage's {} rows",
                        weight.bytes,
                        inter.unwrap_or(rows)
                    ));
                }
                *bound = crate::resident_weights::MatrixBind {
                    weight: weight.ptr,
                    scales: scale.ptr,
                };
            }
            experts.push(pair);
        }
        let inter = inter.ok_or("the draft stage holds no routed experts")?;
        Ok((experts, inter))
    }

    pub(super) fn stated_upload(
        &self,
        bytes: &[u8],
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<Deviceptr, String> {
        let ptr = self.cuda.alloc(bytes.len().max(4), &mut 0)?;
        allocations.push(ptr);
        self.cuda.copy_htod(&ptr, bytes)?;
        Ok(ptr)
    }

    /// The rank's `[rows, columns]` matrix `name` as [matrix] reads it, where a block-scaled
    /// E4M3 matrix may store its 128 x 128 block scales as BF16 (two bytes a block, the only
    /// two-byte scale a layout states): those are widened once to the f32 the tiled body reads,
    /// into `widened`. BF16 to f32 is exact, so the projection's arithmetic is the stored scales'.
    pub(super) fn stated_matrix(
        &self,
        arena: &sparkflash_device::arena::ResidentArena,
        name: &str,
        (rows, columns): (usize, usize),
        widened: &RefCell<Vec<Deviceptr>>,
    ) -> Result<TiledMatrix, String> {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let blocks = rows.div_ceil(ACTIVATION_TILE) * columns.div_ceil(ACTIVATION_TILE);
        let Some(scales) = arena
            .slice(&format!("{stem}.scale"))
            .filter(|scales| scales.bytes == blocks * 2)
        else {
            return self.matrix(arena, name, (rows, columns));
        };
        let weight = slice(arena, name)?;
        if weight.bytes != rows * columns {
            return Err(format!(
                "stated: {name} holds {} bytes and BF16 block scales, not a [{rows}, {columns}] E4M3 matrix",
                weight.bytes
            ));
        }
        let wide = self.widened_block_scales(scales.ptr, blocks)?;
        let ptr = self.stated_upload(&wide, &mut widened.borrow_mut())?;
        Ok(TiledMatrix::whole(weight.ptr, Some(ptr), rows, columns))
    }

    /// The rank's matrix `name` ([matrix]) with its packed copy where the stack takes one
    /// ([DenseCopies]): what a body's row projections read.
    pub(super) fn matrix(
        &self,
        arena: &sparkflash_device::arena::ResidentArena,
        name: &str,
        shape: (usize, usize),
    ) -> Result<TiledMatrix, String> {
        self.dense
            .borrow_mut()
            .with_copy(self.cuda, matrix(arena, name, shape)?)
    }

    /// `blocks` 128 x 128 block scales stored as BF16 at `scales`, widened to the f32 the E4M3
    /// bodies read. BF16 to f32 is exact, so a projection's arithmetic stays the stored scales'.
    fn widened_block_scales(&self, scales: Deviceptr, blocks: usize) -> Result<Vec<u8>, String> {
        let mut stored = vec![0u8; blocks * 2];
        self.cuda.copy_dtoh(&mut stored, &scales)?;
        Ok(stored
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|bits| {
                f32::from_bits(u32::from(u16::from_le_bytes([bits[0], bits[1]])) << 16)
                    .to_le_bytes()
            })
            .collect())
    }

    /// The rank's `kv_b` (`[heads (nope + value), latent]`, BF16 or block-scaled E4M3) widened
    /// to f32 in the absorbed attention's layout: a head's key rows as stored, then its value
    /// rows transposed to `[latent][value]` ([AbsorbedWeights::kv_b]).
    pub(super) fn stated_kv_b(
        &self,
        arena: &sparkflash_device::arena::ResidentArena,
        name: &str,
        geometry: AbsorbedGeometry,
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<(Deviceptr, Option<(Deviceptr, Deviceptr)>), String> {
        let AbsorbedGeometry {
            heads,
            nope,
            value,
            latent,
            ..
        } = geometry;
        let rows = heads * (nope + value);
        let stored = matrix(arena, name, (rows, latent))?;
        let mut bf16_pair = None;
        let decoded: Vec<f32> = match stored.scales {
            None => {
                let mut bits = vec![0u8; rows * latent * 2];
                self.cuda.copy_dtoh(&mut bits, &stored.weight)?;
                // A4: transpose each head's [nope][latent] BF16 key rows to [latent][nope] BF16
                // for sparse_mla_heads_bf16_mma when latent == 512 and value is 128-aligned.
                if latent == 512 && value.is_multiple_of(128) {
                    let mut key_t = vec![0u8; heads * latent * nope * 2];
                    for head in 0..heads {
                        let first = head * (nope + value);
                        for k in 0..nope {
                            for col in 0..latent {
                                let src = ((first + k) * latent + col) * 2;
                                let dst = ((head * latent + col) * nope + k) * 2;
                                key_t[dst] = bits[src];
                                key_t[dst + 1] = bits[src + 1];
                            }
                        }
                    }
                    let key_t_dev = self.stated_upload(&key_t, allocations)?;
                    bf16_pair = Some((stored.weight, key_t_dev));
                }
                bits.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|word| {
                        sparkflash_weights::quant::bf16_to_f32(u16::from_le_bytes([
                            word[0], word[1],
                        ]))
                    })
                    .collect()
            }
            Some(scales) => {
                let mut codes = vec![0u8; rows * latent];
                self.cuda.copy_dtoh(&mut codes, &stored.weight)?;
                let blocks = latent.div_ceil(ACTIVATION_TILE);
                let mut scale_bytes = vec![0u8; rows.div_ceil(ACTIVATION_TILE) * blocks * 4];
                self.cuda.copy_dtoh(&mut scale_bytes, &scales)?;
                let scale = |row: usize, column: usize| {
                    let at = ((row / ACTIVATION_TILE) * blocks + column / ACTIVATION_TILE) * 4;
                    f32::from_le_bytes([
                        scale_bytes[at],
                        scale_bytes[at + 1],
                        scale_bytes[at + 2],
                        scale_bytes[at + 3],
                    ])
                };
                codes
                    .iter()
                    .enumerate()
                    .map(|(at, &code)| {
                        sparkflash_weights::quant::f8e4m3_to_f32(code)
                            * scale(at / latent, at % latent)
                    })
                    .collect()
            }
        };
        let bytes = absorbed_kv_b_layout(&decoded, geometry);
        Ok((self.stated_upload(&bytes, allocations)?, bf16_pair))
    }

    /// Opens a stated stack's device state from the arena: the shared bodies at the producer's
    /// types and each block's tensors. The routed experts are the bind's rank slices
    /// ([Self::attach_routed]), which must be attached first.
    ///
    /// # Errors
    /// A wiring the walk does not run, a tensor the arena does not hold in the shape and type
    /// the bodies read, or a kernel that does not load, each by name.
    pub(super) fn attach_stated(
        &mut self,
        arena: &sparkflash_device::arena::ResidentArena,
        bind: &crate::tp4_resident::DeviceBind,
    ) -> Result<(), String> {
        if self.stated.is_some() {
            return Err("stated: attached twice".to_owned());
        }
        // Block scales stored as BF16, widened for the tiled body ([Self::stated_matrix]).
        let widened = RefCell::new(Vec::new());
        let description = crate::plan::description();
        let values = description.values();
        let wiring = values.stated();
        // The low-rank gated residual folds through its own connection and keeps the producer's
        // f32 stream (the description refuses it beside the manifold fold or stream). The plain
        // residual is its one-stream case: each sublayer reads the stream through its own norm.
        let low_rank = wiring.low_rank_mixer();
        // The block-attention residual (Inkling's) keeps its own f32 stream and folds through
        // its own entry; its attach refuses what it does not run ([Self::attach_block_stack]).
        let block_stack = values.block_residual.is_some();
        // A plain residual norms each sublayer's input with the stack's own gains; the mix
        // through a bottleneck keeps its zero-centred ones ([LowRankMixer::with_gains]).
        if wiring.low_rank && !wiring.zero_centred {
            return Err(
                "stated: the low-rank mixer norms with zero-centred gains (`1 + w`), and this \
                 layout states plain ones"
                    .to_owned(),
            );
        }
        for (on, what) in [
            (
                wiring.own_mix || wiring.plain_residual,
                "each sublayer collapses with its own mix (own_mix)",
            ),
            (
                wiring.mean_fold || low_rank,
                "the head folds the copies by their mean (mean_fold)",
            ),
            (
                wiring.bf16_stream || low_rank,
                "the stream holds BF16 values (bf16_stream)",
            ),
        ] {
            if !on && !block_stack {
                return Err(format!(
                    "stated: the device walk runs a stack where {what}, and this layout states otherwise"
                ));
            }
        }
        if wiring.activation_tile != 0 && wiring.activation_tile != ACTIVATION_TILE {
            return Err(format!(
                "stated: activations quantised on {}-wide tiles; the tiled body quantises {ACTIVATION_TILE}-wide ones",
                wiring.activation_tile
            ));
        }
        let quantise = wiring.activation_tile != 0;
        // The router the description's score names: the softmax top-k (Qwen's) runs on the
        // shared token router and the NVFP4 token experts, any other score on the noaux choice
        // and the block-scaled expert GEMV (GLM's).
        let softmax = values.score_func == "softmax";
        // A layer the softmax or noaux route does not run takes the token route
        // ([token_route_reason], D214); the scaled route's own facts are its attach's.
        let cuda = self.cuda;
        let world = self.routed_geometry.world;
        let dim = self.dim;
        let hc = values.hc_mult;
        let expert_offload = sparkflash_model::active_profile()
            .runtime
            .expert_offload
            .unwrap_or(false);
        let host_slices: std::collections::HashMap<u64, (usize, usize)> = if expert_offload {
            arena
                .slices()
                .values()
                .filter_map(|s| s.host_ptr.map(|h| (s.ptr.0, (h, s.bytes))))
                .collect()
        } else {
            std::collections::HashMap::new()
        };
        let mut expert_regs: Vec<super::expert_cache::LayerRegistration> = Vec::new();
        let manifold = if low_rank || block_stack {
            None
        } else {
            Some(ManifoldMixer::open(
                cuda,
                sparkflash_weights::mhc::HcGeometry {
                    hc_mult: hc,
                    dim,
                    hc_sinkhorn_iters: values.hc_sinkhorn_iters as _,
                    hc_eps: values.hc_eps as f32,
                    norm_eps: values.norm_eps as f32,
                },
                Precision::Bf16,
            )?)
        };
        let tiled = TiledProjection::open(
            cuda,
            quantise,
            tiled_activation(
                quantise,
                sparkflash_model::active_profile().prefill.activation,
            ),
        )?;
        let split = |what: &str, count: usize| {
            if count.is_multiple_of(world) {
                Ok(count / world)
            } else {
                Err(format!(
                    "stated: {count} {what} do not split over {world} ranks"
                ))
            }
        };
        let absorbed_geometry = match values.absorbed_latent {
            Some(latent) => Some(AbsorbedGeometry {
                heads: split("query heads", values.n_heads)?,
                nope: values.head_dim,
                value: latent.v_head_dim,
                latent: latent.kv_lora_rank,
                q_lora: values.q_lora_rank,
            }),
            None => None,
        };
        let pooled_geometry = PooledGeometry {
            heads: values.index_n_heads,
            head_dim: values.index_head_dim,
            pool: wiring.index_pool,
            topk: values.index_topk,
            always_select_tail: wiring.index_tail,
        };
        let [router] = if softmax {
            KernelTable {
                image: Image::TokenExperts,
                symbols: [("token_router", Precision::Bf16)],
            }
            .load(cuda)?
        } else {
            KernelTable {
                image: Image::Decode,
                symbols: [("token_noaux_router", Precision::F32)],
            }
            .load(cuda)?
        };
        let [expert] = KernelTable {
            image: Image::Decode,
            symbols: [("token_expert_gemv_e4m3_block", Precision::Fp8E4M3)],
        }
        .load(cuda)?;
        let token = KernelTable {
            image: Image::Token,
            symbols: [
                ("token_copy_rows", Precision::F32),
                ("token_swiglu_held", Precision::Bf16),
                ("token_combine_held", Precision::Bf16),
                ("token_narrow_bf16", Precision::Bf16),
                ("token_combine_held_bf16y", Precision::Bf16),
            ],
        }
        .load(cuda)?;
        let geometry = self.routed_geometry;
        // The shared experts' rows at the width the release states for them
        // (`shared_expert_intermediate_size`, which a Qwen-style release sets apart from a routed
        // expert's; otherwise a routed expert's).
        let shared_inter = split(
            "shared-expert rows",
            crate::plan::description()
                .plan()
                .architecture()
                .first_moe()
                .map_or(0, |moe| moe.shared_intermediate * moe.shared_experts),
        )?;
        let dense_inter = split("dense-MLP rows", values.dense_inter_dim)?;
        let kda = super::rows::recurrent_geometry()?;
        let mut allocations = Vec::new();
        let residual = match manifold {
            Some(mixer) => StatedResidual::Manifold(mixer),
            None if block_stack => {
                StatedResidual::Block(self.attach_block_stack(arena, &mut allocations)?)
            }
            None => {
                let head =
                    self.stated_low_rank(arena, (None, "hc_head"), (hc, dim), &mut allocations)?;
                StatedResidual::LowRank {
                    mixer: LowRankMixer::open(
                        cuda,
                        LowRankGeometry {
                            streams: hc,
                            hidden: dim,
                            lowrank: head.lowrank,
                            norm_eps: values.norm_eps as f32,
                        },
                        // A stated BF16 stream (N3) holds the producer's types in the mix.
                        wiring.bf16_stream,
                    )?
                    // The stack's gains, and on a BF16 stream whose norm multiplies the
                    // input-typed row the normalised row rounded before its gain.
                    .with_gains(
                        wiring.zero_centred,
                        wiring.bf16_stream && !wiring.wide_norm_product,
                    )?,
                    head,
                }
            }
        };
        let mut layers = Vec::with_capacity(values.n_layers);
        // The routed layers that take the token route, and why (D214).
        let mut token_layers: Vec<(usize, String)> = Vec::new();
        let mut any_absorbed = false;
        let mut any_indexer = false;
        let mut columns = (hc * dim).max(dim);
        let mut routed_inter = geometry.local_inter;
        // A stated draft stage (Qwen's MTP, doc 09 D1) attaches as one more layer past the
        // language blocks, claimed under its own index and run as the block it copies.
        let stage = super::stated_draft::grouped_draft_stage();
        if let Some((at, _)) = stage
            && at != values.n_layers
        {
            return Err(format!(
                "stated: the draft stage is block {at}, and the walk holds it right after the \
                 {} language blocks",
                values.n_layers
            ));
        }
        for layer in 0..values.n_layers + usize::from(stage.is_some()) {
            let what = |error: String| format!("stated layer {layer}: {error}");
            let block = match stage.filter(|_| layer == values.n_layers) {
                Some((_, block)) => block,
                None => match description.block_steps(layer).map_err(what)? {
                    crate::plan::BlockSteps::Stated(block) => *block,
                    other => {
                        return Err(format!(
                            "stated layer {layer}: a stated stack's block runs {other:?}"
                        ));
                    }
                },
            };
            let mixes = (2 + hc) * hc;
            let mix = |sub: &str, norm: &str, allocations: &mut Vec<Deviceptr>| {
                Ok::<_, String>(Mix {
                    projection: self.stated_matrix(
                        arena,
                        claim(layer, &format!("hc_{sub}_fn"))?,
                        (mixes, hc * dim),
                        &widened,
                    )?,
                    scale: self.stated_vector(
                        arena,
                        claim(layer, &format!("hc_{sub}_scale"))?,
                        (3, true),
                        allocations,
                    )?,
                    base: self.stated_vector(
                        arena,
                        claim(layer, &format!("hc_{sub}_base"))?,
                        (mixes, true),
                        allocations,
                    )?,
                    norm: self.stated_vector(
                        arena,
                        claim(layer, norm)?,
                        (dim, false),
                        allocations,
                    )?,
                })
            };
            let mixes = match &residual {
                StatedResidual::Manifold(_) => [
                    SublayerMix::Manifold(
                        mix("attn", &sublayer_norm("attn"), &mut allocations).map_err(what)?,
                    ),
                    SublayerMix::Manifold(
                        mix("ffn", &sublayer_norm("ffn"), &mut allocations).map_err(what)?,
                    ),
                ],
                StatedResidual::LowRank { head, .. } => {
                    let mut low = |stem: &str| {
                        let connection = self
                            .stated_low_rank(
                                arena,
                                (Some(layer), stem),
                                (hc, dim),
                                &mut allocations,
                            )
                            .map_err(what)?;
                        if connection.lowrank != head.lowrank {
                            return Err(what(format!(
                                "{stem}'s bottleneck is {} wide and the head's {}; the stack's \
                                 connections share one width",
                                connection.lowrank, head.lowrank
                            )));
                        }
                        Ok(SublayerMix::LowRank(connection))
                    };
                    [low("hc_attn")?, low("hc_ffn")?]
                }
                StatedResidual::Block(_) => {
                    let full = matches!(block.mixer, StatedMixer::Relative { windowed: false });
                    let [attention, ffn] = self
                        .attach_block_entries(arena, layer, full, &mut allocations)
                        .map_err(what)?;
                    [SublayerMix::Block(attention), SublayerMix::Block(ffn)]
                }
            };
            let mixer = match block.mixer {
                StatedMixer::Relative { windowed } => {
                    if !matches!(residual, StatedResidual::Block(_)) {
                        return Err(format!(
                            "stated layer {layer}: the device walk runs relative attention on the \
                             block-attention residual, and this stack states another"
                        ));
                    }
                    let relative = self
                        .attach_relative(arena, layer, windowed, &mut allocations)
                        .map_err(what)?;
                    columns = columns.max(relative.o.columns);
                    MixerTensors::Relative(relative)
                }
                StatedMixer::Kda => {
                    let geometry = kda.ok_or_else(|| {
                        format!("stated layer {layer}: a KDA block in a stack with no KDA geometry")
                    })?;
                    let names = sparkflash_engine::tensor::KDA_TENSORS;
                    let (width, part, heads, low, taps) = (
                        geometry.value_width(),
                        geometry.key_width(),
                        geometry.heads,
                        geometry.key_dim,
                        geometry.taps,
                    );
                    let m = |tail: &str, shape: (usize, usize)| {
                        self.stated_matrix(arena, claim(layer, tail)?, shape, &widened)
                            .map_err(what)
                    };
                    let vector =
                        |tail: &str, shape: (usize, bool), allocations: &mut Vec<Deviceptr>| {
                            self.stated_vector(arena, claim(layer, tail)?, shape, allocations)
                                .map_err(what)
                        };
                    columns = columns.max(width).max(low);
                    MixerTensors::Kda(KdaTensors {
                        qkv: [
                            m(names.qkv[0], (part, dim))?,
                            m(names.qkv[1], (part, dim))?,
                            m(names.qkv[2], (width, dim))?,
                        ],
                        forget: (
                            m(names.forget[0], (low, dim))?,
                            m(names.forget[1], (width, low))?,
                        ),
                        gate: (
                            m(names.gate[0], (low, dim))?,
                            m(names.gate[1], (width, low))?,
                        ),
                        b: m(names.b, (heads, dim))?,
                        out: m(names.out, (dim, width))?,
                        conv: [
                            vector(names.conv[0], (part * taps, false), &mut allocations)?,
                            vector(names.conv[1], (part * taps, false), &mut allocations)?,
                            vector(names.conv[2], (width * taps, false), &mut allocations)?,
                        ],
                        decay: (
                            vector(names.a_log, (heads, true), &mut allocations)?,
                            vector(names.dt_bias, (width, true), &mut allocations)?,
                        ),
                        norm: vector(names.norm, (geometry.value_dim, false), &mut allocations)?,
                    })
                }
                StatedMixer::Gdn => {
                    // The stated walk sums every mixer's rows over the ranks, so a Gated DeltaNet
                    // stated whole (every rank every head) would be summed world times.
                    if world > 1 && !super::rows::gdn_split()? {
                        return Err(format!(
                            "stated layer {layer}: the Gated DeltaNet is stated whole at {world} ranks; the stated walk sums its rows, so it runs split by heads"
                        ));
                    }
                    let geometry = kda.ok_or_else(|| {
                        format!(
                            "stated layer {layer}: a Gated DeltaNet block in a stack with no recurrent geometry"
                        )
                    })?;
                    let names = sparkflash_engine::tensor::GDN_TENSORS;
                    let (conv, value, heads) = (
                        geometry.conv_width(),
                        geometry.value_width(),
                        geometry.heads,
                    );
                    let m = |tail: &str, shape: (usize, usize)| {
                        self.stated_matrix(arena, claim(layer, tail)?, shape, &widened)
                            .map_err(what)
                    };
                    let vector =
                        |tail: &str, shape: (usize, bool), allocations: &mut Vec<Deviceptr>| {
                            self.stated_vector(arena, claim(layer, tail)?, shape, allocations)
                                .map_err(what)
                        };
                    columns = columns.max(value);
                    MixerTensors::Gdn(GdnTensors {
                        qkv: m(names.qkv, (conv, dim))?,
                        z: m(names.z, (value, dim))?,
                        b: m(names.b, (heads, dim))?,
                        a: m(names.a, (heads, dim))?,
                        out: m(names.out, (dim, value))?,
                        conv: vector(names.conv, (conv * geometry.taps, false), &mut allocations)?,
                        decay: (
                            vector(names.a_log, (heads, false), &mut allocations)?,
                            vector(names.dt_bias, (heads, false), &mut allocations)?,
                        ),
                        norm: vector(names.norm, (geometry.value_dim, false), &mut allocations)?,
                    })
                }
                StatedMixer::Gqa { indexed } => {
                    // Each block takes its own geometry: a sliding layer's heads differ (doc 12
                    // G1).
                    let shape = self.grouped_shape_at(layer)?;
                    let geometry = values.grouped_geometry(layer).ok_or_else(|| {
                        format!("stated layer {layer}: a grouped-query block and no geometry")
                    })?;
                    let names = sparkflash_engine::tensor::GQA_TENSORS;
                    let (query, kv) = (shape.query_width(), shape.kv_width());
                    let m = |tail: &str, shape: (usize, usize)| {
                        self.stated_matrix(arena, claim(layer, tail)?, shape, &widened)
                            .map_err(what)
                    };
                    let norms = if geometry.qk_norm == Some(true) {
                        let mut norm = |tail: &str| {
                            self.stated_vector(
                                arena,
                                claim(layer, tail)?,
                                (shape.head_dim, false),
                                &mut allocations,
                            )
                            .map_err(what)
                        };
                        (Some(norm(names.q_norm)?), Some(norm(names.k_norm)?))
                    } else {
                        (None, None)
                    };
                    columns = columns.max(query);
                    let index = if indexed {
                        let index = super::rows::mean_pool_geometry()?.ok_or_else(|| {
                            format!(
                                "stated layer {layer}: a sparse grouped-query block and no indexer geometry"
                            )
                        })?;
                        let mut gains = |tail: &str| {
                            self.stated_vector(
                                arena,
                                claim(layer, tail)?,
                                (index.head_dim, false),
                                &mut allocations,
                            )
                            .map_err(what)
                        };
                        let gains = (gains(names.index_q_norm)?, gains(names.index_k_norm)?);
                        Some((m(names.index_qk, (index.row_width(), dim))?, gains))
                    } else {
                        None
                    };
                    MixerTensors::Gqa(GqaTensors {
                        q: m(names.q, (if shape.gated { 2 * query } else { query }, dim))?,
                        k: m(names.k, (kv, dim))?,
                        v: m(names.v, (kv, dim))?,
                        o: m(names.o, (dim, query))?,
                        g: match shape.own_gate {
                            Some(_) => Some(m(names.g, (shape.gate_width(), dim))?),
                            None => None,
                        },
                        norms,
                        index,
                    })
                }
                StatedMixer::Absorbed { own_indexer } => {
                    any_absorbed = true;
                    let geometry = absorbed_geometry.ok_or_else(|| {
                        format!(
                            "stated layer {layer}: an absorbed block in a stack that states no absorbed latent"
                        )
                    })?;
                    let AbsorbedGeometry {
                        heads,
                        nope,
                        value,
                        latent,
                        q_lora,
                    } = geometry;
                    let m = |tail: &str, shape: (usize, usize)| {
                        self.stated_matrix(arena, claim(layer, tail)?, shape, &widened)
                            .map_err(what)
                    };
                    columns = columns.max(q_lora).max(heads * value);
                    let indexer = if own_indexer {
                        any_indexer = true;
                        let PooledGeometry {
                            heads,
                            head_dim,
                            pool,
                            ..
                        } = pooled_geometry;
                        let vector =
                            |tail: &str, shape: (usize, bool), allocations: &mut Vec<Deviceptr>| {
                                self.stated_vector(arena, claim(layer, tail)?, shape, allocations)
                                    .map_err(what)
                            };
                        Some(IndexerTensors {
                            keys: m("attn.indexer.wk.weight", (head_dim, dim))?,
                            gates: m("attn.indexer.kpool_gate", (head_dim, dim))?,
                            head_weights: m("attn.indexer.weights_proj.weight", (heads, dim))?,
                            queries: m("attn.indexer.wq_b.weight", (heads * head_dim, q_lora))?,
                            key_norm: (
                                vector(
                                    "attn.indexer.k_norm.weight",
                                    (head_dim, false),
                                    &mut allocations,
                                )?,
                                vector(
                                    "attn.indexer.k_norm.bias",
                                    (head_dim, false),
                                    &mut allocations,
                                )?,
                            ),
                            ape: vector(
                                "attn.indexer.kpool_ape",
                                (pool * head_dim, false),
                                &mut allocations,
                            )?,
                        })
                    } else {
                        None
                    };
                    let (kv_b, kv_b_bf16) = self
                        .stated_kv_b(
                            arena,
                            claim(layer, "attn.wkv_b.weight")?,
                            geometry,
                            &mut allocations,
                        )
                        .map_err(what)?;
                    MixerTensors::Absorbed(AbsorbedTensors {
                        q_a: m("attn.wq_a.weight", (q_lora, dim))?,
                        kv_a: m("attn.wkv.weight", (latent, dim))?,
                        q_b: m("attn.wq_b.weight", (heads * nope, q_lora))?,
                        out: m("attn.wo.weight", (dim, heads * value))?,
                        norms: (
                            self.stated_vector(
                                arena,
                                claim(layer, "attn.q_norm.weight")?,
                                (q_lora, false),
                                &mut allocations,
                            )
                            .map_err(what)?,
                            self.stated_vector(
                                arena,
                                claim(layer, "attn.kv_norm.weight")?,
                                (latent, false),
                                &mut allocations,
                            )
                            .map_err(what)?,
                        ),
                        kv_b,
                        kv_b_bf16,
                        indexer,
                    })
                }
            };
            let m = |tail: &str, shape: (usize, usize)| {
                self.stated_matrix(arena, claim(layer, tail)?, shape, &widened)
                    .map_err(what)
            };
            let mlp = |segment: &str, inter: usize| {
                Ok::<_, String>(Mlp {
                    gate: m(&format!("{segment}.w1.weight"), (inter, dim))?,
                    up: m(&format!("{segment}.w3.weight"), (inter, dim))?,
                    down: m(&format!("{segment}.w2.weight"), (dim, inter))?,
                })
            };
            let ffn = match block.ffn {
                StatedFfn::Dense => {
                    columns = columns.max(dense_inter);
                    FfnTensors::Dense(mlp("ffn", dense_inter)?)
                }
                StatedFfn::Moe => {
                    // The stage's experts are its own claims: the routed attach binds the
                    // language blocks' alone.
                    let staged = if layer == values.n_layers {
                        Some(
                            self.stage_experts(arena, layer, geometry.experts)
                                .map_err(what)?,
                        )
                    } else {
                        None
                    };
                    let inter = match &staged {
                        Some((_, inter)) => *inter,
                        None => super::routed_launch_inter(&geometry, layer).map_err(what)?,
                    };
                    routed_inter = routed_inter.max(inter);
                    columns = columns.max(shared_inter).max(inter);
                    let experts = match &staged {
                        Some((experts, _)) => experts.as_slice(),
                        None => self
                            .routed
                            .as_ref()
                            .and_then(|routed| routed.get(layer))
                            .ok_or_else(|| {
                                format!("stated layer {layer}: no routed experts were attached")
                            })?,
                    };
                    let token = token_route_reason(layer, softmax).map_err(what)?;
                    if expert_offload && !(token.is_none() && softmax && quantise) {
                        return Err(what(
                            "expert_offload currently supports SoftmaxTiled (dynamic-quantized FP8 softmax MoE) layers only"
                                .to_owned(),
                        ));
                    }
                    let route = if let Some(reason) = token {
                        token_layers.push((layer, reason));
                        self.stated_token_route(
                            arena,
                            (layer, experts, inter),
                            shared_inter,
                            &mut allocations,
                        )
                        .map_err(what)?
                    } else if softmax {
                        if expert_offload {
                            let reg = self
                                .offloaded_tiled_registration(&host_slices, layer, experts, inter)
                                .map_err(what)?;
                            expert_regs.push(reg);
                            let widened_gate = RefCell::new(Vec::new());
                            let shared_gate = self
                                .stated_matrix(
                                    arena,
                                    claim(layer, "ffn.shared_gate.weight").map_err(what)?,
                                    (1, self.dim),
                                    &widened_gate,
                                )
                                .map_err(what)?;
                            allocations.extend(widened_gate.into_inner());
                            StatedRoute::SoftmaxTiled {
                                tables: [Deviceptr(0); 3],
                                shared_gate,
                                inter,
                            }
                        } else {
                            self.stated_softmax_route(
                                arena,
                                bind,
                                (layer, experts, inter),
                                shared_inter,
                                &mut allocations,
                            )
                            .map_err(what)?
                        }
                    } else if super::stated_block::routes_scaled(layer).map_err(what)? {
                        if shared_inter != 0 {
                            return Err(what(
                                "the scaled route sums no shared expert, and this layer states one"
                                    .to_owned(),
                            ));
                        }
                        self.attach_scaled_route(
                            arena,
                            bind,
                            (layer, experts, inter),
                            &mut allocations,
                        )
                        .map_err(what)?
                    } else {
                        let tables = self
                            .tiled_expert_tables((layer, experts, inter), &mut allocations)
                            .map_err(what)?;
                        StatedRoute::Noaux {
                            bias: self
                                .stated_vector(
                                    arena,
                                    claim(layer, "ffn.gate.bias")?,
                                    (geometry.experts, true),
                                    &mut allocations,
                                )
                                .map_err(what)?,
                            tables,
                            widths: None,
                        }
                    };
                    FfnTensors::Moe {
                        router: m("ffn.gate.weight", (geometry.experts, dim))?,
                        route,
                        shared: if shared_inter == 0 {
                            None
                        } else {
                            Some(mlp("ffn.shared_experts", shared_inter)?)
                        },
                    }
                }
            };
            let ple = match values.ple.as_ref() {
                Some(stack) if stack.layers.contains(&layer) => {
                    let names = sparkflash_engine::tensor::PLE_TENSORS;
                    let (width, embed) = (hc * dim, stack.embed_dim);
                    let m = |tail: &str, shape: (usize, usize)| {
                        self.stated_matrix(arena, claim(layer, tail)?, shape, &widened)
                            .map_err(what)
                    };
                    let gains = |tail: &str, count: usize, allocations: &mut Vec<Deviceptr>| {
                        self.stated_vector(arena, claim(layer, tail)?, (count, false), allocations)
                            .map_err(what)
                    };
                    columns = columns.max(embed);
                    Some(PleTensors {
                        key: m(names.key_proj, (width, embed))?,
                        value: m(names.value_proj, (dim, embed))?,
                        norm_key: gains(names.norm_key, width, &mut allocations)?,
                        norm_query: gains(names.norm_query, width, &mut allocations)?,
                        norm_conv: gains(names.norm_conv, width, &mut allocations)?,
                        conv: gains(names.conv, width * stack.conv_kernel, &mut allocations)?,
                    })
                }
                _ => None,
            };
            layers.push(StatedLayer {
                block,
                mixes,
                mixer,
                ffn,
                ple,
            });
        }
        let absorbed = match absorbed_geometry.filter(|_| any_absorbed) {
            Some(geometry) => Some(AbsorbedMla::open(cuda, geometry, Precision::Bf16)?),
            None => None,
        };
        let indexer = if any_indexer {
            Some(PooledIndexer::open(cuda, pooled_geometry, Precision::Bf16)?)
        } else {
            None
        };
        let any_moe = layers
            .iter()
            .any(|layer| matches!(layer.ffn, FfnTensors::Moe { .. }));
        let any_token = !token_layers.is_empty();
        if let Some((first, reason)) = token_layers.first() {
            eprintln!(
                "[stated] token route (D214): {} routed layer(s) from layer {first}: {reason}",
                token_layers.len()
            );
        }
        let experts = if (softmax || any_token) && any_moe {
            // One reservation stages the widest row either pass reads (the shared token rule).
            let stage = sparkflash_ops::moe::token::stage_bytes(dim, routed_inter)?;
            let staged = |symbol: &'static str, precision: Precision| {
                Bound::shared(
                    cuda,
                    Image::TokenExperts,
                    Image::TokenExperts.bytes(),
                    symbol,
                    precision,
                    stage,
                )
            };
            let [plan] = KernelTable {
                image: Image::MoePlan,
                symbols: [("moe_plan", Precision::Bf16)],
            }
            .load(cuda)?;
            let [combine] = Combine::TABLE.load(cuda)?;
            // Each form a layer stores opens its passes once.
            let stores = |nvfp4: bool| {
                layers.iter().any(|layer| {
                    matches!(
                        layer.ffn,
                        FfnTensors::Moe {
                            route: StatedRoute::Softmax { form, .. },
                            ..
                        } if matches!(form, ExpertForm::Nvfp4 { .. }) == nvfp4
                    )
                })
            };
            // The forms' bodies are the token experts' own table (NVFP4's, then FP8's); a typed
            // walk's are the held forms (doc 09 N3), the draft stage's FP8 experts included.
            let [nvfp4_plain, fp8_plain, _, nvfp4_held, fp8_held, _] = TokenExperts::FORMS;
            let (nvfp4_form, fp8_form) = if values.stated().bf16_stream {
                (nvfp4_held, fp8_held)
            } else {
                (nvfp4_plain, fp8_plain)
            };
            let any_static = layers.iter().any(|layer| {
                matches!(
                    layer.ffn,
                    FfnTensors::Moe {
                        route: StatedRoute::Softmax {
                            inputs: Some(_),
                            ..
                        },
                        ..
                    }
                )
            });
            let passes = |(gate_up, _, down, _, _): (
                &'static str,
                Option<&'static str>,
                &'static str,
                bool,
                bool,
            ),
                          precision: Precision| {
                TokenExperts::new(
                    plan,
                    staged(gate_up, precision)?,
                    None,
                    staged(down, precision)?,
                )
            };
            Some(StatedExperts {
                nvfp4: if stores(true) {
                    Some(passes(nvfp4_form, Precision::NvFp4)?)
                } else {
                    None
                },
                fp8: if stores(false) {
                    Some(passes(fp8_form, Precision::Fp8E4M3)?)
                } else {
                    None
                },
                combine: Combine::new(combine)?,
                static_rule: if any_static {
                    let [kernel] = sparkflash_ops::roles::StaticInputs::TABLE.load(cuda)?;
                    Some(kernel)
                } else {
                    None
                },
                grouped: self.open_held_grouped(
                    cuda,
                    &layers,
                    values.stated().bf16_stream && any_static && stores(true),
                    &mut allocations,
                )?,
                fp8_grouped: self.open_grouped(
                    cuda,
                    &layers,
                    sparkflash_ops::roles::GroupedTokenForm::Fp8,
                    !values.stated().bf16_stream && stores(false),
                )?,
                token: if any_token {
                    // Each form a token-routed layer stores opens its passes once, with the
                    // clamped gate/up where a layer clamps.
                    let token_forms = |bf16: bool| {
                        let mut stored = (false, false);
                        for layer in &layers {
                            if let FfnTensors::Moe {
                                route: StatedRoute::Token { form, rule, .. },
                                ..
                            } = layer.ffn
                                && matches!(form, ExpertForm::Bf16) == bf16
                            {
                                stored.0 = true;
                                stored.1 |= rule.clamp.is_some();
                            }
                        }
                        stored
                    };
                    let open = |(gate_up, clamped, down, _, _): (
                        &'static str,
                        Option<&'static str>,
                        &'static str,
                        bool,
                        bool,
                    ),
                                precision: Precision,
                                (stored, clamps): (bool, bool)| {
                        if !stored {
                            return Ok::<_, String>(None);
                        }
                        let clamped = match (clamps, clamped) {
                            (false, _) => None,
                            (true, Some(symbol)) => Some(staged(symbol, precision)?),
                            (true, None) => {
                                return Err(format!(
                                    "the token passes {gate_up} have no clamped form"
                                ));
                            }
                        };
                        Ok(Some(TokenExperts::new(
                            plan,
                            staged(gate_up, precision)?,
                            clamped,
                            staged(down, precision)?,
                        )?))
                    };
                    // A BF16 stream's passes are the held forms (each slot's down row BF16 and
                    // unweighted), weighed by the held combine: in BF16 where the release types
                    // its router's weights, in f32 as the plain BF16 grouped-mm body weighs them
                    // otherwise (the host's stated_expert_body rule).
                    let [_, fp8_plain, bf16_plain, _, fp8_held, bf16_held] = TokenExperts::FORMS;
                    let wiring = values.stated();
                    let (fp8_token, bf16_token) = if wiring.bf16_stream {
                        (fp8_held, bf16_held)
                    } else {
                        (fp8_plain, bf16_plain)
                    };
                    // A router whose logits the layout states BF16 weighs as a typed one does (the
                    // host's stated_expert_body); a stack that rounds or scales its routed sum
                    // takes the summed combine, which weighs that way only.
                    let typed_weights = wiring.typed_router || wiring.bf16_router_logits;
                    let held_summed = wiring.bf16_combine || wiring.scale_routed_sum;
                    if wiring.bf16_stream && held_summed && !typed_weights {
                        return Err(
                            "the held combine rounds or scales a routed sum only over BF16 \
                             weights (moe.router_logits or router_weights = logits), and this \
                             stack weighs each choice in f32"
                                .to_string(),
                        );
                    }
                    let held_combine = if wiring.bf16_stream {
                        let symbol = if held_summed {
                            "token_combine_held_summed"
                        } else if typed_weights {
                            "token_combine_held"
                        } else {
                            "token_combine_held_wide"
                        };
                        let [combine] = KernelTable {
                            image: Image::Token,
                            symbols: [(symbol, Precision::Bf16)],
                        }
                        .load(cuda)?;
                        Some(combine)
                    } else {
                        None
                    };
                    let [route] = KernelTable {
                        image: Image::TokenExperts,
                        symbols: [("token_route", Precision::Bf16)],
                    }
                    .load(cuda)?;
                    Some(TokenRouteBodies {
                        router: Router::new(route)?,
                        bf16: open(bf16_token, Precision::Bf16, token_forms(true))?,
                        fp8: open(fp8_token, Precision::Fp8E4M3, token_forms(false))?,
                        held_combine,
                        held_summed: held_summed && wiring.bf16_stream,
                        grouped: self.open_grouped(
                            cuda,
                            &layers,
                            sparkflash_ops::roles::GroupedTokenForm::Bf16Held,
                            wiring.bf16_stream && token_forms(true).0,
                        )?,
                    })
                } else {
                    None
                },
            })
        } else {
            None
        };
        let bulk_rows = prefill_chunk();
        let grouped = if quantise && any_moe && bulk_rows > super::rows::R_MAX {
            let slots = bulk_rows.max(super::draft::draft_rows()) * geometry.top_k;
            let ones: Vec<u8> = std::iter::repeat_n(1.0f32.to_le_bytes(), slots)
                .flatten()
                .collect();
            Some(GroupedBulk {
                body: GroupedExperts::open(cuda)?,
                ones: self.stated_upload(&ones, &mut allocations)?,
                slots,
            })
        } else {
            None
        };
        let ple = match super::rows::ple_geometry()? {
            Some(ple_geometry) => {
                if !wiring.zero_centred {
                    return Err(
                        "stated: the PLE norms with zero-centred gains (`1 + w`), and this layout \
                         states plain ones"
                            .to_owned(),
                    );
                }
                let [contiguous, strided] = Norm::TABLE.load(cuda)?;
                let kernels = PleKernels::new(
                    PleKernels::TABLE.load(cuda)?,
                    Norm::new(contiguous, Some(strided))?,
                )?;
                let scale_name = sparkflash_engine::tensor::PLE_TENSORS.table_scale;
                let scales = super::rows::ple_layers()
                    .iter()
                    .map(|&layer| {
                        let tensor = slice(arena, claim(layer, scale_name)?)?;
                        let mut bits = vec![0u8; tensor.bytes];
                        cuda.copy_dtoh(&mut bits, &tensor.ptr)?;
                        match *bits.as_slice() {
                            [a, b] => Ok(sparkflash_weights::quant::bf16_to_f32(
                                u16::from_le_bytes([a, b]),
                            )),
                            [a, b, c, d] => Ok(f32::from_le_bytes([a, b, c, d])),
                            _ => Err(format!(
                                "stated layer {layer}: {scale_name} holds {} bytes, not one BF16 or f32 scale",
                                tensor.bytes
                            )),
                        }
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let staging_rows = bulk_rows
                    .max(super::rows::R_MAX)
                    .max(super::draft::draft_rows());
                let bytes = (scales.len() * staging_rows * ple_geometry.embed).max(1);
                let staging = cuda.alloc_host_mapped(bytes, &mut 0)?;
                let ahead = || -> Result<PleAhead, String> {
                    Ok(PleAhead {
                        staging: cuda.alloc_host_mapped(bytes, &mut 0)?,
                        fence: cuda.stream_event()?,
                    })
                };
                let ahead = [ahead()?, ahead()?];
                Some(StatedPle {
                    kernels,
                    geometry: ple_geometry,
                    scales,
                    staging,
                    staging_rows,
                    fence: cuda.stream_event()?,
                    dirty: RefCell::default(),
                    staged: RefCell::default(),
                    ahead,
                })
            }
            None => None,
        };
        let scaled = super::stated_block::open_scaled(cuda, layers.iter().map(|layer| &layer.ffn))?;
        let head_cap = super::stated_block::open_head_cap(cuda)?;
        // A head stated in BF16 (`lm_head.logits`, N3) holds its linear's output, which the
        // width-free head's tiled projection does at every width ([WidthFree]).
        let width_free = WidthFree::open(cuda, self.dim, values.stated().bf16_logits)?;
        // The width-free head is the stack's largest dense matrix: its copy is made here, and
        // the head finds it by the rows' address ([DenseCopies::copy_of]).
        if width_free.is_some()
            && let Some(head) = arena.slice("head.weight")
            && head.bytes.is_multiple_of(2 * self.dim)
        {
            let rows = head.bytes / (2 * self.dim);
            self.dense
                .borrow_mut()
                .with_copy(cuda, TiledMatrix::whole(head.ptr, None, rows, self.dim))?;
        }
        eprintln!("[stated] {}", self.dense.borrow().summary());
        // A chunk that keeps a step's bits (`prefill.row_invariant`, D250) is honoured where
        // every body a chunk runs computes a row the same at every row count: chunks kept whole
        // (the plain residual), grouped-query mixers without an indexer, no PLE branch, and
        // experts on the token route's held passes. Anything else is refused by name rather than
        // left with another chunk arithmetic beside the switch.
        if super::rows::row_invariant_chunks() {
            let plain = matches!(&residual, StatedResidual::LowRank { mixer, .. } if mixer.plain());
            let other = layers.iter().enumerate().find_map(|(layer, tensors)| {
                if !matches!(tensors.block.mixer, StatedMixer::Gqa { indexed: false }) {
                    Some(format!("layer {layer}'s {:?} mixer", tensors.block.mixer))
                } else if tensors.ple.is_some() {
                    Some(format!("layer {layer}'s PLE branch"))
                } else if let FfnTensors::Moe { route, .. } = &tensors.ffn
                    && !matches!(route, StatedRoute::Token { .. })
                {
                    Some(format!(
                        "layer {layer}'s routed experts off the token route"
                    ))
                } else {
                    None
                }
            });
            let refused = if block_stack || !plain {
                Some("a residual whose chunks split over the ranks or read every row".to_owned())
            } else if quantise {
                Some("a chunk that quantises its activations".to_owned())
            } else {
                other
            };
            if let Some(what) = refused {
                return Err(format!(
                    "stated: prefill.row_invariant keeps a chunk's rows at an exact step's bits, \
                     and {what} has no form of that here; unset it for this stack"
                ));
            }
        }
        let expert_cache = if expert_offload && !expert_regs.is_empty() {
            let policy = super::expert_cache::CachePolicy::parse(
                sparkflash_model::active_profile()
                    .runtime
                    .expert_cache_policy
                    .as_deref(),
            )?;
            let cache =
                super::expert_cache::ExpertCache::open(cuda, expert_regs, layers.len(), policy)?;
            for (layer, layer_state) in layers.iter_mut().enumerate() {
                if let FfnTensors::Moe {
                    route: StatedRoute::SoftmaxTiled { tables, .. },
                    ..
                } = &mut layer_state.ffn
                {
                    *tables = cache.layer_tables(layer)?;
                }
            }
            Some(cache)
        } else {
            None
        };
        self.stated = Some(StatedDevice {
            residual,
            tiled,
            absorbed,
            indexer,
            router: Router::new(router)?,
            expert,
            experts,
            token,
            grouped,
            layers,
            widths: Widths {
                columns,
                kda_part: kda.map_or(0, |geometry| {
                    geometry.key_width().max(geometry.value_width())
                }),
                experts: geometry.experts,
                top_k: geometry.top_k,
                routed_inter,
                mlp: shared_inter.max(dense_inter),
            },
            quantise,
            e4m3_latent: latent_cache_fp8(),
            ple,
            scaled,
            head_cap,
            width_free,
            expert_cache,
            phase_arena: std::cell::RefCell::new(None),
            prefill_bulk_bytes_hint: std::cell::Cell::new(0),
            allocations: {
                allocations.extend(widened.into_inner());
                allocations
            },
        });
        Ok(())
    }

    /// Allocates the expert cache's VRAM slot pool (or persistent dual-ended `VramPhaseArena` in
    /// single-stream staged mode) from remaining free VRAM after `lanes_creatable`.
    pub(super) fn finalize_expert_cache(&self, lanes_creatable: usize) -> Result<(), String> {
        let Some(stated) = self.stated.as_ref() else {
            return Ok(());
        };
        let Some(cache) = stated.expert_cache.as_ref() else {
            return Ok(());
        };
        if super::stage_vram_enabled() {
            self.dense.borrow_mut().offload_packed_to_host(self.cuda)?;
            let reserve_mb = sparkflash_model::active_profile()
                .runtime
                .expert_vram_reserve_mb
                .unwrap_or(384);
            let reserve_bytes = lanes_creatable.saturating_add(reserve_mb << 20);
            let mut arena =
                super::phase_arena::VramPhaseArena::reserve_remaining(self.cuda, reserve_bytes)?;
            let packed_bytes = self.dense.borrow().packed_slab_bytes();
            if packed_bytes > 0 {
                let slab = Deviceptr(arena.alloc_top(packed_bytes)?);
                self.dense
                    .borrow_mut()
                    .swap_to_decode_in_arena(self.cuda, slab, packed_bytes)?;
            }
            cache.expand_in_arena_for_decode(self.cuda, &mut arena)?;
            *stated.phase_arena.borrow_mut() = Some(arena);
            Ok(())
        } else {
            cache.finalize_vram_pool(self.cuda, lanes_creatable)
        }
    }

    /// Shrinks the expert cache bottom region inside the persistent `VramPhaseArena` to leave top
    /// room for Prefill dense BF16 + `bulk_rows` (+ optional vision) while keeping lower hot slots
    /// resident, then uploads BF16 dense weights into top of the arena.
    pub(super) fn enter_prefill_phase_arena(
        &self,
        need_bulk: bool,
        bulk_chunk: usize,
        vision_images: usize,
        has_bulk_already: bool,
    ) -> Result<bool, String> {
        let Some(stated) = self.stated.as_ref() else {
            return Ok(false);
        };
        let mut arena_borrow = stated.phase_arena.borrow_mut();
        let Some(arena) = arena_borrow.as_mut() else {
            return Ok(false);
        };
        self.cuda.synchronize()?;
        self.dense.borrow_mut().offload_packed_to_host(self.cuda)?;
        let need_bf16 = !self.dense.borrow().has_prefill_slab();
        if need_bf16 {
            arena.reset_top();
        }
        let bf16_need = if need_bf16 {
            self.dense.borrow().prefill_slab_bytes()
        } else {
            0
        };
        let bulk_need = if need_bulk && !has_bulk_already {
            let hint = stated.prefill_bulk_bytes_hint.get();
            if hint > 0 {
                hint
            } else {
                (bulk_chunk * 1024 * 1024).max(256 << 20)
            }
        } else {
            0
        };
        let vision_need = self.vision_prefill_bytes_needed(vision_images);
        let top_planned = arena.top_bytes()
            + super::phase_arena::align_up(bf16_need)
            + bulk_need
            + vision_need
            + (32 << 20);
        if let Some(cache) = stated.expert_cache.as_ref() {
            let avail_bottom = arena.available_bottom_with_top(top_planned);
            cache.resize_in_arena_for_prefill(self.cuda, arena, avail_bottom, 256)?;
        }
        if bf16_need > 0 {
            let slab = Deviceptr(arena.alloc_top(bf16_need)?);
            self.dense
                .borrow_mut()
                .swap_to_prefill_in_arena(self.cuda, slab, bf16_need)?;
        }
        Ok(true)
    }

    /// Opens bulk prefill `RowsState` inside the top end of `VramPhaseArena`, shrinking bottom
    /// hot cache slots and retrying once if the first-ever chunk exceeds the initial bulk size
    /// estimate, then records the exact measured footprint for all subsequent requests.
    pub(super) fn open_bulk_rows_in_arena(
        &self,
        kernel_dir: &std::path::Path,
        cap: usize,
    ) -> Result<super::rows::RowsState, String> {
        let stated = self
            .stated
            .as_ref()
            .ok_or("phase-arena: stated device missing")?;
        let mut arena_borrow = stated.phase_arena.borrow_mut();
        let arena = arena_borrow
            .as_mut()
            .ok_or("phase-arena: arena not initialized")?;
        let top_before = arena.top_bytes();
        let first_try = {
            let mut alloc = |bytes: usize| arena.alloc_top(bytes);
            super::rows::RowsState::open_shared_with_alloc(
                self,
                kernel_dir,
                cap,
                None,
                Some(&mut alloc),
            )
        };
        match first_try {
            Ok(state) => {
                let measured = arena.top_bytes().saturating_sub(top_before);
                if measured > 0 {
                    stated.prefill_bulk_bytes_hint.set(measured);
                }
                Ok(state)
            }
            Err(_) => {
                arena.rollback_top(top_before);
                if let Some(cache) = stated.expert_cache.as_ref() {
                    let min_bottom = cache.min_prefill_bytes(256);
                    cache.resize_in_arena_for_prefill(self.cuda, arena, min_bottom, 256)?;
                }
                let mut alloc = |bytes: usize| arena.alloc_top(bytes);
                let state = super::rows::RowsState::open_shared_with_alloc(
                    self,
                    kernel_dir,
                    cap,
                    None,
                    Some(&mut alloc),
                )?;
                let measured = arena.top_bytes().saturating_sub(top_before);
                if measured > 0 {
                    stated.prefill_bulk_bytes_hint.set(measured);
                }
                Ok(state)
            }
        }
    }

    pub(super) fn is_in_prefill_vram_phase(&self) -> bool {
        self.dense.borrow().has_prefill_slab()
    }

    /// Sub-allocates `bytes` from the top end of `VramPhaseArena`, shrinking bottom `ExpertCache`
    /// slots if necessary while keeping lower hot slots intact. Returns `None` outside arena mode.
    pub(super) fn alloc_top_in_phase_arena(
        &self,
        bytes: usize,
    ) -> Result<Option<Deviceptr>, String> {
        if !super::stage_vram_enabled() {
            return Ok(None);
        }
        let Some(stated) = self.stated.as_ref() else {
            return Ok(None);
        };
        let mut arena_borrow = stated.phase_arena.borrow_mut();
        let Some(arena) = arena_borrow.as_mut() else {
            return Ok(None);
        };
        let need = super::phase_arena::align_up(bytes.max(4));
        if arena.free_bytes() < need
            && let Some(cache) = stated.expert_cache.as_ref()
        {
            let budget = arena.available_bottom_with_top(arena.top_bytes() + need);
            cache.resize_in_arena_for_prefill(self.cuda, arena, budget, 256)?;
        }
        Ok(Some(Deviceptr(arena.alloc_top(bytes)?)))
    }

    /// Reclaims top Prefill allocations in O(1), restores `PackedSet` into top of `VramPhaseArena`,
    /// and expands the bottom Decode expert cache while keeping lower hot slots intact.
    pub(super) fn enter_decode_phase_arena(&self) -> Result<bool, String> {
        let Some(stated) = self.stated.as_ref() else {
            return Ok(false);
        };
        let mut arena_borrow = stated.phase_arena.borrow_mut();
        let Some(arena) = arena_borrow.as_mut() else {
            return Ok(false);
        };
        self.cuda.synchronize()?;
        self.dense.borrow_mut().detach_prefill_slab(self.cuda);
        arena.reset_top();
        let packed_bytes = self.dense.borrow().packed_slab_bytes();
        if packed_bytes > 0 {
            let slab = Deviceptr(arena.alloc_top(packed_bytes)?);
            self.dense
                .borrow_mut()
                .swap_to_decode_in_arena(self.cuda, slab, packed_bytes)?;
        }
        if let Some(cache) = stated.expert_cache.as_ref() {
            cache.expand_in_arena_for_decode(self.cuda, arena)?;
        }
        Ok(true)
    }

    /// Shrinks the expert cache VRAM pool to a streaming-sized ring for prefill chunks.
    pub(super) fn shrink_expert_cache_for_prefill(&self) -> Result<(), String> {
        if let Some(stated) = self.stated.as_ref()
            && let Some(cache) = stated.expert_cache.as_ref()
        {
            cache.shrink_for_prefill(self.cuda, 256)?;
        }
        Ok(())
    }

    /// Expands the expert cache VRAM pool to fill all remaining free VRAM for decode.
    pub(super) fn expand_expert_cache_for_decode(&self) -> Result<(), String> {
        if let Some(stated) = self.stated.as_ref()
            && let Some(cache) = stated.expert_cache.as_ref()
        {
            let reserve_mb = if super::stage_vram_enabled() { 128 } else { 512 };
            cache.expand_for_decode(self.cuda, self.lane_creatable_bytes(), reserve_mb)?;
        }
        Ok(())
    }

    /// Swaps packed Decode weights out of VRAM and stages prefill BF16 dense weights into VRAM.
    pub(super) fn swap_dense_to_prefill(&self) -> Result<(), String> {
        if super::stage_vram_enabled() {
            self.dense.borrow_mut().swap_to_prefill(self.cuda)?;
        }
        Ok(())
    }

    /// Frees the prefill BF16 dense slab and restores packed Decode weights into VRAM.
    pub(super) fn swap_dense_to_decode(&self) -> Result<(), String> {
        if super::stage_vram_enabled() {
            self.dense.borrow_mut().swap_to_decode(self.cuda)?;
        }
        Ok(())
    }
}

/// A stated walk's rows, carved from a rows state's allocator: every row's mix, branch and
/// routing, and a [CHUNK]'s attention and expert scratch.
pub(super) struct StatedRows {
    mix: RowsMix,
    pub(super) scratch: TiledScratch,
    /// The sublayer's f32 output before it narrows to the BF16 wire, `[rows][hidden]`.
    pub(super) branch: Deviceptr,
    pub(super) absorbed: Option<AbsorbedRows>,
    pub(super) pooled: Option<PooledRows>,
    pub(super) router: RouterRows,
    /// The bodies' gate, up and activation rows, a chunk's.
    pub(super) gate: Deviceptr,
    pub(super) up: Deviceptr,
    pub(super) act: Deviceptr,
    /// The routed experts' held outputs, a chunk's `[rows][top_k][hidden]`; one word on a stack
    /// whose routes all mix in place ([StatedRoute::Scaled]), see [Self::held_routes].
    pub(super) expert_out: Deviceptr,
    /// The shared expert's held output, `[rows][hidden]` (zero where a stack has none); one word
    /// where [Self::held_routes] is false.
    pub(super) shared: Deviceptr,
    /// Whether a layer's route holds its slots' rows (noaux or softmax) and so reads
    /// [Self::expert_out] and [Self::shared]. A scaled route mixes into the branch itself, so a
    /// stack of only those (Inkling's) carves neither: ~166 KB a prompt row at Inkling's widths.
    pub(super) held_routes: bool,
    /// The softmax route's expert plan for a [CHUNK] (the slots in run order and the run bounds)
    /// and every row's shared-gate logit; null on a stack with no softmax route.
    pub(super) runs: Option<(Deviceptr, Deviceptr, Deviceptr)>,
    /// The stage a KDA projection's packed rows are placed from.
    pub(super) stage: Deviceptr,
    /// The head's folded and normed rows, f32.
    pub(super) head: Deviceptr,
    /// The routed-expert plan of a bulk rows state, carved when the device opened the grouped
    /// experts, and of every rows state where a token route's held BF16 experts take them.
    pub(super) bulk: Option<BulkPlan>,
    /// The rows were carved for a whole prompt chunk at once ([StatedRows::open]'s `bulk`).
    pub(super) whole: bool,
    /// The PLE branch's codes and scratch, on a PLE stack.
    pub(super) ple: Option<StatedPleRows>,
    /// The block residual's rows, on a block-attention stack.
    pub(super) block: Option<super::stated_block::BlockRows>,
}

/// A stated walk's mix rows: the manifold mix's projection sums and coefficients, or the
/// low-rank mix's normed streams, bottleneck and injection weights.
#[derive(Debug, Clone, Copy)]
enum RowsMix {
    Manifold(ManifoldRows),
    LowRank(LowRankRows),
    /// The block residual's rows are [StatedRows::block].
    Block,
}

/// A bulk chunk's routed-expert plan: the slots in expert order, the items (one expert's run of
/// slots each, cut by the grouped body that reads them) and how many were written.
#[derive(Debug, Clone, Copy)]
pub(super) struct BulkPlan {
    sorted: Deviceptr,
    /// `[4 * plan_items(slots, experts)]` i32: either grouped body's cut fits.
    items: Deviceptr,
    item_count: Deviceptr,
}

/// The items a bulk plan holds for `slots` slots over `experts` experts: the most either grouped
/// body cuts. The q8 tile ([GroupedExperts]) cuts [ITEM_ROWS]-slot items ([grouped_items]); the
/// held NVFP4 walk ([sparkflash_ops::roles::HeldGroupedExperts]) cuts
/// [sparkflash_ops::moe::grouped::ITEM_ROWS]-slot items and tells `moe_plan` it may write
/// [sparkflash_ops::moe::grouped::items] of them. Sized for the first alone, a prompt chunk past
/// about half the state's rows wrote items past the list and into what followed it.
pub(super) const fn plan_items(slots: usize, experts: usize) -> usize {
    let tile = grouped_items(slots, experts);
    let held = sparkflash_ops::moe::grouped::items(slots, experts);
    if tile > held { tile } else { held }
}

impl StatedRows {
    /// The rows of a `d`-row state. A `bulk` state (a prompt chunk's) carves the attention's
    /// projections, the indexer's keys and the FFN's rows for every row, so a chunk projects
    /// them at once; the logits and the pool scores stay a [CHUNK]'s. A `verify` state (a verify
    /// pass's) carves the block stack's history snapshots.
    ///
    /// # Errors
    /// No stated device was attached, or an allocation failed.
    pub(super) fn open(
        device: &DeviceLayer<'_>,
        (d, bulk, verify): (usize, bool, bool),
        alloc: &mut impl FnMut(usize) -> Result<u64, String>,
    ) -> Result<Self, String> {
        let stated = device
            .stated
            .as_ref()
            .ok_or("rows: a stated stack's rows state opened before its device state")?;
        let widths = stated.widths;
        let dim = device.dim;
        let chunk = d.min(CHUNK);
        let whole = if bulk { d } else { chunk };
        let block = match &stated.residual {
            StatedResidual::Block(stack) => Some(super::stated_block::carve_block_rows(
                stack,
                stated
                    .scaled
                    .as_ref()
                    .map(|_| (widths.experts, widths.top_k, widths.routed_inter)),
                (d, dim, verify, bulk),
                alloc,
            )?),
            _ => None,
        };
        let held_routes = stated.layers.iter().any(|layer| {
            matches!(
                layer.ffn,
                FfnTensors::Moe {
                    route: StatedRoute::Noaux { .. }
                        | StatedRoute::Softmax { .. }
                        | StatedRoute::SoftmaxTiled { .. }
                        | StatedRoute::Token { .. },
                    ..
                }
            )
        });
        let mut f32s = |count: usize| alloc(count * 4).map(Deviceptr);
        let (partials, counters) = TiledScratch::gemv_bytes();
        // A token route's held BF16 experts take the grouped MMA at every row count, so a decode
        // or verify state carves the plan as well (doc 12 L4).
        let token_walk = stated
            .experts
            .as_ref()
            .and_then(|experts| experts.token.as_ref().and_then(|token| token.grouped));
        let token_grouped = token_walk.is_some();
        // The grouped bodies a bulk chunk opens carve their item rows; the token route's held
        // BF16 walk writes slot rows, a whole chunk's at once (`body` below).
        let padded = bulk
            && widths.experts > 0
            && (stated.grouped.is_some()
                || stated.experts.as_ref().is_some_and(|experts| {
                    experts.grouped.is_some() || experts.fp8_grouped.is_some()
                }));
        let grouped = padded || (widths.experts > 0 && token_grouped);
        let item_rows = if padded {
            grouped_items(d * widths.top_k, widths.experts) * ITEM_ROWS
        } else {
            0
        };
        // The codes hold the widest activation a body quantises: a chunk's rows at the widest
        // projection input, or the grouped experts' item rows at their intermediate (the down
        // projection's input), which is the wider when a rank holds a whole expert.
        let values = (d * widths.columns).max(item_rows * widths.routed_inter);
        let (code_bytes, code_scale_bytes) =
            TiledScratch::code_bytes(values.next_multiple_of(ACTIVATION_TILE));
        let scratch = TiledScratch {
            partials: f32s(partials.div_ceil(4))?,
            counters: f32s(counters.div_ceil(4))?,
            codes: f32s(code_bytes.div_ceil(4))?,
            code_scales: f32s(code_scale_bytes.div_ceil(4))?,
            code_capacity: values,
        };
        let mix = match &stated.residual {
            StatedResidual::Manifold(mixer) => RowsMix::Manifold(ManifoldRows {
                raw: f32s(d * mixer.mixes())?,
                coeffs: f32s(d * mixer.mixes())?,
            }),
            StatedResidual::LowRank { mixer, .. } => {
                let LowRankGeometry {
                    streams,
                    hidden,
                    lowrank,
                    ..
                } = mixer.geometry_of();
                RowsMix::LowRank(LowRankRows {
                    normed: f32s(d * streams * hidden)?,
                    raw: f32s(d * streams * hidden)?,
                    low: f32s(d * lowrank.max(1))?,
                    injection: f32s(d * streams)?,
                })
            }
            StatedResidual::Block(_) => RowsMix::Block,
        };
        let absorbed = match stated.absorbed {
            Some(body) => {
                let AbsorbedGeometry {
                    heads,
                    nope,
                    value,
                    latent,
                    q_lora,
                } = body.geometry_of();
                Some(AbsorbedRows {
                    q_latent: f32s(whole * q_lora)?,
                    latent: f32s(whole * latent)?,
                    query: f32s(whole * heads * nope)?,
                    absorbed: f32s(whole * heads * latent)?,
                    logits: f32s(chunk * heads * MAX_SELECTED_TOKENS)?,
                    total: f32s(chunk * heads)?,
                    mixed: f32s(chunk * heads * latent)?,
                    heads: f32s(whole * heads * value)?,
                })
            }
            None => None,
        };
        let pooled = match stated.indexer {
            Some(body) => {
                let PooledGeometry {
                    heads, head_dim, ..
                } = body.geometry_of();
                Some(PooledRows {
                    keys: f32s(whole * head_dim)?,
                    gates: f32s(whole * head_dim)?,
                    head_weights: f32s(whole * heads)?,
                    // A prompt chunk projects every row's queries at once; the scores stay a
                    // CHUNK's.
                    queries: f32s(whole * heads * head_dim)?,
                    scores: f32s(chunk * body.score_stride(device.max_positions))?,
                    // The selection outlives the chunk: the next block without an indexer reads
                    // every row's.
                    selected: f32s(d * MAX_SELECTED_TOKENS)?,
                    count: f32s(d)?,
                })
            }
            None => None,
        };
        let body = (if token_grouped { whole } else { chunk } * widths.top_k * widths.routed_inter)
            .max(whole * widths.mlp)
            .max(item_rows * widths.routed_inter);
        let plan = if grouped {
            let slots = d * widths.top_k;
            let max_items = plan_items(slots, widths.experts);
            Some(BulkPlan {
                sorted: f32s(slots)?,
                // An item is an int4.
                items: f32s(max_items * 4)?,
                item_count: f32s(1)?,
            })
        } else {
            None
        };
        let ple = match &stated.ple {
            Some(ple) => {
                let (embed, width) = (ple.geometry.embed, ple.geometry.width());
                let chunk = d.min(PLE_CHUNK);
                Some(StatedPleRows {
                    codes: f32s((ple.scales.len() * d * embed).div_ceil(4))?,
                    rows: d,
                    chunk,
                    scratch: PleRows {
                        embedding: f32s(chunk * embed)?,
                        key: f32s(chunk * width)?,
                        value: f32s(chunk * ple.geometry.dim)?,
                        query: f32s(chunk * width)?,
                        gated: f32s(chunk * width)?,
                        normed: f32s(chunk * width)?,
                        out: f32s(chunk * width)?,
                    },
                })
            }
            None => None,
        };
        Ok(Self {
            mix,
            scratch,
            branch: f32s(d * dim)?,
            absorbed,
            pooled,
            router: RouterRows {
                logits: f32s(d * widths.experts.max(1))?,
                indices: f32s(d * widths.top_k.max(1))?,
                weights: f32s(d * widths.top_k.max(1))?,
            },
            // The grouped walk's gate and up keep a plane a K slice.
            gate: f32s(body.max(token_walk.map_or(0, |walk| {
                walk.gate_up_floats(whole * widths.top_k, dim, widths.routed_inter)
            })))?,
            up: f32s(body.max(token_walk.map_or(0, |walk| {
                walk.gate_up_floats(whole * widths.top_k, dim, widths.routed_inter)
            })))?,
            act: f32s(body)?,
            expert_out: f32s(if held_routes {
                whole * widths.top_k.max(1) * dim
            } else {
                1
            })?,
            shared: f32s(if held_routes { whole * dim } else { 1 })?,
            held_routes,
            runs: match stated.experts {
                Some(_) => Some((
                    f32s(chunk * widths.top_k)?,
                    f32s(2 * chunk * widths.top_k)?,
                    f32s(d)?,
                )),
                None => None,
            },
            stage: f32s(d * widths.kda_part.max(1))?,
            head: f32s(d * dim)?,
            bulk: plan,
            whole: bulk,
            ple,
            block,
        })
    }
}

/// The rows `first..first + rows` of a pass's segments, each piece re-based to that chunk.
/// Whether the bulk routed experts run gate, up, the SwiGLU and the activation's quantisation in
/// one launch ([GroupedExperts::project_swiglu], the same bits); SPARKFLASH_FUSED_SWIGLU=0 runs
/// the four launches.
fn fused_swiglu() -> bool {
    static FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FUSED.get_or_init(|| std::env::var("SPARKFLASH_FUSED_SWIGLU").ok().as_deref() != Some("0"))
}

/// Whether the bulk routed experts' down projection stores each slot's row as BF16 words
/// (`block_experts_q8_mma_bf16o`, read by `token_combine_held_bf16y`; the same bits in half the
/// bytes); SPARKFLASH_BF16_CHOICES=0 stores and reads f32 rows.
fn bf16_choices() -> bool {
    static BF16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BF16.get_or_init(|| std::env::var("SPARKFLASH_BF16_CHOICES").ok().as_deref() != Some("0"))
}

/// Whether the bulk low-rank mix stores its typed normed rows as BF16 words (`token_rmsnorm_bf16o`,
/// read by the down, injection and fused up projections; the same values in half the bytes);
/// SPARKFLASH_BF16_NORMED=0 stores and reads f32 rows.
fn bf16_normed() -> bool {
    static BF16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BF16.get_or_init(|| std::env::var("SPARKFLASH_BF16_NORMED").ok().as_deref() != Some("0"))
}

fn chunk_segments(segments: &[LaneSegment], first: usize, rows: usize) -> Vec<LaneSegment> {
    segments
        .iter()
        .filter_map(|segment| {
            let start = segment.first.max(first);
            let end = (segment.first + segment.rows).min(first + rows);
            (start < end).then(|| LaneSegment {
                first: start - first,
                rows: end - start,
                position: segment.position + (start - segment.first),
                regions: segment.regions.clone(),
                snapshots: Vec::new(),
                rotary: segment.rotary,
            })
        })
        .collect()
}

impl DeviceLayer<'_> {
    /// Whether an `n`-row pass over `state` takes the chunk bodies: a prompt chunk of more than a
    /// rows step on rows carved whole. Its projections take the bulk tiles, its routed experts the
    /// grouped MMA, and its attention one pass over every row; the router's and the indexer's
    /// projections keep the row GEMV's bits, so a chunk routes and selects as its tokens would
    /// (the crate's `prefill.exact`). A decode or verify step never does, at any lane count.
    pub(super) fn stated_bulk(&self, state: &StatedRows, n: usize) -> bool {
        self.prompt_rows && state.whole && n > super::rows::R_MAX
    }

    /// Whether an `n`-row pass's projections take the bulk tiles: a chunk's ([Self::stated_bulk])
    /// unless its rows keep an exact step's bits (`prefill.row_invariant`, D250), where each
    /// projection keeps the row GEMV's, so a resumed prompt's rows are a whole one's.
    pub(super) fn stated_tiles(&self, state: &StatedRows, n: usize) -> bool {
        self.stated_bulk(state, n) && !super::rows::row_invariant_chunks()
    }

    /// Whether a stated stack's prompt chunks split over the ranks by rows
    /// ([DeviceLayer::enable_prefill_sp]): its residual is widened, the manifold mix or the
    /// low-rank one over several streams, whose kernels and projections each compute a row from
    /// that row alone, so each rank mixes a quarter of the streams' bytes. The plain residual
    /// (one stream) keeps chunks whole: its mix is the norm alone, which costs less than
    /// gathering its f32 rows; the block-attention residual reads every row's block summaries.
    pub(super) fn stated_splits_rows(&self) -> bool {
        self.stated
            .as_ref()
            .is_some_and(|stated| match &stated.residual {
                StatedResidual::Manifold(_) => true,
                StatedResidual::LowRank { mixer, .. } => !mixer.plain(),
                StatedResidual::Block(_) => false,
            })
    }

    pub(super) fn stated_share(&self) -> Result<Option<sparkflash_model::TpPlan>, String> {
        let world = self.routed_geometry.world;
        (world > 1)
            .then(|| sparkflash_model::TpPlan::new(world, self.tp_rank))
            .transpose()
            .map_err(|error| error.to_string())
    }

    /// The absorbed block's lane regions for every segment of `segs`: the attention's (latent
    /// cache, scales) and the indexer's (keys, gates, pooled keys).
    pub(super) fn absorbed_segments(
        &self,
        layer: usize,
        segs: &[super::lanes::Seg],
    ) -> Result<(Vec<LaneSegment>, Vec<LaneSegment>), String> {
        let lanes = self.lanes.as_ref().ok_or_else(|| {
            format!("rows layer {layer}: an absorbed block keeps its caches in the lanes, and none are attached")
        })?;
        let mut attention = Vec::new();
        let mut indexer = Vec::new();
        for seg in segs {
            let lane = if seg.lane == super::lanes::NO_LANE {
                lanes.selected
            } else {
                seg.lane
            };
            let regions = lanes
                .pointers(lane)
                .absorbed
                .get(layer)
                .copied()
                .flatten()
                .ok_or_else(|| format!("rows layer {layer}: lane {lane} holds no absorbed caches"))?
                .map(Deviceptr);
            let piece = |regions: &[Deviceptr]| LaneSegment {
                first: seg.row0,
                rows: seg.n,
                position: seg.p0,
                regions: regions.to_vec(),
                snapshots: Vec::new(),
                rotary: None,
            };
            attention.push(piece(&regions[..2]));
            indexer.push(piece(&regions[2..]));
        }
        Ok((attention, indexer))
    }

    /// A low-rank stack's head fold of `n` rows of `stream` (f32) into `out` (f32 `[n][dim]`):
    /// through the stack's own `hc_head` connection, or `exit`, a draft stage's own (doc 09 D1).
    /// On a plain residual the fold is the final norm itself (the stack's, or the stage's), so a
    /// plain stack's draft stage reads the main rows through it, as the producer's MTP reads the
    /// model's normed output.
    ///
    /// # Errors
    /// A stack whose residual is not the low-rank one, or the driver's refusal.
    pub(super) fn stated_fold(
        &self,
        rows: &RowsState,
        exit: Option<&LowRankMix>,
        (stream, out): (u64, Deviceptr),
        n: usize,
    ) -> Result<(), String> {
        let stated = self.stated.as_ref().ok_or("rows fold: no stated device")?;
        let state = rows.stated.as_ref().ok_or("rows fold: no stated rows")?;
        let cx = RowsCx::<TiledLinear<'_>>::new(self.cuda, n, None);
        let (StatedResidual::LowRank { mixer, head }, RowsMix::LowRank(mix)) =
            (&stated.residual, state.mix)
        else {
            return Err("rows fold: the stack's residual is not the low-rank one".to_owned());
        };
        // The fold through hc_head is the stack's last norm: no final norm follows it. On a
        // plain residual the fold is the final norm itself.
        let linear = |matrix| TiledLinear {
            body: &stated.tiled,
            scratch: &state.scratch,
            matrix: self.dense.borrow().resolve(matrix),
            exact: true,
            held: false,
            stage: None,
        };
        let head = match exit {
            Some(own) if own.lowrank != head.lowrank => {
                return Err(format!(
                    "rows fold: the draft stage's exit mixes through {} rows, and the rows \
                     carved the stack's {}",
                    own.lowrank, head.lowrank
                ));
            }
            Some(own) => own,
            None => head,
        };
        let bottleneck = head.mix.map(|(down, up)| (linear(down), linear(up)));
        mixer
            .enter(
                &cx,
                &LowRankWeights {
                    norm: head.norm,
                    mix: bottleneck.as_ref().map(|(down, up)| (down, up)),
                    inject: None,
                    up_interleaved: None,
                    bf16_normed: false,
                },
                mix,
                (Deviceptr(stream), out),
            )
            .map_err(|error| format!("rows fold: {error}"))
    }

    /// The head's input in a stated stack: the first `n` rows' streams folded by their mean and
    /// normed with the producer's two rounds ([ManifoldMixer::head]), or folded through the
    /// low-rank stack's `hc_head` connection (its own norm; `norm_weight` is not read), narrowed
    /// to the BF16 rows the LM head reads (exact: the norm's output is held). `exit` folds a draft
    /// stage's own streams through its own connection instead (doc 09 D1): the stage's exit
    /// mixer and the rows it reads.
    pub(super) fn stated_head(
        &self,
        rows: &RowsState,
        norm_weight: Option<Deviceptr>,
        eps: f32,
        n: usize,
        exit: Option<(&LowRankMix, u64)>,
    ) -> Result<(), String> {
        let stated = self.stated.as_ref().ok_or("rows head: no stated device")?;
        let state = rows.stated.as_ref().ok_or("rows head: no stated rows")?;
        let b = rows.b;
        let cx = RowsCx::<TiledLinear<'_>>::new(self.cuda, n, None);
        if let StatedResidual::Block(stack) = &stated.residual {
            if exit.is_some() {
                return Err(
                    "rows head: a draft stage's exit on the block-attention residual (doc 09 D)"
                        .to_owned(),
                );
            }
            self.block_head(rows, (stack, state), n)?;
            return cx
                .call(
                    stated.token[3],
                    calls::narrow(b.lm_normed, state.head.0, n * self.dim),
                )
                .map_err(|error| format!("rows head: {error}"));
        }
        match (&stated.residual, state.mix) {
            (StatedResidual::Manifold(_), _) if exit.is_some() => {
                return Err(
                    "rows head: a draft stage's exit folds a low-rank residual, and this stack's is the manifold one"
                        .to_owned(),
                );
            }
            (StatedResidual::Manifold(mixer), _) => {
                let norm = norm_weight.ok_or(
                    "rows head: the manifold fold norms under the final norm, and the stack states none",
                )?;
                mixer.head(&cx, (Deviceptr(b.stream), norm, state.head), (eps, true))
            }
            (StatedResidual::LowRank { .. }, RowsMix::LowRank(_)) => {
                let (head, stream) = match exit {
                    Some((own, stream)) => (Some(own), stream),
                    None => (None, b.stream),
                };
                return self
                    .stated_fold(rows, head, (stream, state.head), n)
                    .and_then(|()| {
                        cx.call(
                            stated.token[3],
                            calls::narrow(b.lm_normed, state.head.0, n * self.dim),
                        )
                        .map_err(|error| format!("rows head: {error}"))
                    });
            }
            (StatedResidual::LowRank { .. }, _) => {
                return Err("rows head: a low-rank stack's rows carved another mix".to_owned());
            }
            (StatedResidual::Block(_), _) => {
                return Err("rows head: the block residual folds through its own entry".to_owned());
            }
        }
        .map_err(|error| format!("rows head: {error}"))?;
        cx.call(
            stated.token[3],
            calls::narrow(b.lm_normed, state.head.0, n * self.dim),
        )
        .map_err(|error| format!("rows head: {error}"))
    }

    /// The LM head at a width the rows family has no build for ([WidthFree]): the BF16 rows the
    /// head reads (`lm_normed`, whichever fold wrote them) widened exactly into the head's f32
    /// rows, the stack's tiled projection over this rank's head weight into the logits (exact:
    /// the row GEMV's bits at every row count, so a verify row scores as a decode row does), then
    /// each chunk's best score and entry through the shared epilogue, capped at `cap` (0: none)
    /// and cut at the `scored` ids. These are the chunk maxima the rows head writes, so the fold
    /// and the pick that follow are the same code.
    ///
    /// `head` is this rank's head weight, or a draft stage's E4M3 copy of it: the copy's input is
    /// read as it is ([TiledProjection::unquantised]), and its scores are a draft's, not the
    /// stack's.
    pub(super) fn width_free_head(
        &self,
        rows: &RowsState,
        head: &TiledMatrix,
        n: usize,
        (scored, cap): (usize, f32),
        noise: calls::HeadNoise,
    ) -> Result<(), String> {
        let stated = self
            .stated
            .as_ref()
            .ok_or("width-free head: no stated device")?;
        let free = stated
            .width_free
            .as_ref()
            .ok_or("width-free head: the rows family is built at this width")?;
        let state = rows
            .stated
            .as_ref()
            .ok_or("width-free head: no stated rows")?;
        let b = rows.b;
        let vocab = crate::plan::vocab_per_rank();
        let cx = RowsCx::<TiledLinear<'_>>::new(self.cuda, n, None);
        cx.call(
            free.widen,
            calls::widen_f32(b.lm_normed, state.head.0, n * self.dim),
        )
        .map_err(|error| format!("width-free head: {error}"))?;
        if head.rows != vocab || head.columns != self.dim {
            return Err(format!(
                "width-free head: a [{}, {}] head for {vocab} ids at hidden {}",
                head.rows, head.columns, self.dim
            ));
        }
        let tiled = if head.scales.is_some() {
            stated.tiled.unquantised()
        } else {
            stated.tiled
        };
        tiled
            .project(
                &cx,
                &state.scratch,
                head,
                (state.head, Deviceptr(b.logits)),
                n,
                // Exact, and held when the head returns BF16 logits (N3): the maxima, the cap
                // and the sampled distribution are then the BF16 logits'.
                (
                    true,
                    crate::plan::description().values().stated().bf16_logits,
                ),
            )
            .map_err(|error| format!("width-free head: {error}"))?;
        cx.call(
            free.scores,
            calls::logit_softcap_scores(
                (b.logits, b.lm_block_max, b.lm_block_arg),
                (n, vocab, crate::tp4_tail::CHUNK as usize),
                (scored, cap),
                noise,
            ),
        )
        .map_err(|error| format!("width-free head: {error}"))
    }

    /// The embedding gather at a width the rows family has no build for ([WidthFree]): rows
    /// `0..n` are the ids' table rows, widened and copied over the stack's streams by the shared
    /// token body; rows `n..total` are the f32 `noise` row on every stream. It reads the whole
    /// table on this rank (the replica, or the one shard at world 1): the rows family's
    /// exchanged gather is built at its widths only. The pre mix is not written: no stated
    /// residual reads it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn width_free_embed(
        &self,
        rows: &RowsState,
        embed: u64,
        ids: u64,
        (n, total): (usize, usize),
        noise: u64,
        spans: bool,
    ) -> Result<(), String> {
        let stated = self
            .stated
            .as_ref()
            .ok_or("width-free embedding: no stated device")?;
        let free = stated
            .width_free
            .as_ref()
            .ok_or("width-free embedding: the rows family is built at this width")?;
        if n == 0 || n > total || total > rows.cap || (total > n && noise == 0) {
            return Err(format!(
                "width-free embedding: {n} id rows of {total} (cap {}), noise {noise:#x}",
                rows.cap
            ));
        }
        let table = match (self.embed_table, self.device_exchange()) {
            (Some(table), _) => table,
            (None, None) => embed,
            (None, Some(_)) => {
                return Err(
                    "width-free embedding: the gather reads the replicated table, and \
                     diagnostics.embed_replica = false keeps this rank's shard alone"
                        .to_owned(),
                );
            }
        };
        let streams = self.hc_mult;
        let cx = RowsCx::<TiledLinear<'_>>::new(self.cuda, total, None);
        sparkflash_ops::roles::Embed::new(free.embed, Deviceptr(table), self.dim, streams)
            .and_then(|body| body.rows(&cx, Deviceptr(rows.b.stream), Deviceptr(ids), n))
            .map_err(|error| format!("width-free embedding: {error}"))?;
        // A prefill chunk's image rows: no exchanged gather carries the tower rank's splice here,
        // so every rank ran the tower and widens the encoded rows over the placeholder's. A stack
        // that norms its embedding writes them again after that norm ([Self::widen_image_rows]).
        if spans {
            self.widen_image_rows(&cx, rows.b.stream, n)
                .map_err(|error| format!("width-free embedding: {error}"))?;
        }
        if total > n {
            let row = streams * self.dim;
            cx.call(
                stated.token[0],
                calls::copy_rows(
                    (rows.b.stream + (n * row * 4) as u64, self.dim),
                    (noise, 0),
                    self.dim,
                    (total - n) * streams,
                ),
            )
            .map_err(|error| format!("width-free embedding: {error}"))?;
        }
        Ok(())
    }

    /// Widens the chunk's encoded image rows over their placeholders' rows of `stream` (`n` rows
    /// of the stack's streams, the chunk's first at `stream`), with the width-free embedding's
    /// token body, the encoded image standing for the table. Nothing when the chunk has none.
    ///
    /// The producers scatter an image's rows into the embedded prompt after every embedding
    /// step, so a stack that norms its embedding (Inkling's block residual) calls this again on
    /// the normed rows: the norm is the text's alone.
    ///
    /// # Errors
    /// A run past the chunk's rows, no width-free body, or the driver.
    pub(super) fn widen_image_rows(
        &self,
        cx: &RowsCx<TiledLinear<'_>>,
        stream: u64,
        n: usize,
    ) -> Result<(), String> {
        let (run_ids, runs) = self.vision_image_runs()?;
        if runs.is_empty() {
            return Ok(());
        }
        let embed = self
            .stated
            .as_ref()
            .and_then(|stated| stated.width_free.as_ref())
            .ok_or("image rows: the rows family is built at this width")?
            .embed;
        let streams = self.hc_mult;
        let row = streams * self.dim;
        for run in runs {
            if run.offset + run.count > n {
                return Err(format!(
                    "image rows {}..{} pass the chunk's {n}",
                    run.offset,
                    run.offset + run.count
                ));
            }
            sparkflash_ops::roles::Embed::new(embed, run.slot, self.dim, streams)
                .and_then(|body| {
                    body.rows(
                        cx,
                        Deviceptr(stream + (run.offset * row * 4) as u64),
                        Deviceptr(run_ids.0 + (run.ids_at * 4) as u64),
                        run.count,
                    )
                })
                .map_err(|error| format!("image rows: {error}"))?;
        }
        Ok(())
    }

    /// Layer `layer`'s stated block over rows p0..p0+n, the pass's segments `segs`: the attention
    /// sublayer, then the FFN's, each between its mix's entry and leave with the base's reduce
    /// between. A drafter's pass states its own segments (one row a sequence at its draft
    /// position) where the walk states the step's. `stream` holds the rows' widened stream: the
    /// walk's own (`rows.b.stream`), or a draft stage's, which must not overwrite the walk's
    /// before its head reads it. `mixer_only` stops after the attention sublayer: a draft
    /// stage's seed caches its keys and values and reads no FFN.
    pub(super) fn run_block_stated(
        &self,
        rows: &RowsState,
        (layer, block): (usize, StatedBlock),
        segs: &[super::lanes::Seg],
        (stream, mixer_only): (u64, bool),
        (p0, n): (usize, usize),
    ) -> Result<(), String> {
        let stated = self
            .stated
            .as_ref()
            .ok_or_else(|| format!("rows layer {layer}: no stated device was attached"))?;
        // A split chunk ([DeviceLayer::enable_prefill_sp]) mixes, posts and keeps the streams of
        // its own rows alone; the manifold and low-rank mixes split ([Self::stated_splits_rows]).
        let sp = self.sp_rows(rows, n);
        if sp.is_some() && !self.stated_splits_rows() {
            return Err(format!(
                "rows layer {layer}: a split chunk reached a stated block whose residual reads \
                 every row; that walk keeps chunks whole (enable_prefill_sp)"
            ));
        }
        let state = rows
            .stated
            .as_ref()
            .ok_or_else(|| format!("rows layer {layer}: the rows state carved no stated rows"))?;
        let tensors = *stated
            .layers
            .get(layer)
            .ok_or_else(|| format!("rows layer {layer}: past the stated layers"))?;
        if tensors.block != block {
            return Err(format!(
                "rows layer {layer}: the walk was asked for {block:?} and attached {:?}",
                tensors.block
            ));
        }
        if let StatedResidual::Block(stack) = &stated.residual {
            let [SublayerMix::Block(attention), SublayerMix::Block(ffn)] = tensors.mixes else {
                return Err(format!(
                    "rows layer {layer}: the block-attention residual's layer attached another mix"
                ));
            };
            let relative = match tensors.mixer {
                MixerTensors::Relative(relative) => Some(relative),
                _ => None,
            };
            // The next layer's attention entry, which this layer's FFN entry scores for.
            let next_attention = match stated.layers.get(layer + 1).map(|next| next.mixes[0]) {
                Some(SublayerMix::Block(entry)) => Some(entry),
                _ => None,
            };
            return self.run_block_relative(
                rows,
                (stated, state, stack),
                ([attention, ffn], next_attention, relative, &tensors.ffn),
                layer,
                segs,
                (stream, mixer_only),
                n,
            );
        }
        let what =
            |error: sparkflash_model::backend::BackendError| format!("rows layer {layer}: {error}");
        if let Some(ple) = tensors.ple {
            self.run_ple_stated(rows, (stated, state), &ple, layer, (p0, n))?;
        }
        let share = self.stated_share()?;
        let mut b = rows.b;
        b.stream = stream;
        let dim = self.dim;
        let eps = crate::plan::description().values().norm_eps as f32;
        // The low-rank mix's projections take the bulk tiles on a prompt chunk, as the crate's
        // mixer did (its GEMM past the row GEMV's batch), and keep the row GEMV's bits on a
        // decode or verify pass at any row count ([Self::stated_tiles], D144). The manifold mix's
        // takes the bulk route past the row GEMV's batch, as the crate's mixer did (`gemv`,
        // which is the bulk GEMM past eight rows): the skinny kernel over its few outputs.
        let tiles = self.stated_tiles(state, n);
        let linear = |matrix: TiledMatrix| TiledLinear {
            body: &stated.tiled,
            scratch: &state.scratch,
            matrix: self.dense.borrow().resolve(matrix),
            exact: !tiles,
            held: true,
            stage: None,
        };
        let cx = RowsCx::<TiledLinear<'_>>::new(self.cuda, n, share);
        let raw = |matrix: TiledMatrix| TiledLinear {
            held: false,
            ..linear(matrix)
        };
        // A split chunk's mix runs over this rank's rows: its streams, coefficients and normed
        // rows are those rows' own, and every kernel of the mix computes a row from that row
        // alone, so a row's values are the whole chunk's. The normed rows are then gathered for
        // the branch, which reads every row, and the branch's partial sums reduce-scattered into
        // the rows that rank mixes back.
        let hc = self.hc_mult;
        let own = |base: u64, row_bytes: usize| {
            sp.map_or(base, |sp| base + (sp.first * row_bytes) as u64)
        };
        let mix_cx = RowsCx::<TiledLinear<'_>>::new(self.cuda, sp.map_or(n, |sp| sp.count), share);
        let own_rows = |mix: ManifoldRows, mixes: usize| ManifoldRows {
            raw: Deviceptr(own(mix.raw.0, mixes * 4)),
            coeffs: Deviceptr(own(mix.coeffs.0, mixes * 4)),
        };
        // The low-rank mix's rows, f32: the normed streams and raw sums `[streams * hidden]` a
        // row, the bottleneck `[lowrank]` (carved at least one wide) and the injection weights
        // `[streams]`.
        let own_low_rank = |mix: LowRankRows, geometry: LowRankGeometry| LowRankRows {
            normed: Deviceptr(own(mix.normed.0, geometry.streams * geometry.hidden * 4)),
            raw: Deviceptr(own(mix.raw.0, geometry.streams * geometry.hidden * 4)),
            low: Deviceptr(own(mix.low.0, geometry.lowrank.max(1) * 4)),
            injection: Deviceptr(own(mix.injection.0, geometry.streams * 4)),
        };
        // A split chunk's normed rows go whole to the branch: the in-place AllGather of each
        // rank's block of f32 rows, sent as their bytes.
        let gather_normed = || match sp {
            Some(sp) => self
                .sp_collective(
                    rows,
                    "all_gather_normed",
                    true,
                    own(b.normed, dim * 4),
                    b.normed,
                    sp.part * dim * 2,
                )
                .map_err(|error| sparkflash_model::backend::BackendError::new("collective", error)),
            None => Ok(()),
        };
        let sublayers = if mixer_only { 1 } else { tensors.mixes.len() };
        // `SPARKFLASH_ROWS_DUMP` (a whole chunk, not a split one): each sublayer's stream in, its
        // mix's coefficients and normed branch input, and its reduced output, as every rank
        // holds them; the per-layer dump cannot, because the sublayers reuse the same buffers.
        let dump = sp.is_none().then(super::spec::sublayer_dump_dir).flatten();
        for (sublayer, mix) in tensors.mixes.iter().enumerate().take(sublayers) {
            let name = format!("L{layer:02}-s{sublayer}");
            if let Some(dir) = dump.as_deref() {
                self.rows_dump(dir, &name, &[("in", b.stream, n * hc * dim * 4)], 0, n)?;
            }
            match (&stated.residual, *mix, state.mix) {
                (
                    StatedResidual::Manifold(mixer),
                    SublayerMix::Manifold(mix),
                    RowsMix::Manifold(rows_mix),
                ) => mixer
                    .enter(
                        &mix_cx,
                        &ManifoldWeights {
                            projection: &TiledLinear {
                                exact: false,
                                ..raw(mix.projection)
                            },
                            scale: mix.scale,
                            base: mix.base,
                        },
                        own_rows(rows_mix, mixer.mixes()),
                        (
                            Deviceptr(own(b.stream, hc * dim * 4)),
                            mix.norm,
                            Deviceptr(own(b.normed, dim * 4)),
                        ),
                        (eps, true),
                    )
                    .and_then(|()| gather_normed()),
                // The connection's own norm is the sublayer's: its mix is the branch's input.
                (
                    StatedResidual::LowRank { mixer, .. },
                    SublayerMix::LowRank(mix),
                    RowsMix::LowRank(rows_mix),
                ) => mixer
                    .enter(
                        &mix_cx,
                        &LowRankWeights {
                            norm: mix.norm,
                            mix: mix
                                .mix
                                .map(|(down, up)| (raw(down), raw(up)))
                                .as_ref()
                                .map(|(down, up)| (down, up)),
                            inject: mix.inject.map(raw).as_ref(),
                            up_interleaved: mix.up_interleaved.map(raw).as_ref(),
                            bf16_normed: bf16_normed(),
                        },
                        own_low_rank(rows_mix, mixer.geometry_of()),
                        (
                            Deviceptr(own(b.stream, hc * dim * 4)),
                            Deviceptr(own(b.normed, dim * 4)),
                        ),
                    )
                    .and_then(|()| gather_normed()),
                _ => {
                    return Err(format!(
                        "rows layer {layer}: the stack's residual, the layer's mix and the rows' \
                         mix were attached for different residuals"
                    ));
                }
            }
            .map_err(what)?;
            if let Some(dir) = dump.as_deref() {
                let mut buffers = vec![("normed", b.normed, n * dim * 4)];
                if let (StatedResidual::Manifold(mixer), RowsMix::Manifold(rows_mix)) =
                    (&stated.residual, state.mix)
                {
                    buffers.push(("coeffs", rows_mix.coeffs.0, n * mixer.mixes() * 4));
                }
                self.rows_dump(dir, &name, &buffers, 0, n)?;
            }
            if sublayer == 0 {
                self.stated_mixer(rows, (stated, state), &tensors, layer, segs, n)?;
                // The GLM DFly2 drafter's selection tap (super::stated_dfly2): after a paired
                // layer's attention, a pass's picks and counts at it, which the next sparse layer
                // overwrites. Bulk and split passes are not kept: their next step is a plain one.
                let rows_max = super::rows::R_MAX;
                if let Some((copy, tap, layers)) = rows.dfly2_sel.as_ref()
                    && sp.is_none()
                    && n <= rows_max
                    && let Some(slot) = layers.iter().position(|&paired| paired == layer)
                    && let Some(pooled) = state.pooled
                {
                    for (src, dst, words) in [
                        (
                            pooled.selected.0,
                            tap + (slot * rows_max * MAX_SELECTED_TOKENS * 4) as u64,
                            n * MAX_SELECTED_TOKENS,
                        ),
                        (
                            pooled.count.0,
                            tap + ((3 * rows_max * MAX_SELECTED_TOKENS + slot * rows_max) * 4)
                                as u64,
                            n,
                        ),
                    ] {
                        self.cuda.launch(
                            *copy,
                            (words.div_ceil(256).min(1024) as u32, 1, 1),
                            (256, 1, 1),
                            &[src, dst, words as u64],
                        )?;
                    }
                }
                cx.call(
                    stated.token[3],
                    calls::narrow(b.attn_out, state.branch.0, n * dim),
                )
                .map_err(what)?;
            } else {
                self.stated_ffn(
                    (stated, state),
                    &tensors.ffn,
                    b,
                    layer,
                    n,
                    share,
                    layer >= crate::plan::description().values().n_layers,
                )?;
            }
            match sp {
                Some(sp) => self.sp_collective(
                    rows,
                    "reduce_scatter",
                    false,
                    b.attn_out,
                    b.reduced + (sp.first * dim * 2) as u64,
                    sp.part * dim,
                )?,
                None => self.reduce_layer_rows(
                    rows,
                    "all_reduce",
                    span(b.attn_out, n * dim * 2),
                    span(b.reduced, n * dim * 2),
                    n,
                )?,
            }
            if let Some(dir) = dump.as_deref() {
                self.rows_dump(dir, &name, &[("out", b.reduced, n * dim * 2)], 0, n)?;
            }
            // The sum arrives on the BF16 wire: the manifold leave rounds the stream to the
            // producer's BF16, the low-rank one keeps its f32 stream (D128's wire half).
            match (&stated.residual, state.mix) {
                (StatedResidual::Manifold(mixer), RowsMix::Manifold(rows_mix)) => mixer.leave(
                    &mix_cx,
                    (
                        Deviceptr(own(b.stream, hc * dim * 4)),
                        Deviceptr(own(b.reduced, dim * 2)),
                        own_rows(rows_mix, mixer.mixes()).coeffs,
                    ),
                    (true, true),
                ),
                (StatedResidual::LowRank { mixer, .. }, RowsMix::LowRank(rows_mix)) => mixer.leave(
                    &mix_cx,
                    (
                        Deviceptr(own(b.stream, hc * dim * 4)),
                        Deviceptr(own(b.reduced, dim * 2)),
                        // The plain residual adds its branch with weight one.
                        (!mixer.plain())
                            .then_some(own_low_rank(rows_mix, mixer.geometry_of()).injection),
                    ),
                    true,
                ),
                _ => {
                    return Err(format!(
                        "rows layer {layer}: the rows' mix is not the stack's residual"
                    ));
                }
            }
            .map_err(what)?;
        }
        let tapped = rows
            .dflash_tap
            .as_ref()
            .is_some_and(|(_, _, targets, _)| targets.contains(&layer));
        // A split chunk's streams are whole again where a reader takes every row: a DFlash 2 tap,
        // and past the stack's last layer the head, the drafter's seed and its rings. A draft
        // stage's own streams (which only its keys and values leave) stay split.
        if let Some(sp) = sp.filter(|_| {
            stream == rows.b.stream
                && (tapped || layer + 1 == crate::plan::description().values().n_layers)
        }) {
            self.sp_collective(
                rows,
                "all_gather_stream",
                true,
                own(b.stream, hc * dim * 4),
                b.stream,
                sp.part * hc * dim * 2,
            )?;
        }
        if let Some((kernel, features, ref targets, feature_width)) = rows.dflash_tap
            && let Some(slot) = targets.iter().position(|&id| id == layer)
        {
            self.cuda.launch(
                kernel,
                (dim.div_ceil(256) as u32, n as u32, 1),
                (256, 1, 1),
                &[
                    b.stream,
                    features.0,
                    dim as u64,
                    self.hc_mult as u64,
                    feature_width as u64,
                    slot as u64,
                ],
            )?;
        }
        Ok(())
    }

    /// Layer `layer`'s PLE branch over the pass's rows (doc 09 P2), added to the widened residual
    /// before the block's first mix, as the host walk and the crate add it. The rows' looked-up
    /// codes were staged by [Self::ple_set_rows]; a pass whose rows were not is refused by name.
    /// The projections keep the row GEMV's bits on a decode or verify pass at any row count and
    /// take the bulk tile only on a prompt chunk ([Self::stated_bulk], D143), and keep their f32
    /// output unheld (the producer's f32 branch) unless the stream is typed. A pass longer than [PLE_CHUNK] walks it a chunk at a
    /// time, each piece's convolution resuming from the lane's history (a verify pass, which
    /// keeps snapshots, is never that long).
    fn run_ple_stated(
        &self,
        rows: &RowsState,
        (stated, state): (&StatedDevice, &StatedRows),
        tensors: &PleTensors,
        layer: usize,
        (p0, n): (usize, usize),
    ) -> Result<(), String> {
        let what = |error: sparkflash_model::backend::BackendError| {
            format!("rows layer {layer} PLE: {error}")
        };
        let (ple, ple_rows) = match (stated.ple.as_ref(), state.ple.as_ref()) {
            (Some(ple), Some(ple_rows)) => (ple, ple_rows),
            _ => {
                return Err(format!(
                    "rows layer {layer}: a PLE layer on a device or rows state that carved no PLE"
                ));
            }
        };
        let place = super::rows::ple_place(layer)?;
        {
            let staged = ple.staged.borrow();
            let mut covered = vec![false; n];
            for &(_, row0, count) in staged.iter().filter(|entry| entry.0 == ple_rows.codes.0) {
                let end = (row0 + count).min(n);
                if row0 < end {
                    covered[row0..end].fill(true);
                }
            }
            if let Some(row) = covered.iter().position(|&on| !on) {
                return Err(format!(
                    "rows layer {layer}: PLE row {row} of a {n}-row pass at position {p0} was never \
                     staged (ple_set_rows); the branch is refused rather than run over stale codes"
                ));
            }
        }
        // The pass's last PLE layer spends its rows: the next pass stages its own.
        if place + 1 == ple.scales.len() {
            ple.staged
                .borrow_mut()
                .retain(|entry| entry.0 != ple_rows.codes.0);
        }
        let segments = self.ple_segments(rows, layer, (p0, n))?;
        let share = self.stated_share()?;
        let values = crate::plan::description().values();
        let eps = values.norm_eps as f32;
        // A stated BF16 stream runs the branch in the producer's types (doc 09 N3): the
        // projections held, the rest in PleLayer's typed kernels. A prompt chunk takes the bulk
        // tiles; a decode or verify step keeps the row GEMV's bits at any row count, so a lane's
        // rows do not change with the lanes stepped beside it (doc 09 D143).
        let typed = values.stated().bf16_stream;
        let tiles = self.stated_tiles(state, n);
        let linear = |matrix: TiledMatrix| TiledLinear {
            body: &stated.tiled,
            scratch: &state.scratch,
            matrix: self.dense.borrow().resolve(matrix),
            exact: !tiles,
            held: typed,
            stage: None,
        };
        let (key, value) = (linear(tensors.key), linear(tensors.value));
        let body = PleLayer {
            key: &key,
            value: &value,
            norm_key: tensors.norm_key,
            norm_query: tensors.norm_query,
            norm_conv: tensors.norm_conv,
            conv: tensors.conv,
            typed,
        };
        let (embed, width) = (ple.geometry.embed, ple.geometry.width());
        let mut first = 0;
        while first < n {
            let count = (n - first).min(ple_rows.chunk);
            let pieces;
            let segments = if count == n {
                &segments
            } else {
                if segments.iter().any(|segment| !segment.snapshots.is_empty()) {
                    return Err(format!(
                        "rows layer {layer}: a {n}-row PLE pass keeps snapshots and is longer than \
                         the branch's {} scratch rows",
                        ple_rows.chunk
                    ));
                }
                pieces = chunk_segments(&segments, first, count);
                &pieces
            };
            body.run(
                &RowsCx::new(self.cuda, count, share).with_segments(segments),
                &ple.kernels,
                &ple.geometry,
                &ple_rows.scratch,
                (
                    Deviceptr(ple_rows.codes.0 + ((place * ple_rows.rows + first) * embed) as u64),
                    ple.scales[place],
                    Deviceptr(rows.b.stream + (first * width * 4) as u64),
                ),
                eps,
            )
            .map_err(what)?;
            first += count;
        }
        Ok(())
    }

    /// The token mixer over the normed rows into the f32 branch.
    fn stated_mixer(
        &self,
        rows: &RowsState,
        (stated, state): (&StatedDevice, &StatedRows),
        tensors: &StatedLayer,
        layer: usize,
        segs: &[super::lanes::Seg],
        n: usize,
    ) -> Result<(), String> {
        let what =
            |error: sparkflash_model::backend::BackendError| format!("rows layer {layer}: {error}");
        let share = self.stated_share()?;
        let b = rows.b;
        let eps = crate::plan::description().values().norm_eps as f32;
        // A prompt chunk's mixer projections take the bulk tiles, as both crates' prefill did
        // (`gemv`, the bulk GEMM past the row tile); an indexer's keep the row GEMV's bits, so a
        // chunk selects as its tokens would. A decode or verify step keeps the row GEMV's, and so
        // does a chunk whose rows keep a step's bits ([Self::stated_tiles]).
        let tiles = self.stated_tiles(state, n);
        let linear = |matrix: TiledMatrix| TiledLinear {
            body: &stated.tiled,
            scratch: &state.scratch,
            matrix: self.dense.borrow().resolve(matrix),
            exact: !tiles,
            held: true,
            stage: None,
        };
        let normed = Deviceptr(b.normed);
        match (&tensors.mixer, tensors.block.mixer) {
            (MixerTensors::Kda(kda), StatedMixer::Kda) => {
                let (recurrent, segments) =
                    self.recurrent_segments(rows, layer, segs, "Kimi Delta Attention")?;
                let RecurrentBody::Kda {
                    chunk,
                    rows: scratch,
                    conv: joined,
                    lower_bound,
                } = &recurrent.body
                else {
                    return Err(format!(
                        "rows layer {layer}: a Kimi Delta Attention block in a stack whose recurrent rows are a Gated DeltaNet's"
                    ));
                };
                let geometry = recurrent.geometry;
                let mut at = 0;
                for (conv, rows) in kda.conv.iter().zip([
                    geometry.key_width(),
                    geometry.key_width(),
                    geometry.value_width(),
                ]) {
                    let bytes = rows * geometry.taps * 2;
                    self.cuda.copy_dtod_async(&joined.offset(at), conv, bytes)?;
                    at += bytes;
                }
                let staged = |matrix: TiledMatrix| TiledLinear {
                    stage: Some((stated.token[0], state.stage)),
                    ..linear(matrix)
                };
                let qkv = kda.qkv.map(staged);
                let forget = (linear(kda.forget.0), linear(kda.forget.1));
                let gate = (linear(kda.gate.0), linear(kda.gate.1));
                let (write, out) = (linear(kda.b), linear(kda.out));
                KdaLayer {
                    qkv: [&qkv[0], &qkv[1], &qkv[2]],
                    forget: (&forget.0, &forget.1),
                    gate: (&gate.0, &gate.1),
                    b: &write,
                    out: &out,
                    conv: *joined,
                    decay: kda.decay,
                    norm: kda.norm,
                    held: true,
                }
                .run(
                    &RowsCx::new(self.cuda, n, share).with_segments(&segments),
                    (chunk, recurrent.scan),
                    &geometry,
                    scratch,
                    (normed, state.branch),
                    (eps, *lower_bound),
                )
                .map_err(what)
            }
            (MixerTensors::Gdn(gdn), StatedMixer::Gdn) => {
                let (recurrent, segments) =
                    self.recurrent_segments(rows, layer, segs, "Gated DeltaNet")?;
                let RecurrentBody::Gdn {
                    chunk,
                    rows: scratch,
                } = &recurrent.body
                else {
                    return Err(format!(
                        "rows layer {layer}: a Gated DeltaNet block in a stack whose recurrent rows are Kimi Delta Attention's"
                    ));
                };
                let (qkv, z, beta, decay, out) = (
                    linear(gdn.qkv),
                    linear(gdn.z),
                    linear(gdn.b),
                    linear(gdn.a),
                    linear(gdn.out),
                );
                sparkflash_ops::roles::GdnLayer {
                    qkv: &qkv,
                    z: &z,
                    b: &beta,
                    a: &decay,
                    out: &out,
                    conv: gdn.conv,
                    decay: gdn.decay,
                    norm: gdn.norm,
                }
                .run(
                    &RowsCx::new(self.cuda, n, share).with_segments(&segments),
                    (chunk, recurrent.scan),
                    &recurrent.geometry,
                    scratch,
                    (normed, state.branch),
                    (
                        eps,
                        crate::plan::description()
                            .values()
                            .stated()
                            .gdn_sigmoid_gate,
                    ),
                )
                .map_err(what)
            }
            (MixerTensors::Gqa(gqa), StatedMixer::Gqa { indexed }) => {
                if indexed != gqa.index.is_some() {
                    return Err(format!(
                        "rows layer {layer}: the block's indexer and its attached tensors disagree"
                    ));
                }
                let grouped = rows.grouped.ok_or_else(|| {
                    format!("rows layer {layer}: the rows state carved no grouped-query rows")
                })?;
                let segments = self.grouped_segments(layer, segs)?;
                let zero_centred = crate::plan::description()
                    .values()
                    .gqa
                    .is_some_and(|geometry| geometry.zero_centred);
                let (q, k, v, o) = (linear(gqa.q), linear(gqa.k), linear(gqa.v), linear(gqa.o));
                let projection = gqa.index.map(|(projection, _)| TiledLinear {
                    exact: true,
                    ..linear(projection)
                });
                let index = match (gqa.index, &projection, grouped.index.as_ref()) {
                    (None, _, _) => None,
                    (Some((_, norms)), Some(projection), Some((indexer, scratch))) => {
                        Some(sparkflash_ops::roles::GqaIndex {
                            indexer,
                            weights: sparkflash_ops::roles::MeanPoolWeights { projection, norms },
                            rows: *scratch,
                        })
                    }
                    _ => {
                        return Err(format!(
                            "rows layer {layer}: a sparse grouped-query block and the rows state carved no indexer"
                        ));
                    }
                };
                let g = gqa.g.map(linear);
                sparkflash_ops::roles::GqaLayer {
                    q: &q,
                    k: &k,
                    v: &v,
                    o: &o,
                    g: g.as_ref(),
                    norms: gqa.norms,
                    index,
                }
                .run(
                    &RowsCx::new(self.cuda, n, share).with_segments(&segments),
                    (&grouped.attention, &grouped.norm),
                    grouped.layer_shape(layer)?,
                    &grouped.rows,
                    (normed, state.branch),
                    (eps, zero_centred),
                )
                .map_err(what)
            }
            (MixerTensors::Absorbed(absorbed), StatedMixer::Absorbed { own_indexer }) => {
                if own_indexer != absorbed.indexer.is_some() {
                    return Err(format!(
                        "rows layer {layer}: the block's indexer and its attached tensors disagree"
                    ));
                }
                let (attention, index) = self.absorbed_segments(layer, segs)?;
                self.stated_absorbed_exec(
                    (stated, state),
                    absorbed,
                    (&attention, &index),
                    normed,
                    n,
                    &format!("rows layer {layer}"),
                    true,
                )
            }
            (_, mixer) => Err(format!(
                "rows layer {layer}: the walk was asked for {mixer:?} and attached another mixer's tensors"
            )),
        }
    }

    /// Runs absorbed MLA cache, optional pooled indexer cache+pick, and optional attend over
    /// `normed` (`[n][dim]` f32), shared by backbone MLA layers and GLM's MTP draft stack.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stated_absorbed_exec(
        &self,
        (stated, state): (&StatedDevice, &StatedRows),
        absorbed: &AbsorbedTensors,
        (attention, index): (&[LaneSegment], &[LaneSegment]),
        normed: Deviceptr,
        n: usize,
        label: &str,
        attend: bool,
    ) -> Result<(), String> {
        let what = |error: sparkflash_model::backend::BackendError| format!("{label}: {error}");
        let share = self.stated_share()?;
        let dim = self.dim;
        let eps = crate::plan::description().values().norm_eps as f32;
        let bulk = self.stated_bulk(state, n);
        // The indexer's projections keep the row GEMV's bits in a chunk: they choose what a row
        // attends over.
        let linear = |matrix: TiledMatrix, exact: bool| TiledLinear {
            body: &stated.tiled,
            scratch: &state.scratch,
            matrix: self.dense.borrow().resolve(matrix),
            exact,
            held: true,
            stage: None,
        };
        let body = stated
            .absorbed
            .ok_or_else(|| format!("{label}: no absorbed attention was opened"))?;
        let scratch = state
            .absorbed
            .ok_or_else(|| format!("{label}: no absorbed rows were carved"))?;
        let selection = state.pooled.ok_or_else(|| {
            format!("{label}: an absorbed block with no indexer rows to select by")
        })?;
        let (q_a, kv_a, q_b, out) = (
            linear(absorbed.q_a, !bulk),
            linear(absorbed.kv_a, !bulk),
            linear(absorbed.q_b, !bulk),
            linear(absorbed.out, !bulk),
        );
        let weights = AbsorbedWeights {
            q_a: &q_a,
            kv_a: &kv_a,
            q_b: &q_b,
            out: &out,
            norms: absorbed.norms,
            kv_b: absorbed.kv_b,
            kv_b_bf16: absorbed.kv_b_bf16,
        };
        let indexer = absorbed.indexer.map(|tensors| {
            (
                linear(tensors.keys, true),
                linear(tensors.gates, true),
                linear(tensors.head_weights, true),
                linear(tensors.queries, true),
                tensors,
            )
        });
        let key_eps = crate::plan::description().values().index_key_norm_eps as f32;
        if bulk {
            // A prompt chunk: every row's latents and indexer keys are cached at once (a row reads
            // only positions at or before its own, all cached by then), the pool scores a CHUNK
            // at a time (their rows span the window), and the attention in one pass when its bulk
            // body takes the rows, else a CHUNK at a time on the token body's logits.
            let cx = RowsCx::new(self.cuda, n, share).with_segments(attention);
            body.cache(
                &cx,
                &weights,
                &scratch,
                normed,
                (eps, stated.e4m3_latent, true),
            )
            .map_err(what)?;
            let q_lora = body.geometry_of().q_lora;
            if let Some((keys, gates, head_weights, queries, tensors)) = indexer.as_ref() {
                let picker = stated
                    .indexer
                    .ok_or_else(|| format!("{label}: no pooled indexer was opened"))?;
                let pooled_weights = PooledWeights {
                    keys,
                    gates,
                    head_weights,
                    queries,
                    key_norm: tensors.key_norm,
                    ape: tensors.ape,
                };
                picker
                    .cache(
                        &RowsCx::new(self.cuda, n, share).with_segments(index),
                        &pooled_weights,
                        &selection,
                        normed,
                        (key_eps, true),
                    )
                    .map_err(what)?;
                if attend {
                    let PooledGeometry {
                        heads, head_dim, ..
                    } = picker.geometry_of();
                    // Every row's queries in one projection (the bulk tile past the row GEMV's
                    // group, at the row GEMV's bits); the scores and picks a CHUNK at a time.
                    picker
                        .project_queries(
                            &RowsCx::new(self.cuda, n, share).with_segments(index),
                            &pooled_weights,
                            &selection,
                            scratch.q_latent,
                        )
                        .map_err(what)?;
                    for first in (0..n).step_by(CHUNK) {
                        let count = CHUNK.min(n - first);
                        let index = chunk_segments(index, first, count);
                        let pooled_rows = PooledRows {
                            queries: selection.queries.offset(first * heads * head_dim * 4),
                            head_weights: selection.head_weights.offset(first * heads * 4),
                            selected: selection.selected.offset(first * MAX_SELECTED_TOKENS * 4),
                            count: selection.count.offset(first * 4),
                            ..selection
                        };
                        picker
                            .pick(
                                &RowsCx::new(self.cuda, count, share).with_segments(&index),
                                &pooled_weights,
                                &pooled_rows,
                                None,
                                // A prompt chunk's run past the row GEMV's batch scores on the
                                // run body, which keeps a tile of pooled keys while it walks
                                // the rows and computes the token kernel's floats bit for bit
                                // (the crate's rule; block_prefill_device pins the parity).
                                (
                                    picker.score_stride(self.max_positions),
                                    sparkflash_ops::gemv::GEMV_MAX_BATCH,
                                    true,
                                ),
                            )
                            .map_err(what)?;
                    }
                }
            }
            if !attend {
                return Ok(());
            }
            if body.bulk_attends(stated.e4m3_latent, true, n) {
                return body
                    .attend(
                        &cx,
                        &weights,
                        &scratch,
                        (selection.selected, selection.count),
                        state.branch,
                        (stated.e4m3_latent, true, true),
                    )
                    .map_err(what);
            }
            for first in (0..n).step_by(CHUNK) {
                let count = CHUNK.min(n - first);
                let attention = chunk_segments(attention, first, count);
                let rows = AbsorbedRows {
                    q_latent: scratch.q_latent.offset(first * q_lora * 4),
                    ..scratch
                };
                body.attend(
                    &RowsCx::new(self.cuda, count, share).with_segments(&attention),
                    &weights,
                    &rows,
                    (
                        selection.selected.offset(first * MAX_SELECTED_TOKENS * 4),
                        selection.count.offset(first * 4),
                    ),
                    state.branch.offset(first * dim * 4),
                    (stated.e4m3_latent, true, true),
                )
                .map_err(what)?;
            }
            return Ok(());
        }
        for first in (0..n).step_by(CHUNK) {
            let count = CHUNK.min(n - first);
            let input = normed.offset(first * dim * 4);
            let selected = selection.selected.offset(first * MAX_SELECTED_TOKENS * 4);
            let picked = selection.count.offset(first * 4);
            let attention = chunk_segments(attention, first, count);
            let cx = RowsCx::new(self.cuda, count, share).with_segments(&attention);
            body.cache(
                &cx,
                &weights,
                &scratch,
                input,
                (eps, stated.e4m3_latent, true),
            )
            .map_err(what)?;
            if let Some((keys, gates, head_weights, queries, tensors)) = indexer.as_ref() {
                let picker = stated
                    .indexer
                    .ok_or_else(|| format!("{label}: no pooled indexer was opened"))?;
                let index = chunk_segments(index, first, count);
                let cx = RowsCx::new(self.cuda, count, share).with_segments(&index);
                let pooled_weights = PooledWeights {
                    keys,
                    gates,
                    head_weights,
                    queries,
                    key_norm: tensors.key_norm,
                    ape: tensors.ape,
                };
                let pooled_rows = PooledRows {
                    selected,
                    count: picked,
                    ..selection
                };
                picker
                    .cache(&cx, &pooled_weights, &pooled_rows, input, (key_eps, true))
                    .map_err(what)?;
                if attend {
                    picker
                        .pick(
                            &cx,
                            &pooled_weights,
                            &pooled_rows,
                            Some(scratch.q_latent),
                            (picker.score_stride(self.max_positions), usize::MAX, true),
                        )
                        .map_err(what)?;
                }
            }
            if attend {
                body.attend(
                    &cx,
                    &weights,
                    &scratch,
                    (selected, picked),
                    state.branch.offset(first * dim * 4),
                    (stated.e4m3_latent, true, self.prompt_rows),
                )
                .map_err(what)?;
            }
        }
        Ok(())
    }

    /// The FFN over the normed rows into the BF16 rows the reduce sums (`attn_out`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stated_ffn<'s>(
        &self,
        (stated, state): (&'s StatedDevice, &'s StatedRows),
        ffn: &FfnTensors,
        b: super::rows::RowsBuffers,
        layer: usize,
        n: usize,
        share: Option<sparkflash_model::TpPlan>,
        draft: bool,
    ) -> Result<(), String> {
        let what =
            |error: sparkflash_model::backend::BackendError| format!("rows layer {layer}: {error}");
        let dim = self.dim;
        let limit = crate::plan::description().values().swiglu_limit as f32;
        let [_, swiglu, combine, narrow, combine_bf16] = stated.token;
        let bulk = self.stated_bulk(state, n);
        let tiles = self.stated_tiles(state, n);
        let linear = |matrix: TiledMatrix, held: bool| TiledLinear::<'s> {
            body: &stated.tiled,
            scratch: &state.scratch,
            matrix: self.dense.borrow().resolve(matrix),
            exact: !tiles,
            held,
            stage: None,
        };
        // A chunk's rows run the bodies at once; a step's a CHUNK at a time.
        let step = if bulk { n.max(1) } else { CHUNK };
        // One gated MLP over `count` rows from `input` into `output` (f32, held). Gate and up stay
        // unrounded: token_swiglu_held, their one reader, holds them on the read.
        let mlp = |cx: &RowsCx<'_, TiledLinear<'s>>,
                   body: &Mlp,
                   input: Deviceptr,
                   output: Deviceptr,
                   count: usize| {
            use sparkflash_ops::roles::DeviceCx;
            let (gate, up, down) = (
                linear(body.gate, false),
                linear(body.up, false),
                linear(body.down, true),
            );
            cx.project(&gate, input, state.gate, count)?;
            cx.project(&up, input, state.up, count)?;
            cx.call(
                swiglu,
                calls::swiglu_held(
                    state.gate.0,
                    state.up.0,
                    state.act.0,
                    count * body.gate.rows,
                    limit,
                ),
            )?;
            cx.project(&down, state.act, output, count)
        };
        let normed = Deviceptr(b.normed);
        match ffn {
            FfnTensors::Dense(body) => {
                for first in (0..n).step_by(step) {
                    let count = step.min(n - first);
                    let cx = RowsCx::new(self.cuda, count, share);
                    mlp(
                        &cx,
                        body,
                        normed.offset(first * dim * 4),
                        state.branch.offset(first * dim * 4),
                        count,
                    )
                    .map_err(what)?;
                }
                RowsCx::<TiledLinear<'_>>::new(self.cuda, n, share)
                    .call(narrow, calls::narrow(b.attn_out, state.branch.0, n * dim))
                    .map_err(what)
            }
            FfnTensors::Moe {
                router,
                route,
                shared,
            } => {
                let widths = stated.widths;
                let (mut experts, mut top_k, mut inter) =
                    (widths.experts, widths.top_k, widths.routed_inter);
                let values = crate::plan::description().values();
                let cx = RowsCx::new(self.cuda, n, share);
                // A softmax route on the typed walk takes its router's logits as the producer's
                // BF16 linear returns them (doc 09 N3, `typed_router`).
                // A token route's router types its logits where the release types its weights.
                let typed_route = match route {
                    StatedRoute::Softmax { .. } => values.stated().bf16_stream,
                    StatedRoute::Token { .. } => {
                        values.stated().typed_router || values.stated().bf16_router_logits
                    }
                    _ => false,
                };
                {
                    use sparkflash_ops::roles::DeviceCx;
                    // The router keeps the row GEMV's bits in a chunk: it chooses the experts.
                    let router = TiledLinear {
                        exact: true,
                        ..linear(*router, typed_route)
                    };
                    cx.project(&router, normed, state.router.logits, n)
                        .map_err(what)?;
                }
                // The tiled experts' tables and, on the softmax route, the shared expert's gate
                // (its row and every row's logit); each arm runs its own router.
                let (tables, gated) = match *route {
                    StatedRoute::Noaux {
                        bias,
                        tables,
                        widths: own,
                    } => {
                        if let Some((own_experts, own_top_k)) = own {
                            if own_experts > widths.experts || own_top_k > widths.top_k {
                                return Err(format!(
                                    "rows layer {layer}: {own_experts} experts top-{own_top_k} \
                                     route past the rows' {} experts top-{}",
                                    widths.experts, widths.top_k
                                ));
                            }
                            (experts, top_k) = (own_experts, own_top_k);
                        }
                        stated
                            .router
                            .run(
                                &cx,
                                RouterRule::NoauxAscending {
                                    bias,
                                    renormalise: values.norm_topk_prob,
                                    scaling: values.route_scale as f32,
                                },
                                &state.router,
                                (experts, top_k),
                                n,
                            )
                            .map_err(what)?;
                        (tables, None)
                    }
                    StatedRoute::SoftmaxTiled {
                        tables,
                        shared_gate,
                        inter: own,
                    } => {
                        // The softmax route's choice and weights (each row's renormalised
                        // weights over the first slots of its probabilities), then the experts
                        // as the noaux route runs them: the producer's FP8 experts are one
                        // module under either router (`finegrained_fp8.py` FP8Experts).
                        let (_, _, gate_logit) = state.runs.ok_or_else(|| {
                            format!(
                                "rows layer {layer}: a softmax route's rows carve no gate logits"
                            )
                        })?;
                        if shared.is_none() {
                            return Err(format!(
                                "rows layer {layer}: the softmax route sums a gated shared expert, \
                                 and this layer has none"
                            ));
                        }
                        if own > inter {
                            return Err(format!(
                                "rows layer {layer}: experts {own} rows wide past the rows' {inter}"
                            ));
                        }
                        inter = own;
                        stated
                            .router
                            .run(
                                &cx,
                                RouterRule::Softmax,
                                &RouterRows {
                                    weights: state.router.logits,
                                    ..state.router
                                },
                                (experts, top_k),
                                n,
                            )
                            .map_err(what)?;
                        (tables, Some((shared_gate, gate_logit)))
                    }
                    StatedRoute::Scaled {
                        bias,
                        layer: scaled,
                    } => {
                        if shared.is_some() {
                            return Err(format!(
                                "rows layer {layer}: the scaled route sums no shared expert, and \
                                 this layer has one"
                            ));
                        }
                        let wired = self.scaled_ffn(
                            (stated, state),
                            (bias, &scaled),
                            (normed, Deviceptr(b.attn_out)),
                            layer,
                            (n, share, draft),
                        )?;
                        if wired {
                            return Ok(());
                        }
                        return RowsCx::<TiledLinear<'_>>::new(self.cuda, n, share)
                            .call(narrow, calls::narrow(b.attn_out, state.branch.0, n * dim))
                            .map_err(what);
                    }
                    StatedRoute::Token {
                        table,
                        form,
                        bias,
                        shared_gate,
                        inter: own,
                        rule,
                    } => {
                        // The layer's own rule on the shared router, the token passes of its
                        // form (each slot's down row weighted), the shared expert (zero where the
                        // layer has none) and its gate's logit, the f32 combine, then the one
                        // narrow onto the BF16 wire (D214). On a BF16 stream the held passes
                        // leave each slot's row BF16 and unweighted, and the held combine weighs
                        // them, sums them in ascending expert order, adds the shared row in BF16
                        // and writes the wire itself.
                        let bodies = stated.experts.as_ref().ok_or_else(|| {
                            format!("rows layer {layer}: a token route opened no expert bodies")
                        })?;
                        let token = bodies.token.as_ref().ok_or_else(|| {
                            format!("rows layer {layer}: a token route opened no token bodies")
                        })?;
                        let passes = token
                            .passes(form)
                            .map_err(|error| format!("rows layer {layer}: {error}"))?;
                        let (sorted, runs, gate_logit) = state.runs.ok_or_else(|| {
                            format!("rows layer {layer}: a token route's rows carve no expert plan")
                        })?;
                        if own > inter {
                            return Err(format!(
                                "rows layer {layer}: experts {own} rows wide past the rows' {inter}"
                            ));
                        }
                        token
                            .router
                            .run(
                                &cx,
                                RouterRule::Route {
                                    score: rule.score,
                                    bias,
                                    renormalise: rule.renormalise,
                                    scaling: rule.scaling,
                                },
                                &state.router,
                                (experts, top_k),
                                n,
                            )
                            .map_err(what)?;
                        if !draft {
                            self.record_routing(state.router.indices.0, layer, n, top_k);
                        }
                        let shape = ExpertShape {
                            experts,
                            top_k,
                            hidden: dim,
                            intermediate: own,
                            weight_stride: top_k,
                        };
                        // The held BF16 experts on the grouped MMA (doc 12 L4) at every row
                        // count: a prompt chunk's rows in one pass, so each expert's weights are
                        // read once for the chunk; a step's a CHUNK at a time, as the token
                        // passes take them.
                        let grouped = match (token.grouped, form) {
                            (Some(grouped), ExpertForm::Bf16)
                                if passes.held()
                                    && sparkflash_ops::roles::GroupedTokenExperts::fits(
                                        sparkflash_ops::roles::GroupedTokenForm::Bf16Held,
                                        dim,
                                        own,
                                        experts,
                                    ) =>
                            {
                                Some((
                                grouped,
                                state.bulk.ok_or_else(|| {
                                    format!(
                                        "rows layer {layer}: the grouped experts' rows carve no \
                                         plan"
                                    )
                                })?,
                                ))
                            }
                            _ => None,
                        };
                        let step = if grouped.is_some() && bulk {
                            n.max(1)
                        } else {
                            CHUNK
                        };
                        for first in (0..n).step_by(step) {
                            use sparkflash_ops::roles::DeviceCx;
                            let count = step.min(n - first);
                            let cx = RowsCx::new(self.cuda, count, share);
                            let input = normed.offset(first * dim * 4);
                            let indices = state.router.indices.offset(first * top_k * 4);
                            let weights = state.router.weights.offset(first * top_k * 4);
                            match grouped {
                                Some((grouped, plan)) => grouped.run(
                                    &cx,
                                    table,
                                    &sparkflash_ops::roles::GroupedTokenRows {
                                        indices,
                                        weights,
                                        input,
                                        sorted: plan.sorted,
                                        items: plan.items,
                                        item_count: plan.item_count,
                                        gate: state.gate,
                                        up: state.up,
                                        activated: state.act,
                                        partials: state.expert_out,
                                    },
                                    shape,
                                    count,
                                    rule.clamp,
                                ),
                                None => passes.run(
                                    &cx,
                                    (table, form.globals()),
                                    &ExpertRows {
                                        indices,
                                        weights,
                                        input,
                                        sorted,
                                        runs,
                                        activated: state.act,
                                        partials: state.expert_out,
                                    },
                                    shape,
                                    count,
                                    (rule.clamp, None),
                                ),
                            }
                            .map_err(what)?;
                            match shared.as_ref() {
                                Some(body) => {
                                    mlp(&cx, body, input, state.shared, count).map_err(what)?;
                                }
                                // The combine always adds a shared row: a layer without one
                                // adds zeros.
                                None => self
                                    .cuda
                                    .memset_d8_async(state.shared, 0, count * dim * 4)
                                    .map_err(|error| {
                                        format!("rows layer {layer}: the shared row: {error}")
                                    })?,
                            }
                            let gate = match shared_gate {
                                Some(matrix) => {
                                    // The gate's logit keeps the row GEMV's bits and stays f32.
                                    let gate = gate_logit.offset(first * 4);
                                    let gate_row = TiledLinear {
                                        exact: true,
                                        ..linear(matrix, false)
                                    };
                                    cx.project(&gate_row, input, gate, count).map_err(what)?;
                                    Some(gate)
                                }
                                None => None,
                            };
                            if passes.held() {
                                let combine = token.held_combine.ok_or_else(|| {
                                    format!(
                                        "rows layer {layer}: held token passes opened no held \
                                         combine"
                                    )
                                })?;
                                let held = calls::combine_held_gated(
                                    (
                                        state.expert_out.0,
                                        state.router.weights.offset(first * top_k * 4).0,
                                        state.shared.0,
                                    ),
                                    (
                                        gate.map_or(0, |gate| gate.0),
                                        state.router.indices.offset(first * top_k * 4).0,
                                        top_k,
                                    ),
                                    b.attn_out + (first * dim * 2) as u64,
                                    (count, top_k, dim),
                                );
                                if token.held_summed {
                                    cx.call(
                                        combine,
                                        calls::combine_held_summed(
                                            held,
                                            values.stated().bf16_combine,
                                            rule.sum_scale,
                                        ),
                                    )
                                } else {
                                    cx.call(combine, held)
                                }
                                .map_err(what)?;
                                continue;
                            }
                            bodies
                                .combine
                                .run(
                                    &cx,
                                    state.branch.offset(first * dim * 4),
                                    (state.expert_out, state.shared, gate),
                                    Injection::NONE,
                                    (top_k, dim),
                                    count,
                                )
                                .map_err(what)?;
                        }
                        if passes.held() {
                            return Ok(());
                        }
                        return RowsCx::<TiledLinear<'_>>::new(self.cuda, n, share)
                            .call(narrow, calls::narrow(b.attn_out, state.branch.0, n * dim))
                            .map_err(what);
                    }
                    StatedRoute::Softmax {
                        table,
                        form,
                        shared_gate,
                        inter,
                        inputs,
                    } => {
                        // The crate's order (doc 09 M3, before N3's bit change): the softmax top-k
                        // over every expert in f32, its renormalised weights over the first slots
                        // of each row's probabilities; the NVFP4 experts on the shared token
                        // passes over the f32 rows (W4A16), each slot's down row weighted; the
                        // shared expert and its sigmoid gate's logit; the f32 combine, then the
                        // one narrow onto the BF16 wire.
                        let bodies = stated.experts.as_ref().ok_or_else(|| {
                            format!("rows layer {layer}: a softmax route opened no expert bodies")
                        })?;
                        let passes = bodies
                            .passes(form)
                            .map_err(|error| format!("rows layer {layer}: {error}"))?;
                        let (sorted, runs, gate_logit) = state.runs.ok_or_else(|| {
                            format!(
                                "rows layer {layer}: a softmax route's rows carve no expert plan"
                            )
                        })?;
                        let body = shared.as_ref().ok_or_else(|| {
                            format!(
                                "rows layer {layer}: the softmax route sums a gated shared expert, \
                                 and this layer has none"
                            )
                        })?;
                        stated
                            .router
                            .run(
                                &cx,
                                RouterRule::Softmax,
                                &RouterRows {
                                    weights: state.router.logits,
                                    ..state.router
                                },
                                (experts, top_k),
                                n,
                            )
                            .map_err(what)?;
                        if !draft {
                            self.record_routing(state.router.indices.0, layer, n, top_k);
                        }
                        let shape = ExpertShape {
                            experts,
                            top_k,
                            hidden: dim,
                            intermediate: inter,
                            weight_stride: experts,
                        };
                        // The typed walk (doc 09 N3): the held passes (each slot's down row BF16
                        // and unweighted), the static rule on their inputs where the layer
                        // states it (the gate/up input staged in the shared row, which the shared
                        // expert writes only after), and the held combine, which weighs each slot
                        // in BF16, sums them in ascending expert order, gates the shared row in
                        // BF16 and writes the BF16 wire itself.
                        let held = passes.held();
                        let rule = match (inputs, bodies.static_rule) {
                            (None, _) => None,
                            (Some((gate_up, down)), Some(kernel)) if held => {
                                Some(sparkflash_ops::roles::StaticInputs {
                                    kernel,
                                    gate_up,
                                    down,
                                    staged: state.shared,
                                })
                            }
                            (Some(_), _) => {
                                return Err(format!(
                                    "rows layer {layer}: the static activation rule runs on the \
                                     held passes with its kernel opened"
                                ));
                            }
                        };
                        // A prompt chunk on the grouped MMA (doc 09 N3): each expert's weights
                        // read once for the chunk's slots, the same held types, the static rule
                        // on both inputs, then the shared expert, its gate's logit and the held
                        // combine over every row at once.
                        if let (true, Some(plan), Some((grouped, ones)), Some(rule), true) = (
                            bulk,
                            state.bulk,
                            bodies.grouped,
                            rule.as_ref(),
                            matches!(form, ExpertForm::Nvfp4 { .. }),
                        ) {
                            use sparkflash_ops::roles::DeviceCx;
                            let run = || -> Result<(), sparkflash_model::backend::BackendError> {
                                grouped.run(
                                    &cx,
                                    (table, form.globals()),
                                    &sparkflash_ops::roles::HeldGroupedRows {
                                        indices: state.router.indices,
                                        input: normed,
                                        staged: rule.staged,
                                        sorted: plan.sorted,
                                        items: plan.items,
                                        item_count: plan.item_count,
                                        activated: state.act,
                                        partials: state.expert_out,
                                        ones,
                                    },
                                    shape,
                                    n,
                                    rule,
                                )?;
                                // The staged input is read; the shared expert's row takes its
                                // place.
                                mlp(&cx, body, normed, state.shared, n)?;
                                let gate_row = TiledLinear {
                                    exact: true,
                                    ..linear(shared_gate, false)
                                };
                                cx.project(&gate_row, normed, gate_logit, n)?;
                                cx.call(
                                    combine,
                                    calls::combine_held_gated(
                                        (state.expert_out.0, state.router.logits.0, state.shared.0),
                                        (gate_logit.0, state.router.indices.0, experts),
                                        b.attn_out,
                                        (n, top_k, dim),
                                    ),
                                )
                            };
                            return run().map_err(what);
                        }
                        // A prompt chunk's plain FP8 experts on the grouped MMA (D95): each
                        // expert's weights read once for the chunk's slots, each slot's down row
                        // weighted as the token passes weigh it, then the shared expert, its
                        // gate's logit and the f32 combine over every row at once.
                        if let (true, Some(plan), Some(grouped), ExpertForm::Fp8, false, None) = (
                            bulk,
                            state.bulk,
                            bodies.fp8_grouped,
                            form,
                            held,
                            rule.as_ref(),
                        ) {
                            use sparkflash_ops::roles::DeviceCx;
                            let run = || -> Result<(), sparkflash_model::backend::BackendError> {
                                grouped.run(
                                    &cx,
                                    table,
                                    &sparkflash_ops::roles::GroupedTokenRows {
                                        indices: state.router.indices,
                                        weights: state.router.logits,
                                        input: normed,
                                        sorted: plan.sorted,
                                        items: plan.items,
                                        item_count: plan.item_count,
                                        gate: state.gate,
                                        up: state.up,
                                        activated: state.act,
                                        partials: state.expert_out,
                                    },
                                    shape,
                                    n,
                                    None,
                                )?;
                                mlp(&cx, body, normed, state.shared, n)?;
                                let gate_row = TiledLinear {
                                    exact: true,
                                    ..linear(shared_gate, false)
                                };
                                cx.project(&gate_row, normed, gate_logit, n)?;
                                bodies.combine.run(
                                    &cx,
                                    state.branch,
                                    (state.expert_out, state.shared, Some(gate_logit)),
                                    Injection::NONE,
                                    (top_k, dim),
                                    n,
                                )?;
                                cx.call(narrow, calls::narrow(b.attn_out, state.branch.0, n * dim))
                            };
                            return run().map_err(what);
                        }
                        for first in (0..n).step_by(CHUNK) {
                            use sparkflash_ops::roles::DeviceCx;
                            let count = CHUNK.min(n - first);
                            let cx = RowsCx::new(self.cuda, count, share);
                            let input = normed.offset(first * dim * 4);
                            let gate = gate_logit.offset(first * 4);
                            passes
                                .run(
                                    &cx,
                                    (table, form.globals()),
                                    &ExpertRows {
                                        indices: state.router.indices.offset(first * top_k * 4),
                                        weights: state.router.logits.offset(first * experts * 4),
                                        input,
                                        sorted,
                                        runs,
                                        activated: state.act,
                                        partials: state.expert_out,
                                    },
                                    shape,
                                    count,
                                    (None, rule.as_ref()),
                                )
                                .map_err(what)?;
                            mlp(&cx, body, input, state.shared, count).map_err(what)?;
                            // The gate's logit keeps the row GEMV's bits and stays f32.
                            let gate_row = TiledLinear {
                                exact: true,
                                ..linear(shared_gate, false)
                            };
                            cx.project(&gate_row, input, gate, count).map_err(what)?;
                            if held {
                                cx.call(
                                    combine,
                                    calls::combine_held_gated(
                                        (
                                            state.expert_out.0,
                                            state.router.logits.offset(first * experts * 4).0,
                                            state.shared.0,
                                        ),
                                        (
                                            gate.0,
                                            state.router.indices.offset(first * top_k * 4).0,
                                            experts,
                                        ),
                                        b.attn_out + (first * dim * 2) as u64,
                                        (count, top_k, dim),
                                    ),
                                )
                                .map_err(what)?;
                                continue;
                            }
                            bodies
                                .combine
                                .run(
                                    &cx,
                                    state.branch.offset(first * dim * 4),
                                    (state.expert_out, state.shared, Some(gate)),
                                    Injection::NONE,
                                    (top_k, dim),
                                    count,
                                )
                                .map_err(what)?;
                        }
                        if held {
                            return Ok(());
                        }
                        return RowsCx::<TiledLinear<'_>>::new(self.cuda, n, share)
                            .call(narrow, calls::narrow(b.attn_out, state.branch.0, n * dim))
                            .map_err(what);
                    }
                };
                // Rows `first..first + count`'s combine: each slot's held down row under its
                // weight and the shared expert's row, gated on the softmax route (whose weights
                // are the first slots of each row's probabilities, summed in ascending expert
                // order, as the producer's loop over the experts hit sums them).
                let combine_rows =
                    |cx: &RowsCx<'_, TiledLinear<'s>>,
                     first: usize,
                     count: usize,
                     combine: Bound|
                     -> Result<(), sparkflash_model::backend::BackendError> {
                        use sparkflash_ops::roles::DeviceCx;
                        let out = b.attn_out + (first * dim * 2) as u64;
                        let Some((shared_gate, gate_logit)) = gated else {
                            return cx.call(
                                combine,
                                calls::combine_held(
                                    (
                                        state.expert_out.0,
                                        state.router.weights.offset(first * top_k * 4).0,
                                        state.shared.0,
                                    ),
                                    out,
                                    (count, top_k, dim),
                                ),
                            );
                        };
                        // The gate's logit keeps the row GEMV's bits and stays f32.
                        let gate = gate_logit.offset(first * 4);
                        let gate_row = TiledLinear {
                            exact: true,
                            ..linear(shared_gate, false)
                        };
                        cx.project(&gate_row, normed.offset(first * dim * 4), gate, count)?;
                        cx.call(
                            combine,
                            calls::combine_held_gated(
                                (
                                    state.expert_out.0,
                                    state.router.logits.offset(first * experts * 4).0,
                                    state.shared.0,
                                ),
                                (
                                    gate.0,
                                    state.router.indices.offset(first * top_k * 4).0,
                                    experts,
                                ),
                                out,
                                (count, top_k, dim),
                            ),
                        )
                    };
                // The coverage dump counts this layer's chosen experts. The ids are already on the
                // device, where the router just wrote them, so a recording build pays one read-back
                // a layer and every other build pays one `Option` check. This is the stated stack's
                // seam: GLM's FFN runs here, not through the part walk's `rows_moe_routed`, so a
                // recorder wired only there would have counted nothing on a GLM run — which is what
                // the first coverage window measured (19 inputs, every layer's hits empty).
                if !draft {
                    self.record_routing(state.router.indices.0, layer, n, top_k);
                }
                let rounding = stated.tiled.rounding();
                let is_bulk = bulk && state.bulk.is_some() && stated.grouped.is_some();
                let expert_queued = if let Some(cache) = stated.expert_cache.as_ref() {
                    cache.prepare_layer(self.cuda, layer, state.router.indices, n * top_k, is_bulk)?
                } else {
                    false
                };
                if let (true, Some(plan), Some(grouped)) =
                    (bulk, state.bulk, stated.grouped.as_ref())
                {
                    let slots = n * top_k;
                    if slots > grouped.slots {
                        return Err(format!(
                            "rows layer {layer}: a chunk of {n} rows routes {slots} slots, past the {} the grouped experts' unit route holds",
                            grouped.slots
                        ));
                    }
                    let max_items = grouped_items(slots, experts);
                    let item_values = max_items * ITEM_ROWS * inter;
                    let scratch = &state.scratch;
                    let codes = (scratch.codes, scratch.code_scales, scratch.code_capacity);
                    // By default the down projection stores each slot's row as BF16 words, the
                    // value token_combine_held holds on its read, and the combine reads those.
                    let bf16_rows = bf16_choices();
                    let run = || -> Result<(), sparkflash_model::backend::BackendError> {
                        // A slot no expert owns is dropped from the plan and its row zeroed: the
                        // down projection writes only the planned slots' rows.
                        grouped.body.plan(
                            &cx,
                            &MoePlanCall::items(
                                state.router.indices.0,
                                plan.sorted.0,
                                (plan.items.0, plan.item_count.0),
                                (slots, experts, top_k),
                                ITEM_ROWS,
                                max_items,
                            )
                            .zeroing(state.expert_out.0, if bf16_rows { dim / 2 } else { dim }),
                        )?;
                        let items = (plan.items, plan.sorted, max_items);
                        // gate and up over the chunk's rows quantised once, each output held, as
                        // the producer's FP8 experts return BF16: token_swiglu_held, their one
                        // reader, rounds them on the read.
                        stated.tiled.quantise_into(&cx, normed, codes, n, dim)?;
                        if expert_queued && let Some(cache) = stated.expert_cache.as_ref() {
                            cache
                                .wait_ready(self.cuda)
                                .map_err(|msg| sparkflash_model::backend::BackendError::new("expert_cache", msg))?;
                        }
                        // By default one launch computes the same codes the four in the other
                        // arm do: the activation's codes land in `act`, its scales in `gate`,
                        // both unread otherwise, while `codes` still holds the chunk's input.
                        let activation = if fused_swiglu() {
                            grouped.body.project_swiglu(
                                &cx,
                                (tables[0], tables[1]),
                                items,
                                (codes.0, codes.1),
                                (state.act, state.gate),
                                (inter, dim, top_k),
                                limit,
                            )?;
                            (state.act, state.gate)
                        } else {
                            for (table, out) in [(tables[0], state.gate), (tables[1], state.up)] {
                                grouped.body.project(
                                    &cx,
                                    table,
                                    items,
                                    (codes.0, codes.1),
                                    out,
                                    (inter, dim, top_k),
                                    None,
                                )?;
                            }
                            cx.call(
                                swiglu,
                                calls::swiglu_held(
                                    state.gate.0,
                                    state.up.0,
                                    state.act.0,
                                    item_values,
                                    limit,
                                ),
                            )?;
                            stated.tiled.quantise_into(
                                &cx,
                                state.act,
                                codes,
                                max_items * ITEM_ROWS,
                                inter,
                            )?;
                            (codes.0, codes.1)
                        };
                        // down over the item rows' activations into each slot's own row, at a
                        // unit route, then held by token_combine_held on the read, which applies
                        // the router's weight.
                        let down = (dim, inter, top_k);
                        if bf16_rows {
                            grouped.body.project_bf16_rows(
                                &cx,
                                tables[2],
                                items,
                                activation,
                                state.expert_out,
                                down,
                                grouped.ones,
                            )?;
                        } else {
                            grouped.body.project(
                                &cx,
                                tables[2],
                                items,
                                activation,
                                state.expert_out,
                                down,
                                Some(grouped.ones),
                            )?;
                        }
                        if let Some(body) = shared {
                            mlp(&cx, body, normed, state.shared, n)?;
                        }
                        combine_rows(&cx, 0, n, if bf16_rows { combine_bf16 } else { combine })
                    };
                    return run().map_err(what);
                }
                let quantise = u64::from(stated.quantise);
                for first in (0..n).step_by(CHUNK) {
                    let count = CHUNK.min(n - first);
                    let cx = RowsCx::new(self.cuda, count, share);
                    let input = normed.offset(first * dim * 4);
                    let indices = state.router.indices.offset(first * top_k * 4);
                    let mut shared_done = false;
                    if first == 0 && expert_queued {
                        if let Some(body) = shared {
                            // Overlap shared expert MLP with side-stream expert weight H2D copies.
                            mlp(&cx, body, input, state.shared, count).map_err(what)?;
                            shared_done = true;
                        }
                        if let Some(cache) = stated.expert_cache.as_ref() {
                            cache.wait_ready(self.cuda)?;
                        }
                    }
                    // gate and up on the token's input, down on the pair's activation; each
                    // output held, as the producer's FP8 experts return BF16, by its reader
                    // (token_swiglu_held, token_combine_held) on the read. The probe reads a
                    // decode row's expert outputs itself, so that row's down output is rounded
                    // here.
                    let probe = n == 1 && !draft;
                    let expert = |table: Deviceptr,
                                  (x, y): (Deviceptr, Deviceptr),
                                  (outputs, inputs, per_slot): (usize, usize, u64),
                                  held: bool| {
                        for group in (0..count).step_by(EXPERT_TOKENS) {
                            let tokens = EXPERT_TOKENS.min(count - group);
                            let pairs = tokens * top_k;
                            let x_row = if per_slot == 0 {
                                group * inputs
                            } else {
                                group * top_k * inputs
                            };
                            cx.launch(
                                stated.expert,
                                (
                                    (outputs.div_ceil(EXPERT_TILE) as u32, 1, pairs as u32),
                                    (EXPERT_THREADS, 1, 1),
                                ),
                                &[
                                    table.0,
                                    indices.offset(group * top_k * 4).0,
                                    0,
                                    x.offset(x_row * 4).0,
                                    y.offset(group * top_k * outputs * 4).0,
                                    outputs as u64,
                                    inputs as u64,
                                    top_k as u64,
                                    per_slot,
                                    quantise,
                                ],
                            )?;
                        }
                        if held {
                            sparkflash_ops::roles::round_bf16(
                                &cx,
                                rounding,
                                y,
                                count * top_k * outputs,
                            )?;
                        }
                        Ok(())
                    };
                    expert(tables[0], (input, state.gate), (inter, dim, 0), false).map_err(what)?;
                    expert(tables[1], (input, state.up), (inter, dim, 0), false).map_err(what)?;
                    cx.call(
                        swiglu,
                        calls::swiglu_held(
                            state.gate.0,
                            state.up.0,
                            state.act.0,
                            count * top_k * inter,
                            limit,
                        ),
                    )
                    .map_err(what)?;
                    expert(
                        tables[2],
                        (state.act, state.expert_out),
                        (dim, inter, 1),
                        probe,
                    )
                    .map_err(what)?;
                    if !shared_done && let Some(body) = shared {
                        mlp(&cx, body, input, state.shared, count).map_err(what)?;
                    }
                    combine_rows(&cx, first, count, combine).map_err(what)?;
                }
                // The monitor probe: one row, read once the layer's combine has written it. The
                // recorder's own checks make this a no-op outside the probe step and off rank 0, and
                // the numbers are the ones just computed rather than a second pass over the experts.
                if n == 1 && !draft {
                    self.record_probe_rows(
                        layer,
                        state.router.indices.0,
                        // One row's weights: the softmax route's are its probabilities' first
                        // slots.
                        if gated.is_some() {
                            state.router.logits.0
                        } else {
                            state.router.weights.0
                        },
                        state.expert_out.0,
                        b.attn_out,
                        top_k,
                        dim,
                    );
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkflash_kernels::checkpoint::Checkpoint;
    use sparkflash_kernels::lane_memory::{ChunkDevice, ChunkPool, LaneSpan, Layout};
    use std::cell::RefCell;

    const GLM_CONFIG: &str = include_str!("../../../../models/configs/glm53_flash.hf.json");
    const GRANULARITY: usize = 2 << 20;
    const ROW_QUANTUM: usize = 2048;
    const ONE_MILLION: usize = 1_048_576;
    const DEFAULT_LANE_BUDGET: usize = 24 << 30;

    /// A bulk plan holds every item either grouped body may write: window qs31's memcheck caught
    /// `moe_plan` writing the held NVFP4 walk's 32-slot items past a list sized for the q8 tile's
    /// 128-slot ones (1,024 rows of ten slots over 512 experts: 593 reserved, up to 832 cut).
    #[test]
    fn a_bulk_plan_holds_either_grouped_bodys_items() {
        assert_eq!(grouped_items(10_240, 512), 593);
        assert_eq!(sparkflash_ops::moe::grouped::items(10_240, 512), 832);
        for experts in [8, 64, 128, 256, 512] {
            for slots in (1..=40_960).step_by(37) {
                let held = plan_items(slots, experts);
                assert!(
                    held >= grouped_items(slots, experts),
                    "{slots} slots, {experts}"
                );
                assert!(
                    held >= sparkflash_ops::moe::grouped::items(slots, experts),
                    "{slots} slots, {experts}"
                );
            }
        }
    }

    #[derive(Default)]
    struct MockDevice {
        next: RefCell<u64>,
        copies: RefCell<Vec<(u64, u64, usize)>>,
        unmaps: RefCell<Vec<u64>>,
    }

    impl ChunkDevice for MockDevice {
        fn create(&self, _bytes: usize) -> Result<u64, String> {
            let mut next = self.next.borrow_mut();
            *next += 1;
            Ok(*next)
        }
        fn release(&self, _handle: u64) {}
        fn map(&self, _at: u64, _bytes: usize, _handle: u64) -> Result<(), String> {
            Ok(())
        }
        fn unmap(&self, at: u64, _bytes: usize) -> Result<(), String> {
            self.unmaps.borrow_mut().push(at);
            Ok(())
        }
        fn zero(&self, _at: u64, _bytes: usize) -> Result<(), String> {
            Ok(())
        }
        fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<(), String> {
            self.copies.borrow_mut().push((dst, src, bytes));
            Ok(())
        }
    }

    fn glm_description(world: usize) -> crate::plan::Description {
        let plan = sparkflash_ops::engine_plan::EnginePlan::from_json(
            GLM_CONFIG,
            sparkflash_model::Target::Sm121,
            world,
            0,
        )
        .expect("the real GLM-5.3-Flash plan builds");
        crate::plan::Description::new(plan).expect("the real GLM-5.3-Flash description builds")
    }

    #[allow(clippy::type_complexity)]
    fn build_glm_lane_shape(
        description: &crate::plan::Description,
        max_positions: usize,
        e4m3_latent: bool,
        world: usize,
    ) -> (
        sparkflash_kernels::lane_memory::LaneShape,
        Vec<(
            usize,
            [Option<usize>; super::super::lanes::ABSORBED_REGIONS],
        )>,
        usize,
    ) {
        let mut layout = Layout::default();
        let plans = absorbed_regions_for(description, e4m3_latent).expect("absorbed regions");
        let mut offsets = Vec::with_capacity(plans.len());
        for plan in plans {
            let reg = super::super::lanes::plan_absorbed_regions(&mut layout, max_positions, plan);
            offsets.push((plan.layer, reg));
        }
        let values = description.values();
        let kda_layers = values.kda_layers.len();
        let kda = values.kda.expect("GLM states KDA geometry");
        let heads = kda.heads / world;
        let conv_width = heads * kda.head_dim * 3;
        let history_bytes = conv_width * kda.conv.saturating_sub(1) * 4;
        let state_bytes = heads * kda.head_dim * kda.head_dim * 4;
        let mut recurrent_sizes = Vec::with_capacity(kda_layers * 2);
        for _ in 0..kda_layers {
            recurrent_sizes.push(history_bytes);
            recurrent_sizes.push(state_bytes);
            layout.state(history_bytes);
            layout.state(state_bytes);
        }
        let checkpoint_bytes = Checkpoint::arena_bytes(&recurrent_sizes);
        layout.state(checkpoint_bytes);
        let recurrent_total = recurrent_sizes.iter().sum::<usize>() + checkpoint_bytes;
        (
            layout.finish(GRANULARITY, ROW_QUANTUM),
            offsets,
            recurrent_total,
        )
    }

    #[test]
    fn a2_e4m3_latent_cache_fits_1m_window_with_slide_and_prefix_adoption() {
        let description = glm_description(4);
        let plans_fp8 = absorbed_regions_for(&description, true).expect("fp8 plans");
        let plans_f32 = absorbed_regions_for(&description, false).expect("f32 plans");
        assert_eq!(
            plans_fp8.len(),
            11,
            "GLM-5.3-Flash has 11 sparse MLA layers"
        );
        assert_eq!(
            plans_fp8.iter().filter(|p| p.indexer.is_some()).count(),
            11,
            "all 11 sparse language layers in GLM-5.3-Flash own a pooled indexer (MTP shares the last)"
        );
        for (fp8, f32_plan) in plans_fp8.iter().zip(&plans_f32) {
            assert_eq!(fp8.latent_row_bytes, 512);
            assert_eq!(fp8.scale_row_bytes, Some(16));
            assert_eq!(f32_plan.latent_row_bytes, 2048);
            assert_eq!(f32_plan.scale_row_bytes, None);
        }

        let (shape_fp8, offsets, recurrent_bytes) =
            build_glm_lane_shape(&description, ONE_MILLION, true, 4);
        let (shape_f32, _, _) = build_glm_lane_shape(&description, ONE_MILLION, false, 4);

        let floor_1m = super::super::lanes::slide_floor(ONE_MILLION);
        let fp8_1m_bytes = shape_fp8.chunks_for(ONE_MILLION, floor_1m) * GRANULARITY;
        let f32_1m_bytes = shape_f32.chunks_for(ONE_MILLION, floor_1m) * GRANULARITY;
        eprintln!(
            "GLM-5.3-Flash TP4 lane @ 1M (floor {floor_1m}): E4M3={:.2} GiB, F32={:.2} GiB, 34-KDA state+ckpt={:.2} MiB, stride_fp8={:.2} GiB",
            fp8_1m_bytes as f64 / (1u64 << 30) as f64,
            f32_1m_bytes as f64 / (1u64 << 30) as f64,
            recurrent_bytes as f64 / (1u64 << 20) as f64,
            shape_fp8.stride as f64 / (1u64 << 30) as f64,
        );
        assert!(
            fp8_1m_bytes < 8 << 30,
            "1M E4M3 window should stay under 8 GiB, got {} MiB (recurrent {} MiB)",
            fp8_1m_bytes >> 20,
            recurrent_bytes >> 20,
        );
        assert!(fp8_1m_bytes < DEFAULT_LANE_BUDGET / 3);
        assert!(
            f32_1m_bytes > fp8_1m_bytes * 3,
            "f32 latent should be >3x E4M3 ({} MiB vs {} MiB)",
            f32_1m_bytes >> 20,
            fp8_1m_bytes >> 20,
        );

        let device = MockDevice::default();
        let mut pool = ChunkPool::new(GRANULARITY, DEFAULT_LANE_BUDGET);
        let mut lane0 = LaneSpan::new(0x1000_0000, &shape_fp8);
        let mut lane1 = LaneSpan::new(0x2000_0000, &shape_fp8);

        let rows = 65_536;
        assert!(
            lane0
                .ensure(&device, &shape_fp8, &mut pool, rows)
                .expect("grow")
        );
        let mapped_before = lane0.mapped();
        let floor = super::super::lanes::slide_floor(rows);
        assert!(floor > 0);
        let reclaimed = lane0
            .slide(&device, &shape_fp8, &mut pool, floor)
            .expect("slide");
        assert!(
            reclaimed > 0 && lane0.mapped() < mapped_before,
            "sliding raw indexer keys/gates must reclaim physical chunks (reclaimed {reclaimed})"
        );
        assert_eq!(device.unmaps.borrow().len(), reclaimed);

        device.copies.borrow_mut().clear();
        assert!(
            lane1
                .copy_prefix(&device, &shape_fp8, &mut pool, &lane0, rows, floor)
                .expect("copy_prefix")
        );
        let copies = device.copies.borrow();
        let first_layer_regions = offsets[0].1;
        let latent_off = first_layer_regions[0].expect("latent");
        let scales_off = first_layer_regions[1].expect("scales");
        assert!(
            copies
                .iter()
                .any(|&(dst, _, len)| dst == lane1.base() + latent_off as u64 && len == rows * 512),
            "prefix adoption must copy the E4M3 latent codes"
        );
        assert!(
            copies
                .iter()
                .any(|&(dst, _, len)| dst == lane1.base() + scales_off as u64 && len == rows * 16),
            "prefix adoption must copy the E4M3 block scales"
        );
        assert_eq!(copies.len(), 11 * 2 + 11 * 3);
        lane0
            .release(&device, &shape_fp8, &mut pool)
            .expect("release 0");
        lane1
            .release(&device, &shape_fp8, &mut pool)
            .expect("release 1");
    }

    #[test]
    fn a2_shared_indexer_layer_allocates_no_indexer_regions() {
        const TINY: &str =
            include_str!("../../../sparkflash-engine/tests/fixtures/glm-tiny/config.json");
        let plan = sparkflash_ops::engine_plan::EnginePlan::from_json(
            TINY,
            sparkflash_model::Target::Sm121,
            1,
            0,
        )
        .expect("glm-tiny plan");
        let description = crate::plan::Description::new(plan).expect("glm-tiny description");
        let plans = absorbed_regions_for(&description, true).expect("tiny absorbed plans");
        assert_eq!(plans.len(), 3);
        assert!(plans[0].indexer.is_some(), "L3 owns an indexer");
        assert!(plans[1].indexer.is_some(), "L6 owns an indexer");
        assert!(plans[2].indexer.is_none(), "L7 shares L6's selection");
    }

    #[test]
    fn a2_profile_switch_selects_e4m3_by_default_and_f32_when_asked() {
        assert!(latent_cache_fp8_for(None));
        assert!(latent_cache_fp8_for(Some(
            sparkflash_model::profile::LatentCacheMode::Auto
        )));
        assert!(latent_cache_fp8_for(Some(
            sparkflash_model::profile::LatentCacheMode::Fp8
        )));
        assert!(!latent_cache_fp8_for(Some(
            sparkflash_model::profile::LatentCacheMode::F32
        )));
    }

    #[test]
    fn k4_kda_interleaves_prompt_chunks_while_gdn_stays_refused() {
        assert!(crate::plan::interleaves(sparkflash_model::Part::KdaScan));
        assert!(!crate::plan::interleaves(sparkflash_model::Part::GdnScan));
        // Q2: a grouped-query layer's chunks write and read its lane's cache in order at each
        // layer, as the MLA's do.
        assert!(crate::plan::interleaves(
            sparkflash_model::Part::GqaAttention
        ));

        let description = glm_description(4);
        let non_interleaving = description
            .plan()
            .stacks()
            .iter()
            .filter(|stack| stack.kind == sparkflash_model::StackKind::Language)
            .flat_map(|stack| &stack.blocks)
            .find_map(|block| {
                block
                    .parts
                    .iter()
                    .find(|instance| !crate::plan::interleaves(instance.part))
                    .map(|instance| (block.index, instance.part))
            });
        assert_eq!(
            non_interleaving, None,
            "every GLM language block interleaves"
        );
    }
}
