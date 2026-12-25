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

//! The block-attention residual's stack on the stated walk (doc 09 A, C, M and R, Inkling's):
//! every sublayer reads its input as the block residual's mix over the position's block summaries
//! and its partial stream ([BlockResidualMixer::enter]), under its own norms; the token mixer is
//! relative attention over its short-convolved keys and values ([RelativeAttention],
//! [ChunkConv]); the FFN is the routed experts in their release's scaled forms
//! ([ScaledExperts]) under the shared noaux router; each sublayer's sum arrives on the base's
//! BF16 wire, passes its static output convolution and leaves through the block residual
//! ([BlockResidualMixer::leave]). The head reads its own entry and the final norm, and its
//! logits are softcapped and cut at the unpadded vocabulary on the device.
//!
//! The host reference (`sparkflash-engine` `forward::relative` and the block
//! residual of `forward::stated`) walks the same order. Its arithmetic is held by device equals
//! host on the `inkling` synthetic variant at worlds 1, 2 and 4 (doc 09); the walk's one bit
//! change is version 3's.

use super::rows::{RowsCx, RowsState, TiledLinear, span};
use sparkflash_engine::tensor::STACK_TENSORS as STACK;

use super::stated::{FfnTensors, StatedDevice, StatedRoute, StatedRows, claim, named};
use super::*;
use sparkflash_kernels::images::Image;
use sparkflash_ops::calls;
use sparkflash_ops::gdn::{ChunkConv, ConvRows, StreamConv, StreamStore};
use sparkflash_ops::plan::Precision;
use sparkflash_ops::relative_walk::{
    ChunkScratch, KeyTables, PromptPlanes, RelativeWalk, RowScratch,
};
use sparkflash_ops::roles::{
    BlockResidualMixer, BlockResidualRows, Bound, ExpertWalk as ScaledExpertWalk, KernelTable,
    Launcher, Norm, RelativeAttention, RelativeCache, RelativeLayer, RelativeRows, ScaledExperts,
    ScaledForm, ScaledLayer, ScaledMatrix, ScaledRows, ScaledShape, ScaledTable,
};
use sparkflash_ops::tiled::TiledMatrix;

/// The rows one scaled-expert pass carves its slot scratch for; a longer pass walks them this
/// many rows at a time (each slot's band, activation and down row are its own, so the walk is the
/// same arithmetic in pieces).
const SCALED_CHUNK: usize = 512;

/// The rows a bulk state's prompt pass walks its scaled experts at a time on the grouped MMA
/// ([ScaledExpertWalk::Mma]): up to a 4096-row tick's, so an expert's item reads its weights
/// for as many rows as the pass has (the gate/up pass reads its weights in about the same time
/// for 4096 rows as for 2048; the slot scratch is ~205 KB a row).
const SCALED_MMA_CHUNK: usize = 4096;

/// The switch for [SCALED_MMA_CHUNK]: the rows a prompt pass walks its scaled experts at a time,
/// a multiple of 512 (the pass carves its slot scratch for that many). The arithmetic is the same
/// at any size; a larger walk reads each expert's weights for more rows and carves more memory.
const SCALED_MMA_CHUNK_ENV: &str = "SPARKFLASH_EXPERT_CHUNK";

/// [SCALED_MMA_CHUNK_ENV]'s rows, or [SCALED_MMA_CHUNK] unset.
fn scaled_mma_chunk() -> Result<usize, String> {
    match std::env::var(SCALED_MMA_CHUNK_ENV).ok().as_deref() {
        None | Some("") => Ok(SCALED_MMA_CHUNK),
        Some(value) => match value.parse::<usize>() {
            Ok(rows) if rows >= SCALED_CHUNK && rows.is_multiple_of(SCALED_CHUNK) => Ok(rows),
            _ => Err(format!(
                "{SCALED_MMA_CHUNK_ENV}={value} is not a row count: use a multiple of \
                 {SCALED_CHUNK} (unset: {SCALED_MMA_CHUNK})"
            )),
        },
    }
}

/// The bands a bulk prompt pass's block-scaled expert walk ([ScaledExpertWalk::Mma]) runs its
/// down pass and mix over, one after another (`prefill.expert_down_bands`,
/// `SPARKFLASH_EXPERT_DOWN_BANDS`): the per-slot f32 down rows (`[slots][hidden]`, 147 KB a
/// prompt row at Inkling's top-8) shrink to a band's columns. Each output column is the same sum
/// in the same order at any band count, so this trades only launches for memory. A divisor of the
/// hidden size whose bands are whole 128-column panels; unset is 1 (whole rows).
///
/// The band width for a hidden size of `dim`: `dim / bands`.
fn down_band(dim: usize) -> Result<usize, String> {
    let bands = sparkflash_model::active_profile()
        .prefill
        .expert_down_bands
        .unwrap_or(1);
    if bands == 0
        || !dim.is_multiple_of(bands)
        || !(dim / bands).is_multiple_of(sparkflash_ops::moe::grouped::DOWN_COLUMNS)
    {
        return Err(format!(
            "prefill.expert_down_bands = {bands} (SPARKFLASH_EXPERT_DOWN_BANDS): the bands must \
             split hidden {dim} into whole panels of {} columns (unset: 1)",
            sparkflash_ops::moe::grouped::DOWN_COLUMNS
        ));
    }
    Ok(dim / bands)
}

/// One sublayer's entry through the block residual: its bank of queries (`[nq][dim]` f32; `None`
/// at layer 0's attention, which reads the stream itself), the inputs it reads, each input's norm
/// gains (BF16; the attention's query input under `attn_norm`, a full layer's key and value
/// inputs under their own), and the sublayer's static output convolution (BF16 `[dim][kernel]`).
#[derive(Debug, Clone, Copy)]
pub(super) struct BlockEntry {
    pub(super) queries: Option<Deviceptr>,
    pub(super) nq: usize,
    pub(super) norms: [Deviceptr; 3],
    pub(super) conv: Deviceptr,
}

/// The block residual's bodies: the mixer, the head's entry, the summary span, the output and
/// key/value convolutions, the norms and the stack's epilogues.
pub(super) struct BlockStack {
    pub(super) mixer: BlockResidualMixer,
    pub(super) head: BlockEntry,
    pub(super) per_block: usize,
    pub(super) conv: ChunkConv,
    /// The static output convolution from the BF16 wire straight into the stream.
    pub(super) stream_conv: StreamConv,
    pub(super) dynamic: ChunkConv,
    pub(super) kernel: usize,
    pub(super) norm: Norm,
    /// `epilogue_widen_f32` and `epilogue_position_taus`.
    pub(super) epilogues: [Bound; 2],
    pub(super) relative: Option<RelativeAttention>,
    pub(super) geometry: Option<RelativeRank>,
    /// The stated embedding norm's gains (BF16), applied to the looked-up rows at layer 0.
    pub(super) embed_norm: Option<Deviceptr>,
    /// On a BF16 stream (D128: BF16 where the producer is BF16), whether the walk's module outputs are held to BF16 on
    /// their stores: the norms (each the f32 row times the widened gain, rounded once), the
    /// sublayers' output convolutions and the stream after each FFN's leave.
    pub(super) held: bool,
}

/// The relative attention's rank geometry: the body's, the convolution taps, the window and the
/// bank's distances, and the full layers' log scaling.
#[derive(Debug, Clone, Copy)]
pub(super) struct RelativeRank {
    pub(super) body: calls::RelativeGeometry,
    pub(super) window: usize,
    pub(super) rel_extent: usize,
    pub(super) log_scaling: Option<(f32, f32)>,
}

impl RelativeRank {
    pub(super) fn query_width(&self) -> usize {
        self.body.heads * self.body.head_dim
    }

    pub(super) fn kv_width(&self) -> usize {
        self.body.kv_heads * self.body.head_dim
    }
}

/// A relative layer's key and value convolutions: a windowed layer's static taps (BF16
/// `[kv][kernel]`), or a full layer's tables (BF16 `[kernel][kv]`) and the projections of each
/// row's own taps (`[kv_heads * kernel, dim]`).
// A layer holds one, by value beside its other Copy tensors; boxing the full layer's form would
// cost the Copy for 200 bytes a layer.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy)]
pub(super) enum RelativeConv {
    Static([Deviceptr; 2]),
    Dynamic {
        tables: [Deviceptr; 2],
        taps: [TiledMatrix; 2],
    },
}

/// A relative-attention block's tensors on this rank.
#[derive(Debug, Clone, Copy)]
pub(super) struct RelativeTensors {
    pub(super) q: TiledMatrix,
    pub(super) k: TiledMatrix,
    pub(super) v: TiledMatrix,
    pub(super) rel: TiledMatrix,
    pub(super) gate: TiledMatrix,
    pub(super) sink: TiledMatrix,
    pub(super) o: TiledMatrix,
    pub(super) layer: RelativeLayer,
    pub(super) conv: RelativeConv,
    pub(super) windowed: bool,
}

/// A rows state's block-residual rows, `d` rows each.
#[derive(Debug, Clone)]
pub(super) struct BlockRows {
    residual: BlockResidualRows,
    /// `[d][3][dim]` f32, an entry's mixed inputs.
    entry: Deviceptr,
    /// The full layer's key and value inputs, normed, `[d][dim]` f32 each.
    inputs: [Deviceptr; 2],
    /// The sublayer's summed rows widened to f32, and their output convolution, `[d][dim]`.
    wide: Deviceptr,
    conv_out: Deviceptr,
    relative: Option<RelativePassRows>,
    /// The scaled experts' slot scratch, the rows one pass walks at a time, and under
    /// [ScaledExpertWalk::Check] the MMA's mix rows beside the item walk's.
    scaled: Option<(ScaledRows, usize, Option<Deviceptr>)>,
    /// A verify state's snapshots of every relative block's four convolution histories after
    /// each pass row, in the lane's order ([relative_history_sizes]), for the kept row's commit.
    pub(super) snapshots: Option<sparkflash_kernels::checkpoint::VerifySnapshots>,
    /// What the residual's statistics rows carry for the next entry, when the last entry was
    /// chained and scored that entry's queries ([BlockResidualMixer::enter_chained]).
    carry: std::cell::Cell<Option<CarryTag>>,
}

/// The entry a chained block-residual entry scored its summary rows for: sublayer `sublayer` of
/// layer `layer` over the first `n` rows of `stream`, whose first `scored` summary rows the carry
/// holds. Any other entry finds no carry and reads its whole stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CarryTag {
    layer: usize,
    sublayer: usize,
    stream: u64,
    n: usize,
    scored: usize,
}

#[derive(Debug, Clone, Copy)]
struct RelativePassRows {
    pass: RelativeRows,
    /// The raw key and value projections and their convolutions, `[d][kv]` f32.
    raw: [Deviceptr; 2],
    convolved: [Deviceptr; 2],
    /// A full layer's per-row taps, `[d][kv_heads * kernel]` f32 each.
    taps: [Deviceptr; 2],
    /// A full layer's per-row temperatures, `[d]` f32.
    taus: Deviceptr,
    /// Under the fast walks, a prompt pass's tensor-core buffers ([ChunkScratch]).
    chunk: Option<ChunkScratch>,
    /// Under the fast walks, a decode or verify pass's split-key span ([RowScratch]); a bulk
    /// state's passes are prompts and carve none.
    split: Option<RowScratch>,
    /// Under [RelativeWalk::Check], the fast walks' BF16 output beside the exact one's.
    check: Option<Deviceptr>,
}

/// The planes the relative attention's tensor-core prompt walk carries q and the softmax
/// weights on: one when the profile's `prefill.activation` is `bf16` (the producer's bfloat16
/// compute: one BF16 copy of the prompt inputs, D155), the head-and-remainder split otherwise. `fp8` names the GEMMs' quantised
/// activations, which the attention has none of, so it keeps the split.
pub(super) fn prompt_planes(
    mode: Option<sparkflash_model::profile::ActivationMode>,
) -> PromptPlanes {
    match mode {
        Some(sparkflash_model::profile::ActivationMode::Bf16) => PromptPlanes::Bf16,
        Some(
            sparkflash_model::profile::ActivationMode::Split
            | sparkflash_model::profile::ActivationMode::Fp8,
        )
        | None => PromptPlanes::Split,
    }
}

/// The relative attention's geometry on this rank, or `None` for a stack with no relative block.
///
/// # Errors
/// Relative blocks and no geometry or short convolution, or heads that do not split over the
/// world.
pub(super) fn relative_rank() -> Result<Option<(RelativeRank, usize)>, String> {
    let description = crate::plan::description();
    let values = description.values();
    if values.relative_layers.is_empty() {
        return Ok(None);
    }
    let geometry = values
        .relative
        .ok_or("rows relative attention: the stack has relative blocks and no geometry")?;
    let kernel = values
        .short_conv
        .ok_or("rows relative attention: the stack has relative blocks and no short convolution")?
        .kernel;
    let world = description.plan().tp().world();
    if world == 0
        || !geometry.heads.is_multiple_of(world)
        || !geometry.kv_heads.is_multiple_of(world)
    {
        return Err(format!(
            "rows relative attention: {} query heads and {} key/value heads do not split over \
             {world} ranks",
            geometry.heads, geometry.kv_heads
        ));
    }
    Ok(Some((
        RelativeRank {
            body: calls::RelativeGeometry {
                heads: geometry.heads / world,
                kv_heads: geometry.kv_heads / world,
                head_dim: geometry.head_dim,
                d_rel: geometry.d_rel,
                qk_clip: geometry.qk_clip as f32,
                rel_clip: geometry.rel_clip as f32,
                value_norm: geometry.value_norm,
                eps: values.norm_eps as f32,
            },
            window: geometry.window,
            rel_extent: geometry.rel_extent,
            log_scaling: geometry
                .log_scaling
                .map(|(floor, alpha)| (floor as f32, alpha as f32)),
        },
        kernel,
    )))
}

/// The relative layers whose lanes keep [KeyTables]: the full ones, under the fast walks.
///
/// # Errors
/// As [relative_rank] and [RelativeWalk::from_env], or a relative layer whose block is not
/// stated.
pub(super) fn relative_table_layers() -> Result<Vec<usize>, String> {
    let Some((rank, _)) = relative_rank()? else {
        return Ok(Vec::new());
    };
    if !RelativeWalk::from_env(&rank.body)?.fast() {
        return Ok(Vec::new());
    }
    relative_full_layers()
}

/// The relative layers that attend over the whole context; the others read a window.
///
/// # Errors
/// A relative layer whose block is not stated.
pub(super) fn relative_full_layers() -> Result<Vec<usize>, String> {
    let description = crate::plan::description();
    let mut layers = Vec::new();
    for &layer in &description.values().relative_layers {
        match description.block_steps(layer)? {
            crate::plan::BlockSteps::Stated(block) => {
                if matches!(
                    block.mixer,
                    crate::plan::StatedMixer::Relative { windowed: false }
                ) {
                    layers.push(layer);
                }
            }
            other => {
                return Err(format!(
                    "rows relative attention: layer {layer} is relative and runs {other:?}"
                ));
            }
        }
    }
    Ok(layers)
}

/// Each relative layer's four convolution histories' bytes, in layer order: the keys' and the
/// values' (`kernel - 1` raw rows of this rank's key/value width) and the attention and FFN
/// outputs' (`kernel - 1` rows of the stream). They ride a lane's recurrent regions after the
/// recurrent blocks' and the PLE layers': its checkpoint and its rewind keep them.
///
/// # Errors
/// As [relative_rank], or a stack that holds recurrent blocks beside relative ones (the verify
/// slab is laid out for one kind).
pub(super) fn relative_history_sizes() -> Result<Vec<usize>, String> {
    let Some((rank, kernel)) = relative_rank()? else {
        return Ok(Vec::new());
    };
    let values = crate::plan::description().values();
    if !super::rows::recurrent_layers().is_empty() {
        return Err(
            "rows relative attention: the stack holds recurrent blocks beside relative ones; a \
             lane's regions are laid out for one kind"
                .to_owned(),
        );
    }
    let keep = kernel.saturating_sub(1);
    let (kv, dim) = (rank.kv_width() * keep * 4, values.dim * keep * 4);
    Ok(values
        .relative_layers
        .iter()
        .flat_map(|_| [kv, kv, dim, dim])
        .collect())
}

impl DeviceLayer<'_> {
    /// The block residual's bodies and the head's entry, from the arena.
    ///
    /// # Errors
    /// A fact the device walk does not run, a tensor the arena does not hold, or a kernel that
    /// does not load, each by name.
    pub(super) fn attach_block_stack(
        &self,
        arena: &sparkflash_device::arena::ResidentArena,
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<BlockStack, String> {
        let values = crate::plan::description().values();
        let wiring = values.stated();
        let block = values
            .block_residual
            .as_ref()
            .ok_or("stated: the block-residual stack states no block residual")?;
        for (holds, what) in [
            (values.hc_mult == 1, "keeps one stream (hc_mult = 1)"),
            (
                !wiring.zero_centred,
                "norms with plain gains (not zero-centred)",
            ),
            (
                !wiring.bf16_stream || wiring.wide_norm_product,
                "rounds a BF16 stream's norm twice (the device norm rounds its f32 product once)",
            ),
            (
                block.layers_per_block > 0,
                "spans at least one layer a block",
            ),
        ] {
            if !holds {
                return Err(format!(
                    "stated: the device's block residual runs a stack that {what}, and this \
                     layout states otherwise"
                ));
            }
        }
        let cuda = self.cuda;
        let dim = self.dim;
        let kernel = values.short_conv.map_or(0, |conv| conv.kernel);
        // On a BF16 stream the static output convolution holds its stores to BF16 itself.
        let [residual, dynamic, history] = KernelTable {
            image: Image::BulkScan,
            symbols: [
                (
                    if wiring.bf16_stream {
                        ChunkConv::RESIDUAL_HELD
                    } else {
                        ChunkConv::RESIDUAL_SYMBOLS[0]
                    },
                    Precision::Bf16,
                ),
                (ChunkConv::RESIDUAL_SYMBOLS[1], Precision::Bf16),
                (ChunkConv::SYMBOLS[1], Precision::Bf16),
            ],
        }
        .load(cuda)?;
        let [stream_rows, stream_history] = KernelTable {
            image: Image::BulkScan,
            symbols: [
                (StreamConv::SYMBOLS[0], Precision::Bf16),
                (StreamConv::SYMBOLS[1], Precision::Bf16),
            ],
        }
        .load(cuda)?;
        let [contiguous, strided] = Norm::TABLE.load(cuda)?;
        let epilogues = KernelTable {
            image: Image::RelativeStack,
            symbols: [
                sparkflash_ops::roles::RelativeAttention::WIDEN,
                ("epilogue_position_taus", Precision::F32),
            ],
        }
        .load(cuda)?;
        let rank = relative_rank()?;
        let relative = match rank {
            Some((rank, _)) => Some(RelativeAttention::open_typed(
                cuda,
                rank.body,
                wiring.bf16_stream,
                prompt_planes(sparkflash_model::active_profile().prefill.activation),
            )?),
            None => None,
        };
        let head = BlockEntry {
            queries: Some(self.stated_vector(
                arena,
                named("head_res_query")?,
                (dim, true),
                allocations,
            )?),
            nq: 1,
            norms: [self.stated_vector(arena, named(STACK.norm)?, (dim, false), allocations)?; 3],
            conv: Deviceptr(0),
        };
        let embed_norm = if wiring.embedding_norm {
            Some(self.stated_vector(arena, named(STACK.embed_norm)?, (dim, false), allocations)?)
        } else {
            None
        };
        Ok(BlockStack {
            mixer: BlockResidualMixer::open(
                cuda,
                dim,
                block.normalize,
                wiring.bf16_stream,
                values.norm_eps as f32,
            )?,
            head,
            per_block: block.layers_per_block,
            conv: ChunkConv::new(residual, history)?,
            stream_conv: StreamConv::new(stream_rows, stream_history)?,
            dynamic: ChunkConv::new(dynamic, history)?,
            kernel,
            norm: Norm::new(contiguous, Some(strided))?,
            epilogues,
            relative,
            geometry: rank.map(|(rank, _)| rank),
            embed_norm,
            held: wiring.bf16_stream,
        })
    }

    /// Layer `layer`'s two entries through the block residual: the attention's (its bank, the
    /// query input's `attn_norm` and a full layer's key and value input norms) and the FFN's
    /// (`ffn_res_query` and `ffn_norm`), each with its output convolution.
    pub(super) fn attach_block_entries(
        &self,
        arena: &sparkflash_device::arena::ResidentArena,
        layer: usize,
        full: bool,
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<[BlockEntry; 2], String> {
        let values = crate::plan::description().values();
        let dim = self.dim;
        let names = sparkflash_engine::tensor::RELATIVE_TENSORS;
        let block = values
            .block_residual
            .as_ref()
            .ok_or("stated: a block entry in a stack with no block residual")?;
        let mut vector = |tail: &str, (count, wide): (usize, bool)| {
            self.stated_vector(arena, claim(layer, tail)?, (count, wide), allocations)
        };
        let attention_queries = block.attention_queries.get(layer).copied().unwrap_or(0);
        let nq = if full { 3 } else { 1 };
        if attention_queries != 0 && attention_queries != nq {
            return Err(format!(
                "stated layer {layer}: the attention's bank holds {attention_queries} queries, \
                 and a {} layer reads {nq} inputs",
                if full { "full" } else { "windowed" }
            ));
        }
        let queries = if attention_queries == 0 {
            None
        } else {
            Some(vector("attn_res_query", (nq * dim, true))?)
        };
        let attn_norm = vector(STACK.attn_norm, (dim, false))?;
        let norms = if full {
            [
                attn_norm,
                vector(names.input_norms[0], (dim, false))?,
                vector(names.input_norms[1], (dim, false))?,
            ]
        } else {
            [attn_norm; 3]
        };
        let attention = BlockEntry {
            queries,
            nq,
            norms,
            conv: vector(
                names.out_conv[0],
                (dim * values.short_conv.map_or(0, |c| c.kernel), false),
            )?,
        };
        let ffn_norm = vector(STACK.ffn_norm, (dim, false))?;
        let ffn = BlockEntry {
            queries: Some(vector("ffn_res_query", (dim, true))?),
            nq: 1,
            norms: [ffn_norm; 3],
            conv: vector(
                names.out_conv[1],
                (dim * values.short_conv.map_or(0, |c| c.kernel), false),
            )?,
        };
        Ok([attention, ffn])
    }

    /// A relative-attention block's tensors on this rank.
    pub(super) fn attach_relative(
        &self,
        arena: &sparkflash_device::arena::ResidentArena,
        layer: usize,
        windowed: bool,
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<RelativeTensors, String> {
        let (rank, kernel) = relative_rank()?.ok_or_else(|| {
            format!("stated layer {layer}: a relative block in a stack with no relative geometry")
        })?;
        let dim = self.dim;
        let names = sparkflash_engine::tensor::RELATIVE_TENSORS;
        let (query, kv) = (rank.query_width(), rank.kv_width());
        let calls::RelativeGeometry {
            heads,
            kv_heads,
            d_rel,
            ..
        } = rank.body;
        let m = |tail: &str, shape: (usize, usize)| self.matrix(arena, claim(layer, tail)?, shape);
        let mut vector = |tail: &str, shape: (usize, bool)| {
            self.stated_vector(arena, claim(layer, tail)?, shape, allocations)
        };
        let conv = if windowed {
            RelativeConv::Static([
                vector(names.conv[0], (kv * kernel, false))?,
                vector(names.conv[1], (kv * kernel, false))?,
            ])
        } else {
            RelativeConv::Dynamic {
                tables: [
                    vector(names.conv_taps[0], (kernel * kv, false))?,
                    vector(names.conv_taps[1], (kernel * kv, false))?,
                ],
                taps: [
                    m(names.conv_proj[0], (kv_heads * kernel, dim))?,
                    m(names.conv_proj[1], (kv_heads * kernel, dim))?,
                ],
            }
        };
        let rel_extent = if windowed {
            rank.window
        } else {
            rank.rel_extent
        };
        if rel_extent > rank.rel_extent || rel_extent == 0 {
            return Err(format!(
                "stated layer {layer}: a window of {rel_extent} over a bank of {} distances",
                rank.rel_extent
            ));
        }
        Ok(RelativeTensors {
            q: m(names.q, (query, dim))?,
            k: m(names.k, (kv, dim))?,
            v: m(names.v, (kv, dim))?,
            rel: m(names.rel, (heads * d_rel, dim))?,
            gate: m(names.gate, (query, dim))?,
            sink: m(names.sink, (heads, dim))?,
            o: m(names.o, (dim, query))?,
            layer: RelativeLayer {
                // The bank is read whole: every rank scores every distance. The attention
                // kernels read it as stored, BF16: a widened copy would put each value's zero
                // low half in every even slot.
                bank: vector(names.rel_bank, (d_rel * rank.rel_extent, false))?,
                rel_extent,
                q_scale: vector(names.q_clip, (query, true))?,
                rel_scale: vector(names.rel_clip, (heads * d_rel, true))?,
            },
            conv,
            windowed,
        })
    }

    /// A scaled routed layer's route: the selection bias and the layer's experts as the scaled
    /// bodies read them, each matrix's experts a uniform stride apart in the arena, with an NVFP4
    /// layer's per-expert output factors.
    pub(super) fn attach_scaled_route(
        &self,
        arena: &sparkflash_device::arena::ResidentArena,
        bind: &crate::tp4_resident::DeviceBind,
        (layer, experts, inter): (usize, &[[crate::resident_weights::MatrixBind; 3]], usize),
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<StatedRoute, String> {
        use crate::resident_weights::Matrix;
        use sparkflash_model::format::{NvFp4Wide, StoredFormat};
        let format = super::routed_expert_format(layer)?;
        let nvfp4 = format.same_arithmetic(StoredFormat::NVFP4_OUTER_16)
            && format.tensor_wide() == NvFp4Wide::Outer;
        if !nvfp4 && !format.same_arithmetic(StoredFormat::MXFP8_ROW_32) {
            return Err(format!(
                "the scaled route's experts run NVFP4 under the outer factor or MXFP8 on 32-column \
                 rows, and this layer stores {}",
                format.describe()
            ));
        }
        let first = experts
            .first()
            .ok_or("the scaled route's layer binds no experts")?;
        // The scaled bodies read a down projection's stored rows; a rank file that padded them to
        // the MXFP4 kernel's 640-wide K rows (a converter before the pair rule) would be read
        // across its row ends.
        for expert in 0..experts.len() {
            let name =
                crate::plan::layer_claim_if(layer, &format!("ffn.experts.{expert}.w2.weight"));
            if let Some(name) = name
                && arena.slice(name).is_some_and(|slice| {
                    slice.layout == sparkflash_device::arena::TensorLayout::MoePadded640
                })
            {
                return Err(format!(
                    "{name}: the scaled route reads the down projection's stored rows, and this \
                     rank file holds them padded to the MXFP4 kernel's 640-wide rows; reconvert \
                     the checkpoint"
                ));
            }
        }
        // The bind keeps the interleaved gate/up in the first place and the down in the last.
        let stride = |place: usize, scales: bool| -> Result<u64, String> {
            let at = |expert: usize| {
                let bound = experts[expert][place];
                if scales {
                    bound.scales.0
                } else {
                    bound.weight.0
                }
            };
            if experts.len() < 2 {
                return Ok(0);
            }
            let step = at(1).wrapping_sub(at(0));
            if (1..experts.len()).any(|expert| at(expert).wrapping_sub(at(expert - 1)) != step) {
                return Err(format!(
                    "the scaled route's {} {} are not a uniform stride apart in the arena",
                    if place == 0 { "gate/up" } else { "down" },
                    if scales { "scales" } else { "codes" }
                ));
            }
            Ok(step)
        };
        let scaled = |place: usize| -> Result<ScaledMatrix, String> {
            Ok(ScaledMatrix {
                codes: first[place].weight,
                scales: first[place].scales,
                code_stride: stride(place, false)?,
                scale_stride: stride(place, true)?,
            })
        };
        let experts_count = experts.len();
        let factors = |matrix: Matrix| -> Result<Vec<f32>, String> {
            (0..experts_count)
                .map(|expert| {
                    super::routed_wide_factor(
                        self.cuda,
                        &bind.moe,
                        (layer, expert, matrix),
                        format.tensor_wide(),
                    )?
                    .ok_or_else(|| "the outer convention stores its tensor-wide factor".to_owned())
                })
                .collect()
        };
        let wide = |values: &[f32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        // The outer scales a local expert's gate, up and down rows take ([ScaledTable]).
        let (form, outer) = if nvfp4 {
            let (gate_up, down) = (factors(Matrix::GateUp)?, factors(Matrix::Down)?);
            let outer: Vec<f32> = gate_up
                .iter()
                .zip(&down)
                .flat_map(|(&gate_up, &down)| [gate_up, gate_up, down])
                .collect();
            (
                ScaledForm::Nvfp4 {
                    gate_up: self.stated_upload(&wide(&gate_up), allocations)?,
                    down: self.stated_upload(&wide(&down), allocations)?,
                },
                outer,
            )
        } else {
            // An MXFP8 expert stores no outer scale.
            (
                ScaledForm::Mxfp8,
                vec![1.0; experts_count * ScaledTable::SCALES],
            )
        };
        let (gate_up, down) = (scaled(0)?, scaled(2)?);
        let mma = if ScaledExpertWalk::from_env()?.mma() {
            Some(self.scaled_table(
                (layer, nvfp4),
                (gate_up, down),
                (experts_count, inter),
                &outer,
                allocations,
            )?)
        } else {
            None
        };
        Ok(StatedRoute::Scaled {
            bias: self.stated_vector(
                arena,
                claim(layer, "ffn.gate.bias")?,
                (experts_count, true),
                allocations,
            )?,
            layer: ScaledLayer {
                form,
                gate_up,
                down,
                mma,
                activation: crate::plan::description()
                    .values()
                    .expert_activation_at(layer),
            },
        })
    }

    /// A scaled layer's grouped-MMA table ([ScaledTable]) over `experts` experts of `inter`
    /// columns: each expert's pointers, checked against the tile's copy alignment, its outer
    /// scales `outer` and the ones the down pass reads. An MXFP8 layer's scale codes are admitted
    /// first: the MMA forms each weight as the item walk does, the E4M3 value times 2^(code - 127)
    /// in f32, and rounds it to BF16, which is exact (an E4M3 value has at most four significant
    /// bits) unless the product falls under BF16's subnormal step, 2^-133; the smallest E4M3 step
    /// is 2^-9, so codes 1 and 2 alone would lose bits, and a layer holding one is refused.
    fn scaled_table(
        &self,
        (layer, nvfp4): (usize, bool),
        (gate_up, down): (ScaledMatrix, ScaledMatrix),
        (experts, inter): (usize, usize),
        outer: &[f32],
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<ScaledTable, String> {
        let hidden = self.dim;
        // One expert's code and block-scale bytes over `rows` rows of `columns`.
        let sizes = |rows: usize, columns: usize| -> (usize, usize) {
            if nvfp4 {
                (rows * columns / 2, rows * columns / 16)
            } else {
                (rows * columns, rows * columns / 32)
            }
        };
        let (code_row, scale_row) = sizes(1, hidden);
        let (gate_up_codes, gate_up_scales) = sizes(2 * inter, hidden);
        let (down_codes, down_scales) = sizes(hidden, inter);
        let strides = [
            (gate_up.code_stride, gate_up_codes, "gate/up codes"),
            (gate_up.scale_stride, gate_up_scales, "gate/up scales"),
            (down.code_stride, down_codes, "down codes"),
            (down.scale_stride, down_scales, "down scales"),
        ];
        for (stride, bytes, what) in strides {
            if experts > 1 && (stride as usize) < bytes {
                return Err(format!(
                    "layer {layer}: the grouped MMA's {what} are {stride} bytes an expert apart, \
                     under the {bytes} bytes an expert of {inter} columns holds"
                ));
            }
        }
        if !nvfp4 {
            // The MXFP8 tile walks a row in 64-column stages and takes a stage's two ue8m0
            // codes from the half of the aligned word that holds them.
            let run = 64;
            if !hidden.is_multiple_of(run) || !inter.is_multiple_of(run) {
                return Err(format!(
                    "layer {layer}: the MXFP8 MMA walks rows of whole {run}-column stages, and \
                     the experts' rows are {hidden} and {inter} wide; {}=items walks them",
                    sparkflash_ops::roles::EXPERT_WALK_ENV
                ));
            }
            for (matrix, bytes, what) in [
                (gate_up, gate_up_scales, "gate/up"),
                (down, down_scales, "down"),
            ] {
                for expert in 0..experts {
                    let mut block = vec![0u8; bytes];
                    self.cuda
                        .copy_dtoh(
                            &mut block,
                            &Deviceptr(matrix.scales.0 + expert as u64 * matrix.scale_stride),
                        )
                        .map_err(|error| format!("layer {layer} {what} scales: {error}"))?;
                    if let Some(at) = block.iter().position(|code| matches!(code, 1 | 2)) {
                        return Err(format!(
                            "layer {layer}: expert {expert}'s {what} scale code {} (byte {at}) \
                             puts the smallest E4M3 steps under BF16's subnormal step, so the \
                             grouped MMA would not hold those weights exactly; {}=items walks \
                             the MXFP8 layers exactly",
                            block[at],
                            sparkflash_ops::roles::EXPERT_WALK_ENV
                        ));
                    }
                }
            }
        }
        let mut pointers = Vec::with_capacity(experts * ScaledTable::ENTRIES);
        for expert in 0..experts {
            let expert = expert as u64;
            let codes = gate_up.codes.0 + expert * gate_up.code_stride;
            let block = gate_up.scales.0 + expert * gate_up.scale_stride;
            pointers.extend([
                codes,
                block,
                codes + code_row as u64,
                block + scale_row as u64,
                down.codes.0 + expert * down.code_stride,
                down.scales.0 + expert * down.scale_stride,
            ]);
        }
        // The tile copies 16 bytes of a row at a time and four bytes of its scales; the MXFP8
        // form copies the aligned word holding a stage's two codes, so its scale rows need two.
        let scale_align = if nvfp4 { 4 } else { 2 };
        const ENTRIES: [&str; ScaledTable::ENTRIES] = [
            "gate codes",
            "gate scales",
            "up codes",
            "up scales",
            "down codes",
            "down scales",
        ];
        for (expert, row) in pointers.chunks(ScaledTable::ENTRIES).enumerate() {
            for (entry, (&pointer, what)) in row.iter().zip(ENTRIES).enumerate() {
                let align = if entry % 2 == 0 { 16 } else { scale_align };
                if pointer % align != 0 {
                    return Err(format!(
                        "layer {layer}: expert {expert}'s {what} start at {pointer:#x}, not on \
                         the {align}-byte boundary the grouped MMA copies from; {}=items walks \
                         them",
                        sparkflash_ops::roles::EXPERT_WALK_ENV
                    ));
                }
            }
        }
        if outer.len() != experts * ScaledTable::SCALES {
            return Err(format!(
                "layer {layer}: {} outer scales for {experts} experts",
                outer.len()
            ));
        }
        let table: Vec<u8> = pointers
            .iter()
            .flat_map(|pointer| pointer.to_le_bytes())
            .collect();
        // The outer scales, then one a slot (every expert's count bounds the top-k).
        let mut floats = outer.to_vec();
        let ones_at = floats.len().next_multiple_of(2);
        floats.resize(ones_at, 0.0);
        floats.extend(std::iter::repeat_n(1.0f32, experts.max(1)));
        let bytes: Vec<u8> = floats
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let scales = self.stated_upload(&bytes, allocations)?;
        Ok(ScaledTable {
            table: self.stated_upload(&table, allocations)?,
            scales,
            ones: Deviceptr(scales.0 + (ones_at * 4) as u64),
        })
    }

    /// Lane `lane`'s relative regions at layer `layer`: the key and value caches, the key and
    /// value histories and the two output convolutions' histories.
    fn relative_regions(
        &self,
        layer: usize,
        lane: usize,
    ) -> Result<[Deviceptr; super::lanes::RELATIVE_REGIONS], String> {
        let lanes = self.lanes.as_ref().ok_or_else(|| {
            format!(
                "rows layer {layer}: a relative block keeps its caches in the lanes, and none \
                 are attached"
            )
        })?;
        let lane = if lane == super::lanes::NO_LANE {
            lanes.selected
        } else {
            lane
        };
        lanes
            .pointers(lane)
            .relative
            .get(layer)
            .copied()
            .flatten()
            .map(|regions| regions.map(Deviceptr))
            .ok_or_else(|| format!("rows layer {layer}: lane {lane} holds no relative caches"))
    }

    /// The conv history `history` (0, 1: the key and value convolutions; 2, 3: the attention's
    /// and the FFN's output convolutions) of relative block `layer` for segment `seg`'s rows: on
    /// a verify pass its slab slot, the rows and a history's floats apart, else none.
    fn relative_snapshot(
        &self,
        block_rows: &BlockRows,
        layer: usize,
        history: usize,
        seg: &super::lanes::Seg,
    ) -> Result<(u64, usize, u64), String> {
        if !self.keep_recurrent {
            return Ok((0, 0, 0));
        }
        let slab = block_rows.snapshots.as_ref().ok_or_else(|| {
            format!("rows layer {layer}: a verify pass ran on a rows state with no snapshot slab")
        })?;
        let place = crate::plan::description()
            .values()
            .relative_layers
            .iter()
            .position(|&candidate| candidate == layer)
            .ok_or_else(|| format!("rows layer {layer}: the layer is not a relative block"))?;
        let region = 4 * place + history;
        let sizes = relative_history_sizes()?;
        let slot = slab
            .slot(region, seg.row0)
            .map_err(|error| format!("rows layer {layer}: {error}"))?;
        Ok((slot.0, seg.n, (sizes[region] / 4) as u64))
    }

    /// The block-residual stack's block `layer` over rows p0..p0+n: the attention sublayer, then
    /// the FFN's, each between the residual's entry and leave, with the base's reduce on the
    /// BF16 wire and the sublayer's output convolution between.
    #[allow(clippy::too_many_lines)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_block_relative(
        &self,
        rows: &RowsState,
        (stated, state, stack): (&StatedDevice, &StatedRows, &BlockStack),
        (entries, next_attention, relative, ffn): (
            [BlockEntry; 2],
            Option<BlockEntry>,
            Option<RelativeTensors>,
            &FfnTensors,
        ),
        layer: usize,
        segs: &[super::lanes::Seg],
        (stream, mixer_only): (u64, bool),
        n: usize,
    ) -> Result<(), String> {
        let what =
            |error: sparkflash_model::backend::BackendError| format!("rows layer {layer}: {error}");
        if mixer_only {
            return Err(format!(
                "rows layer {layer}: a draft stage's seed on the block-residual stack (doc 09 D)"
            ));
        }
        let block_rows = state
            .block
            .as_ref()
            .ok_or_else(|| format!("rows layer {layer}: the rows state carved no block rows"))?;
        let share = self.stated_share()?;
        let b = rows.b;
        let dim = self.dim;
        let eps = crate::plan::description().values().norm_eps as f32;
        let n_layers = crate::plan::description().values().n_layers;
        if layer >= n_layers {
            return Err(format!(
                "rows layer {layer}: the block-residual stack runs no draft stage past its {n_layers} \
                 blocks (doc 09 D)"
            ));
        }
        let cx = RowsCx::<TiledLinear<'_>>::new(self.cuda, n, share);
        let stream = Deviceptr(stream);
        let [widen, _] = stack.epilogues;
        if layer == 0
            && let Some(gains) = stack.embed_norm
        {
            stack
                .norm
                .run(
                    &cx,
                    calls::RmsNorm::new(stream.0, gains.0, block_rows.wide.0, dim, eps)
                        .rounded(stack.held),
                    n,
                )
                .map_err(what)?;
            // The producer scatters an image's rows into the normed embedding, so a prefill
            // chunk's image rows overwrite their placeholders' normed rows: the norm is the
            // text's alone. The runs are offsets into the walk's own stream.
            if self.vision_rows_exchanged() {
                return Err(format!(
                    "rows layer {layer}: this stack norms its embedding and the chunk's image \
                     rows came through the exchanged gather, before the norm; the producer \
                     writes them after it"
                ));
            }
            if stream.0 == rows.b.stream {
                self.widen_image_rows(&cx, block_rows.wide.0, n)
                    .map_err(|error| format!("rows layer {layer}: {error}"))?;
            } else if !self.vision_image_runs()?.1.is_empty() {
                return Err(format!(
                    "rows layer {layer}: a chunk with image rows embedded into a stream other \
                     than the walk's"
                ));
            }
            self.cuda
                .copy_dtod_async(&stream, &block_rows.wide, n * dim * 4)?;
        }
        // A DFlare drafter's tap of this layer: every row's stream as the layer starts on it.
        if let Some(sink) = rows.dflare_tap
            && let Some(slot) = sink.slot(layer)
        {
            sink.capture(&cx, (stream, dim), n, slot).map_err(what)?;
        }
        let [attention, ffn_entry] = entries;
        let per_block = stack.per_block;
        // The summaries a sublayer's entry reads: the attention's at layer l are ceil(l / span)
        // (the block start's push comes at its leave), the FFN's floor(l / span) + 1.
        let entries = [
            (layer.div_ceil(per_block), attention),
            (layer / per_block + 1, ffn_entry),
        ];
        // The entry after each: the FFN's after the attention, the next layer's attention after
        // the FFN (none after the last layer's; the head reads only the rows it answers).
        let followers = [
            ffn_entry
                .queries
                .map(|queries| ((queries, ffn_entry.nq), (layer, 1))),
            next_attention
                .and_then(|next| next.queries.map(|queries| (queries, next.nq)))
                .map(|next| (next, (layer + 1, 0))),
        ];
        for (sublayer, (blocks, entry)) in entries.into_iter().enumerate() {
            // A carry is taken only by the entry it was scored for, over the same rows.
            let carried = match block_rows.carry.take() {
                Some(tag)
                    if (tag.layer, tag.sublayer, tag.stream, tag.n)
                        == (layer, sublayer, stream.0, n) =>
                {
                    tag.scored.min(blocks)
                }
                _ => 0,
            };
            let follower = followers[sublayer];
            let next_nq = follower.map_or(0, |((_, nq), _)| nq);
            match entry.queries {
                Some(queries) if stack.mixer.chains(blocks, entry.nq, next_nq, n) => {
                    stack
                        .mixer
                        .enter_chained(
                            &cx,
                            block_rows.residual,
                            (stream, queries, block_rows.entry),
                            (blocks, entry.nq, n),
                            (carried, follower.map(|(next, _)| next)),
                        )
                        .map_err(what)?;
                    if let Some((_, (next_layer, next_sublayer))) = follower {
                        block_rows.carry.set(Some(CarryTag {
                            layer: next_layer,
                            sublayer: next_sublayer,
                            stream: stream.0,
                            n,
                            scored: blocks,
                        }));
                    }
                }
                _ => stack
                    .mixer
                    .enter(
                        &cx,
                        block_rows.residual,
                        (stream, entry.queries, block_rows.entry),
                        (blocks, entry.nq, n),
                    )
                    .map_err(what)?,
            }
            // Each input under its own norm: the first into the normed rows, a full layer's key
            // and value inputs into their own.
            let outputs = [
                Deviceptr(b.normed),
                block_rows.inputs[0],
                block_rows.inputs[1],
            ];
            for (slot, (norm, output)) in entry.norms.iter().zip(outputs).take(entry.nq).enumerate()
            {
                stack
                    .norm
                    .strided(
                        &cx,
                        calls::RmsNorm::new(
                            block_rows.entry.0 + (slot * dim * 4) as u64,
                            norm.0,
                            output.0,
                            dim,
                            eps,
                        )
                        .rounded(stack.held),
                        n,
                        (entry.nq * dim, dim),
                    )
                    .map_err(what)?;
            }
            if sublayer == 0 {
                let relative = relative.ok_or_else(|| {
                    format!(
                        "rows layer {layer}: the block-attention residual runs relative attention, \
                         and this layer attached another mixer"
                    )
                })?;
                self.relative_mixer(
                    (stated, state, block_rows),
                    (stack, &relative),
                    (layer, Deviceptr(b.normed)),
                    segs,
                    n,
                )?;
                cx.call(
                    stated.token[3],
                    calls::narrow(b.attn_out, state.branch.0, n * dim),
                )
                .map_err(what)?;
            } else {
                self.stated_ffn((stated, state), ffn, b, layer, n, share, false)?;
            }
            self.reduce_layer_rows(
                rows,
                "all_reduce",
                span(b.attn_out, n * dim * 2),
                span(b.reduced, n * dim * 2),
                n,
            )?;
            let block_start = sublayer == 0 && layer.is_multiple_of(per_block);
            // The layer's output: the FFN's leave rounds to the stream's type
            // (modeling_inkling2.py 792, 855); the attention's leave stays f32 (785).
            let hold_sum = sublayer == 1 && stack.held;
            let dump = super::spec::sublayer_dump_dir();
            if dump.is_none() {
                // The output convolution from the reduced BF16 rows straight into the stream:
                // the widened copy, the separate output and the leave's add below, bit for bit.
                if block_start {
                    stack
                        .mixer
                        .retire(&cx, block_rows.residual, stream, blocks, n)
                        .map_err(what)?;
                }
                for seg in segs {
                    let regions = self.relative_regions(layer, seg.lane)?;
                    stack
                        .stream_conv
                        .run(
                            &cx,
                            &ConvRows {
                                raw: Deviceptr(b.reduced + (seg.row0 * dim * 2) as u64),
                                history: regions[4 + sublayer],
                                weight: entry.conv,
                                out: Deviceptr(stream.0 + (seg.row0 * dim * 4) as u64),
                            },
                            (dim, stack.kernel),
                            seg.n,
                            self.relative_snapshot(block_rows, layer, 2 + sublayer, seg)?,
                            StreamStore {
                                hold: stack.held,
                                add: !block_start,
                                hold_sum,
                            },
                        )
                        .map_err(what)?;
                }
                continue;
            }
            cx.call(
                widen,
                calls::widen_f32(b.reduced, block_rows.wide.0, n * dim),
            )
            .map_err(what)?;
            // `SPARKFLASH_ROWS_DUMP`: the sublayer's normed input and its whole output, after the
            // reduce, as every rank holds it (the host's `pre_attention_hidden`/`pre_ffn_hidden`
            // and `attention_out`/`ffn_out`); a rank's partial sum is not comparable.
            if let Some(dir) = dump.as_deref() {
                // A full layer's key and value inputs are normed into their own rows.
                let mut buffers = vec![
                    ("normed", b.normed, n * dim * 4),
                    ("out", b.reduced, n * dim * 2),
                ];
                if entry.nq == 3 {
                    buffers.push(("normed_k", block_rows.inputs[0].0, n * dim * 4));
                    buffers.push(("normed_v", block_rows.inputs[1].0, n * dim * 4));
                }
                self.rows_dump(dir, &format!("L{layer:02}-s{sublayer}"), &buffers, 0, n)?;
            }
            // The sublayer's output convolution over each sequence's rows, from its lane's
            // history.
            for seg in segs {
                let regions = self.relative_regions(layer, seg.lane)?;
                let at = (seg.row0 * dim * 4) as u64;
                stack
                    .conv
                    .run(
                        &cx,
                        &ConvRows {
                            raw: Deviceptr(block_rows.wide.0 + at),
                            history: regions[4 + sublayer],
                            weight: entry.conv,
                            out: Deviceptr(block_rows.conv_out.0 + at),
                        },
                        (dim, stack.kernel),
                        seg.n,
                        self.relative_snapshot(block_rows, layer, 2 + sublayer, seg)?,
                    )
                    .map_err(what)?;
            }
            if let Some(dir) = dump.as_deref() {
                self.rows_dump(
                    dir,
                    &format!("L{layer:02}-s{sublayer}"),
                    &[("conv", block_rows.conv_out.0, n * dim * 4)],
                    0,
                    n,
                )?;
            }
            stack
                .mixer
                .leave(
                    &cx,
                    block_rows.residual,
                    (stream, block_rows.conv_out),
                    (blocks, block_start, n),
                    hold_sum,
                )
                .map_err(what)?;
        }
        // The drafter's last tap: every row's normed output, the head's entry over all of them
        // (the head itself reads the rows it answers, through the same entry, afterwards).
        if let Some(sink) = rows.dflare_tap
            && layer + 1 == n_layers
        {
            self.block_head_from(stream, (stack, state), n)?;
            sink.capture(&cx, (state.head, dim), n, sparkflash_ops::dflare::FINAL_TAP)
                .map_err(what)?;
        }
        Ok(())
    }

    /// Under a check walk ([RelativeWalk::Check], [ScaledExpertWalk::Check]): the largest
    /// difference between the exact walk's `values` and the fast walk's (f32 when `wide`, else
    /// BF16), printed per layer and pass as `what`. A diagnostic: it stalls the step.
    fn walk_check(
        &self,
        (what, layer): (&str, usize),
        (exact, fast): (Deviceptr, Deviceptr),
        (values, wide): (usize, bool),
        (rows, p0): (usize, usize),
    ) -> Result<(), String> {
        self.wait_collectives()?;
        self.cuda.synchronize()?;
        let read = |pointer: Deviceptr| -> Result<Vec<f32>, String> {
            let mut bytes = vec![0u8; values * if wide { 4 } else { 2 }];
            self.cuda
                .copy_dtoh(&mut bytes, &pointer)
                .map_err(|error| format!("rows layer {layer}: {what} check: {error}"))?;
            Ok(if wide {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect()
            } else {
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
                    .collect()
            })
        };
        let (exact, fast) = (read(exact)?, read(fast)?);
        let (mut worst, mut scale, mut differ) = (0f32, 0f32, 0usize);
        for (a, b) in exact.iter().zip(&fast) {
            let gap = (a - b).abs();
            if gap.is_nan() {
                worst = f32::INFINITY;
            } else if gap > worst {
                worst = gap;
            }
            scale = scale.max(a.abs());
            differ += usize::from(a.to_bits() != b.to_bits());
        }
        println!(
            "sparkflash serve: {what} check L{layer:02} {} rows={rows} p0={p0} \
             max|fast-exact|={worst:.3e} max|exact|={scale:.3e} differ={differ}/{values}",
            if self.prompt_rows { "prompt" } else { "rows" },
        );
        Ok(())
    }

    /// The relative attention over the normed rows into the f32 branch: the projections, each
    /// sequence's key and value convolutions from its lane's history, the cache store and the
    /// attention, then the output projection.
    #[allow(clippy::too_many_lines)]
    fn relative_mixer(
        &self,
        (stated, state, block_rows): (&StatedDevice, &StatedRows, &BlockRows),
        (stack, tensors): (&BlockStack, &RelativeTensors),
        (layer, normed): (usize, Deviceptr),
        segs: &[super::lanes::Seg],
        n: usize,
    ) -> Result<(), String> {
        use sparkflash_ops::roles::DeviceCx;
        let what =
            |error: sparkflash_model::backend::BackendError| format!("rows layer {layer}: {error}");
        let (body, rank) = match (stack.relative.as_ref(), stack.geometry) {
            (Some(body), Some(rank)) => (body, rank),
            _ => {
                return Err(format!(
                    "rows layer {layer}: a relative block on a stack that opened no relative body"
                ));
            }
        };
        let pass = block_rows
            .relative
            .ok_or_else(|| format!("rows layer {layer}: the rows state carved no relative rows"))?;
        let share = self.stated_share()?;
        let bulk = self.stated_bulk(state, n);
        // Typed (a BF16 stream, D128), the projections into the attention round to BF16 as
        // the producer's BF16 linears return; the output projection's sum stays f32 to the wire.
        let typed = body.typed();
        let linear_held = |matrix: TiledMatrix, held: bool| TiledLinear {
            body: &stated.tiled,
            scratch: &state.scratch,
            matrix,
            exact: !bulk,
            held,
            stage: None,
        };
        let linear = |matrix: TiledMatrix| linear_held(matrix, typed);
        let cx = RowsCx::<TiledLinear<'_>>::new(self.cuda, n, share);
        let (query, kv) = (rank.query_width(), rank.kv_width());
        let heads = rank.body.heads;
        let (k_in, v_in) = if tensors.windowed {
            (normed, normed)
        } else {
            (block_rows.inputs[0], block_rows.inputs[1])
        };
        let projections = [
            (tensors.q, normed, pass.pass.q),
            (tensors.k, k_in, pass.raw[0]),
            (tensors.v, v_in, pass.raw[1]),
            (tensors.rel, normed, pass.pass.rel),
            (tensors.gate, normed, pass.pass.gate),
            (tensors.sink, normed, pass.pass.sink),
        ];
        for (matrix, input, output) in projections {
            cx.project(&linear(matrix), input, output, n)
                .map_err(what)?;
        }
        if let RelativeConv::Dynamic { taps, .. } = tensors.conv {
            cx.project(&linear(taps[0]), k_in, pass.taps[0], n)
                .map_err(what)?;
            cx.project(&linear(taps[1]), v_in, pass.taps[1], n)
                .map_err(what)?;
        }
        let [_, taus_kernel] = stack.epilogues;
        let kernel = stack.kernel;
        for seg in segs {
            let regions = self.relative_regions(layer, seg.lane)?;
            let row =
                |base: Deviceptr, width: usize| Deviceptr(base.0 + (seg.row0 * width * 4) as u64);
            for side in 0..2 {
                let conv = ConvRows {
                    raw: row(pass.raw[side], kv),
                    history: regions[2 + side],
                    weight: match tensors.conv {
                        RelativeConv::Static(taps) => taps[side],
                        RelativeConv::Dynamic { tables, .. } => tables[side],
                    },
                    out: row(pass.convolved[side], kv),
                };
                let snapshot = self.relative_snapshot(block_rows, layer, side, seg)?;
                match tensors.conv {
                    RelativeConv::Static(_) => {
                        stack
                            .conv
                            .run(&cx, &conv, (kv, kernel), seg.n, snapshot)
                            .map_err(what)?;
                    }
                    RelativeConv::Dynamic { .. } => {
                        stack
                            .dynamic
                            .run_dynamic(
                                &cx,
                                &conv,
                                (
                                    row(pass.taps[side], rank.body.kv_heads * kernel),
                                    rank.body.head_dim,
                                ),
                                (kv, kernel),
                                seg.n,
                                snapshot,
                            )
                            .map_err(what)?;
                    }
                }
            }
            let cache = RelativeCache {
                keys: regions[0],
                values: regions[1],
                cache_rows: 0,
            };
            // Typed: the convolutions' outputs rounded, the keys clipped and the values normed,
            // each rounded, before the store.
            body.type_keys(
                &cx,
                (row(pass.convolved[0], kv), row(pass.convolved[1], kv)),
                seg.n,
            )
            .map_err(what)?;
            body.store(
                &cx,
                cache,
                (row(pass.convolved[0], kv), row(pass.convolved[1], kv)),
                (seg.n, seg.p0),
            )
            .map_err(what)?;
            let taus = match (tensors.windowed, rank.log_scaling) {
                (false, Some((floor, alpha))) => {
                    let at = row(pass.taus, 1);
                    cx.call(
                        taus_kernel,
                        calls::position_taus(at.0, (seg.n, seg.p0), (floor, alpha)),
                    )
                    .map_err(what)?;
                    Some(at)
                }
                _ => None,
            };
            let window = if tensors.windowed { rank.window } else { 0 };
            let tables = if tensors.windowed {
                None
            } else {
                Some(KeyTables {
                    gains: regions[6],
                    scales: regions[7],
                    stride: self.max_positions,
                })
            };
            let rows = RelativeRows {
                q: row(pass.pass.q, query),
                gate: row(pass.pass.gate, query),
                rel: row(pass.pass.rel, heads * rank.body.d_rel),
                sink: row(pass.pass.sink, heads),
                // The attended rows are BF16: half a float each.
                attended: Deviceptr(pass.pass.attended.0 + (seg.row0 * query * 2) as u64),
                out: row(pass.pass.out, query),
            };
            // Typed: the queries and relative states clipped, rounded, times tau, rounded; the walks
            // then read them with no gain, clip, tau or gate (RelativeAttention::attending).
            body.type_queries(&cx, tensors.layer, rows, seg.n, (1.0, taus))
                .map_err(what)?;
            let (attending, attending_rows) = body.attending(tensors.layer, rows);
            let fast_taus = if typed { None } else { taus };
            let walk = body.walk();
            if walk != RelativeWalk::Fast {
                body.attend(
                    &cx,
                    (tensors.layer, cache),
                    rows,
                    (seg.n, seg.p0, window),
                    (1.0, taus),
                )
                .map_err(what)?;
            }
            if let Some(fast) = body.fast() {
                if let Some(tables) = tables {
                    fast.store_tables(&cx, tables, cache, (seg.n, seg.p0))
                        .map_err(what)?;
                }
                let out = match (walk, pass.check) {
                    (RelativeWalk::Check, Some(check)) => {
                        Deviceptr(check.0 + (seg.row0 * query * 2) as u64)
                    }
                    (RelativeWalk::Check, None) => {
                        return Err(format!(
                            "rows layer {layer}: the check walk runs on a rows state that \
                             carved no check rows"
                        ));
                    }
                    _ => rows.attended,
                };
                let shape = (seg.n, seg.p0, window);
                if self.prompt_rows {
                    let scratch = pass.chunk.ok_or_else(|| {
                        format!(
                            "rows layer {layer}: a prompt pass under the fast walks on a rows \
                             state that carved no chunk scratch"
                        )
                    })?;
                    fast.chunk(
                        &cx,
                        (attending, cache, tables),
                        attending_rows,
                        scratch,
                        out,
                        shape,
                        (1.0, fast_taus),
                    )
                    .map_err(what)?;
                } else {
                    let scratch = pass.split.ok_or_else(|| {
                        format!(
                            "rows layer {layer}: a decode or verify pass under the fast walks \
                             on a rows state that carved no split-key span"
                        )
                    })?;
                    fast.rows(
                        &cx,
                        (attending, cache, tables),
                        attending_rows,
                        scratch,
                        out,
                        shape,
                        (1.0, fast_taus),
                    )
                    .map_err(what)?;
                }
                if walk == RelativeWalk::Check {
                    self.walk_check(
                        ("relative", layer),
                        (rows.attended, out),
                        (seg.n * query, false),
                        (seg.n, seg.p0),
                    )?;
                } else {
                    body.finish(&cx, rows, seg.n).map_err(what)?;
                }
            }
        }
        cx.project(
            &linear_held(tensors.o, false),
            pass.pass.out,
            state.branch,
            n,
        )
        .map_err(what)
    }
}

/// The rows a block-residual rows state carves, `d` rows of a stack at this rank's widths.
///
/// # Errors
/// An allocation failure.
pub(super) fn carve_block_rows(
    stack: &BlockStack,
    scaled: Option<(usize, usize, usize)>,
    (d, dim, verify, bulk): (usize, usize, bool, bool),
    alloc: &mut impl FnMut(usize) -> Result<u64, String>,
) -> Result<BlockRows, String> {
    let mut f32s = |count: usize| alloc(count.max(1) * 4).map(Deviceptr);
    // One summary a block (8 for Inkling's 48 layers of 6), not the kernels' most: a prompt
    // row's stack is its widest buffer.
    let depth = BlockResidualRows::depth_of(
        crate::plan::description().values().n_layers,
        stack.per_block,
    );
    let residual = BlockResidualRows {
        summaries: f32s(BlockResidualRows::summary_bytes(d, dim, depth) / 4)?,
        stats: f32s(BlockResidualRows::stats_bytes(d, 3) / 4)?,
        depth,
    };
    let entry = f32s(d * 3 * dim)?;
    let inputs = [f32s(d * dim)?, f32s(d * dim)?];
    let wide = f32s(d * dim)?;
    let conv_out = f32s(d * dim)?;
    let relative = match stack.geometry {
        Some(rank) => {
            let (query, kv) = (rank.query_width(), rank.kv_width());
            let heads = rank.body.heads;
            let taps = rank.body.kv_heads * stack.kernel;
            let walk = stack
                .relative
                .as_ref()
                .map_or(RelativeWalk::Exact, RelativeAttention::walk);
            let mut bytes = |count: usize| f32s(count.div_ceil(4)).map(|pointer| pointer.0);
            let chunk = if walk.fast() {
                Some(ChunkScratch::carve(d, &rank.body, rank.window, &mut bytes)?)
            } else {
                None
            };
            let split = if walk.fast() && !bulk {
                Some(RowScratch::carve(&mut bytes)?)
            } else {
                None
            };
            let check = if walk == RelativeWalk::Check {
                Some(f32s((d * query).div_ceil(2))?)
            } else {
                None
            };
            Some(RelativePassRows {
                pass: RelativeRows {
                    q: f32s(d * query)?,
                    gate: f32s(d * query)?,
                    rel: f32s(d * heads * rank.body.d_rel)?,
                    sink: f32s(d * heads)?,
                    attended: f32s((d * query).div_ceil(2))?,
                    out: f32s(d * query)?,
                },
                raw: [f32s(d * kv)?, f32s(d * kv)?],
                convolved: [f32s(d * kv)?, f32s(d * kv)?],
                taps: [f32s(d * taps)?, f32s(d * taps)?],
                taus: f32s(d)?,
                chunk,
                split,
                check,
            })
        }
        None => None,
    };
    let scaled = match scaled {
        Some((experts, top_k, inter)) => {
            let walk = ScaledExpertWalk::from_env()?;
            let rows = d.min(if walk.mma() && bulk {
                scaled_mma_chunk()?
            } else {
                SCALED_CHUNK
            });
            let slots = rows * top_k;
            // Only the bulk pass's block-scaled walk runs its down pass in bands; the item walk
            // (decode, verify, the check walk's reference) writes whole rows.
            let down_columns = if walk == ScaledExpertWalk::Mma && bulk {
                down_band(dim)?
            } else {
                dim
            };
            // The MMA's plan cuts items of 32 slots an expert, and its band holds the input's
            // two BF16 planes.
            let (items, band) = if walk.mma() {
                (
                    sparkflash_ops::moe::grouped::items(slots, experts).max(experts.min(slots)),
                    (slots * 2 * inter).max(rows * dim),
                )
            } else {
                (experts.min(slots), slots * 2 * inter)
            };
            let check = if walk == ScaledExpertWalk::Check {
                Some(f32s(rows * dim)?)
            } else {
                None
            };
            Some((
                ScaledRows {
                    input: Deviceptr(0),
                    indices: Deviceptr(0),
                    shares: Deviceptr(0),
                    mix_shares: f32s(slots)?,
                    local: f32s(slots)?,
                    sorted: f32s(slots)?,
                    items: f32s(4 * items)?,
                    item_count: f32s(1)?,
                    band: f32s(band)?,
                    activated: f32s(slots * inter)?,
                    down: f32s(slots * down_columns)?,
                    down_columns,
                    mix: Deviceptr(0),
                    // Every rank's slot of the down input's row maxima, `[world][slots]` f32.
                    amax: f32s(crate::plan::world() * slots)?,
                    wire: Deviceptr(0),
                },
                rows,
                check,
            ))
        }
        None => None,
    };
    // A verify pass's rows are at most R_MAX, the slab's copies.
    let sizes = if verify {
        relative_history_sizes()?
    } else {
        Vec::new()
    };
    let snapshots = if sizes.is_empty() {
        None
    } else {
        let rows = super::rows::R_MAX;
        let bytes = sparkflash_kernels::checkpoint::VerifySnapshots::slab_bytes(&sizes, rows);
        Some(sparkflash_kernels::checkpoint::VerifySnapshots::new(
            Deviceptr(alloc(bytes)?),
            sizes,
            rows,
        ))
    };
    Ok(BlockRows {
        residual,
        entry,
        inputs,
        wide,
        conv_out,
        relative,
        scaled,
        snapshots,
        carry: std::cell::Cell::new(None),
    })
}

impl DeviceLayer<'_> {
    /// The block-residual stack's head entry: the mix of every summary and the stream under
    /// `head_res_query`, then the final norm, into the head's f32 rows.
    pub(super) fn block_head(
        &self,
        rows: &RowsState,
        (stack, state): (&BlockStack, &StatedRows),
        n: usize,
    ) -> Result<(), String> {
        self.block_head_from(Deviceptr(rows.b.stream), (stack, state), n)
    }

    /// Row `row`'s summaries in `from` into the first row of `to`, which [Self::block_head] reads
    /// beside that row's stream: a block stack's head mixes the summaries too, so a row moved to
    /// other rows for its head carries them. Nothing when neither state is a block stack's.
    pub(super) fn move_block_summaries(
        &self,
        from: &RowsState,
        row: usize,
        to: &RowsState,
    ) -> Result<(), String> {
        fn block(rows: &RowsState) -> Option<&BlockRows> {
            rows.stated.as_ref().and_then(|state| state.block.as_ref())
        }
        let (source, target) = match (block(from), block(to)) {
            (None, None) => return Ok(()),
            (Some(source), Some(target)) => (source, target),
            _ => {
                return Err(
                    "rows head: a row moved between a block stack's rows and another's".to_owned(),
                );
            }
        };
        if source.residual.depth != target.residual.depth || row >= from.cap {
            return Err(format!(
                "rows head: row {row} of {} rows with {} summaries moved to rows of {}",
                from.cap, source.residual.depth, target.residual.depth
            ));
        }
        let bytes = BlockResidualRows::summary_bytes(1, self.dim, source.residual.depth);
        self.cuda.copy_dtod_async(
            &target.residual.summaries,
            &Deviceptr(source.residual.summaries.0 + (row * bytes) as u64),
            bytes,
        )
    }

    /// [Self::block_head] over the first `n` rows of `stream`.
    fn block_head_from(
        &self,
        stream: Deviceptr,
        (stack, state): (&BlockStack, &StatedRows),
        n: usize,
    ) -> Result<(), String> {
        let what = |error: sparkflash_model::backend::BackendError| format!("rows head: {error}");
        let block_rows = state
            .block
            .as_ref()
            .ok_or("rows head: the rows state carved no block rows")?;
        let values = crate::plan::description().values();
        let cx = RowsCx::<TiledLinear<'_>>::new(self.cuda, n, None);
        let head = stack.head;
        // The two-launch entry writes the statistics rows the chained entries carry through.
        block_rows.carry.set(None);
        stack
            .mixer
            .enter(
                &cx,
                block_rows.residual,
                (stream, head.queries, block_rows.entry),
                (values.n_layers.div_ceil(stack.per_block), 1, n),
            )
            .map_err(what)?;
        stack
            .norm
            .run(
                &cx,
                calls::RmsNorm::new(
                    block_rows.entry.0,
                    head.norms[0].0,
                    state.head.0,
                    self.dim,
                    values.norm_eps as f32,
                )
                .rounded(stack.held),
                n,
            )
            .map_err(what)
    }

    /// The scaled routed experts over the normed rows into the f32 branch: the noaux choice over
    /// the selection bias (the router's logits are already in `state.router.logits`), then the
    /// scaled bodies a [SCALED_CHUNK] of rows at a time; the branch is this rank's partial.
    pub(super) fn scaled_ffn(
        &self,
        (stated, state): (&StatedDevice, &StatedRows),
        (bias, layer_experts): (Deviceptr, &ScaledLayer),
        (normed, wire): (Deviceptr, Deviceptr),
        layer: usize,
        (n, share, draft): (usize, Option<sparkflash_model::TpPlan>, bool),
    ) -> Result<bool, String> {
        let what =
            |error: sparkflash_model::backend::BackendError| format!("rows layer {layer}: {error}");
        let values = crate::plan::description().values();
        let widths = stated.widths;
        let (experts, top_k, inter) = (widths.experts, widths.top_k, widths.routed_inter);
        let body = stated
            .scaled
            .as_ref()
            .ok_or_else(|| format!("rows layer {layer}: a scaled route opened no scaled bodies"))?;
        let (scratch, chunk, check) = state
            .block
            .as_ref()
            .and_then(|rows| rows.scaled)
            .ok_or_else(|| format!("rows layer {layer}: the rows state carved no scaled rows"))?;
        let cx = RowsCx::<TiledLinear<'_>>::new(self.cuda, n, share);
        stated
            .router
            .run(
                &cx,
                sparkflash_ops::roles::RouterRule::NoauxAscending {
                    bias,
                    renormalise: values.norm_topk_prob,
                    scaling: values.route_scale as f32,
                },
                &state.router,
                (experts, top_k),
                n,
            )
            .map_err(what)?;
        if !draft {
            self.record_routing(state.router.indices.0, layer, n, top_k);
        }
        let caps = values
            .softcaps
            .map_or((0.0, 0.0), |caps| (caps.gate as f32, caps.up as f32));
        let dim = self.dim;
        let walk = body.walk();
        // A prompt pass's rows take the grouped MMA, and so do a decode or verify step's unless
        // `decode.tensor_cores = false` keeps them on the band and item walks. A row's MMA sums
        // are its own whatever the step's other rows, so a verified row is a decoded row's bits.
        let mma = walk.mma()
            && (self.prompt_rows
                || sparkflash_model::active_profile().decode.tensor_cores != Some(false));
        // The tensor-core walk rounds its mix straight onto the BF16 wire `[n][dim]` at `wire`,
        // the narrow's bits; the band and item walks (and the check walk, which compares the f32
        // mixes) leave the f32 mix for the caller to narrow.
        let wired = mma && walk != ScaledExpertWalk::Check;
        let shape = ScaledShape {
            experts,
            top_k,
            hidden: dim,
            intermediate: inter,
            caps,
        };
        // A group whose ranks each hold a run of the intermediate columns folds the four-over-six
        // rule's down-input row maxima over every rank, so the row's global is the whole row's
        // (D127: activations follow the release's recipe): this rank's maxima go to its slot of the scratch's `[world][slots]` and
        // every peer's land in theirs.
        let world = crate::plan::world();
        let rank = if world > 1 && layer_experts.activation.is_some() {
            let reduce = self.reduce.ok_or_else(|| {
                format!(
                    "rows layer {layer}: the experts' activation rule folds each row's maximum \
                     over the group, and the run carries no device reduce handle"
                )
            })?;
            let handle = reduce.0.try_borrow().map_err(|_| {
                format!("rows layer {layer}: the reduce handle is already borrowed")
            })?;
            handle.world_rank().1
        } else {
            0
        };
        let gather = scratch.amax;
        let local = Deviceptr(gather.0 + (rank * chunk * top_k * 4) as u64);
        let fold = |_amax: Deviceptr,
                    slots: usize|
         -> Result<(), sparkflash_model::backend::BackendError> {
            let failed = |error: String| {
                sparkflash_model::backend::BackendError::new("scaled experts fold", error)
            };
            // Each rank's slot holds `chunk * top_k` maxima; a short chunk's tail is not read.
            self.exchange_slots(gather.0, 2 * chunk * top_k, rank, "the experts' row maxima")
                .map_err(failed)?;
            let cx = RowsCx::<TiledLinear<'_>>::new(self.cuda, slots, share);
            body.fold_maxima(&cx, (local, gather, local), chunk * top_k, (rank, world))
        };
        let group: Option<sparkflash_ops::roles::RowMaxFold<'_>> =
            (world > 1).then_some(&fold as _);
        for first in (0..n).step_by(chunk) {
            let count = chunk.min(n - first);
            let cx = RowsCx::<TiledLinear<'_>>::new(self.cuda, count, share);
            let rows = ScaledRows {
                input: Deviceptr(normed.0 + (first * dim * 4) as u64),
                indices: Deviceptr(state.router.indices.0 + (first * top_k * 4) as u64),
                shares: Deviceptr(state.router.weights.0 + (first * top_k * 4) as u64),
                mix: Deviceptr(state.branch.0 + (first * dim * 4) as u64),
                amax: local,
                wire: if wired {
                    Deviceptr(wire.0 + (first * dim * 2) as u64)
                } else {
                    Deviceptr(0)
                },
                ..scratch
            };
            if !mma || walk == ScaledExpertWalk::Check {
                body.run(&cx, layer_experts, &rows, shape, count, group)
                    .map_err(what)?;
            }
            if mma {
                let mix = match (walk, check) {
                    (ScaledExpertWalk::Check, Some(check)) => check,
                    (ScaledExpertWalk::Check, None) => {
                        return Err(format!(
                            "rows layer {layer}: the experts' check walk on a rows state that \
                             carved no check rows"
                        ));
                    }
                    _ => rows.mix,
                };
                body.run_mma(
                    &cx,
                    layer_experts,
                    &ScaledRows { mix, ..rows },
                    shape,
                    count,
                    group,
                )
                .map_err(what)?;
                if walk == ScaledExpertWalk::Check {
                    self.walk_check(
                        ("experts", layer),
                        (rows.mix, mix),
                        (count * dim, true),
                        (count, first),
                    )?;
                }
            }
        }
        Ok(wired)
    }
}

/// The scaled experts' bodies, opened when a layer routes in a scaled form.
pub(super) fn open_scaled<'f>(
    cuda: &Cuda,
    mut layers: impl Iterator<Item = &'f FfnTensors>,
) -> Result<Option<ScaledExperts>, String> {
    if layers.any(|ffn| {
        matches!(
            ffn,
            FfnTensors::Moe {
                route: StatedRoute::Scaled { .. },
                ..
            }
        )
    }) {
        // On a BF16 stream the experts' projections and activation round (D128: BF16 where the producer is BF16); the
        // profile names the type a prompt pass's per-slot rows travel in (D160: no value wider than the producer's).
        Ok(Some(ScaledExperts::open_rows(
            cuda,
            crate::plan::description().values().stated().bf16_stream,
            sparkflash_model::active_profile()
                .prefill
                .expert_slot_rows
                .unwrap_or(sparkflash_model::profile::SlotRows::F32),
        )?))
    } else {
        Ok(None)
    }
}

/// Whether layer `layer`'s routed experts take the scaled bodies: a release's NVFP4 under the
/// outer factor or MXFP8 on 32-column rows.
///
/// # Errors
/// The plan states no expert format for the layer.
pub(super) fn routes_scaled(layer: usize) -> Result<bool, String> {
    use sparkflash_model::format::StoredFormat;
    let format = super::routed_expert_format(layer)?;
    Ok(format.same_arithmetic(StoredFormat::NVFP4_OUTER_16)
        || format.same_arithmetic(StoredFormat::MXFP8_ROW_32))
}

/// The head's softcap and padding cut (`logit_softcap`, `unpadded_vocab`): the epilogue and its
/// cap (0 for a cut alone), or `None` for a head that scores every id it computes raw.
///
/// # Errors
/// The epilogue does not load.
pub(super) fn open_head_cap(cuda: &Cuda) -> Result<Option<(Bound, f32)>, String> {
    let values = crate::plan::description().values();
    if values.logit_softcap.is_none() && values.unpadded_vocab == 0 {
        return Ok(None);
    }
    let [kernel] = KernelTable {
        image: Image::RelativeStack,
        symbols: [("epilogue_logit_softcap_scores", Precision::F32)],
    }
    .load(cuda)?;
    Ok(Some((kernel, values.logit_softcap.unwrap_or(0.0) as f32)))
}
