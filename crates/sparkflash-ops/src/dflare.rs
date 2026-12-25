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

//! A DFlare block drafter with an `rnn_hidden` Markov head on the device: a checkpoint's
//! `mtp.safetensors`, a block of rows through bidirectional layers over the target's fused taps,
//! then the Markov head that turns the block's rows into drafts. The forward is written up in
//! docs/models/inkling2-small-drafter.md; the kernels are kernels/draft_round_sm121.cu and
//! DFlash 2's block attention.
//!
//! An arm runs the drafter through [DflareDevice]: the arm's launches, its BF16 projections and
//! its group's sums. The drafter only proposes tokens; a verify runs the chain as one forward of
//! the target, so the drafter's arithmetic moves how many positions a forward covers, never what
//! they hold.
//!
//! # Taps and context
//!
//! Every committed target row carries [TAPS] taps: the stream before each of seven target layers
//! and the post-final-norm hidden. The walks leave them in the sequence's tap buffer
//! ([TapSink]); [DraftState::inject] then mixes each row's taps into every draft layer's context
//! keys and values (DFlare's fused features and context projections) and keeps the last row's
//! Markov fusion for the head. A prompt injects its chunks as they are walked, a plain step its
//! row, and a verify only the rows the caller fed, when the round settles.
//!
//! # Sharding
//!
//! The block is tensor-parallel like the target: each rank holds its share of the query, key,
//! value, gate and up rows and of the output and down columns, and the two sums a layer are the
//! group's. The head is the target's own vocabulary slice, the Markov head's fold is computed
//! against it, and each step's pick is the best of the ranks' slices.
//!
//! Attribution: the forward follows SGLang's Inkling 2 drafter (github.com/sgl-project/sglang,
//! branch inkling-2-small-support at 778fb834e745bffd9a303ff388435fb44b644746, Apache-2.0,
//! Copyright 2023-2024 SGLang Team: python/sglang/srt/models/inkling2_mtp.py); no source is
//! copied. The method is DFlash's block drafting (MIT, Copyright (c) 2026 Z Lab), DFlare's layer
//! fusion (arXiv:2606.02091) and DSpark's Markov head (arXiv:2607.05147). See the root NOTICE.

use std::path::Path;

use serde_json::Value;
use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr};
use sparkflash_kernels::images::{Image, dflash2_cubin, relative_stack_cubin};
use sparkflash_model::backend::BackendError;
use sparkflash_weights::quant::{bf16_to_f32, f32_to_bf16_bits};

use crate::dflash::{DraftUploader, Part, single_file_source};
use crate::plan::Precision;
use crate::roles::{Bound, Launcher};
use crate::tiled::FP8_BLOCK;

const DOMAIN: &str = "dflare";

/// The drafter's file in the checkpoint directory; the checkpoint's index does not list it.
pub const DRAFT_FILE: &str = "mtp.safetensors";

/// The taps a committed row carries: seven pre-layer streams, then the post-final-norm hidden.
pub const TAPS: usize = 8;
/// The tap slot of the post-final-norm hidden.
pub const FINAL_TAP: usize = TAPS - 1;
/// The fusion rows: one a draft layer, then the Markov head's.
const FUSION_ROWS: usize = 6;
/// The context rows one injection pass mixes and projects at once.
const INJECT_ROWS: usize = 1024;
/// The drafter's head width, which the attention and the rotary assume.
const HEAD_DIM: usize = 128;
/// Threads of a norm, mix-norm, gate or pick block (a multiple of 32, and hidden <= 32 a thread).
const BLOCK: u32 = 256;
/// Threads of a flat elementwise launch.
const ELEMENT_BLOCK: u32 = 256;
/// The most rows the row GEMV walks at once: a draft block fits one walk.
pub const BATCH_ROWS: usize = 8;
/// The contiguous runs the block attention splits a span's keys into, a block each
/// (q4d_attn_span_chunk). 48 measured as fast as 96 or 192 at a 93k span and fastest at a local
/// layer's, on Inkling's shapes at TP4.
const ATTENTION_CHUNKS: usize = 48;
/// The floats one run leaves for the merge (Q4D_ATTN_PART).
const ATTENTION_PART: usize = HEAD_DIM + 4;
/// The queries a warp of the attention's first stage holds (Q4D_SPAN_QUERIES).
const ATTENTION_QUERIES: usize = 8;
/// The most queries of a key head one block holds: a warp's worth per 32 threads, 1,024 threads.
const ATTENTION_MAX_QUERIES: usize = ATTENTION_QUERIES * 32;
/// The logits one step-logits thread scores (IKD_LOGIT_PER_THREAD).
const LOGIT_PER_THREAD: usize = 8;
/// The floats a rank's pick slot takes (IKD_PICK_SLOT).
const PICK_SLOT: usize = 4;

fn error(message: impl std::fmt::Display) -> BackendError {
    BackendError::new(DOMAIN, message.to_string())
}

/// The route a projection of the drafter takes on the arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// The row GEMV's bits at any count of rows: a row is the bits its own launch gives it,
    /// whatever rows share the launch (a round's blocks, the fold against the head).
    Rows,
    /// The route the target's prompt projections take at `rows` rows (the context projections
    /// of the injected rows).
    Prompt,
}

/// What the drafter asks of the arm it runs on.
/// One of the drafter's dense matrices on the device: BF16, or (with `scales`) E4M3 codes and
/// one f32 scale a 128 x 128 block, the form `drafter.weights_fp8` quantises it to at load.
#[derive(Debug, Clone, Copy)]
pub struct DraftWeight {
    /// The values, row-major: two bytes each for BF16, one for E4M3.
    pub pointer: Deviceptr,
    /// The E4M3 matrix's `[ceil(rows / 128)][columns / 128]` scales.
    pub scales: Option<Deviceptr>,
}

impl DraftWeight {
    /// A BF16 matrix.
    #[must_use]
    pub const fn bf16(pointer: Deviceptr) -> Self {
        Self {
            pointer,
            scales: None,
        }
    }
}

pub trait DflareDevice: Launcher {
    /// The arm's device.
    fn cuda(&self) -> &Cuda;
    /// This rank and the group's world.
    fn rank(&self) -> usize;
    /// The group's world.
    fn world(&self) -> usize;
    /// The vocabulary rows of this rank's head slice.
    fn rank_vocab(&self) -> usize;
    /// One dense projection of `rows` rows on `route`: `out[rows][width]` from
    /// `input[rows][inner]`.
    ///
    /// # Errors
    /// The arm's refusal.
    #[allow(clippy::too_many_arguments)]
    fn project(
        &self,
        route: Route,
        weight: DraftWeight,
        input: Deviceptr,
        out: Deviceptr,
        width: usize,
        inner: usize,
        rows: usize,
    ) -> Result<(), BackendError>;
    /// The block-scaled E4M3 form of the BF16 `[rows][columns]` matrix at `weight`, in device
    /// buffers the caller then owns, when this arm's row projection reads that form at least as
    /// fast as BF16; `None` when it does not, and the matrix stays BF16.
    ///
    /// # Errors
    /// The device's refusal.
    fn fp8(
        &self,
        _weight: Deviceptr,
        _rows: usize,
        _columns: usize,
    ) -> Result<Option<DraftWeight>, String> {
        Ok(None)
    }
    /// An in-place sum of `elements` f32 over the group, in rank order (a no-op at world 1).
    ///
    /// # Errors
    /// The collective's or the device's refusal.
    fn sum(&self, pointer: Deviceptr, elements: usize) -> Result<(), BackendError>;
    /// The normed embedding of this rank's vocabulary row `local` into the f32 row at `out` (the
    /// target's embedding and embedding norm).
    ///
    /// # Errors
    /// The device's refusal.
    fn embed_normed(&self, local: u32, out: Deviceptr) -> Result<(), BackendError>;
    /// Whether the group's device leg is still sound after a round, read once it drained.
    ///
    /// # Errors
    /// A failed collective.
    fn check_device(&self) -> Result<(), String> {
        Ok(())
    }
}

fn bits(value: f32) -> u64 {
    u64::from(value.to_bits())
}

fn flat(elements: usize) -> u32 {
    u32::try_from(elements.div_ceil(ELEMENT_BLOCK as usize).max(1))
        .unwrap_or(u32::MAX)
        .min(65_535)
}

fn grid_blocks(items: usize, per_block: usize) -> u32 {
    u32::try_from(items.div_ceil(per_block).max(1)).unwrap_or(u32::MAX)
}

fn row_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// A window for the drafter's full-attention layers, read from the serving profile: `None` (the
/// default) reads the whole context, a count of positions reads only that many before the block,
/// as a local layer does. The drafter only proposes tokens, so the window moves acceptance, never
/// an emitted token. Anything else is refused by name.
///
/// # Errors
/// A value that is neither `full` nor a positive count.
pub fn full_window(name: &str, value: Option<&str>) -> Result<Option<usize>, String> {
    match value {
        None | Some("" | "full") => Ok(None),
        Some(text) => match text.parse::<usize>() {
            Ok(window) if window > 0 => Ok(Some(window)),
            _ => Err(format!(
                "{name}={text} is not a window: use full (the default: the drafter's full layers \
                 read the whole context) or a positive count of positions"
            )),
        },
    }
}

/// The drafter's released geometry (`mtp_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct DflareConfig {
    /// Draft layers.
    pub num_hidden_layers: usize,
    /// Draft width (the target's).
    pub hidden_size: usize,
    /// Query heads.
    pub num_attention_heads: usize,
    /// Key/value heads.
    pub num_key_value_heads: usize,
    /// Head width.
    pub head_dim: usize,
    /// Dense MLP width.
    pub intermediate_size: usize,
    /// The sliding layers.
    pub local_layer_ids: Vec<usize>,
    /// The sliding layers' window.
    pub sliding_window_size: usize,
    /// Draft block rows (the anchor and the mask rows).
    pub block_size: usize,
    /// The RNN Markov head's rank.
    pub markov_rank: usize,
    /// The target layers whose pre-layer streams are taps, then the target's layer count (the
    /// post-final-norm hidden).
    pub target_layer_ids: Vec<usize>,
    /// RoPE base.
    pub rope_theta: f64,
    /// The drafter's RMSNorm epsilon.
    pub rms_norm_eps: f64,
}

impl DflareConfig {
    /// The drafter a checkpoint's `config.json` (`root`) describes under `mtp_config`, or `None`
    /// when it describes none. Every value is the release's: a missing one is refused by name,
    /// and so is a Markov head other than `rnn_hidden`.
    ///
    /// # Errors
    /// A missing or ill-typed value, or another head.
    pub fn from_config(root: &Value) -> Result<Option<Self>, String> {
        let Some(config) = root.get("mtp_config").filter(|value| value.is_object()) else {
            return Ok(None);
        };
        let count = |name: &str| -> Result<usize, String> {
            config
                .get(name)
                .and_then(Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| format!("mtp_config.{name} is missing or not a count"))
        };
        let float = |name: &str| -> Result<f64, String> {
            config
                .get(name)
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("mtp_config.{name} is missing or not a number"))
        };
        let list = |name: &str| -> Result<Vec<usize>, String> {
            config
                .get(name)
                .and_then(Value::as_array)
                .ok_or_else(|| format!("mtp_config.{name} is missing or not a list"))?
                .iter()
                .map(|value| {
                    value
                        .as_u64()
                        .and_then(|value| usize::try_from(value).ok())
                        .ok_or_else(|| format!("mtp_config.{name} holds a value not a count"))
                })
                .collect()
        };
        match config.get("markov_head_type").and_then(Value::as_str) {
            Some("rnn_hidden") => {}
            other => {
                return Err(format!(
                    "mtp_config.markov_head_type {other:?}: this drafter runs the rnn_hidden head"
                ));
            }
        }
        Ok(Some(Self {
            num_hidden_layers: count("num_hidden_layers")?,
            hidden_size: count("hidden_size")?,
            num_attention_heads: count("num_attention_heads")?,
            num_key_value_heads: count("num_key_value_heads")?,
            head_dim: count("head_dim")?,
            intermediate_size: count("intermediate_size")?,
            local_layer_ids: list("local_layer_ids")?,
            sliding_window_size: count("sliding_window_size")?,
            block_size: count("block_size")?,
            markov_rank: count("markov_rank")?,
            target_layer_ids: list("target_layer_ids")?,
            rope_theta: float("rope_theta")?,
            rms_norm_eps: float("rms_norm_eps")?,
        }))
    }
}

/// What the drafter reads of the target.
#[derive(Debug, Clone, Copy)]
pub struct DflareTarget {
    /// The target's width.
    pub hidden: usize,
    /// The target's layers: the post-final-norm tap names this count.
    pub layers: usize,
    /// The padded vocabulary the head's slices cover.
    pub vocab: usize,
    /// The ids a draft may name (the release's unpadded vocabulary).
    pub valid_vocab: usize,
    /// The final logits' softcap, if the target caps them.
    pub final_logit_softcap: Option<f32>,
    /// This rank's BF16 head slice, `[rank_vocab][hidden]`.
    pub head: Deviceptr,
}

/// The drafter's kernels.
struct DraftKernels {
    capture: Bound,
    mix_norm: Bound,
    masks: Bound,
    round: Bound,
    norm: Bound,
    add_round: Bound,
    swiglu: Bound,
    rope: Bound,
    context: Bound,
    markov_input: Bound,
    markov_gates: Bound,
    markov_logits: Bound,
    markov_local: Bound,
    markov_last: Bound,
    /// DFlash 2's block attention over one span of the rings: every query's walks, and their
    /// merge.
    attention_part: Bound,
    attention_merge: Bound,
}

// SAFETY: driver function handles, launched only on the arm's stream, so moving or sharing them
// between threads cannot race a launch.
unsafe impl Send for DraftKernels {}
// SAFETY: as above.
unsafe impl Sync for DraftKernels {}

impl DraftKernels {
    fn load(cuda: &Cuda) -> Result<Self, String> {
        let stack = relative_stack_cubin();
        let dflash = dflash2_cubin();
        if dflash.is_empty() {
            return Err(
                "this build has no DFlash 2 cubin: the drafter's block attention is \
                 kernels/dflash2_sm121.cu's q4d_attn_span_chunk and q4d_attn_span_merge"
                    .to_owned(),
            );
        }
        let draft = |name: &'static str, precision: Precision| {
            Bound::new(cuda, Image::RelativeStack, stack, name, precision)
        };
        Ok(Self {
            capture: draft("draft_capture", Precision::F32)?,
            mix_norm: draft("draft_mix_norm", Precision::Bf16)?,
            masks: draft("draft_masks", Precision::Bf16)?,
            round: draft("draft_round", Precision::F32)?,
            norm: draft("draft_norm", Precision::F32)?,
            add_round: draft("draft_add_round", Precision::F32)?,
            swiglu: draft("draft_swiglu", Precision::F32)?,
            rope: draft("draft_rope", Precision::F32)?,
            context: draft("draft_context", Precision::F32)?,
            markov_input: draft("draft_markov_input", Precision::F32)?,
            markov_gates: draft("draft_markov_gates", Precision::F32)?,
            markov_logits: draft("draft_markov_logits", Precision::F32)?,
            markov_local: draft("draft_markov_local", Precision::F32)?,
            markov_last: draft("draft_markov_last", Precision::F32)?,
            attention_part: Bound::new(
                cuda,
                Image::Dflash2,
                dflash,
                "q4d_attn_span_chunk",
                Precision::Bf16,
            )?,
            attention_merge: Bound::new(
                cuda,
                Image::Dflash2,
                dflash,
                "q4d_attn_span_merge",
                Precision::Bf16,
            )?,
        })
    }
}

/// One draft layer's share of the weights on this rank.
struct DraftLayer {
    input_norm: Deviceptr,
    post_norm: Deviceptr,
    /// The norm over this layer's fused context feature.
    fusion_norm: Deviceptr,
    query: DraftWeight,
    key: DraftWeight,
    value: DraftWeight,
    context_key: DraftWeight,
    context_value: DraftWeight,
    out: DraftWeight,
    query_norm: Deviceptr,
    key_norm: Deviceptr,
    context_key_norm: Deviceptr,
    gate: DraftWeight,
    up: DraftWeight,
    down: DraftWeight,
    /// A local layer's window, or a full layer's under a stated window; `None` for a full layer
    /// that reads the whole context.
    window: Option<usize>,
}

/// The drafter's weights and geometry on this rank: loaded once ([DraftModel::load]) and shared
/// by the rank's sequences.
pub struct DraftModel {
    kernels: DraftKernels,
    layers: Vec<DraftLayer>,
    /// `bf16(softmax(fuse_weight))`, [FUSION_ROWS][TAPS].
    alpha: Deviceptr,
    mask: Deviceptr,
    norm: Deviceptr,
    /// The Markov head's token table `markov_w1`, [vocabulary][rank], whole on every rank.
    markov_embed: Deviceptr,
    rnn_weight: DraftWeight,
    rnn_bias: Deviceptr,
    /// The fold against this rank's head slice: `bf16(W_lm W_ho)` [rank_vocab][rank] and
    /// `bf16(W_lm b_ho)` [rank_vocab].
    fold_weight: DraftWeight,
    fold_bias: Deviceptr,
    /// This rank's head slice as the base logits read it: the target's BF16, or under
    /// `drafter.head_fp8` an E4M3 copy of it.
    head: DraftWeight,
    markov_norm: Deviceptr,
    /// The target layers whose pre-layer streams are taps 0..FINAL_TAP.
    tap_layers: [usize; FINAL_TAP],
    target: DflareTarget,
    block: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    intermediate: usize,
    rank: usize,
    eps: f32,
    theta: f32,
    /// The matrices only the GEMV walks and the prompt tiles read, as (slot, rows, columns), that
    /// an arm may pack in place once they are loaded: the layers' projections but the block's key
    /// and value, the Markov head's input projection and its fold ([Self::dense_matrices]).
    dense: Vec<(Deviceptr, usize, usize)>,
    allocations: Vec<Deviceptr>,
    bytes: usize,
}

// SAFETY: device addresses and counts, and the kernels' handles (see [DraftKernels]).
unsafe impl Send for DraftModel {}
// SAFETY: as above.
unsafe impl Sync for DraftModel {}

/// A walk's sink for the drafter's taps: the tap buffer, `[rows][TAPS][hidden]` BF16, and the
/// target layers whose pre-layer streams it keeps.
#[derive(Debug, Clone, Copy)]
pub struct TapSink {
    capture: Bound,
    taps: Deviceptr,
    layers: [usize; FINAL_TAP],
    hidden: usize,
    /// The rows the buffer holds.
    rows: usize,
}

// SAFETY: the capture entry is a driver function handle launched on the arm's stream, and the
// rest are device addresses and counts.
unsafe impl Send for TapSink {}
// SAFETY: as above.
unsafe impl Sync for TapSink {}

impl TapSink {
    /// The slot of the tap taken before target layer `layer`, if any.
    #[must_use]
    pub fn slot(&self, layer: usize) -> Option<usize> {
        self.layers.iter().position(|tap| *tap == layer)
    }

    /// The rows the buffer holds.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The bytes one row's taps take: [TAPS] BF16 rows of the target's width.
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        TAPS * self.hidden * 2
    }

    /// Where row `row`'s taps start.
    #[must_use]
    pub fn row(&self, row: usize) -> Deviceptr {
        self.taps.offset(row * self.row_bytes())
    }

    /// Tap `slot` of the first `rows` rows of `stream` (f32 rows `stride` floats apart, the
    /// first `hidden` of each taken), rounded to BF16, into the buffer's first `rows` rows.
    ///
    /// # Errors
    /// Rows past the buffer, or the device's refusal.
    pub fn capture<L: Launcher + ?Sized>(
        &self,
        cx: &L,
        (stream, stride): (Deviceptr, usize),
        rows: usize,
        slot: usize,
    ) -> Result<(), BackendError> {
        if rows > self.rows {
            return Err(error(format!(
                "{rows} rows of taps overflow the drafter's {}-row tap buffer",
                self.rows
            )));
        }
        if slot >= TAPS || stride < self.hidden {
            return Err(error(format!(
                "tap slot {slot} of a {stride}-float stream: the buffer keeps {TAPS} slots of \
                 {} floats",
                self.hidden
            )));
        }
        let hidden = self.hidden;
        cx.launch(
            self.capture,
            (
                (grid_blocks(hidden, BLOCK as usize), rows as u32, 1),
                (BLOCK, 1, 1),
            ),
            &[
                stream.0,
                self.taps.0,
                hidden as u64,
                stride as u64,
                TAPS as u64,
                slot as u64,
            ],
        )
    }
}

/// The sizes a sequence's state is planned for.
#[derive(Debug, Clone, Copy)]
pub struct StateSizes {
    /// The positions a sequence may hold.
    pub context: usize,
    /// The widest prompt chunk a walk taps at once.
    pub prompt_chunk: usize,
    /// Whether a sequence may rewind past a chunk (a local layer's ring then keeps a chunk more
    /// than its window, so a rewind still finds the window before the boundary).
    pub rewind: bool,
}

impl DraftModel {
    /// Which layers keep a ring as long as the whole context (a full layer with no stated
    /// window): a sequence's lane holds those ([DraftState::allocate]).
    #[must_use]
    pub fn whole_context_rings(&self) -> Vec<bool> {
        self.layers
            .iter()
            .map(|layer| layer.window.is_none())
            .collect()
    }

    /// The bytes one position adds to a layer's key ring (and as many to its value ring).
    #[must_use]
    pub const fn ring_row_bytes(&self) -> usize {
        self.kv_heads * HEAD_DIM * std::mem::size_of::<f32>()
    }

    /// The bytes the Markov feature holds: what a prompt-boundary checkpoint copies of the
    /// sequence's drafter state ([DraftState::feature]).
    #[must_use]
    pub const fn feature_bytes(&self) -> usize {
        self.hidden * std::mem::size_of::<f32>()
    }

    /// The target layers whose pre-layer streams are taps 0..[FINAL_TAP].
    #[must_use]
    pub const fn tap_layers(&self) -> [usize; FINAL_TAP] {
        self.tap_layers
    }

    /// Each layer's ring rows for a state planned for `sizes`: a full layer's the whole context,
    /// a local layer's its window (and a widest chunk past it under [StateSizes::rewind], so a
    /// rewind still finds the window before the boundary).
    #[must_use]
    pub fn ring_rows(&self, sizes: StateSizes) -> Vec<usize> {
        let rewind_rows = if sizes.rewind {
            sizes.prompt_chunk.saturating_sub(1)
        } else {
            0
        };
        self.layers
            .iter()
            .map(|layer| {
                layer
                    .window
                    .map_or(sizes.context, |window| window + rewind_rows)
                    .min(sizes.context)
                    .max(1)
            })
            .collect()
    }

    /// The bytes a tap buffer of `rows` rows takes ([TapSink::row_bytes] a row).
    #[must_use]
    pub const fn tap_bytes(&self, rows: usize) -> usize {
        rows * TAPS * self.hidden * 2
    }

    /// A sink over the caller's tap buffer `taps` of `rows` rows ([Self::tap_bytes]): an arm
    /// whose walk serves several sequences at once taps every row there and hands each
    /// sequence its rows there ([DraftState::inject_from]).
    #[must_use]
    pub const fn tap_sink(&self, taps: Deviceptr, rows: usize) -> TapSink {
        TapSink {
            capture: self.kernels.capture,
            taps,
            layers: self.tap_layers,
            hidden: self.hidden,
            rows,
        }
    }

    /// Loads the drafter `config` describes from `directory`'s [DRAFT_FILE] onto this rank: the
    /// block's shares, the fusion weights, the Markov head, and its fold against this rank's head
    /// slice. `full_window` is the full layers' stated window ([full_window]).
    ///
    /// # Errors
    /// A drafter this body has no kernel for, a file that does not open or lacks a tensor, or a
    /// device failure.
    #[allow(clippy::too_many_lines)]
    pub fn load<D: DflareDevice + ?Sized>(
        device: &D,
        config: &DflareConfig,
        target: DflareTarget,
        directory: &Path,
        full_window: Option<usize>,
    ) -> Result<Self, String> {
        let mtp = config;
        let world = device.world();
        let rank = device.rank();
        let hidden = target.hidden;
        if mtp.hidden_size != hidden {
            return Err(format!(
                "the drafter is {} wide and the target {hidden}: its taps are the target's rows",
                mtp.hidden_size
            ));
        }
        if mtp.head_dim != HEAD_DIM {
            return Err(format!(
                "the drafter's heads are {} wide; the block attention takes {HEAD_DIM}",
                mtp.head_dim
            ));
        }
        if mtp.block_size < 2 || mtp.block_size > BATCH_ROWS {
            return Err(format!(
                "a {}-row draft block: the block GEMV walks 2..={BATCH_ROWS} rows",
                mtp.block_size
            ));
        }
        if hidden > BLOCK as usize * 32 {
            return Err(format!(
                "a {hidden}-wide row is wider than the mix-norm block holds"
            ));
        }
        for (what, count) in [
            ("query heads", mtp.num_attention_heads),
            ("key/value heads", mtp.num_key_value_heads),
            ("MLP rows", mtp.intermediate_size),
        ] {
            if count == 0 || !count.is_multiple_of(world) {
                return Err(format!(
                    "the drafter's {count} {what} do not split over {world} ranks"
                ));
            }
        }
        let heads = mtp.num_attention_heads / world;
        let kv_heads = mtp.num_key_value_heads / world;
        if !heads.is_multiple_of(kv_heads) {
            return Err(format!(
                "{heads} query heads a rank do not group over {kv_heads} key/value heads"
            ));
        }
        if (heads / kv_heads) * mtp.block_size > ATTENTION_MAX_QUERIES {
            return Err(format!(
                "{} queries of a key head ({heads} query heads over {kv_heads} key/value heads, \
                 {} block rows): the block attention holds at most {ATTENTION_MAX_QUERIES}",
                (heads / kv_heads) * mtp.block_size,
                mtp.block_size
            ));
        }
        let intermediate = mtp.intermediate_size / world;
        let markov = mtp.markov_rank;
        if markov == 0 {
            return Err("the drafter has no Markov head (markov_rank 0)".to_owned());
        }
        let ids = &mtp.target_layer_ids;
        if ids.len() != TAPS || ids.last() != Some(&target.layers) {
            return Err(format!(
                "the drafter taps {ids:?}: this body takes {FINAL_TAP} pre-layer streams and \
                 the post-final-norm hidden ({})",
                target.layers
            ));
        }
        let mut tap_layers = [0usize; FINAL_TAP];
        for (slot, layer) in ids[..FINAL_TAP].iter().enumerate() {
            if *layer >= target.layers {
                return Err(format!("tap layer {layer} is not a layer of this target"));
            }
            tap_layers[slot] = *layer;
        }
        if mtp
            .local_layer_ids
            .iter()
            .any(|layer| *layer >= mtp.num_hidden_layers)
        {
            return Err(format!(
                "local layers {:?} outside the drafter's {}",
                mtp.local_layer_ids, mtp.num_hidden_layers
            ));
        }
        if !mtp.local_layer_ids.is_empty() && mtp.sliding_window_size == 0 {
            return Err("the drafter's local layers have no window".to_owned());
        }
        if mtp.num_hidden_layers + 1 != FUSION_ROWS {
            return Err(format!(
                "a {}-layer drafter: the fusion weights hold {FUSION_ROWS} rows, one a layer and \
                 the Markov head's",
                mtp.num_hidden_layers
            ));
        }
        let head = target.head;
        let cuda = device.cuda();
        let kernels = DraftKernels::load(cuda)?;
        let source = single_file_source(directory, DRAFT_FILE)
            .map_err(|error| format!("{}: {error}", directory.display()))?;
        let up = DraftUploader::new(cuda, &source);
        let mut dense = Vec::new();
        let mut allocations = Vec::new();
        let mut bytes = 0usize;
        let mut keep = |pointer: Deviceptr, size: usize| -> Deviceptr {
            allocations.push(pointer);
            bytes += size;
            pointer
        };
        let profile = &sparkflash_model::active_profile().drafter;
        let fp8 = profile.weights_fp8();
        let q_width = heads * HEAD_DIM;
        let kv_width = kv_heads * HEAD_DIM;
        let q_total = mtp.num_attention_heads * HEAD_DIM;
        let kv_total = mtp.num_key_value_heads * HEAD_DIM;
        let mut layers = Vec::with_capacity(mtp.num_hidden_layers);
        for layer in 0..mtp.num_hidden_layers {
            let name = |tail: &str| format!("layers.{layer}.{tail}");
            let mut vector = |tail: &str, elements: usize| -> Result<Deviceptr, String> {
                Ok(keep(up.vector(&name(tail), elements)?, elements * 2))
            };
            let input_norm = vector("input_layernorm.weight", hidden)?;
            let post_norm = vector("post_attention_layernorm.weight", hidden)?;
            let fusion_norm = vector("dflare_norm.weight", hidden)?;
            let query_norm = vector("self_attn.q_norm.weight", HEAD_DIM)?;
            let key_norm = vector("self_attn.k_norm.weight", HEAD_DIM)?;
            let context_key_norm = vector("self_attn.k_norm_ctx.weight", HEAD_DIM)?;
            let mut part = |tail: &str, shape: (usize, usize), part: Part| {
                let matrix = up.mat_part(&name(tail), shape, part)?;
                let shape = (matrix.rows, matrix.columns);
                dense_weight(device, fp8, &mut keep, matrix.pointer, shape, true)
            };
            let rows = |count: usize| Part::Rows(rank * count, count);
            let columns = |count: usize| Part::Columns(rank * count, count);
            layers.push(DraftLayer {
                input_norm,
                post_norm,
                fusion_norm,
                query: part("self_attn.q_proj.weight", (q_total, hidden), rows(q_width))?,
                key: part(
                    "self_attn.k_proj.weight",
                    (kv_total, hidden),
                    rows(kv_width),
                )?,
                value: part(
                    "self_attn.v_proj.weight",
                    (kv_total, hidden),
                    rows(kv_width),
                )?,
                context_key: part(
                    "self_attn.k_proj_ctx.weight",
                    (kv_total, hidden),
                    rows(kv_width),
                )?,
                context_value: part(
                    "self_attn.v_proj_ctx.weight",
                    (kv_total, hidden),
                    rows(kv_width),
                )?,
                out: part(
                    "self_attn.o_proj.weight",
                    (hidden, q_total),
                    columns(q_width),
                )?,
                query_norm,
                key_norm,
                context_key_norm,
                gate: part(
                    "mlp.gate_proj.weight",
                    (mtp.intermediate_size, hidden),
                    rows(intermediate),
                )?,
                up: part(
                    "mlp.up_proj.weight",
                    (mtp.intermediate_size, hidden),
                    rows(intermediate),
                )?,
                down: part(
                    "mlp.down_proj.weight",
                    (hidden, mtp.intermediate_size),
                    columns(intermediate),
                )?,
                window: if mtp.local_layer_ids.contains(&layer) {
                    Some(mtp.sliding_window_size)
                } else {
                    full_window
                },
            });
            // The block's key and value stay BF16: at the block's 8 rows their 256-row packed walk
            // measured slower (26.5 us against 19.5), where every other projection, the context
            // pair at a round's few fed rows included, measured as fast or faster packed.
            let layer = layers.last().expect("the layer was just pushed");
            dense.extend(
                [
                    (layer.query, q_width, hidden),
                    (layer.context_key, kv_width, hidden),
                    (layer.context_value, kv_width, hidden),
                    (layer.out, hidden, q_width),
                    (layer.gate, intermediate, hidden),
                    (layer.up, intermediate, hidden),
                    (layer.down, hidden, intermediate),
                ]
                .into_iter()
                .filter(|(weight, ..)| weight.scales.is_none())
                .map(|(weight, rows, columns)| (weight.pointer, rows, columns)),
            );
        }
        // The fusion rows' softmax over the taps, in fp32 and rounded to BF16 as the reference
        // keeps them.
        let fuse = up.read("fuse_weight", FUSION_ROWS * TAPS * 2)?;
        let fuse: Vec<f32> = fuse
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| bf16_to_f32(u16::from_le_bytes(*pair)))
            .collect();
        let mut alpha = Vec::with_capacity(FUSION_ROWS * TAPS * 2);
        for row in fuse.chunks(TAPS) {
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|value| (value - top).exp()).collect();
            let total: f32 = exps.iter().sum();
            for value in exps {
                alpha.extend_from_slice(&f32_to_bf16_bits(value / total).to_le_bytes());
            }
        }
        let alpha = keep(up.bytes(&alpha)?, alpha.len());
        let mask = keep(up.vector("mask_embed", hidden)?, hidden * 2);
        let norm = keep(up.vector("norm.weight", hidden)?, hidden * 2);
        let markov_norm = keep(
            up.vector("markov_head.dflare_norm.weight", hidden)?,
            hidden * 2,
        );
        let vocabulary = target.vocab;
        let markov_embed = up.mat("markov_head.markov_w1.weight", vocabulary, markov)?;
        let markov_embed = keep(markov_embed.pointer, vocabulary * markov * 2);
        let z_width = 2 * markov + 2 * hidden;
        let rnn = up.mat("markov_head.rnn_proj.weight", 3 * markov, z_width)?;
        let rnn_weight = dense_weight(
            device,
            fp8,
            &mut keep,
            rnn.pointer,
            (3 * markov, z_width),
            true,
        )?;
        if rnn_weight.scales.is_none() {
            dense.push((rnn_weight.pointer, 3 * markov, z_width));
        }
        let rnn_bias = keep(
            up.vector("markov_head.rnn_proj.bias", 3 * markov)?,
            6 * markov,
        );
        let (fold_weight, fold_bias) = fold(device, &up, head, hidden, markov)?;
        let rank_vocab = device.rank_vocab();
        let fold_weight = dense_weight(
            device,
            fp8,
            &mut keep,
            fold_weight,
            (rank_vocab, markov),
            true,
        )?;
        if fold_weight.scales.is_none() {
            dense.push((fold_weight.pointer, rank_vocab, markov));
        }
        let fold_bias = keep(fold_bias, rank_vocab * 2);
        // The base logits' copy of the head slice; the target's own BF16 slice is not the
        // drafter's to free.
        let head = dense_weight(
            device,
            profile.head_fp8(),
            &mut keep,
            head,
            (rank_vocab, hidden),
            false,
        )?;
        Ok(Self {
            kernels,
            layers,
            alpha,
            mask,
            norm,
            markov_embed,
            rnn_weight,
            rnn_bias,
            fold_weight,
            fold_bias,
            head,
            markov_norm,
            tap_layers,
            target,
            block: mtp.block_size,
            hidden,
            heads,
            kv_heads,
            intermediate,
            rank: markov,
            eps: mtp.rms_norm_eps as f32,
            theta: mtp.rope_theta as f32,
            dense,
            allocations,
            bytes,
        })
    }

    /// The device bytes the drafter's weights take on this rank.
    #[must_use]
    pub const fn device_bytes(&self) -> usize {
        self.bytes
    }

    /// The matrices an arm may pack in place: see the field.
    #[must_use]
    pub fn dense_matrices(&self) -> &[(Deviceptr, usize, usize)] {
        &self.dense
    }

    /// The most drafts a block proposes.
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        self.block - 1
    }

    /// Gives the weights back.
    pub fn free(&mut self, cuda: &Cuda) {
        let refs: Vec<&Deviceptr> = self.allocations.iter().collect();
        cuda.free_buffers(&refs);
        self.allocations.clear();
    }
}

/// `pointer`, a BF16 `[rows][columns]` matrix on the device, as the drafter multiplies by it: its
/// block-scaled E4M3 form when `fp8` asks for one and the arm's row projection reads it
/// ([DflareDevice::fp8]), else itself. `owned` says the BF16 matrix is the drafter's: it is then
/// freed for the E4M3 form or kept in `keep`'s account; the target's head slice is neither.
fn dense_weight<D: DflareDevice + ?Sized>(
    device: &D,
    fp8: bool,
    keep: &mut impl FnMut(Deviceptr, usize) -> Deviceptr,
    pointer: Deviceptr,
    (rows, columns): (usize, usize),
    owned: bool,
) -> Result<DraftWeight, String> {
    let quantised = if fp8 && columns.is_multiple_of(FP8_BLOCK) {
        device.fp8(pointer, rows, columns)?
    } else {
        None
    };
    let Some(weight) = quantised else {
        if owned {
            keep(pointer, rows * columns * 2);
        }
        return Ok(DraftWeight::bf16(pointer));
    };
    if owned {
        device.cuda().free_buffers(&[&pointer]);
    }
    keep(weight.pointer, rows * columns);
    if let Some(scales) = weight.scales {
        keep(scales, rows.div_ceil(FP8_BLOCK) * (columns / FP8_BLOCK) * 4);
    }
    Ok(weight)
}

/// The Markov head's fold against this rank's head slice `head` ([rank_vocab][hidden] BF16):
/// `bf16(W_lm W_ho)` as [rank_vocab][rank] and `bf16(W_lm b_ho)`, both summed on the device with
/// the row GEMV's f32 sums (the reference folds in fp64; a BF16 result moves only where an f32
/// sum straddles a rounding).
fn fold<D: DflareDevice + ?Sized>(
    device: &D,
    up: &DraftUploader<'_>,
    head: Deviceptr,
    hidden: usize,
    markov: usize,
) -> Result<(Deviceptr, Deviceptr), String> {
    let cuda = device.cuda();
    let rank_vocab = device.rank_vocab();
    let weight = up.read("markov_head.hidden_out.weight", hidden * markov * 2)?;
    let bias = up.read("markov_head.hidden_out.bias", hidden * 2)?;
    let weight: Vec<f32> = weight
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| bf16_to_f32(u16::from_le_bytes(*pair)))
        .collect();
    // W_ho is [hidden][rank]; its transpose's rows are the rank inputs the head multiplies.
    let mut transposed = vec![0f32; markov * hidden];
    for row in 0..hidden {
        for column in 0..markov {
            transposed[column * hidden + row] = weight[row * markov + column];
        }
    }
    let bias: Vec<f32> = bias
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| bf16_to_f32(u16::from_le_bytes(*pair)))
        .collect();
    let mut total = 0usize;
    let inputs = cuda.alloc((markov + 1) * hidden * 4, &mut total)?;
    let outputs = cuda.alloc((markov + 1) * rank_vocab * 4, &mut total)?;
    let run = || -> Result<(Vec<u8>, Vec<u8>), String> {
        cuda.copy_htod(&inputs, &row_bytes(&transposed))?;
        cuda.copy_htod(&inputs.offset(markov * hidden * 4), &row_bytes(&bias))?;
        device
            .project(
                Route::Rows,
                DraftWeight::bf16(head),
                inputs,
                outputs,
                rank_vocab,
                hidden,
                markov + 1,
            )
            .map_err(|error| error.message().to_owned())?;
        cuda.synchronize()?;
        let mut product = vec![0u8; markov * rank_vocab * 4];
        cuda.copy_dtoh(&mut product, &outputs)?;
        let mut shift = vec![0u8; rank_vocab * 4];
        cuda.copy_dtoh(&mut shift, &outputs.offset(markov * rank_vocab * 4))?;
        Ok((product, shift))
    };
    let result = run();
    cuda.free_buffers(&[&inputs, &outputs]);
    let (product, shift) = result?;
    let product = from_bytes(&product);
    let mut folded = Vec::with_capacity(rank_vocab * markov * 2);
    for id in 0..rank_vocab {
        for column in 0..markov {
            let value = product[column * rank_vocab + id];
            folded.extend_from_slice(&f32_to_bf16_bits(value).to_le_bytes());
        }
    }
    let shift: Vec<u8> = from_bytes(&shift)
        .into_iter()
        .flat_map(|value| f32_to_bf16_bits(value).to_le_bytes())
        .collect();
    Ok((up.bytes(&folded)?, up.bytes(&shift)?))
}

/// One region of a sequence's drafter arena.
#[derive(Debug, Clone, Copy)]
struct Region(usize);

/// Hands out 256-byte aligned regions of one allocation.
struct Layout {
    bytes: usize,
}

impl Layout {
    fn take(&mut self, bytes: usize) -> Region {
        let at = self.bytes;
        self.bytes = (at + bytes).next_multiple_of(256);
        Region(at)
    }
}

/// One sequence's drafter state: each layer's context rings, the tap buffer the walks fill, the
/// injection's scratch and the Markov feature. A round's scratch is [BlockScratch].
pub struct DraftState {
    arena: Deviceptr,
    arena_bytes: usize,
    /// Each layer's key and value rings, `[ring][kv_width]` f32, and the ring's rows.
    rings: Vec<(Deviceptr, Deviceptr, usize)>,
    sink: TapSink,
    fused: Deviceptr,
    context_keys: Deviceptr,
    context_values: Deviceptr,
    /// The Markov head's fused feature of the last committed row.
    feature: Deviceptr,
    /// The positions whose context the rings hold: 0..committed.
    committed: usize,
}

// SAFETY: device addresses and counts, and the sink's kernel handle (see [TapSink]).
unsafe impl Send for DraftState {}
// SAFETY: as above.
unsafe impl Sync for DraftState {}

/// One layer's whole-context ring of a lane, its keys and values, when the lane holds one.
pub type LaneRing = Option<(Deviceptr, Deviceptr)>;

impl DraftState {
    /// A sequence's drafter state: a full layer's rings hold the whole context, a local layer's
    /// its window (and a widest chunk past it under [StateSizes::rewind], so a rewind still finds
    /// the window before the boundary), and the tap buffer the widest chunk a prompt walks.
    ///
    /// A full layer's whole-context rings are the sequence's lane's (`lane`, by layer, from
    /// [DraftModel::whole_context_rings]), backed as the sequence grows; the rest is one arena.
    ///
    /// # Errors
    /// The allocation.
    pub fn allocate<D: DflareDevice + ?Sized>(
        device: &D,
        model: &DraftModel,
        lane: &[LaneRing],
        sizes: StateSizes,
    ) -> Result<Self, String> {
        Self::allocate_in(device, model, (lane, None), sizes)
    }

    /// [Self::allocate] with any layer's rings the lane's (a local layer's, `ring_rows` of
    /// [DraftModel::ring_rows] long, addressed modulo its rows as the arena's), and the Markov
    /// feature too when `feature` names one ([DraftModel::feature_bytes]): what a lane keeps
    /// rides its checkpoint and copies.
    ///
    /// # Errors
    /// The allocation.
    pub fn allocate_in<D: DflareDevice + ?Sized>(
        device: &D,
        model: &DraftModel,
        (lane, lane_feature): (&[LaneRing], Option<Deviceptr>),
        sizes: StateSizes,
    ) -> Result<Self, String> {
        let hidden = model.hidden;
        let kv_width = model.kv_heads * HEAD_DIM;
        let tap_rows = sizes.prompt_chunk.max(model.block);
        let mut layout = Layout { bytes: 0 };
        let f = std::mem::size_of::<f32>();
        let rings: Vec<(Option<(Region, Region)>, usize)> = model
            .ring_rows(sizes)
            .into_iter()
            .enumerate()
            .map(|(index, ring)| {
                let in_lane = lane.get(index).copied().flatten().is_some();
                (
                    (!in_lane).then(|| {
                        (
                            layout.take(ring * kv_width * f),
                            layout.take(ring * kv_width * f),
                        )
                    }),
                    ring,
                )
            })
            .collect();
        let taps = layout.take(tap_rows * TAPS * hidden * 2);
        let fused = layout.take(INJECT_ROWS * hidden * f);
        let context_keys = layout.take(INJECT_ROWS * kv_width * f);
        let context_values = layout.take(INJECT_ROWS * kv_width * f);
        let feature = layout.take(hidden * f);
        let mut total = 0usize;
        let arena = device.cuda().alloc(layout.bytes, &mut total)?;
        let at = |region: Region| arena.offset(region.0);
        Ok(Self {
            arena,
            arena_bytes: layout.bytes,
            rings: rings
                .into_iter()
                .enumerate()
                .map(|(index, (own, ring))| match own {
                    Some((keys, values)) => (at(keys), at(values), ring),
                    None => {
                        let (keys, values) =
                            lane[index].expect("a ring outside the arena is the lane's");
                        (keys, values, ring)
                    }
                })
                .collect(),
            sink: TapSink {
                capture: model.kernels.capture,
                taps: at(taps),
                layers: model.tap_layers,
                hidden,
                rows: tap_rows,
            },
            fused: at(fused),
            context_keys: at(context_keys),
            context_values: at(context_values),
            feature: lane_feature.unwrap_or_else(|| at(feature)),
            committed: 0,
        })
    }

    /// The device memory this state owns: one arena of [Self::arena_bytes].
    #[must_use]
    pub const fn buffers(&self) -> [Deviceptr; 1] {
        [self.arena]
    }

    /// The bytes the arena holds.
    #[must_use]
    pub const fn arena_bytes(&self) -> usize {
        self.arena_bytes
    }

    /// Where the walks leave this sequence's taps.
    #[must_use]
    pub const fn sink(&self) -> TapSink {
        self.sink
    }

    /// Forget the context: the next prompt injects from position zero. The rings keep their
    /// bytes; nothing reads a position at or past [Self::committed].
    pub fn reset(&mut self) {
        self.committed = 0;
    }

    /// The Markov feature of the last committed row and its bytes: what a prompt-boundary
    /// checkpoint copies, since the rings hold every other piece of the context.
    #[must_use]
    pub const fn feature(&self, model: &DraftModel) -> (Deviceptr, usize) {
        (self.feature, model.hidden * std::mem::size_of::<f32>())
    }

    /// Takes the context back to `position`, once the caller has copied that position's feature
    /// back ([Self::feature]). The rings keep the rows before it: nothing past it is read until a
    /// later inject writes it again.
    ///
    /// # Errors
    /// A position past the context the rings hold.
    pub fn rewind(&mut self, position: usize) -> Result<(), String> {
        if position > self.committed {
            return Err(format!(
                "the drafter's context ends at {} and cannot rewind to {position}",
                self.committed
            ));
        }
        self.committed = position;
        Ok(())
    }

    /// The positions whose context the rings hold.
    #[must_use]
    pub const fn committed(&self) -> usize {
        self.committed
    }

    /// Takes the context to `position` whose rings and feature the caller restored (a lane's
    /// checkpoint at a prompt's boundary, or one adopted from another lane's).
    pub fn resume(&mut self, position: usize) {
        self.committed = position;
    }

    /// The Markov features of `rows` tap rows from `taps` (rows [TapSink::row_bytes] apart)
    /// into `out` (`rows` rows of [DraftModel::feature_bytes]): what an arm keeps of the rows a
    /// walk ran past the rows it will keep, so the feature of the last kept one is at hand.
    ///
    /// # Errors
    /// The launch.
    pub fn features<D: DflareDevice + ?Sized>(
        device: &D,
        model: &DraftModel,
        taps: Deviceptr,
        rows: usize,
        out: Deviceptr,
    ) -> Result<(), BackendError> {
        if rows == 0 {
            return Ok(());
        }
        device.launch(
            model.kernels.mix_norm,
            ((rows as u32, 1, 1), (BLOCK, 1, 1)),
            &[
                taps.0,
                model.alpha.offset((FUSION_ROWS - 1) * TAPS * 2).0,
                model.markov_norm.0,
                out.0,
                model.hidden as u64,
                TAPS as u64,
                bits(model.eps),
            ],
        )
    }

    /// Mixes the tap buffer's first `rows` rows (positions `position..position + rows`) into
    /// every layer's context, and keeps the last row's Markov feature. A local layer takes only
    /// the rows its window keeps.
    ///
    /// # Errors
    /// A position that does not continue the context, or a device failure.
    pub fn inject<D: DflareDevice + ?Sized>(
        &mut self,
        device: &D,
        model: &DraftModel,
        rows: usize,
        position: usize,
    ) -> Result<(), BackendError> {
        if rows > self.sink.rows {
            return Err(error(format!(
                "{rows} rows to inject; the tap buffer holds {}",
                self.sink.rows
            )));
        }
        let taps = self.sink.taps;
        self.inject_from(device, model, taps, rows, position)
    }

    /// [Self::inject] from the taps at `taps` (rows [TapSink::row_bytes] apart, another sink's
    /// [TapSink::row]): an arm whose walk serves several sequences at once taps every row into
    /// one sink and hands each sequence its own rows there.
    ///
    /// # Errors
    /// A position that does not continue the context, or a device failure.
    pub fn inject_from<D: DflareDevice + ?Sized>(
        &mut self,
        device: &D,
        model: &DraftModel,
        taps: Deviceptr,
        rows: usize,
        position: usize,
    ) -> Result<(), BackendError> {
        if rows == 0 {
            return Ok(());
        }
        if position != self.committed {
            return Err(error(format!(
                "the drafter's context ends at {} and the rows to inject start at {position}",
                self.committed
            )));
        }
        let hidden = model.hidden;
        let kv_width = model.kv_heads * HEAD_DIM;
        let tap_row = TAPS * hidden * 2;
        let kernels = &model.kernels;
        for (index, layer) in model.layers.iter().enumerate() {
            let (key_ring, value_ring, ring) = self.rings[index];
            let from = layer.window.map_or(0, |window| rows.saturating_sub(window));
            let mut at = from;
            while at < rows {
                let take = (rows - at).min(INJECT_ROWS);
                device.launch(
                    kernels.mix_norm,
                    ((take as u32, 1, 1), (BLOCK, 1, 1)),
                    &[
                        taps.offset(at * tap_row).0,
                        model.alpha.offset(index * TAPS * 2).0,
                        layer.fusion_norm.0,
                        self.fused.0,
                        hidden as u64,
                        TAPS as u64,
                        bits(model.eps),
                    ],
                )?;
                for (weight, out) in [
                    (layer.context_key, self.context_keys),
                    (layer.context_value, self.context_values),
                ] {
                    device.project(
                        Route::Prompt,
                        weight,
                        self.fused,
                        out,
                        kv_width,
                        hidden,
                        take,
                    )?;
                }
                device.launch(
                    kernels.context,
                    (
                        (model.kv_heads as u32, take as u32, 1),
                        (HEAD_DIM as u32, 1, 1),
                    ),
                    &[
                        self.context_keys.0,
                        self.context_values.0,
                        layer.context_key_norm.0,
                        key_ring.0,
                        value_ring.0,
                        model.kv_heads as u64,
                        (position + at) as u64,
                        ring as u64,
                        bits(model.eps),
                        bits(model.theta),
                    ],
                )?;
                at += take;
            }
        }
        Self::features(
            device,
            model,
            taps.offset((rows - 1) * tap_row),
            1,
            self.feature,
        )?;
        self.committed = position + rows;
        Ok(())
    }
}

/// A block's drafts and the probability the drafter gave each.
pub type Drafts = (Vec<u32>, Vec<f32>);

/// One block of a drafting round: a sequence's context, the token its drafts follow and its
/// request's noise.
pub struct RoundBlock<'a> {
    /// The sequence's context; the anchor is the token at position [DraftState::committed].
    pub state: &'a DraftState,
    /// The token the drafts follow.
    pub anchor: u32,
    /// A sampled request's 1/T and seed
    /// ([sparkflash_model::gumbel::GumbelSampler::draft_noise]); `None` picks the largest logit.
    pub noise: Option<(f32, u64)>,
}

/// A drafting round's scratch: what a block's pass and its Markov steps write, for
/// [Self::blocks] blocks back to back. A round's blocks take the first slots, so one launch of a
/// projection covers every block's rows and reads its weights once.
pub struct BlockScratch {
    arena: Deviceptr,
    arena_bytes: usize,
    blocks: usize,
    block: Deviceptr,
    normed: Deviceptr,
    queries: Deviceptr,
    keys: Deviceptr,
    values: Deviceptr,
    attention: Deviceptr,
    /// Each query's runs of the block attention, `[rows][heads][ATTENTION_CHUNKS]` of
    /// ATTENTION_PART floats.
    attention_parts: Deviceptr,
    delta: Deviceptr,
    gate: Deviceptr,
    up: Deviceptr,
    /// Every row's sums against this rank's slice of the head.
    base: Deviceptr,
    z: Deviceptr,
    projected: Deviceptr,
    state: Deviceptr,
    latent: Deviceptr,
    product: Deviceptr,
    part_values: Deviceptr,
    part_ids: Deviceptr,
    /// Each step-logits block's mass: its sum of exp(logit - the block's best).
    part_sums: Deviceptr,
    /// Each step-logits block's best perturbed score under a sampled request's noise.
    part_scores: Deviceptr,
    slots: Deviceptr,
    tokens: Deviceptr,
    /// The probability the step's softmax gave each pick, beside [Self::tokens].
    confidence: Deviceptr,
    /// The step-logits blocks one draft block's vocabulary slice takes.
    parts: usize,
}

// SAFETY: device addresses and counts.
unsafe impl Send for BlockScratch {}
// SAFETY: as above.
unsafe impl Sync for BlockScratch {}

impl BlockScratch {
    /// Scratch for rounds of up to `blocks` blocks.
    ///
    /// # Errors
    /// The allocation.
    pub fn allocate<D: DflareDevice + ?Sized>(
        device: &D,
        model: &DraftModel,
        blocks: usize,
    ) -> Result<Self, String> {
        let hidden = model.hidden;
        let kv_width = model.kv_heads * HEAD_DIM;
        let q_width = model.heads * HEAD_DIM;
        let rows = blocks * model.block;
        let rank_vocab = device.rank_vocab();
        let world = device.world();
        let parts = rank_vocab.div_ceil(BLOCK as usize * LOGIT_PER_THREAD);
        let f = std::mem::size_of::<f32>();
        let mut layout = Layout { bytes: 0 };
        let block = layout.take(rows * hidden * f);
        let normed = layout.take(rows * hidden * f);
        let queries = layout.take(rows * q_width * f);
        let keys = layout.take(rows * kv_width * f);
        let values = layout.take(rows * kv_width * f);
        let attention = layout.take(rows * q_width * f);
        let attention_parts =
            layout.take(rows * model.heads * ATTENTION_CHUNKS * ATTENTION_PART * f);
        let delta = layout.take(rows * hidden * f);
        let gate = layout.take(rows * model.intermediate * f);
        let up = layout.take(rows * model.intermediate * f);
        let base = layout.take(rows * rank_vocab * f);
        let z = layout.take(blocks * (2 * model.rank + 2 * hidden) * f);
        let projected = layout.take(blocks * 3 * model.rank * f);
        let state = layout.take(blocks * model.rank * f);
        let latent = layout.take(blocks * model.rank * f);
        let product = layout.take(blocks * rank_vocab * f);
        let part_values = layout.take(blocks * parts * f);
        let part_ids = layout.take(blocks * parts * 4);
        let part_sums = layout.take(blocks * parts * f);
        let part_scores = layout.take(blocks * parts * f);
        let slots = layout.take(blocks * world * PICK_SLOT * f);
        let tokens = layout.take(rows * 4);
        let confidence = layout.take(rows * f);
        let arena = device.cuda().alloc(layout.bytes, &mut 0)?;
        let at = |region: Region| arena.offset(region.0);
        Ok(Self {
            arena,
            arena_bytes: layout.bytes,
            blocks,
            block: at(block),
            normed: at(normed),
            queries: at(queries),
            keys: at(keys),
            values: at(values),
            attention: at(attention),
            attention_parts: at(attention_parts),
            delta: at(delta),
            gate: at(gate),
            up: at(up),
            base: at(base),
            z: at(z),
            projected: at(projected),
            state: at(state),
            latent: at(latent),
            product: at(product),
            part_values: at(part_values),
            part_ids: at(part_ids),
            part_sums: at(part_sums),
            part_scores: at(part_scores),
            slots: at(slots),
            tokens: at(tokens),
            confidence: at(confidence),
            parts,
        })
    }

    /// The blocks a round of this scratch holds.
    #[must_use]
    pub const fn blocks(&self) -> usize {
        self.blocks
    }

    /// The device memory this scratch owns: one arena of [Self::arena_bytes].
    #[must_use]
    pub const fn buffers(&self) -> [Deviceptr; 1] {
        [self.arena]
    }

    /// The bytes the arena holds.
    #[must_use]
    pub const fn arena_bytes(&self) -> usize {
        self.arena_bytes
    }

    /// Up to `depth` drafts after each block's anchor and the probability the drafter gave each,
    /// in block order: the blocks through the layers, their rows' base logits through the head,
    /// and the Markov head's steps.
    ///
    /// Every projection, norm and sum is one launch over all the blocks' rows, and a row is the
    /// bits its own launch would give it, so a block's drafts do not depend on the blocks that
    /// share its round. What reads one sequence's context or position (the rotary, the
    /// attention's first stage, the Markov head's kernels) is launched a block.
    ///
    /// A step picks its largest logit, or under a block's noise the largest of
    /// `logit / T + G(seed, index, id)` over every id, `index` the sequence index the draft lands
    /// at: the noise the target's sample takes, so a draft the drafter's distribution shares with
    /// the target's tends to be the target's sample. Every rank must be given the same noise.
    ///
    /// A draft's probability is its step's softmax at the step's largest logit (the pick itself
    /// unless noise moved it). It is computed on the device from the values every rank exchanged,
    /// so every rank reads the same floats and a depth chosen from them is the same on each.
    ///
    /// # Errors
    /// More blocks than the scratch holds, a sequence with no committed row (the Markov head's
    /// feature is the last one's), a depth past the block, or a device failure.
    #[allow(clippy::too_many_lines)]
    pub fn draft<D: DflareDevice + ?Sized>(
        &self,
        device: &D,
        model: &DraftModel,
        blocks: &[RoundBlock<'_>],
        depth: usize,
    ) -> Result<Vec<Drafts>, BackendError> {
        if depth == 0 || blocks.is_empty() {
            return Ok(blocks.iter().map(|_| (Vec::new(), Vec::new())).collect());
        }
        if depth > model.max_depth() {
            return Err(error(format!(
                "{depth} drafts from a {}-row block",
                model.block
            )));
        }
        let count = blocks.len();
        if count > self.blocks {
            return Err(error(format!(
                "a round of {count} blocks; the scratch holds {}",
                self.blocks
            )));
        }
        let target = model.target;
        for block in blocks {
            if block.state.committed == 0 {
                return Err(error(
                    "the drafter drafts after a committed row: this sequence has none",
                ));
            }
            if block.anchor as usize >= target.vocab {
                return Err(error(format!(
                    "anchor {} is outside the vocabulary {}",
                    block.anchor, target.vocab
                )));
            }
        }
        let kernels = &model.kernels;
        let run = |result: Result<(), String>| result.map_err(error);
        let rows = model.block;
        let all = count * rows;
        let hidden = model.hidden;
        let heads = model.heads;
        let kv_heads = model.kv_heads;
        let q_width = heads * HEAD_DIM;
        let kv_width = kv_heads * HEAD_DIM;
        let f = std::mem::size_of::<f32>();
        let world = device.world();
        let rank_vocab = device.rank_vocab();
        let first_id = device.rank() * rank_vocab;
        let cuda = device.cuda();
        let norm = |input: Deviceptr, weight: Deviceptr, out: Deviceptr, groups: usize, group| {
            device.launch(
                kernels.norm,
                (
                    (groups as u32, 1, 1),
                    (
                        if group < BLOCK as usize {
                            HEAD_DIM as u32
                        } else {
                            BLOCK
                        },
                        1,
                        1,
                    ),
                ),
                &[input.0, weight.0, out.0, group as u64, bits(model.eps)],
            )
        };
        let elementwise = |entry: Bound, args: &[u64], count: usize| {
            device.launch(entry, ((flat(count), 1, 1), (ELEMENT_BLOCK, 1, 1)), args)
        };
        let project = |weight, input, out, width, inner, rows| {
            device.project(Route::Rows, weight, input, out, width, inner, rows)
        };

        // Row 0 of each block: its anchor's normed embedding, which only the rank that owns the
        // id holds. The anchors are summed over the group side by side (in the delta rows, which
        // nothing reads before the first layer writes them), then each heads its block.
        for (index, block) in blocks.iter().enumerate() {
            let row = self.delta.offset(index * hidden * f);
            match (block.anchor as usize).checked_sub(first_id) {
                Some(local) if local < rank_vocab => device.embed_normed(local as u32, row)?,
                _ => run(cuda.memset_d8_async(row, 0, hidden * f))?,
            }
        }
        device.sum(self.delta, count * hidden)?;
        elementwise(
            kernels.round,
            &[self.delta.0, (count * hidden) as u64],
            count * hidden,
        )?;
        for index in 0..count {
            let block = self.block.offset(index * rows * hidden * f);
            run(cuda.copy_dtod_async(&block, &self.delta.offset(index * hidden * f), hidden * f))?;
            device.launch(
                kernels.masks,
                (
                    (grid_blocks(hidden, BLOCK as usize), (rows - 1) as u32, 1),
                    (BLOCK, 1, 1),
                ),
                &[model.mask.0, block.0, hidden as u64],
            )?;
        }

        for (index, layer) in model.layers.iter().enumerate() {
            norm(self.block, layer.input_norm, self.normed, all, hidden)?;
            for (weight, out, width) in [
                (layer.query, self.queries, q_width),
                (layer.key, self.keys, kv_width),
                (layer.value, self.values, kv_width),
            ] {
                project(weight, self.normed, out, width, hidden, all)?;
            }
            norm(
                self.queries,
                layer.query_norm,
                self.queries,
                all * heads,
                HEAD_DIM,
            )?;
            norm(
                self.keys,
                layer.key_norm,
                self.keys,
                all * kv_heads,
                HEAD_DIM,
            )?;
            elementwise(
                kernels.round,
                &[self.values.0, (all * kv_width) as u64],
                all * kv_width,
            )?;
            for (at, block) in blocks.iter().enumerate() {
                let position = block.state.committed;
                let (key_ring, value_ring, ring) = block.state.rings[index];
                let queries = self.queries.offset(at * rows * q_width * f);
                let keys = self.keys.offset(at * rows * kv_width * f);
                for (pointer, count, stride) in
                    [(queries, heads, q_width), (keys, kv_heads, kv_width)]
                {
                    device.launch(
                        kernels.rope,
                        (
                            (count as u32, rows as u32, 1),
                            ((HEAD_DIM / 2) as u32, 1, 1),
                        ),
                        &[
                            pointer.0,
                            HEAD_DIM as u64,
                            position as u64,
                            bits(model.theta),
                            stride as u64,
                        ],
                    )?;
                }
                // Every row of a block sees the same keys: the window's (or the whole
                // context's) committed positions before the block, and the block's own rows. A
                // block of the first stage walks one of a key head's ATTENTION_CHUNKS runs of
                // them for every query reading that head, so the span is read once, not once a
                // query.
                let lowest = layer
                    .window
                    .map_or(0, |window| position.saturating_sub(window));
                let group_queries = (heads / kv_heads) * rows;
                device.launch(
                    kernels.attention_part,
                    (
                        (kv_heads as u32, ATTENTION_CHUNKS as u32, 1),
                        (
                            (group_queries.div_ceil(ATTENTION_QUERIES) * 32) as u32,
                            1,
                            1,
                        ),
                    ),
                    &[
                        queries.0,
                        key_ring.0,
                        value_ring.0,
                        keys.0,
                        self.values.offset(at * rows * kv_width * f).0,
                        self.attention_parts
                            .offset(at * rows * heads * ATTENTION_CHUNKS * ATTENTION_PART * f)
                            .0,
                        heads as u64,
                        kv_heads as u64,
                        HEAD_DIM as u64,
                        position as u64,
                        lowest as u64,
                        ring as u64,
                        rows as u64,
                        bits(1.0 / (HEAD_DIM as f32).sqrt()),
                    ],
                )?;
            }
            device.launch(
                kernels.attention_merge,
                ((heads as u32, all as u32, 1), (32, 1, 1)),
                &[
                    self.attention_parts.0,
                    self.attention.0,
                    heads as u64,
                    HEAD_DIM as u64,
                    ATTENTION_CHUNKS as u64,
                ],
            )?;
            elementwise(
                kernels.round,
                &[self.attention.0, (all * q_width) as u64],
                all * q_width,
            )?;
            project(layer.out, self.attention, self.delta, hidden, q_width, all)?;
            device.sum(self.delta, all * hidden)?;
            elementwise(
                kernels.add_round,
                &[self.block.0, self.delta.0, (all * hidden) as u64],
                all * hidden,
            )?;
            norm(self.block, layer.post_norm, self.normed, all, hidden)?;
            let inner = model.intermediate;
            project(layer.gate, self.normed, self.gate, inner, hidden, all)?;
            project(layer.up, self.normed, self.up, inner, hidden, all)?;
            elementwise(
                kernels.swiglu,
                &[self.gate.0, self.up.0, self.gate.0, (all * inner) as u64],
                all * inner,
            )?;
            project(layer.down, self.gate, self.delta, hidden, inner, all)?;
            device.sum(self.delta, all * hidden)?;
            elementwise(
                kernels.add_round,
                &[self.block.0, self.delta.0, (all * hidden) as u64],
                all * hidden,
            )?;
        }
        norm(self.block, model.norm, self.normed, all, hidden)?;
        // Every row's base logits, this rank's slice of the head read once: the blocks' rows are
        // back to back, so a block's anchor row rides along and nothing reads its sums.
        project(model.head, self.normed, self.base, rank_vocab, hidden, all)?;

        let markov = model.rank;
        let z_width = 2 * markov + 2 * hidden;
        let padded = rank_vocab * world;
        let valid = target.valid_vocab.min(padded).max(1);
        let cap = target.final_logit_softcap.unwrap_or(0.0);
        let noises: Vec<(f32, u64)> = blocks
            .iter()
            .map(|block| {
                block
                    .noise
                    .filter(|(inv_t, _)| *inv_t > 0.0)
                    .unwrap_or((0.0, 0))
            })
            .collect();
        let part = self.parts * f;
        let slot = world * PICK_SLOT * f;
        run(cuda.memset_d8_async(self.state, 0, count * markov * f))?;
        for step in 0..depth {
            for (at, block) in blocks.iter().enumerate() {
                device.launch(
                    kernels.markov_input,
                    ((flat(z_width), 1, 1), (ELEMENT_BLOCK, 1, 1)),
                    &[
                        self.z.offset(at * z_width * f).0,
                        self.state.offset(at * markov * f).0,
                        model.markov_embed.0,
                        self.tokens.offset(at * rows * 4).0,
                        u64::from(block.anchor),
                        self.slots.offset(at * slot).0,
                        world as u64,
                        step as u64,
                        self.normed.offset((at * rows + step + 1) * hidden * f).0,
                        block.state.feature.0,
                        markov as u64,
                        hidden as u64,
                        self.confidence.offset(at * rows * f).0,
                        u64::from(noises[at].0 > 0.0),
                    ],
                )?;
            }
            project(
                model.rnn_weight,
                self.z,
                self.projected,
                3 * markov,
                z_width,
                count,
            )?;
            for at in 0..count {
                device.launch(
                    kernels.markov_gates,
                    ((1, 1, 1), (BLOCK, 1, 1)),
                    &[
                        self.projected.offset(at * 3 * markov * f).0,
                        model.rnn_bias.0,
                        self.state.offset(at * markov * f).0,
                        self.latent.offset(at * markov * f).0,
                        markov as u64,
                    ],
                )?;
            }
            project(
                model.fold_weight,
                self.latent,
                self.product,
                rank_vocab,
                markov,
                count,
            )?;
            for (at, block) in blocks.iter().enumerate() {
                let (inv_t, seed) = noises[at];
                let part_values = self.part_values.offset(at * part);
                let part_ids = self.part_ids.offset(at * self.parts * 4);
                let part_sums = self.part_sums.offset(at * part);
                let part_scores = self.part_scores.offset(at * part);
                let slots = self.slots.offset(at * slot);
                device.launch(
                    kernels.markov_logits,
                    ((self.parts as u32, 1, 1), (BLOCK, 1, 1)),
                    &[
                        self.base.offset((at * rows + step + 1) * rank_vocab * f).0,
                        self.product.offset(at * rank_vocab * f).0,
                        model.fold_bias.0,
                        rank_vocab as u64,
                        first_id as u64,
                        valid as u64,
                        bits(cap),
                        part_values.0,
                        part_ids.0,
                        part_sums.0,
                        bits(inv_t),
                        seed,
                        // The draft of step `step` lands after the anchor and the drafts before
                        // it.
                        (block.state.committed + 1 + step) as u64,
                        part_scores.0,
                    ],
                )?;
                device.launch(
                    kernels.markov_local,
                    ((1, 1, 1), (BLOCK, 1, 1)),
                    &[
                        part_values.0,
                        part_ids.0,
                        self.parts as u64,
                        slots.0,
                        device.rank() as u64,
                        world as u64,
                        part_sums.0,
                        if inv_t > 0.0 { part_scores.0 } else { 0 },
                    ],
                )?;
            }
            device.sum(self.slots, count * world * PICK_SLOT)?;
        }
        for (at, (inv_t, _)) in noises.iter().enumerate() {
            device.launch(
                kernels.markov_last,
                ((1, 1, 1), (32, 1, 1)),
                &[
                    self.slots.offset(at * slot).0,
                    world as u64,
                    self.tokens.offset(at * rows * 4).0,
                    depth as u64,
                    self.confidence.offset(at * rows * f).0,
                    u64::from(*inv_t > 0.0),
                ],
            )?;
        }
        run(cuda.synchronize())?;
        run(device.check_device())?;
        // Word 0 of each block's is the anchor's, which no step picks.
        let mut tokens = vec![0u8; all * 4];
        run(cuda.copy_dtoh(&mut tokens, &self.tokens))?;
        let mut confidence = vec![0u8; all * f];
        run(cuda.copy_dtoh(&mut confidence, &self.confidence))?;
        let confidence = from_bytes(&confidence);
        let mut out = Vec::with_capacity(count);
        for at in 0..count {
            let picked = at * rows + 1..at * rows + 1 + depth;
            let drafts: Vec<u32> = tokens.as_chunks::<4>().0[picked.clone()]
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect();
            if let Some(bad) = drafts.iter().find(|id| **id as usize >= valid) {
                return Err(error(format!(
                    "the drafter picked {bad}, past the {valid} ids it may draft"
                )));
            }
            let confidence = confidence[picked].to_vec();
            if let Some(bad) = confidence.iter().find(|p| !(0.0..=1.0).contains(*p)) {
                return Err(error(format!(
                    "the drafter gave a pick the probability {bad}"
                )));
            }
            out.push((drafts, confidence));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{DflareConfig, full_window};

    #[test]
    fn full_window_reads_full_or_a_count_and_refuses_the_rest() {
        let name = "SPARKFLASH_DRAFT_WINDOW";
        assert_eq!(full_window(name, None), Ok(None));
        assert_eq!(full_window(name, Some("")), Ok(None));
        assert_eq!(full_window(name, Some("full")), Ok(None));
        assert_eq!(full_window(name, Some("8192")), Ok(Some(8192)));
        for bad in ["0", "-1", "8k", "window"] {
            assert!(full_window(name, Some(bad)).is_err(), "{bad} was taken");
        }
    }

    fn released() -> serde_json::Value {
        serde_json::json!({"mtp_config": {
            "hidden_size": 4608, "num_hidden_layers": 5, "num_attention_heads": 48,
            "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 18432,
            "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "local_layer_ids": [0, 1, 3, 4],
            "sliding_window_size": 1024, "block_size": 8, "markov_rank": 256,
            "markov_head_type": "rnn_hidden", "target_layer_ids": [5, 11, 17, 23, 29, 35, 41, 48]
        }})
    }

    #[test]
    fn the_config_reads_every_released_value_and_refuses_a_missing_one() {
        let config = DflareConfig::from_config(&released())
            .expect("parses")
            .expect("a drafter");
        assert_eq!(config.block_size, 8);
        assert_eq!(config.target_layer_ids.last(), Some(&48));
        assert!((config.rope_theta - 1e6).abs() < 1e-3);
        assert_eq!(DflareConfig::from_config(&serde_json::json!({})), Ok(None));
        for key in [
            "rope_theta",
            "rms_norm_eps",
            "block_size",
            "markov_head_type",
        ] {
            let mut root = released();
            root["mtp_config"]
                .as_object_mut()
                .expect("object")
                .remove(key);
            let refusal = DflareConfig::from_config(&root).expect_err("refused");
            assert!(refusal.contains(key), "{key}: {refusal}");
        }
        let mut other = released();
        other["mtp_config"]["markov_head_type"] = serde_json::json!("additive");
        assert!(DflareConfig::from_config(&other).is_err());
    }
}
