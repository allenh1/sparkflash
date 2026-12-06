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

//! DFlash 2 block drafting on the device (kernels/dflash2_sm121.cu), for the drafters
//! [crate::dflash] describes: Qwen3.8-Flash-Next's on this arm, and GLM-5.3-Flash's on each rank
//! of its tensor-parallel world. An arm runs the drafter through [DraftDevice], which puts the
//! drafter's launches on the arm's stream and its BF16 GEMVs through the arm's own.
//!
//! A sequence asks two things of the drafter. After every forward it commits the positions the
//! target kept: their captured rows go through the drafter's context path and land in each
//! layer's key and value ring. Then it drafts the block after the token the target chose: the
//! anchor and `block_size - 1` mask rows run through the five layers at once, the target's own
//! head scores the mask rows, and the selector walks their top candidates into one chain.
//!
//! The drafter's projections, norms, rotary and SwiGLU are the token image's kernels on the
//! drafter's weights; its embedding table is the target's, and its head an E4M3 copy of the
//! target's. The block's projections are E4M3 as well, at half the bytes a draft reads: the
//! drafts are only proposals, and the context path, which also runs a prefill's rows, keeps its
//! BF16 matrices for the GEMM. A verify then runs the
//! chain as one forward of the target, whose rows compute as the decode steps they stand in for,
//! so a draft only ever changes how many positions a forward covers, never what they hold.
//!
//! # Attribution
//!
//! * Block-diffusion speculative drafting is the DFlash method of Jian Chen, Yesheng Liang and
//!   Zhijian Liu ("DFlash: Block Diffusion for Flash Speculative Decoding", ICML 2026), with its
//!   reference implementation in [z-lab/dflash](https://github.com/z-lab/dflash) (MIT,
//!   Copyright (c) 2026 Z Lab).
//! * The DFlash 2 drafter for Qwen3.8-Flash-Next is Inco AI's
//!   [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)
//!   (Apache-2.0). Its weights are loaded from the user's copy, not redistributed.
//! * The forward and the verify protocol follow SGLang's DFlash support
//!   ([sgl-project/sglang](https://github.com/sgl-project/sglang), Apache-2.0). No source is
//!   copied. See the root NOTICE file.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, Kernel};
use sparkflash_model::BackendError;
use sparkflash_weights::safetensors::{
    CheckpointIndex, MAX_HEADER_BYTES, SafeTensorsHeader, SafeTensorsSource,
};

use crate::calls::{self, RmsNorm, Rope};
use crate::gemv::{
    E4M3_TILE, GEMV_MAX_BATCH, GemvDevice, GpuMat, GpuMatE4m3, GpuMatE4m3Tile,
    tiled_gemv_e4m3_splits, tiled_operands,
};
use sparkflash_model::dflash2::{Dflash2Config, DraftForm, DraftTarget};
use sparkflash_weights::{DType, TensorSpec, WeightSource};

/// The drafter's own errors, whichever arm runs it.
const DOMAIN: &str = "dflash2";

/// The drafter cubin this build embeds, for kernel-level tests.
#[must_use]
pub fn embedded_dflash2_cubin() -> &'static [u8] {
    sparkflash_kernels::images::dflash2_cubin()
}

/// The released drafter is one safetensors file with no index.
const DRAFT_SHARD: &str = "model.safetensors";

/// Threads per top-k block and the values each holds (Q4D_TOPK_PER_THREAD), so a first-stage
/// block covers this many ids.
const TOPK_THREADS: usize = 256;
const TOPK_PER_THREAD: usize = 8;
const TOPK_CHUNK: usize = TOPK_THREADS * TOPK_PER_THREAD;

/// Threads per q4d_attn block: eight warps (Q4D_ATTN_WARPS) splitting the keys.
const ATTN_THREADS: u32 = 256;

/// What the drafter asks of the arm that runs it: launches in order on the arm's stream, the
/// arm's BF16 GEMV, the split sums and tile counters its tiled GEMVs share, and a profiling mark.
/// Qwen's session and GLM's rank are the two.
pub trait DraftDevice: GemvDevice {
    /// Charge the time since the last mark to `name`, when the arm profiles.
    ///
    /// # Errors
    /// When the stream cannot be drained.
    fn mark(&self, _name: &'static str) -> Result<(), BackendError> {
        Ok(())
    }

    /// `residual += partial` over `rows` rows of `width` floats, where `partial` is this rank's
    /// share of a drafter sharded over a tensor-parallel world ([GpuDflash2::load]): every rank's
    /// partials summed in rank order, so every rank adds the same bits.
    ///
    /// # Errors
    /// An arm that runs the drafter whole has no world to sum over and refuses; otherwise when
    /// the collective fails or the device refuses a launch.
    fn reduce_add(
        &self,
        _partial: Deviceptr,
        _residual: Deviceptr,
        _rows: usize,
        _width: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::new(
            DOMAIN,
            "this arm runs the drafter whole; a sharded drafter's partials need a world to sum over",
        ))
    }
}

/// The drafter's kernels: its own (kernels/dflash2_sm121.cu) and the token image's that it runs
/// on its own weights, loaded for the drafter so every arm runs the same ones.
#[derive(Debug, Clone, Copy)]
struct Dflash2Kernels {
    capture: Kernel,
    block_embed: Kernel,
    conv: Kernel,
    kv_ring: Kernel,
    attn: Kernel,
    topk_partial: Kernel,
    topk_final: Kernel,
    select: Kernel,
    head_gate: Kernel,
    quantize: Kernel,
    gemv_e4m3: Kernel,
    rmsnorm: Kernel,
    rope: Kernel,
    swiglu: Kernel,
    add: Kernel,
    copy_flat: Kernel,
}

// SAFETY: a Kernel is a function handle loaded from the cubin; the handle is immutable and each
// arm launches it on its own stream.
unsafe impl Send for Dflash2Kernels {}
// SAFETY: as above.
unsafe impl Sync for Dflash2Kernels {}

impl Dflash2Kernels {
    fn load(cuda: &Cuda) -> Result<Self, String> {
        let token = sparkflash_kernels::images::token_cubin();
        if embedded_dflash2_cubin().is_empty() || token.is_empty() {
            return Err(
                "this build has no Qwen4-Exp DFlash 2 cubin: rebuild on a host with nvcc so \
                 build.rs compiles kernels/dflash2_sm121.cu"
                    .to_owned(),
            );
        }
        let named = |cubin: &[u8], name: &'static str| -> Result<Kernel, String> {
            let (_, kernel) = cuda.load_named(cubin, name)?;
            Ok(kernel)
        };
        Ok(Self {
            capture: named(embedded_dflash2_cubin(), "q4d_capture")?,
            block_embed: named(embedded_dflash2_cubin(), "q4d_block_embed")?,
            conv: named(embedded_dflash2_cubin(), "q4d_conv")?,
            kv_ring: named(embedded_dflash2_cubin(), "q4d_kv_ring")?,
            attn: named(embedded_dflash2_cubin(), "q4d_attn")?,
            topk_partial: named(embedded_dflash2_cubin(), "q4d_topk_partial")?,
            topk_final: named(embedded_dflash2_cubin(), "q4d_topk_final")?,
            select: named(embedded_dflash2_cubin(), "q4d_select")?,
            head_gate: named(embedded_dflash2_cubin(), "q4d_head_gate")?,
            quantize: named(token, "token_quantize_e4m3_rows")?,
            gemv_e4m3: named(token, "token_gemv_tiled_e4m3")?,
            rmsnorm: named(token, "token_rmsnorm")?,
            rope: named(token, "token_rope")?,
            swiglu: named(token, "token_swiglu")?,
            add: named(token, "token_add")?,
            copy_flat: named(token, "token_copy_flat")?,
        })
    }
}

/// One sublayer's grouped convolution: the checkpoint's [2][taps][hidden] base kernel and the
/// projection that turns the sublayer's input into per-row, per-group corrections to it.
#[derive(Debug)]
struct GpuConv {
    base: Deviceptr,
    projection: GpuMatE4m3,
}

/// DFlash 2's convolutions around one layer's attention and MLP.
#[derive(Debug)]
struct GpuConvs {
    attention: GpuConv,
    mlp: GpuConv,
}

/// DFlash 2's candidate selector: the mask rows' projection and the two codebooks its walk
/// scores transitions with.
#[derive(Debug)]
struct GpuSelector {
    hidden_projection: GpuMat,
    predecessor: Deviceptr,
    successor: Deviceptr,
}

#[derive(Debug)]
struct GpuDraftLayer {
    input_norm: Deviceptr,
    post_norm: Deviceptr,
    /// DFlash 2's convolutions; `None` for a form without them ([DraftForm::Laguna]).
    convs: Option<GpuConvs>,
    /// Laguna's per-head gate projection, this rank's heads' rows; `None` for DFlash 2.
    head_gate: Option<GpuMat>,
    q_proj: GpuMatE4m3,
    /// The context path projects a forward's rows into the rings with these too.
    k_proj: GpuMat,
    v_proj: GpuMat,
    o_proj: GpuMatE4m3,
    q_norm: Deviceptr,
    k_norm: Deviceptr,
    gate_proj: GpuMatE4m3,
    up_proj: GpuMatE4m3,
    down_proj: GpuMatE4m3,
}

/// The drafter's resident weights and kernels: about 0.8 GB (the selector's codebooks are a third
/// of it). It scores with the E4M3 copy of the head the arm gives it (0.64 GB of Qwen3.8's whole
/// head), which the arm keeps.
#[derive(Debug)]
pub struct GpuDflash2 {
    /// The drafter's configuration as this rank runs it: its share of the attention heads and of
    /// the MLP's width ([Self::load]).
    pub config: Dflash2Config,
    /// The ranks the drafter's heads and MLP are sharded over, 1 when it runs whole.
    world: usize,
    kernels: Dflash2Kernels,
    /// The target's head, or a rank's slice of it, as E4M3, which scores the mask rows: the arm's
    /// copy, which it frees.
    head: GpuMatE4m3,
    fc: GpuMat,
    hidden_norm: Deviceptr,
    norm: Deviceptr,
    layers: Vec<GpuDraftLayer>,
    /// Laguna's per-tap norms, `[taps][hidden]` BF16 in feature order; `None` for DFlash 2.
    tap_norms: Option<Deviceptr>,
    /// DFlash 2's selector; `None` for a form whose rows draft their argmax.
    selector: Option<GpuSelector>,
}

impl GpuDflash2 {
    /// The drafter in `directory` for `target`, scoring its mask rows with `head`, an E4M3 copy
    /// ([GpuMatE4m3::quantize]) of the target's BF16 head or of one rank's slice of its rows, whose
    /// candidates then carry the ids the slice starts at ([Self::score]). The caller keeps the
    /// copy and frees it after the drafter.
    ///
    /// `(rank, world)` shards the block's layers over a tensor-parallel world as the target's
    /// are: the rank holds its `1 / world` of the query heads and of the MLP's width, with
    /// `o_proj` and `down_proj` cut along their input columns, so each sublayer leaves a partial
    /// that [DraftDevice::reduce_add] sums over the ranks. Its key-value heads (its share of every
    /// layer's ring) are the ones its query heads read ([Dflash2Config::rank_share]): with fewer
    /// heads than ranks, several ranks hold the same head. `(0, 1)` runs it whole. The E4M3 parts hold the whole matrices' codes and row
    /// scales, so only the sums' order sets a sharded drafter apart from a whole one.
    ///
    /// # Errors
    /// A drafter that cannot be read, that is not a DFlash 2 checkpoint this arm runs, or that
    /// was trained for another target; a head of another width or more rows than the
    /// vocabulary; query heads or an MLP width the world does not divide, or key-value heads it
    /// neither divides nor is a multiple of; a missing kernel or a device allocation failure.
    pub fn load(
        cuda: &Cuda,
        directory: &Path,
        target: impl Into<DraftTarget>,
        head: &GpuMatE4m3,
        (rank, world): (usize, usize),
    ) -> Result<Self, String> {
        let text = std::fs::read_to_string(directory.join("config.json"))
            .map_err(|error| format!("cannot read config.json: {error}"))?;
        let whole = Dflash2Config::from_json(&text).map_err(|error| error.to_string())?;
        whole
            .check_target(target)
            .map_err(|error| error.to_string())?;
        let (config, kv_first) = whole.rank_share(rank, world)?;
        let rows = |width: usize| Part::Rows(rank * width, width);
        let columns = |width: usize| Part::Columns(rank * width, width);
        let (q_width, kv_width) = (config.q_width(), config.kv_width());
        let kv_rows = Part::Rows(kv_first * config.head_dim, kv_width);
        let intermediate = config.intermediate_size;
        if head.columns != config.hidden_size || !(1..=config.vocab_size).contains(&head.rows) {
            return Err(format!(
                "a [{}, {}] head does not score a {}-wide drafter over {} tokens",
                head.rows, head.columns, config.hidden_size, config.vocab_size
            ));
        }
        let kernels = Dflash2Kernels::load(cuda)?;
        let quantize = kernels.quantize;
        let source = single_file_source(directory, DRAFT_SHARD)?;
        let uploader = DraftUploader::new(cuda, &source);
        let hidden = config.hidden_size;
        let laguna = config.form == DraftForm::Laguna;
        let conv = |prefix: String| -> Result<GpuConv, String> {
            Ok(GpuConv {
                base: uploader.vector(
                    &format!("{prefix}.base_kernel"),
                    2 * config.conv_kernel_size * hidden,
                )?,
                projection: uploader.mat_e4m3(
                    quantize,
                    &format!("{prefix}.kernel_projection.weight"),
                    config.conv_taps_width(),
                    hidden,
                )?,
            })
        };
        // Laguna's query, key and value rows are one fused matrix: the queries, then the keys,
        // then the values, each head's rows in order.
        let qkv_rows = whole.q_width() + 2 * whole.kv_width();
        let kv_offset = kv_first * config.head_dim;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let at = |name: &str| format!("layers.{index}.{name}");
            let (q_proj, k_proj, v_proj) = if laguna {
                let qkv = at("self_attn.qkv_proj.weight");
                (
                    uploader.mat_e4m3_part(quantize, &qkv, (qkv_rows, hidden), rows(q_width))?,
                    uploader.mat_part(
                        &qkv,
                        (qkv_rows, hidden),
                        Part::Rows(whole.q_width() + kv_offset, kv_width),
                    )?,
                    uploader.mat_part(
                        &qkv,
                        (qkv_rows, hidden),
                        Part::Rows(whole.q_width() + whole.kv_width() + kv_offset, kv_width),
                    )?,
                )
            } else {
                (
                    uploader.mat_e4m3_part(
                        quantize,
                        &at("self_attn.q_proj.weight"),
                        (whole.q_width(), hidden),
                        rows(q_width),
                    )?,
                    uploader.mat_part(
                        &at("self_attn.k_proj.weight"),
                        (whole.kv_width(), hidden),
                        kv_rows,
                    )?,
                    uploader.mat_part(
                        &at("self_attn.v_proj.weight"),
                        (whole.kv_width(), hidden),
                        kv_rows,
                    )?,
                )
            };
            let heads = config.num_attention_heads;
            layers.push(GpuDraftLayer {
                input_norm: uploader.vector(&at("input_layernorm.weight"), hidden)?,
                post_norm: uploader.vector(&at("post_attention_layernorm.weight"), hidden)?,
                convs: if laguna {
                    None
                } else {
                    Some(GpuConvs {
                        attention: conv(at("attention_conv"))?,
                        mlp: conv(at("mlp_conv"))?,
                    })
                },
                head_gate: if laguna {
                    Some(uploader.mat_part(
                        &at("self_attn.g_proj.weight"),
                        (whole.num_attention_heads, hidden),
                        Part::Rows(rank * heads, heads),
                    )?)
                } else {
                    None
                },
                q_proj,
                k_proj,
                v_proj,
                o_proj: uploader.mat_e4m3_part(
                    quantize,
                    &at("self_attn.o_proj.weight"),
                    (hidden, whole.q_width()),
                    columns(q_width),
                )?,
                q_norm: uploader.vector(&at("self_attn.q_norm.weight"), config.head_dim)?,
                k_norm: uploader.vector(&at("self_attn.k_norm.weight"), config.head_dim)?,
                gate_proj: uploader.mat_e4m3_part(
                    quantize,
                    &at("mlp.gate_proj.weight"),
                    (whole.intermediate_size, hidden),
                    rows(intermediate),
                )?,
                up_proj: uploader.mat_e4m3_part(
                    quantize,
                    &at("mlp.up_proj.weight"),
                    (whole.intermediate_size, hidden),
                    rows(intermediate),
                )?,
                down_proj: uploader.mat_e4m3_part(
                    quantize,
                    &at("mlp.down_proj.weight"),
                    (hidden, whole.intermediate_size),
                    columns(intermediate),
                )?,
            });
        }
        let tap_norms = if laguna {
            let mut gains = Vec::with_capacity(config.feature_width() * 2);
            for tap in 0..config.target_layer_ids.len() {
                gains.extend(uploader.read(&format!("aux_hidden_norms.{tap}.weight"), hidden * 2)?);
            }
            Some(uploader.bytes(&gains)?)
        } else {
            None
        };
        let selector = if laguna {
            None
        } else {
            let codebook = config.vocab_size * config.selector_rank;
            Some(GpuSelector {
                hidden_projection: uploader.mat(
                    "candidate_selector.hidden_projection.weight",
                    config.selector_rank,
                    hidden,
                )?,
                predecessor: uploader
                    .vector("candidate_selector.predecessor_codebook", codebook)?,
                successor: uploader.vector("candidate_selector.successor_codebook", codebook)?,
            })
        };
        Ok(Self {
            kernels,
            head: *head,
            fc: uploader.mat("fc.weight", hidden, config.feature_width())?,
            hidden_norm: uploader.vector("hidden_norm.weight", hidden)?,
            norm: uploader.vector("norm.weight", hidden)?,
            layers,
            tap_norms,
            selector,
            config,
            world,
        })
    }

    /// The drafter's shape, as the kernels run it.
    #[must_use]
    pub fn config(&self) -> &Dflash2Config {
        &self.config
    }

    /// Frees the drafter's device buffers; nothing may run on them after.
    pub fn free(&self, cuda: &Cuda) {
        let mut buffers = vec![&self.fc.pointer, &self.hidden_norm, &self.norm];
        buffers.extend(&self.tap_norms);
        if let Some(selector) = &self.selector {
            buffers.extend([
                &selector.hidden_projection.pointer,
                &selector.predecessor,
                &selector.successor,
            ]);
        }
        for layer in &self.layers {
            if let Some(convs) = &layer.convs {
                for conv in [&convs.attention, &convs.mlp] {
                    buffers.extend([&conv.base, &conv.projection.weight, &conv.projection.scales]);
                }
            }
            if let Some(gate) = &layer.head_gate {
                buffers.push(&gate.pointer);
            }
            for matrix in [
                &layer.q_proj,
                &layer.o_proj,
                &layer.gate_proj,
                &layer.up_proj,
                &layer.down_proj,
            ] {
                buffers.extend([&matrix.weight, &matrix.scales]);
            }
            buffers.extend([
                &layer.input_norm,
                &layer.post_norm,
                &layer.k_proj.pointer,
                &layer.v_proj.pointer,
                &layer.q_norm,
                &layer.k_norm,
            ]);
        }
        cuda.free_buffers(&buffers);
    }

    /// The first top-k stage's blocks per row.
    fn topk_parts(&self) -> usize {
        self.head.rows.div_ceil(TOPK_CHUNK)
    }
}

/// The rows or columns `first..first + count` of a matrix: a rank's share of a tensor-parallel
/// drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// Rows `first..first + count` of the matrix.
    Rows(usize, usize),
    /// Columns `first..first + count` of the matrix.
    Columns(usize, usize),
}

impl Part {
    fn shape(self, (rows, columns): (usize, usize)) -> Result<(usize, usize), String> {
        let (first, count, within) = match self {
            Self::Rows(first, count) => (first, count, rows),
            Self::Columns(first, count) => (first, count, columns),
        };
        if count == 0 || first + count > within {
            return Err(format!(
                "{self:?} is not a part of a [{rows}, {columns}] matrix"
            ));
        }
        Ok(match self {
            Self::Rows(..) => (count, columns),
            Self::Columns(..) => (rows, count),
        })
    }

    fn of(self, bytes: &[u8], (rows, columns): (usize, usize)) -> Vec<u8> {
        Self::all_of(&[self], bytes, (rows, columns))
    }

    /// The shape of `parts` of a `[rows, columns]` matrix laid one after another: all of them
    /// row runs (the rows stacked) or all column runs (each row's runs side by side).
    fn shape_of(parts: &[Self], (rows, columns): (usize, usize)) -> Result<(usize, usize), String> {
        let stacked = parts.iter().all(|part| matches!(part, Self::Rows(..)));
        if parts.is_empty() {
            return Err("no part of the matrix is named".to_owned());
        }
        if !stacked && !parts.iter().all(|part| matches!(part, Self::Columns(..))) {
            return Err(format!("{parts:?} mix rows and columns"));
        }
        let mut total = 0;
        for part in parts {
            let (part_rows, part_columns) = part.shape((rows, columns))?;
            total += if stacked { part_rows } else { part_columns };
        }
        Ok(if stacked {
            (total, columns)
        } else {
            (rows, total)
        })
    }

    /// The bytes of `parts`, as [Self::shape_of] lays them out, of the row-major `bytes` of a
    /// `[rows, columns]` matrix.
    fn all_of(parts: &[Self], bytes: &[u8], (rows, columns): (usize, usize)) -> Vec<u8> {
        let row = bytes.len() / rows;
        let element = row / columns;
        if parts.iter().all(|part| matches!(part, Self::Rows(..))) {
            return parts
                .iter()
                .flat_map(|part| match *part {
                    Self::Rows(first, count) | Self::Columns(first, count) => {
                        &bytes[first * row..(first + count) * row]
                    }
                })
                .copied()
                .collect();
        }
        bytes
            .chunks_exact(row)
            .flat_map(|values| {
                parts.iter().flat_map(move |part| match *part {
                    Self::Rows(first, count) | Self::Columns(first, count) => {
                        &values[first * element..(first + count) * element]
                    }
                })
            })
            .copied()
            .collect()
    }

    /// The part in whole `tile`-wide units: the part of a tile grid the part of the matrix is.
    const fn tiles(self, tile: usize) -> Self {
        match self {
            Self::Rows(first, count) => Self::Rows(first / tile, count.div_ceil(tile)),
            Self::Columns(first, count) => Self::Columns(first / tile, count.div_ceil(tile)),
        }
    }
}

/// Uploads a drafter's own BF16 tensors from its one safetensors file ([single_file_source]): the
/// DFlash 2 drafters' here, and Inkling-2's DSpark drafter in its arm.
pub struct DraftUploader<'a> {
    cuda: &'a Cuda,
    source: &'a dyn WeightSource,
}

impl<'a> DraftUploader<'a> {
    /// An uploader over one device and the drafter's single-shot weight source.
    #[must_use]
    pub fn new(cuda: &'a Cuda, source: &'a dyn WeightSource) -> Self {
        Self { cuda, source }
    }

    /// `bytes` in a device allocation of their own.
    ///
    /// # Errors
    /// The allocation or the copy.
    pub fn bytes(&self, bytes: &[u8]) -> Result<Deviceptr, String> {
        let pointer = self.cuda.alloc(bytes.len().max(4), &mut 0)?;
        self.cuda.copy_htod(&pointer, bytes)?;
        Ok(pointer)
    }

    /// Tensor `name`'s bytes, which must be `expected` long.
    ///
    /// # Errors
    /// A tensor the source cannot read, or one of another length.
    pub fn read(&self, name: &str, expected: usize) -> Result<Vec<u8>, String> {
        let bytes = self.source.read(name).map_err(|error| error.to_string())?;
        if bytes.len() != expected {
            return Err(format!(
                "{name} is {} bytes, expected {expected}",
                bytes.len()
            ));
        }
        Ok(bytes)
    }

    /// A BF16 vector of `elements` on the device.
    ///
    /// # Errors
    /// As [Self::read] and [Self::bytes].
    pub fn vector(&self, name: &str, elements: usize) -> Result<Deviceptr, String> {
        let bytes = self.read(name, elements * 2)?;
        self.bytes(&bytes)
    }

    /// A row-major BF16 matrix on the device.
    ///
    /// # Errors
    /// As [Self::read] and [Self::bytes].
    pub fn mat(&self, name: &str, rows: usize, columns: usize) -> Result<GpuMat, String> {
        let bytes = self.read(name, rows * columns * 2)?;
        Ok(GpuMat {
            pointer: self.bytes(&bytes)?,
            rows,
            columns,
        })
    }

    /// A block-scaled E4M3 matrix on the device: `name`'s `[rows][columns]` codes and the
    /// `[ceil(rows / 128)][ceil(columns / 128)]` inverse scales of its `weight_scale_inv`, held as
    /// the BF16 the tile kernels read. An F32 grid is taken when every scale is a BF16 value, so
    /// the narrowing changes no scale; any other is refused.
    ///
    /// # Errors
    /// A name that is not a `.weight`, codes or scales of another dtype or shape, an F32 scale
    /// BF16 does not hold, and as [Self::read] and [Self::bytes].
    pub fn mat_e4m3_tile(
        &self,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> Result<GpuMatE4m3Tile, String> {
        self.mat_e4m3_tile_parts(name, (rows, columns), &[Part::Rows(0, rows)])
    }

    /// [Self::mat_e4m3_tile]'s [Part]s, laid one after another as [Self::mat_parts] lays a BF16
    /// matrix's: a rank's share of a block-scaled FP8 projection, its codes and the same parts of
    /// the tile grid. A part starts on a tile edge and holds whole tiles; only the last part, and
    /// only where it ends the axis, may end inside the axis's partial last tile (whose one scale
    /// it then holds alone).
    ///
    /// # Errors
    /// A part that splits a scale tile (a last part inside one tile takes that tile's scale),
    /// and as [Self::mat_e4m3_tile].
    pub fn mat_e4m3_tile_parts(
        &self,
        name: &str,
        (rows, columns): (usize, usize),
        parts: &[Part],
    ) -> Result<GpuMatE4m3Tile, String> {
        let (part_rows, part_columns) = Part::shape_of(parts, (rows, columns))?;
        for (index, part) in parts.iter().enumerate() {
            let (first, count, total) = match *part {
                Part::Rows(first, count) => (first, count, rows),
                Part::Columns(first, count) => (first, count, columns),
            };
            // A last part may end short of a tile at the axis's end, or lie inside one source
            // tile (a 64-row key/value head share): its rows or columns then take that tile's
            // scale, as they do whole. Every part before it is whole tiles, so it starts a tile.
            let last = index + 1 == parts.len();
            let ends = last && first + count == total;
            let inside = last && count > 0 && first / E4M3_TILE == (first + count - 1) / E4M3_TILE;
            if !inside
                && (!first.is_multiple_of(E4M3_TILE) || (!count.is_multiple_of(E4M3_TILE) && !ends))
            {
                return Err(format!(
                    "{part:?} of the E4M3 [{rows}, {columns}] {name} splits a \
                     {E4M3_TILE} x {E4M3_TILE} scale tile"
                ));
            }
        }
        let spec = |name: &str| self.source.spec(name).map_err(|error| error.to_string());
        let weight = spec(name)?;
        if weight.dtype != DType::F8E4M3 || weight.shape != [rows, columns] {
            return Err(format!(
                "{name} is {:?} {:?}, not E4M3 [{rows}, {columns}]",
                weight.dtype, weight.shape
            ));
        }
        let scale_name = name
            .strip_suffix(".weight")
            .map(|prefix| format!("{prefix}.weight_scale_inv"))
            .ok_or_else(|| format!("{name} is not a .weight, so it names no weight_scale_inv"))?;
        let grid = [rows.div_ceil(E4M3_TILE), columns.div_ceil(E4M3_TILE)];
        let scale = spec(&scale_name)?;
        if scale.shape != grid {
            return Err(format!(
                "{scale_name} is {:?}, not the {grid:?} grid of 128 x 128 tiles",
                scale.shape
            ));
        }
        let scales = match scale.dtype {
            DType::BF16 => self.read(&scale_name, grid[0] * grid[1] * 2)?,
            DType::F32 => {
                let words = self.read(&scale_name, grid[0] * grid[1] * 4)?;
                let mut narrowed = Vec::with_capacity(words.len() / 2);
                for word in words.as_chunks::<4>().0 {
                    let bits = u32::from_le_bytes(*word);
                    if bits & 0xffff != 0 {
                        return Err(format!(
                            "{scale_name} holds the F32 scale {}, which BF16 does not hold",
                            f32::from_bits(bits)
                        ));
                    }
                    narrowed.extend(((bits >> 16) as u16).to_le_bytes());
                }
                narrowed
            }
            dtype => {
                return Err(format!(
                    "{scale_name} is {dtype:?}; the tile kernels read BF16 inverse scales"
                ));
            }
        };
        let codes = self.read(name, rows * columns)?;
        let codes = Part::all_of(parts, &codes, (rows, columns));
        let tiles: Vec<Part> = parts.iter().map(|part| part.tiles(E4M3_TILE)).collect();
        let scales = Part::all_of(&tiles, &scales, (grid[0], grid[1]));
        let weight = self.bytes(&codes)?;
        let scales = self
            .bytes(&scales)
            .inspect_err(|_| self.cuda.free_buffers(&[&weight]))?;
        Ok(GpuMatE4m3Tile {
            weight,
            scales,
            rows: part_rows,
            columns: part_columns,
        })
    }

    /// One [Part] of a row-major BF16 matrix on the device.
    ///
    /// # Errors
    /// A part outside the matrix, and as [Self::read] and [Self::bytes].
    pub fn mat_part(
        &self,
        name: &str,
        (rows, columns): (usize, usize),
        part: Part,
    ) -> Result<GpuMat, String> {
        self.mat_parts(name, (rows, columns), &[part])
    }

    /// Several [Part]s of a row-major BF16 matrix on the device, one after another: row runs
    /// stacked, or column runs side by side in each row. A rank's share of a fused projection
    /// (a Gated DeltaNet's q, k and v rows) is three runs.
    ///
    /// # Errors
    /// Parts outside the matrix or of both kinds, and as [Self::read] and [Self::bytes].
    pub fn mat_parts(
        &self,
        name: &str,
        (rows, columns): (usize, usize),
        parts: &[Part],
    ) -> Result<GpuMat, String> {
        let (part_rows, part_columns) = Part::shape_of(parts, (rows, columns))?;
        let bytes = self.read(name, rows * columns * 2)?;
        Ok(GpuMat {
            pointer: self.bytes(&Part::all_of(parts, &bytes, (rows, columns)))?,
            rows: part_rows,
            columns: part_columns,
        })
    }

    fn mat_e4m3(
        &self,
        quantize: Kernel,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> Result<GpuMatE4m3, String> {
        let matrix = self.mat(name, rows, columns)?;
        let quantized = GpuMatE4m3::quantize(self.cuda, quantize, &matrix, &mut 0);
        self.cuda.free_buffers(&[&matrix.pointer]);
        quantized
    }

    fn mat_e4m3_part(
        &self,
        quantize: Kernel,
        name: &str,
        (rows, columns): (usize, usize),
        part: Part,
    ) -> Result<GpuMatE4m3, String> {
        let whole = self.mat_e4m3(quantize, name, rows, columns)?;
        if part == Part::Rows(0, rows) {
            return Ok(whole);
        }
        let (mut codes, mut scales) = (vec![0u8; rows * columns], vec![0u8; rows * 4]);
        let copied = self
            .cuda
            .copy_dtoh(&mut codes, &whole.weight)
            .and_then(|()| self.cuda.copy_dtoh(&mut scales, &whole.scales));
        self.cuda.free_buffers(&[&whole.weight, &whole.scales]);
        copied?;
        let (part_rows, part_columns) = part.shape((rows, columns))?;
        if !part_columns.is_multiple_of(16) {
            return Err(format!("{part:?} of {name} has no whole 16-byte E4M3 rows"));
        }
        let scales = match part {
            Part::Rows(..) => part.of(&scales, (rows, 1)),
            Part::Columns(..) => scales.clone(),
        };
        let codes = part.of(&codes, (rows, columns));
        Ok(GpuMatE4m3 {
            weight: self.bytes(&codes)?,
            scales: self.bytes(&scales)?,
            rows: part_rows,
            columns: part_columns,
        })
    }
}

/// A source over a drafter's one file `file` in `directory` ([DRAFT_SHARD] for the DFlash 2
/// drafters, the checkpoint's `mtp.safetensors` for Inkling-2's), its index made from the file's
/// own header, since the checkpoint's index does not list it. Every tensor must be BF16: the
/// uploader checks byte lengths, and only the dtype tells a BF16 matrix from an F16 one of the
/// same shape.
///
/// # Errors
/// A file that cannot be read, a header that is not a safetensors header, or a tensor that is
/// not BF16.
pub fn single_file_source(directory: &Path, file: &str) -> Result<SafeTensorsSource, String> {
    let path = directory.join(file);
    let mut handle =
        std::fs::File::open(&path).map_err(|error| format!("cannot open {file}: {error}"))?;
    let file_len = handle
        .metadata()
        .map_err(|error| format!("cannot stat {file}: {error}"))?
        .len();
    let mut length = [0u8; 8];
    handle
        .read_exact(&mut length)
        .map_err(|error| format!("cannot read {file}'s header length: {error}"))?;
    let header_len = u64::from_le_bytes(length);
    // Bounded before the buffer is sized, so a corrupt length costs an error, not an allocation.
    if header_len > MAX_HEADER_BYTES || header_len > file_len.saturating_sub(8) {
        return Err(format!(
            "{file} declares a {header_len}-byte header in a {file_len}-byte file"
        ));
    }
    let mut prefix = vec![0u8; 8 + header_len as usize];
    prefix[..8].copy_from_slice(&length);
    handle
        .read_exact(&mut prefix[8..])
        .map_err(|error| format!("cannot read {file}'s header: {error}"))?;
    let header = SafeTensorsHeader::from_container(&prefix, file_len, file)
        .map_err(|error| error.to_string())?;
    if let Some((name, tensor)) = header.tensors.iter().find(|(_, t)| t.dtype != "BF16") {
        return Err(format!("{name} is {}, not BF16", tensor.dtype));
    }
    let weight_map = header
        .tensors
        .keys()
        .map(|name| (name.clone(), file.to_owned()))
        .collect();
    Ok(SafeTensorsSource::new(
        directory,
        CheckpointIndex {
            weight_map,
            metadata: BTreeMap::new(),
        },
    ))
}

/// A sequence's drafter buffers: Qwen pools them with the rest of a session's scratch, and GLM
/// keeps them with a sequence's state.
#[derive(Debug, Clone, Copy)]
pub struct DraftScratch {
    /// [rows][feature_width] The captured target rows of the last forward, one slice per layer.
    features: Deviceptr,
    /// [rows][hidden] The context path's fc output, normed in place.
    context: Deviceptr,
    /// [rows][hidden] Laguna's context rows normed by one layer's input norm (unused, one float,
    /// for DFlash 2, whose layers project the context as fc leaves it).
    context_normed: Deviceptr,
    /// [rows][kv_width] One layer's context keys and values on their way into its ring.
    context_keys: Deviceptr,
    context_values: Deviceptr,
    /// [layers][keys, values][ring][kv_width] Every layer's committed positions, position p at
    /// slot p % ring.
    rings: Deviceptr,
    /// [block][hidden] A sublayer's output, the residual stream, a sublayer's normed input, its
    /// convolved input, and a projection's output before the closing convolution.
    hidden: Deviceptr,
    residual: Deviceptr,
    normed: Deviceptr,
    convolved: Deviceptr,
    projected: Deviceptr,
    /// [block][conv_taps_width] The current sublayer's projected convolution taps.
    taps: Deviceptr,
    /// [block][q_width] Queries, then the attention's output.
    query: Deviceptr,
    attention: Deviceptr,
    /// [block][kv_width] The block's own keys and values.
    keys: Deviceptr,
    values: Deviceptr,
    /// [block][intermediate] The MLP's gate, up and activated rows.
    gate: Deviceptr,
    up: Deviceptr,
    activated: Deviceptr,
    /// [block][selector_rank] The mask rows' hidden projections.
    selector: Deviceptr,
    /// [block][heads] Laguna's per-head attention gates before their softplus.
    gates: Deviceptr,
    /// [block][head rows] The head's logits for the mask rows.
    logits: Deviceptr,
    /// [block][parts][top_k] The first top-k stage's values and ids.
    part_values: Deviceptr,
    part_ids: Deviceptr,
    /// [block][top_k] Each mask row's candidates, best first.
    candidate_values: Deviceptr,
    candidate_ids: Deviceptr,
    /// [block] The selected chain, then [block] each draft's confidence (f32).
    drafts: Deviceptr,
    /// The first position the rings hold for the sequence this scratch drafts: 0 for one committed
    /// from its start, later for one resumed past positions the rings hold for another
    /// ([Self::with_floor]); the block's attention reads none before it.
    floor: usize,
}

impl DraftScratch {
    /// Buffers for a forward of up to `rows` rows and the drafter's block, each of the floats
    /// `floats` allocates.
    ///
    /// # Errors
    /// What `floats` reports.
    pub fn allocate(
        draft: &GpuDflash2,
        rows: usize,
        mut floats: impl FnMut(usize) -> Result<Deviceptr, String>,
    ) -> Result<Self, String> {
        let config = &draft.config;
        let block = config.block_size;
        let hidden = config.hidden_size;
        let mut floats = |elements: usize| floats(elements.max(1));
        let ring = config.ring_positions() * config.kv_width();
        let parts = draft.topk_parts() * config.selector_top_k;
        let laguna = config.form == DraftForm::Laguna;
        Ok(Self {
            features: floats(rows * config.feature_width())?,
            context: floats(rows * hidden)?,
            context_normed: floats(if laguna { rows * hidden } else { 0 })?,
            context_keys: floats(rows * config.kv_width())?,
            context_values: floats(rows * config.kv_width())?,
            rings: floats(config.num_hidden_layers * 2 * ring)?,
            hidden: floats(block * hidden)?,
            residual: floats(block * hidden)?,
            normed: floats(block * hidden)?,
            convolved: floats(block * hidden)?,
            projected: floats(block * hidden)?,
            taps: floats(block * config.conv_taps_width())?,
            query: floats(block * config.q_width())?,
            attention: floats(block * config.q_width())?,
            keys: floats(block * config.kv_width())?,
            values: floats(block * config.kv_width())?,
            gate: floats(block * config.intermediate_size)?,
            up: floats(block * config.intermediate_size)?,
            activated: floats(block * config.intermediate_size)?,
            selector: floats(block * config.selector_rank)?,
            gates: floats(if laguna {
                block * config.num_attention_heads
            } else {
                0
            })?,
            logits: floats(block * draft.head.rows)?,
            part_values: floats(block * parts)?,
            part_ids: floats(block * parts)?,
            candidate_values: floats(block * config.selector_top_k)?,
            candidate_ids: floats(block * config.selector_top_k)?,
            drafts: floats(2 * block)?,
            floor: 0,
        })
    }

    /// This scratch with its block's attention reading the rings from position `floor` on: a
    /// sequence resumed where the rings do not hold its earlier positions.
    #[must_use]
    pub fn with_floor(&self, floor: usize) -> Self {
        Self { floor, ..*self }
    }

    /// This scratch with its captured target rows at `features` instead: a prompt chunk's, which
    /// outnumber a step's. The context path, the rings and the block stay this scratch's, so a
    /// commit from there takes at most the rows this scratch was allocated for.
    #[must_use]
    pub fn with_features(&self, features: Deviceptr) -> Self {
        Self { features, ..*self }
    }

    /// Every device pointer this chain owns, in the order the later operations expect them.
    pub fn pointers(&self) -> [&Deviceptr; 27] {
        [
            &self.features,
            &self.context,
            &self.context_normed,
            &self.context_keys,
            &self.context_values,
            &self.rings,
            &self.hidden,
            &self.residual,
            &self.normed,
            &self.convolved,
            &self.projected,
            &self.taps,
            &self.query,
            &self.attention,
            &self.keys,
            &self.values,
            &self.gate,
            &self.up,
            &self.activated,
            &self.selector,
            &self.gates,
            &self.logits,
            &self.part_values,
            &self.part_ids,
            &self.candidate_values,
            &self.candidate_ids,
            &self.drafts,
        ]
    }

    /// Where [GpuDflash2::select] leaves the chain: `block` tokens, then `block` confidences.
    #[must_use]
    pub fn drafts(&self) -> Deviceptr {
        self.drafts
    }

    /// The drafter's context rings as one region, `[layers][keys, values][ring][kv width]` f32,
    /// and how many floats that is: a sequence reused for a second request clears it, because a
    /// ring slot is read by position and a fresh window's are zero.
    #[must_use]
    pub fn rings_region(&self, config: &Dflash2Config) -> (Deviceptr, usize) {
        let floats = config.ring_positions() * config.kv_width();
        (self.rings, config.num_hidden_layers * 2 * floats)
    }

    /// The start of the drafter's context rings ([Self::rings_region]).
    #[must_use]
    pub fn rings(&self) -> Deviceptr {
        self.rings
    }

    /// The captured target rows of the last forward.
    #[must_use]
    pub fn features(&self) -> Deviceptr {
        self.features
    }

    /// Layer `layer`'s key ring and value ring.
    fn ring(&self, config: &Dflash2Config, layer: usize) -> (Deviceptr, Deviceptr) {
        let floats = config.ring_positions() * config.kv_width();
        let keys = self.rings.offset(2 * layer * floats * 4);
        (keys, keys.offset(floats * 4))
    }
}

/// Threads for a top-k block that holds `candidates` values at once, eight a thread.
fn topk_threads(candidates: usize) -> Result<u32, BackendError> {
    let threads = candidates
        .div_ceil(TOPK_PER_THREAD)
        .next_multiple_of(32)
        .max(TOPK_THREADS);
    if threads > 1024 {
        return Err(BackendError::new(
            DOMAIN,
            format!("{candidates} candidates overflow one top-k block"),
        ));
    }
    Ok(threads as u32)
}

/// `output = matrix input` over an E4M3 matrix ([GpuMatE4m3]) for up to GEMV_MAX_BATCH rows, by
/// `kernel` (`token_gemv_tiled_e4m3`) on `device`'s stream: the tiled kernel at every width. The
/// drafter's projections and the head copy drafts score with, the block drafter's and an MTP
/// layer's alike.
///
/// # Errors
/// When there are more rows than the kernel takes, the operands are not 16-byte rows, or the
/// device refuses the launch.
pub fn gemv_e4m3(
    device: &impl DraftDevice,
    kernel: Kernel,
    matrix: &GpuMatE4m3,
    input: Deviceptr,
    output: Deviceptr,
    rows: usize,
) -> Result<(), BackendError> {
    if rows > GEMV_MAX_BATCH || !tiled_operands(matrix, input) {
        return Err(BackendError::new(
            DOMAIN,
            format!(
                "no E4M3 GEMV of {rows} rows over a [{}, {}] matrix",
                matrix.rows, matrix.columns
            ),
        ));
    }
    let tiles = matrix.rows.div_ceil(32);
    let (partials, counters) = device.tiled_scratch();
    device.launch(
        kernel,
        (
            (
                tiles as u32,
                tiled_gemv_e4m3_splits(tiles, matrix.columns) as u32,
                1,
            ),
            (256, 1, 1),
        ),
        &[
            matrix.weight.0,
            matrix.scales.0,
            input.0,
            output.0,
            matrix.rows as u64,
            matrix.columns as u64,
            rows as u64,
            partials.0,
            counters.0,
        ],
    )
}

impl GpuDflash2 {
    /// Copy target layer `index`'s completed rows into the feature rows, when the drafter reads
    /// that layer: the mean of the `hc` hyper-connection streams of each of `rows` rows, laid
    /// `[rows][hc][hidden]` at `streams`.
    ///
    /// # Errors
    /// When the device refuses the launch.
    pub fn capture(
        &self,
        device: &impl DraftDevice,
        scratch: &DraftScratch,
        index: usize,
        (streams, hc): (Deviceptr, usize),
        first: usize,
        rows: usize,
    ) -> Result<(), BackendError> {
        let config = &self.config;
        let Some(slot) = config.target_layer_ids.iter().position(|&id| id == index) else {
            return Ok(());
        };
        let hidden = config.hidden_size;
        device.launch(
            self.kernels.capture,
            ((hidden.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1)),
            &[
                streams.offset(first * hc * hidden * 4).0,
                scratch
                    .features
                    .offset(first * config.feature_width() * 4)
                    .0,
                hidden as u64,
                hc as u64,
                config.feature_width() as u64,
                slot as u64,
            ],
        )
    }

    /// Commit `rows` captured rows of the last forward, from row `first_row` on, which sit at
    /// `position` onward: the drafter's context path, then every layer's ring. A pass longer than
    /// the rings commits only what they keep ([`Dflash2Config::ring_commit`]).
    ///
    /// # Errors
    /// When a GEMV has no kernel for the rows or the device refuses a launch.
    pub fn commit(
        &self,
        device: &impl DraftDevice,
        scratch: &DraftScratch,
        first_row: usize,
        rows: usize,
        position: usize,
    ) -> Result<(), BackendError> {
        if rows == 0 {
            return Ok(());
        }
        let config = &self.config;
        let (first_row, rows, position) = config.ring_commit(first_row, rows, position);
        let hidden = config.hidden_size;
        let kv_width = config.kv_width();
        let features = scratch
            .features
            .offset(first_row * config.feature_width() * 4);
        if let Some(gains) = self.tap_norms {
            // Laguna norms each captured layer's slice by its own gains before fc, in place:
            // these rows are read by fc alone.
            let call = RmsNorm::new(
                features.0,
                gains.0,
                features.0,
                config.feature_width(),
                config.rms_norm_eps as f32,
            )
            .groups(hidden, false)
            .call(rows);
            device.call(self.kernels.rmsnorm, call)?;
        }
        device.gemv(&self.fc, features, scratch.context, rows)?;
        self.norm(device, scratch.context, self.hidden_norm, rows, hidden)?;
        for (index, layer) in self.layers.iter().enumerate() {
            // Laguna's layers project the context through their own input norm.
            let context = if config.form == DraftForm::Laguna {
                self.norm_into(
                    device,
                    scratch.context,
                    layer.input_norm,
                    scratch.context_normed,
                    rows,
                    hidden,
                )?;
                scratch.context_normed
            } else {
                scratch.context
            };
            device.gemv(&layer.k_proj, context, scratch.context_keys, rows)?;
            device.gemv(&layer.v_proj, context, scratch.context_values, rows)?;
            self.norm(
                device,
                scratch.context_keys,
                layer.k_norm,
                rows * config.num_key_value_heads,
                config.head_dim,
            )?;
            self.rope(
                device,
                scratch.context_keys,
                (config.num_key_value_heads, kv_width),
                position,
                rows,
            )?;
            let (key_ring, value_ring) = scratch.ring(config, index);
            device.launch(
                self.kernels.kv_ring,
                ((kv_width.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1)),
                &[
                    key_ring.0,
                    value_ring.0,
                    scratch.context_keys.0,
                    scratch.context_values.0,
                    kv_width as u64,
                    position as u64,
                    config.ring_positions() as u64,
                ],
            )?;
        }
        device.mark("d_commit")
    }

    /// Score the block after `anchor`, the token at `base`: the anchor and `block_size - 1` mask
    /// rows through the layers from `embed` (the target's BF16 embedding table), the head scoring
    /// the mask rows, and each mask row's `selector_top_k` best head rows, as ids from `first_id`,
    /// into `candidates`: `[block - 1][top_k]` values at the first pointer, their ids at the
    /// second. Each row's candidates are greatest first, the lower id first on a tie.
    ///
    /// # Errors
    /// When a GEMV has no kernel for the block or the device refuses a launch.
    #[allow(clippy::too_many_arguments)]
    pub fn score(
        &self,
        device: &impl DraftDevice,
        scratch: &DraftScratch,
        embed: Deviceptr,
        anchor: u32,
        base: usize,
        first_id: usize,
        (values, ids): (Deviceptr, Deviceptr),
    ) -> Result<(), BackendError> {
        let config = &self.config;
        let kernels = &self.kernels;
        let block = config.block_size;
        let hidden = config.hidden_size;
        device.launch(
            kernels.block_embed,
            ((hidden.div_ceil(256) as u32, block as u32, 1), (256, 1, 1)),
            &[
                embed.0,
                scratch.hidden.0,
                u64::from(anchor),
                u64::from(config.mask_token_id),
                hidden as u64,
            ],
        )?;
        let rows = block * hidden;
        let into_residual = |kernel: Kernel| {
            device.launch(
                kernel,
                ((rows.div_ceil(256) as u32, 1, 1), (256, 1, 1)),
                &[scratch.residual.0, scratch.hidden.0, rows as u64],
            )
        };
        // A sharded drafter's sublayers leave this rank's partials, which every rank sums.
        let add_output = || {
            if self.world > 1 {
                device.reduce_add(scratch.hidden, scratch.residual, block, hidden)
            } else {
                into_residual(kernels.add)
            }
        };
        for (index, layer) in self.layers.iter().enumerate() {
            // The residual stream starts as the embeddings and takes each sublayer's output.
            if index == 0 {
                into_residual(kernels.copy_flat)?;
            } else {
                add_output()?;
            }
            self.attention(device, layer, index, scratch, base)?;
            add_output()?;
            self.mlp(device, layer, scratch)?;
        }
        device.mark("d_layers")?;
        add_output()?;
        self.norm_into(
            device,
            scratch.residual,
            self.norm,
            scratch.normed,
            block,
            hidden,
        )?;
        // The anchor row only carries context; the mask rows are the ones the head scores.
        let edges = block - 1;
        let mask_rows = scratch.normed.offset(hidden * 4);
        self.gemv_e4m3(device, &self.head, mask_rows, scratch.logits, edges)?;
        device.mark("d_lm_head")?;
        if let Some(selector) = &self.selector {
            device.gemv(
                &selector.hidden_projection,
                mask_rows,
                scratch.selector,
                edges,
            )?;
        }
        let top_k = config.selector_top_k;
        let parts = self.topk_parts();
        device.launch(
            kernels.topk_partial,
            ((parts as u32, edges as u32, 1), (TOPK_THREADS as u32, 1, 1)),
            &[
                scratch.logits.0,
                scratch.part_values.0,
                scratch.part_ids.0,
                self.head.rows as u64,
                TOPK_CHUNK as u64,
                top_k as u64,
                first_id as u64,
            ],
        )?;
        self.merge_into(
            device,
            (scratch.part_values, scratch.part_ids),
            (parts, parts * top_k, top_k),
            (values, ids),
        )
    }

    /// Each mask row's best `selector_top_k` of `parts` candidate lists ([Self::score]'s), list
    /// `p` of row `r` at float `p * part_stride + r * top_k` of `candidates`' values and of its
    /// ids, into the candidates [Self::select] walks. One list a rank of a tensor-parallel world
    /// makes this the whole vocabulary's top candidates, the same on every rank.
    ///
    /// # Errors
    /// When the lists overflow one top-k block or the device refuses the launch.
    pub fn merge(
        &self,
        device: &impl DraftDevice,
        scratch: &DraftScratch,
        candidates: (Deviceptr, Deviceptr),
        parts: usize,
        part_stride: usize,
    ) -> Result<(), BackendError> {
        let top_k = self.config.selector_top_k;
        self.merge_into(
            device,
            candidates,
            (parts, top_k, part_stride),
            (scratch.candidate_values, scratch.candidate_ids),
        )
    }

    /// q4d_topk_final over `parts` lists of each mask row, row `r`'s from float `r * row_stride`
    /// and list `p` `p * part_stride` floats on.
    fn merge_into(
        &self,
        device: &impl DraftDevice,
        (part_values, part_ids): (Deviceptr, Deviceptr),
        (parts, row_stride, part_stride): (usize, usize, usize),
        (values, ids): (Deviceptr, Deviceptr),
    ) -> Result<(), BackendError> {
        let top_k = self.config.selector_top_k;
        device.launch(
            self.kernels.topk_final,
            (
                ((self.config.block_size - 1) as u32, 1, 1),
                (topk_threads(parts * top_k)?, 1, 1),
            ),
            &[
                part_values.0,
                part_ids.0,
                values.0,
                ids.0,
                parts as u64,
                top_k as u64,
                row_stride as u64,
                part_stride as u64,
            ],
        )
    }

    /// Walk the mask rows' candidates into one chain after `anchor`, into
    /// [DraftScratch::drafts].
    ///
    /// # Errors
    /// When the device refuses the launch.
    pub fn select(
        &self,
        device: &impl DraftDevice,
        scratch: &DraftScratch,
        anchor: u32,
    ) -> Result<(), BackendError> {
        let config = &self.config;
        let block = config.block_size;
        // Without a selector (Laguna) the walk runs at rank 0: each draft is its row's best
        // candidate, at confidence 1.
        let (predecessor, successor) = self.selector.as_ref().map_or((0, 0), |selector| {
            (selector.predecessor.0, selector.successor.0)
        });
        device.launch(
            self.kernels.select,
            ((1, 1, 1), (256, 1, 1)),
            &[
                scratch.candidate_ids.0,
                scratch.candidate_values.0,
                scratch.selector.0,
                predecessor,
                successor,
                scratch.drafts.0,
                scratch.drafts.offset(block * 4).0,
                u64::from(anchor),
                (block - 1) as u64,
                config.selector_top_k as u64,
                config.selector_rank as u64,
            ],
        )
    }

    /// The mask rows' candidates for [Self::score] to leave where [Self::select] walks them, when
    /// no merge runs between.
    #[must_use]
    pub fn candidates(scratch: &DraftScratch) -> (Deviceptr, Deviceptr) {
        (scratch.candidate_values, scratch.candidate_ids)
    }

    /// One layer's attention sublayer over the block in `scratch.residual`, its output (after the
    /// closing convolution) left in `scratch.hidden`.
    fn attention(
        &self,
        device: &impl DraftDevice,
        layer: &GpuDraftLayer,
        index: usize,
        scratch: &DraftScratch,
        base: usize,
    ) -> Result<(), BackendError> {
        let config = &self.config;
        let block = config.block_size;
        let hidden = config.hidden_size;
        self.norm_into(
            device,
            scratch.residual,
            layer.input_norm,
            scratch.normed,
            block,
            hidden,
        )?;
        let input = self.conv_in(device, layer.convs.as_ref().map(|c| &c.attention), scratch)?;
        self.gemv_e4m3(device, &layer.q_proj, input, scratch.query, block)?;
        device.gemv(&layer.k_proj, input, scratch.keys, block)?;
        device.gemv(&layer.v_proj, input, scratch.values, block)?;
        self.norm(
            device,
            scratch.query,
            layer.q_norm,
            block * config.num_attention_heads,
            config.head_dim,
        )?;
        self.norm(
            device,
            scratch.keys,
            layer.k_norm,
            block * config.num_key_value_heads,
            config.head_dim,
        )?;
        self.rope(
            device,
            scratch.query,
            (config.num_attention_heads, config.q_width()),
            base,
            block,
        )?;
        self.rope(
            device,
            scratch.keys,
            (config.num_key_value_heads, config.kv_width()),
            base,
            block,
        )?;
        let (key_ring, value_ring) = scratch.ring(config, index);
        let scale = 1.0 / (config.head_dim as f32).sqrt();
        device.launch(
            self.kernels.attn,
            (
                (config.num_attention_heads as u32, block as u32, 1),
                (ATTN_THREADS, 1, 1),
            ),
            &[
                scratch.query.0,
                key_ring.0,
                value_ring.0,
                scratch.keys.0,
                scratch.values.0,
                scratch.attention.0,
                config.num_attention_heads as u64,
                config.num_key_value_heads as u64,
                config.head_dim as u64,
                base as u64,
                config.window_left as u64,
                config.ring_positions() as u64,
                block as u64,
                u64::from(scale.to_bits()),
                scratch.floor as u64,
                u64::from(config.causal),
            ],
        )?;
        if let Some(gate) = &layer.head_gate {
            // Laguna scales each head's output by softplus of its gate from the normed input.
            let heads = config.num_attention_heads;
            device.gemv(gate, input, scratch.gates, block)?;
            device.launch(
                self.kernels.head_gate,
                ((heads as u32, block as u32, 1), (128, 1, 1)),
                &[
                    scratch.attention.0,
                    scratch.gates.0,
                    heads as u64,
                    config.head_dim as u64,
                ],
            )?;
        }
        self.conv_out(
            device,
            layer.convs.as_ref().map(|c| &c.attention),
            &layer.o_proj,
            scratch.attention,
            scratch,
        )
    }

    /// One layer's MLP sublayer over the block in `scratch.residual`, its output (after the
    /// closing convolution) left in `scratch.hidden`.
    fn mlp(
        &self,
        device: &impl DraftDevice,
        layer: &GpuDraftLayer,
        scratch: &DraftScratch,
    ) -> Result<(), BackendError> {
        let config = &self.config;
        let block = config.block_size;
        let hidden = config.hidden_size;
        self.norm_into(
            device,
            scratch.residual,
            layer.post_norm,
            scratch.normed,
            block,
            hidden,
        )?;
        let input = self.conv_in(device, layer.convs.as_ref().map(|c| &c.mlp), scratch)?;
        self.gemv_e4m3(device, &layer.gate_proj, input, scratch.gate, block)?;
        self.gemv_e4m3(device, &layer.up_proj, input, scratch.up, block)?;
        let width = block * config.intermediate_size;
        let call = calls::swiglu(scratch.gate.0, scratch.up.0, scratch.activated.0, width);
        device.call(self.kernels.swiglu, call)?;
        self.conv_out(
            device,
            layer.convs.as_ref().map(|c| &c.mlp),
            &layer.down_proj,
            scratch.activated,
            scratch,
        )
    }

    /// A sublayer's input from its normed rows in `scratch.normed`: through the opening
    /// convolution into `scratch.convolved` when the drafter has one, else the normed rows.
    fn conv_in(
        &self,
        device: &impl DraftDevice,
        conv: Option<&GpuConv>,
        scratch: &DraftScratch,
    ) -> Result<Deviceptr, BackendError> {
        let Some(conv) = conv else {
            return Ok(scratch.normed);
        };
        let block = self.config.block_size;
        self.gemv_e4m3(
            device,
            &conv.projection,
            scratch.normed,
            scratch.taps,
            block,
        )?;
        self.conv(
            device,
            (scratch.normed, scratch.taps),
            conv.base,
            scratch.convolved,
            0,
        )?;
        Ok(scratch.convolved)
    }

    /// A sublayer's closing projection of `input` into `scratch.hidden`: through
    /// `scratch.projected` and the closing convolution when the drafter has one.
    fn conv_out(
        &self,
        device: &impl DraftDevice,
        conv: Option<&GpuConv>,
        projection: &GpuMatE4m3,
        input: Deviceptr,
        scratch: &DraftScratch,
    ) -> Result<(), BackendError> {
        let block = self.config.block_size;
        let Some(conv) = conv else {
            return self.gemv_e4m3(device, projection, input, scratch.hidden, block);
        };
        self.gemv_e4m3(device, projection, input, scratch.projected, block)?;
        self.conv(
            device,
            (scratch.projected, scratch.taps),
            conv.base,
            scratch.hidden,
            1,
        )
    }

    /// [gemv_e4m3] over one of the drafter's E4M3 matrices.
    fn gemv_e4m3(
        &self,
        device: &impl DraftDevice,
        matrix: &GpuMatE4m3,
        input: Deviceptr,
        output: Deviceptr,
        rows: usize,
    ) -> Result<(), BackendError> {
        gemv_e4m3(device, self.kernels.gemv_e4m3, matrix, input, output, rows)
    }

    /// The block convolution on `side` of a sublayer, from `input` with its projected `taps`
    /// into `output`.
    fn conv(
        &self,
        device: &impl DraftDevice,
        (input, taps): (Deviceptr, Deviceptr),
        base: Deviceptr,
        output: Deviceptr,
        side: u64,
    ) -> Result<(), BackendError> {
        let config = &self.config;
        let hidden = config.hidden_size;
        device.launch(
            self.kernels.conv,
            (
                (hidden.div_ceil(256) as u32, config.block_size as u32, 1),
                (256, 1, 1),
            ),
            &[
                input.0,
                taps.0,
                base.0,
                output.0,
                hidden as u64,
                config.conv_group_size as u64,
                config.conv_kernel_size as u64,
                side,
                config.conv_taps_width() as u64,
                config.block_size as u64,
            ],
        )
    }

    /// The drafter's RMSNorm over `groups` consecutive groups of `group` floats, in place. Its
    /// gains multiply directly, unlike the target's zero-centred ones.
    fn norm(
        &self,
        device: &impl DraftDevice,
        values: Deviceptr,
        weight: Deviceptr,
        groups: usize,
        group: usize,
    ) -> Result<(), BackendError> {
        self.norm_into(device, values, weight, values, groups, group)
    }

    fn norm_into(
        &self,
        device: &impl DraftDevice,
        input: Deviceptr,
        weight: Deviceptr,
        output: Deviceptr,
        groups: usize,
        group: usize,
    ) -> Result<(), BackendError> {
        // Every group takes the same gains: a per-head norm, or one row a group.
        let call = RmsNorm::new(
            input.0,
            weight.0,
            output.0,
            group,
            self.config.rms_norm_eps as f32,
        )
        .groups(group, true)
        .call(groups);
        device.call(self.kernels.rmsnorm, call)
    }

    /// The drafter's full-width NeoX rotary over `tokens` rows of `heads` heads, `row_stride`
    /// floats apart, row t at `position + t`.
    fn rope(
        &self,
        device: &impl DraftDevice,
        rows: Deviceptr,
        (heads, row_stride): (usize, usize),
        position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        let config = &self.config;
        let call = Rope {
            rows: rows.0,
            heads,
            head_dim: config.head_dim,
            rotary: config.head_dim,
            position,
            theta: config.rope_theta as f32,
            row_stride,
            tokens,
        }
        .call();
        device.call(self.kernels.rope, call)
    }
}

/// Every tensor a drafter of `config` stores, at the released names, shapes and dtype (BF16).
#[must_use]
pub fn drafter_tensor_specs(config: &Dflash2Config) -> Vec<TensorSpec> {
    let hidden = config.hidden_size;
    let spec = |name: String, shape: Vec<usize>| TensorSpec {
        name,
        dtype: DType::BF16,
        shape,
    };
    let laguna = config.form == DraftForm::Laguna;
    let mut specs = Vec::new();
    if laguna {
        for tap in 0..config.target_layer_ids.len() {
            specs.push(spec(format!("aux_hidden_norms.{tap}.weight"), vec![hidden]));
        }
    } else {
        specs.extend([
            spec(
                "candidate_selector.hidden_projection.weight".to_owned(),
                vec![config.selector_rank, hidden],
            ),
            spec(
                "candidate_selector.predecessor_codebook".to_owned(),
                vec![config.vocab_size, config.selector_rank],
            ),
            spec(
                "candidate_selector.successor_codebook".to_owned(),
                vec![config.vocab_size, config.selector_rank],
            ),
        ]);
    }
    specs.extend([
        spec("fc.weight".to_owned(), vec![hidden, config.feature_width()]),
        spec("hidden_norm.weight".to_owned(), vec![hidden]),
        spec("norm.weight".to_owned(), vec![hidden]),
    ]);
    for layer in 0..config.num_hidden_layers {
        let at = |name: &str| format!("layers.{layer}.{name}");
        if laguna {
            specs.push(spec(
                at("self_attn.qkv_proj.weight"),
                vec![config.q_width() + 2 * config.kv_width(), hidden],
            ));
            specs.push(spec(
                at("self_attn.g_proj.weight"),
                vec![config.num_attention_heads, hidden],
            ));
        } else {
            for conv in ["attention_conv", "mlp_conv"] {
                specs.push(spec(
                    at(&format!("{conv}.base_kernel")),
                    vec![2, config.conv_kernel_size, hidden],
                ));
                specs.push(spec(
                    at(&format!("{conv}.kernel_projection.weight")),
                    vec![config.conv_taps_width(), hidden],
                ));
            }
            for (name, width) in [
                ("self_attn.q_proj.weight", config.q_width()),
                ("self_attn.k_proj.weight", config.kv_width()),
                ("self_attn.v_proj.weight", config.kv_width()),
            ] {
                specs.push(spec(at(name), vec![width, hidden]));
            }
        }
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            specs.push(spec(at(&format!("{norm}.weight")), vec![hidden]));
        }
        for (name, shape) in [
            ("self_attn.o_proj.weight", vec![hidden, config.q_width()]),
            ("self_attn.q_norm.weight", vec![config.head_dim]),
            ("self_attn.k_norm.weight", vec![config.head_dim]),
            (
                "mlp.gate_proj.weight",
                vec![config.intermediate_size, hidden],
            ),
            ("mlp.up_proj.weight", vec![config.intermediate_size, hidden]),
            (
                "mlp.down_proj.weight",
                vec![hidden, config.intermediate_size],
            ),
        ] {
            specs.push(spec(at(name), shape));
        }
    }
    specs
}

/// Write a synthetic drafter into `directory` for tests and bring-up probes.
///
/// # Errors
/// A document that is not a drafter this stack runs, or a file that cannot be written.
pub fn write_synthetic_drafter(
    directory: &Path,
    config_json: &str,
    seed: u64,
) -> Result<Dflash2Config, String> {
    let config = Dflash2Config::from_json(config_json).map_err(|error| error.to_string())?;
    let tensors = drafter_tensor_specs(&config)
        .into_iter()
        .map(|spec| {
            let elements = usize::try_from(spec.elements())
                .map_err(|_| format!("{} is too large for this machine", spec.name))?;
            let mut state = seed ^ sparkflash_weights::rank_file::fnv1a(spec.name.as_bytes());
            let mut bytes = Vec::with_capacity(elements * 2);
            let norm = spec.name.contains("norm") && spec.name.ends_with(".weight");
            for _ in 0..elements {
                let value = if norm {
                    // A gain near one keeps a synthetic drafter from collapsing every row.
                    1.0 + (next_unit(&mut state) - 0.5) * 0.05
                } else {
                    (next_unit(&mut state) - 0.5) * 0.2
                };
                bytes.extend_from_slice(&half::bf16::from_f32(value).to_le_bytes());
            }
            Ok((spec, bytes))
        })
        .collect::<Result<Vec<_>, String>>()?;
    sparkflash_weights::safetensors::write_checkpoint(directory, &tensors, 1)
        .map_err(|error| error.to_string())?;
    std::fs::write(directory.join("config.json"), config_json)
        .map_err(|error| format!("write the drafter config: {error}"))?;
    Ok(config)
}

fn next_unit(state: &mut u64) -> f32 {
    let mixed = sparkflash_weights::rng::splitmix64(*state);
    *state = state.wrapping_add(sparkflash_weights::rng::SPLITMIX_GAMMA);
    ((mixed >> 40) as f32) / ((1u64 << 24) as f32)
}
