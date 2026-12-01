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
//
// The drafter's arithmetic follows Tencent Hunyuan's AngelSpec (commit 9f11dd0, Apache License
// 2.0): angelspec/models/dflash.py and, under angelspec/models/draft/, dflash.py, glm53_mla.py
// and attentive_correction.py, read for the GLM DFly2 drafter's operations; no AngelSpec source
// is copied (NOTICE).

//! The GLM-5.3-Flash DFly2 drafter (docs/models/glm53-dfly2-b6.md) on the stated stack's bodies.
//!
//! The release ships BF16 only. Its projections and experts are quantised here, at load, to the
//! target's own form (E4M3 over 128 x 128 tiles, f32 scales `amax * (1/448)`), so they run on the
//! bodies the target's FP8 layers run on. The router, the block gate, the fusion's gate vector,
//! the mHC `fn` projections (narrowed to BF16, as the target's are) and every norm stay as
//! released; the biases and sinks are widened to f32.
//!
//! A block is the anchor and `block - 1` mask rows. What runs on the target's bodies:
//!
//! * **The draft layers.** Three layers, each the target's: the manifold mix (the drafter's own
//!   mixes, staggered: a sublayer reads the streams through the mix of the sublayer before it,
//!   the first layer copy 0), the absorbed MLA, the 128-expert top-3 noaux MoE and the shared
//!   expert. A layer's attention writes the block's latents into its paired target layer's cache
//!   at the block's positions (at and past the anchor, which the verify rewrites) and reads, a
//!   row each, the paired layer's picks of the anchor's previous row then the block's positions
//!   up to its own ([Dfly2Glm::sel_tap] keeps those picks from the target's step).
//! * **The fusion.** The block's first row adds `gate * eh_proj([enorm(embed(anchor));
//!   hnorm(h)])`, h the target's final-normed hidden at the anchor's previous row.
//! * **The correction.** The final-normed block rows are corrected by a SwiGLU and an absorbed
//!   attention over `[hidden_norm(h); embed_norm(embed(prev))]`, prev the token before each slot,
//!   whose context read (the last paired layer's cache, at the anchor's previous row's picks) is
//!   joined by a gated causal read of the block's own latents ([AbsorbedMla::attend_with]'s
//!   hook). It runs as a Jacobi iteration over the block, as DeepSeek's DFly2 does
//!   ([super::dfly2]): a pass that left the first i drafts unchanged has the first i + 1 exact.

use std::cell::{Cell, RefCell};
use std::path::Path;

use super::dfly2::{
    CHAIN_PROBS, CHAIN_USED, CHAIN_WORDS, CUBIN, Cut, FOLD_MAX_CHUNKS, PICK_PROBS_OFFSET, Pack,
    SEED_ROWS,
};
use super::draft::{DraftBlock, Drafts, KeepDrafting};
use super::lanes::{NO_LANE, Seg};
use super::rows::{R_MAX, RowsCx, RowsState, TiledLinear, span};
use super::stated::{
    AbsorbedTensors, FfnTensors, Mix, Mlp, StatedDevice, StatedRoute, StatedRows,
    absorbed_kv_b_layout,
};
use super::stated_draft::{StatedDraftDevice, quantize_lm_head_e4m3, resolve_embed_table};
use super::*;
use sparkflash_kernels::cuda_driver::{HostMapped, Kernel, Module};
use sparkflash_kernels::images::Image;
use sparkflash_model::backend::BackendError;
use sparkflash_model::dfly2::Dfly2GlmConfig;
use sparkflash_ops::calls;
use sparkflash_ops::gemv::{GpuMatE4m3, TILED_GEMV_BLOCKS, TILED_GEMV_PARTIALS, gemv_e4m3};
use sparkflash_ops::indexer::MAX_SELECTED_TOKENS;
use sparkflash_ops::plan::Precision;
use sparkflash_ops::roles::{
    AbsorbedGeometry, AbsorbedWeights, Bound, DeviceCx, KernelTable, Launcher, ManifoldRows,
    ManifoldWeights,
};
use sparkflash_ops::tiled::TiledMatrix;
use sparkflash_weights::quant::{bf16_to_f32, f32_to_bf16_bits, quantize_weight_fp8_tiles};

/// dfly2_scan's chunk width over GLM's vocabulary slice (38,720 ids a rank in 19 chunks, within
/// the fold's warp of chunks).
const SCAN_CHUNK: usize = 2048;
/// The most rows a block takes: the E4M3 head GEMV's batch (its drafts) plus the anchor.
const MAX_BLOCK: usize = 8;
/// The gated read's per-head bias rows (dfly2_glm_block_read's DG_MAX_BLOCK).
const BLOCK_SLOTS: usize = 16;
/// The most stream copies dfly2_glm_collapse folds (DG_MAX_HC).
const MAX_HC: usize = 8;

struct GlmKernels {
    _modules: Vec<Module>,
    select: Kernel,
    block_in: Kernel,
    collapse: Kernel,
    cat_norm: Kernel,
    block_read: Kernel,
    add: Kernel,
    scan: Kernel,
    copy: Kernel,
    fold: Kernel,
    pick: Kernel,
    gemv_e4m3: Kernel,
    /// `token_add`: the correction's SwiGLU added to its attention, f32.
    token_add: Bound,
}

/// One draft layer: its two mixes (each with the sublayer norm), its attention and its MoE.
struct DraftLayer {
    attn_mix: Mix,
    ffn_mix: Mix,
    attn: AbsorbedTensors,
    ffn: FfnTensors,
}

/// The fusion's operands (`mtp_fusion`), whole on every rank.
struct Fusion {
    enorm: Deviceptr,
    hnorm: Deviceptr,
    eh: TiledMatrix,
    gate: Deviceptr,
}

/// The correction's operands (`hidden_correction`), this rank's parts.
struct Correction {
    hidden_norm: Deviceptr,
    embed_norm: Deviceptr,
    mlp: Mlp,
    /// The SwiGLU's intermediate on this rank.
    inter: usize,
    /// The attention on the absorbed body: q_in and kv_in as its q_a and kv_a.
    attn: AbsorbedTensors,
    /// This rank's heads: the block gate's rows (BF16), the gate and rel biases
    /// `[heads][BLOCK_SLOTS]` and the block sink, f32.
    block_gate: TiledMatrix,
    gate_bias: Deviceptr,
    rel_bias: Deviceptr,
    sink: Deviceptr,
}

/// The blocks drafted so far, for the periodic report.
#[derive(Clone, Copy, Default)]
struct Tally {
    blocks: u64,
    passes: u64,
    drafts: u64,
    stopped: u64,
    first_ms: f64,
    later_ms: f64,
}

/// The GLM DFly2 drafter's operands, its read of the target and its scratch.
pub(super) struct Dfly2Glm {
    kernels: GlmKernels,
    /// Rows a block: the anchor and its drafts.
    block: usize,
    /// The target layers the draft layers read, in layer order.
    layers: [usize; 3],
    draft: Vec<DraftLayer>,
    fusion: Fusion,
    correction: Correction,
    final_norm: Deviceptr,
    /// The target's final norm (the hidden the fusion and the correction read is final-normed).
    target_norm: Deviceptr,
    head: GpuMatE4m3,
    table: Deviceptr,
    mask_id: u32,
    eps: f32,
    /// [Self::block]'s attention score divisor, sqrt of the key width.
    score_div: f32,
    chain: Deviceptr,
    /// `[inv_t bits, seed low, seed high, first draft's position, anchor]`, written a block.
    params: HostMapped,
    /// `[3][R_MAX][MAX_SELECTED_TOKENS]` i32 picks then `[3][R_MAX]` counts: the step's rows'
    /// selections at the paired layers, written by the target's rows walk.
    tap: Deviceptr,
    /// `[slots][3][SEED_ROWS][MAX_SELECTED_TOKENS]` i32, `[slots][3][SEED_ROWS]` i32 and
    /// `[slots][SEED_ROWS][dim]` f32: each lane's kept rows.
    lane_sel: Deviceptr,
    lane_cnt: Deviceptr,
    lane_hidden: Deviceptr,
    slots: usize,
    /// Each slot's kept rows: (the first's position, how many), or None when it holds none.
    ctx: RefCell<Vec<Option<(usize, usize)>>>,
    /// The block's streams `[block][hc][dim]` f32, its mixes' raw sums and the attention's and the
    /// FFN's coefficients `[block][mixes]`, and the mix's normed output, which the staggered
    /// input does not read.
    streams: Deviceptr,
    raw: Deviceptr,
    coeffs_a: Deviceptr,
    coeffs_b: Deviceptr,
    discard: Deviceptr,
    /// The block's final-normed rows and their corrected values, f32 `[block][dim]`.
    h: Deviceptr,
    corrected: Deviceptr,
    fuse_cat: Deviceptr,
    fused: Deviceptr,
    cat: Deviceptr,
    mlp_out: Deviceptr,
    gate_lin: Deviceptr,
    logits: Deviceptr,
    scan: [Deviceptr; 3],
    partials: Deviceptr,
    counters: Deviceptr,
    tally: Cell<Tally>,
    allocations: Vec<Deviceptr>,
}

/// A BF16 tensor's bytes as f32 values (exact).
fn widened(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| bf16_to_f32(u16::from_le_bytes(*word)))
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A matrix quantised to E4M3 128 x 128 tiles: its codes and its f32 tile scales.
type Tiles = (Vec<u8>, Vec<f32>);

/// Each of `pieces` (a `[rows, columns]` BF16 matrix's bytes) quantised to E4M3 tiles, the pieces
/// spread over the host's threads.
fn quantize_pieces(
    pieces: &[Vec<u8>],
    (rows, columns): (usize, usize),
) -> Result<Vec<Tiles>, String> {
    let threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .clamp(1, pieces.len().max(1));
    let per = pieces.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = pieces
            .chunks(per)
            .map(|group| {
                scope.spawn(move || {
                    group
                        .iter()
                        .map(|bytes| {
                            quantize_weight_fp8_tiles(&widened(bytes), rows, columns)
                                .map_err(|error| error.to_string())
                        })
                        .collect::<Result<Vec<_>, String>>()
                })
            })
            .collect();
        let mut out = Vec::with_capacity(pieces.len());
        for handle in handles {
            out.extend(
                handle
                    .join()
                    .map_err(|_| "dfly2 glm: a quantising thread panicked".to_owned())??,
            );
        }
        Ok(out)
    })
}

/// Reads the release's tensors for this rank, quantises the projections, and uploads them.
struct Loader<'s, 'd, 'b> {
    device: &'d DeviceLayer<'b>,
    pack: Pack<'s>,
    world: usize,
    allocations: Vec<Deviceptr>,
    resident: usize,
}

impl Loader<'_, '_, '_> {
    /// This rank's shape of a `[rows, columns]` tensor cut by `cut`.
    const fn local((rows, columns): (usize, usize), cut: Cut, world: usize) -> (usize, usize) {
        match cut {
            Cut::Whole => (rows, columns),
            Cut::Rows => (rows / world, columns),
            Cut::Cols => (rows, columns / world),
        }
    }

    fn upload(&mut self, bytes: &[u8]) -> Result<Deviceptr, String> {
        self.resident += bytes.len();
        self.device.stated_upload(bytes, &mut self.allocations)
    }

    /// `name`, a BF16 `[rows, columns]` matrix, cut and quantised to E4M3 128 x 128 tiles.
    fn fp8(&mut self, name: &str, shape: (usize, usize), cut: Cut) -> Result<TiledMatrix, String> {
        let bytes = self.pack.read(name, "BF16", &[shape.0, shape.1], cut)?;
        let (rows, columns) = Self::local(shape, cut, self.world);
        let (codes, scales) = quantize_weight_fp8_tiles(&widened(&bytes), rows, columns)
            .map_err(|error| format!("dfly2 glm {name}: {error}"))?;
        let weight = self.upload(&codes)?;
        let scales = self.upload(&f32_bytes(&scales))?;
        Ok(TiledMatrix::whole(weight, Some(scales), rows, columns))
    }

    /// `name`, a BF16 `[rows, columns]` matrix, cut and kept BF16.
    fn bf16(&mut self, name: &str, shape: (usize, usize), cut: Cut) -> Result<TiledMatrix, String> {
        let bytes = self.pack.read(name, "BF16", &[shape.0, shape.1], cut)?;
        let (rows, columns) = Self::local(shape, cut, self.world);
        Ok(TiledMatrix::whole(
            self.upload(&bytes)?,
            None,
            rows,
            columns,
        ))
    }

    /// `name`, F32 `[rows, columns]`, narrowed to a BF16 matrix (the target's mHC `fn` form).
    fn narrowed(
        &mut self,
        name: &str,
        (rows, columns): (usize, usize),
    ) -> Result<TiledMatrix, String> {
        let bytes = self.pack.read(name, "F32", &[rows, columns], Cut::Whole)?;
        let narrowed: Vec<u8> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|word| f32_to_bf16_bits(f32::from_le_bytes(*word)).to_le_bytes())
            .collect();
        Ok(TiledMatrix::whole(
            self.upload(&narrowed)?,
            None,
            rows,
            columns,
        ))
    }

    /// A BF16 vector as released.
    fn vector(&mut self, name: &str, len: usize) -> Result<Deviceptr, String> {
        let bytes = self.pack.read(name, "BF16", &[len], Cut::Whole)?;
        self.upload(&bytes)
    }

    /// A BF16 tensor cut by `cut` and widened to f32.
    fn wide(&mut self, name: &str, shape: &[usize], cut: Cut) -> Result<Deviceptr, String> {
        let bytes = self.pack.read(name, "BF16", shape, cut)?;
        self.upload(&f32_bytes(&widened(&bytes)))
    }

    /// An F32 tensor as released.
    fn f32(&mut self, name: &str, shape: &[usize]) -> Result<Deviceptr, String> {
        let bytes = self.pack.read(name, "F32", shape, Cut::Whole)?;
        self.upload(&bytes)
    }

    /// A `kv_b` (`[heads (nope + value), latent]` BF16), this rank's heads, in the absorbed
    /// attention's f32 layout.
    fn kv_b(&mut self, name: &str, geometry: AbsorbedGeometry) -> Result<Deviceptr, String> {
        let rows = geometry.heads * self.world * (geometry.nope + geometry.value);
        let bytes = self
            .pack
            .read(name, "BF16", &[rows, geometry.latent], Cut::Rows)?;
        let laid = absorbed_kv_b_layout(&widened(&bytes), geometry);
        self.upload(&laid)
    }

    /// Layer `layer`'s `experts` routed experts' `leaf` (BF16 `[rows, columns]` each), cut and
    /// quantised on the host's threads into one allocation of codes and one of scales: the
    /// expert GEMV's `[experts][2]` (codes, scales) table.
    fn experts(
        &mut self,
        layer: usize,
        leaf: &str,
        shape: (usize, usize),
        cut: Cut,
        experts: usize,
    ) -> Result<Deviceptr, String> {
        let pieces = (0..experts)
            .map(|expert| {
                self.pack.read(
                    &format!("layers.{layer}.mlp.experts.{expert}.{leaf}.weight"),
                    "BF16",
                    &[shape.0, shape.1],
                    cut,
                )
            })
            .collect::<Result<Vec<_>, String>>()?;
        let (rows, columns) = Self::local(shape, cut, self.world);
        let quantised = quantize_pieces(&pieces, (rows, columns))
            .map_err(|error| format!("dfly2 glm layer {layer} {leaf}: {error}"))?;
        drop(pieces);
        let code_bytes = rows * columns;
        let scale_bytes = quantised.first().map_or(0, |(_, scales)| scales.len() * 4);
        let codes: Vec<u8> = quantised
            .iter()
            .flat_map(|(codes, _)| codes.iter().copied())
            .collect();
        let scales: Vec<u8> = quantised
            .iter()
            .flat_map(|(_, scales)| f32_bytes(scales))
            .collect();
        drop(quantised);
        let codes = self.upload(&codes)?;
        let scales = self.upload(&scales)?;
        let table: Vec<u8> = (0..experts)
            .flat_map(|expert| {
                [
                    codes.0 + (expert * code_bytes) as u64,
                    scales.0 + (expert * scale_bytes) as u64,
                ]
            })
            .flat_map(u64::to_le_bytes)
            .collect();
        self.upload(&table)
    }
}

impl Dfly2Glm {
    /// Whether the drafter directory `dir` holds the GLM DFly2 release (its config names the
    /// class); an unreadable config is not one, and the caller's own open reports it.
    pub(super) fn names(dir: &Path) -> bool {
        std::fs::read_to_string(dir.join("config.json"))
            .is_ok_and(|text| Dfly2GlmConfig::names_class(&text))
    }

    /// Opens the release in `dir` on this rank: its config checked against the target's bodies,
    /// its tensors cut, quantised and resident, its kernels loaded and its scratch carved.
    ///
    /// # Errors
    /// A config this arm does not run or that does not pair with the target, a missing or
    /// misshapen tensor, a missing kernel, or an allocation.
    pub(super) fn open(
        device: &DeviceLayer<'_>,
        arena: &sparkflash_device::arena::ResidentArena,
        kernel_dir: &Path,
        dir: &Path,
    ) -> Result<Self, String> {
        let started = std::time::Instant::now();
        let cuda = device.cuda;
        let shown = dir.display();
        let document = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|error| format!("dfly2 glm {shown}: {error}"))?;
        let config = Dfly2GlmConfig::from_json(&document)
            .map_err(|error| format!("dfly2 glm {shown}: {error}"))?;
        let stated = device
            .stated
            .as_ref()
            .ok_or("dfly2 glm: the target is not a stated stack")?;
        let body = stated
            .absorbed
            .ok_or("dfly2 glm: the target runs no absorbed attention")?;
        let geometry = body.geometry_of();
        let mixer = stated.residual.manifold("dfly2 glm")?;
        let hc = mixer.geometry_of();
        let values = crate::plan::description().values();
        let world = crate::plan::world();
        let rank = device.tp_rank;
        let dim = device.dim;
        let local_vocab = crate::plan::vocab_per_rank();
        let widths = stated.widths;
        let block = config.block_size;
        let layers: [usize; 3] = config
            .target_kv_layers
            .clone()
            .try_into()
            .map_err(|_| "dfly2 glm: the arm runs three draft layers".to_owned())?;
        // Every fact a kernel or a body runs by, refused by name when the release differs.
        let checks = [
            (config.hidden_size == dim, "hidden width"),
            (config.vocab_size == values.vocab_size, "vocabulary"),
            (config.num_hidden_layers == 3, "draft layers"),
            (
                config.num_attention_heads == geometry.heads * world,
                "heads",
            ),
            (config.q_lora_rank == geometry.q_lora, "query rank"),
            (config.kv_lora_rank == geometry.latent, "latent width"),
            (config.qk_nope_head_dim == geometry.nope, "key width"),
            (config.v_head_dim == geometry.value, "value width"),
            (
                config.moe_intermediate_size % world == 0
                    && config.moe_intermediate_size / world == widths.routed_inter,
                "expert width",
            ),
            (
                config.n_routed_experts <= widths.experts
                    && config.num_experts_per_tok <= widths.top_k,
                "routed experts",
            ),
            (config.n_shared_experts == 1, "shared expert"),
            (
                (config.routed_scaling_factor - values.route_scale).abs() < 1e-9,
                "route scale",
            ),
            (
                config.norm_topk_prob == values.norm_topk_prob,
                "top-k normalisation",
            ),
            (
                (config.swiglu_limit - values.swiglu_limit).abs() < 1e-9
                    && config.shared_expert_swiglu_clamp,
                "SwiGLU clamp",
            ),
            (
                config.hc_mult == hc.hc_mult && hc.hc_mult <= MAX_HC,
                "mHC copies",
            ),
            (
                config.hc_sinkhorn_iters == hc.hc_sinkhorn_iters,
                "Sinkhorn iterations",
            ),
            (
                (config.hc_eps as f32).to_bits() == hc.hc_eps.to_bits(),
                "mHC epsilon",
            ),
            (
                (config.rms_norm_eps - values.norm_eps).abs() < 1e-12,
                "norm epsilon",
            ),
            (
                (2..=MAX_BLOCK).contains(&block) && block <= BLOCK_SLOTS,
                "block size",
            ),
            (block - 1 <= CHAIN_USED - 2, "chain"),
            (
                config.target_index_topk + block <= MAX_SELECTED_TOKENS,
                "selected keys",
            ),
            (
                layers.iter().all(|&layer| layer < values.n_layers),
                "paired layers",
            ),
            (config.correction_inter % world == 0, "correction width"),
            (
                local_vocab.div_ceil(SCAN_CHUNK) <= FOLD_MAX_CHUNKS,
                "vocabulary slice",
            ),
            (stated.head_cap.is_none(), "uncapped head"),
            (2 * dim <= widths.columns, "correction input width"),
            (
                (config.correction_inter / world)
                    .max(config.moe_intermediate_size / world * config.num_experts_per_tok)
                    * block
                    <= (64usize.min(R_MAX) * widths.top_k * widths.routed_inter)
                        .max(R_MAX.min(64) * widths.mlp),
                "SwiGLU rows",
            ),
        ];
        if let Some((_, what)) = checks.iter().find(|(ok, _)| !ok) {
            return Err(format!(
                "dfly2 glm {shown}: the release's {what} is not the one this arm runs \
                 (docs/models/glm53-dfly2-b6.md)"
            ));
        }

        let source = sparkflash_weights::safetensors::open_checkpoint(dir)
            .map_err(|error| format!("dfly2 glm {shown}: {error}"))?;
        let mut load = Loader {
            device,
            pack: Pack::new(&source, world, rank),
            world,
            allocations: Vec::new(),
            resident: 0,
        };
        let heads = config.num_attention_heads;
        let experts = config.n_routed_experts;
        let inter = config.moe_intermediate_size;
        let corr_inter = config.correction_inter;
        let mixes = mixer.mixes();
        let flat = hc.hc_mult * dim;
        let absorbed = |load: &mut Loader<'_, '_, '_>,
                        at: &dyn Fn(&str) -> String,
                        (q_a, kv_a, input): (&str, &str, usize)|
         -> Result<AbsorbedTensors, String> {
            Ok(AbsorbedTensors {
                q_a: load.fp8(&at(q_a), (geometry.q_lora, input), Cut::Whole)?,
                kv_a: load.fp8(&at(kv_a), (geometry.latent, input), Cut::Whole)?,
                q_b: load.fp8(
                    &at("q_b_proj.weight"),
                    (heads * geometry.nope, geometry.q_lora),
                    Cut::Rows,
                )?,
                out: load.fp8(
                    &at("o_proj.weight"),
                    (dim, heads * geometry.value),
                    Cut::Cols,
                )?,
                norms: (
                    load.vector(&at("q_a_layernorm.weight"), geometry.q_lora)?,
                    load.vector(&at("kv_a_layernorm.weight"), geometry.latent)?,
                ),
                kv_b: load.kv_b(&at("kv_b_proj.weight"), geometry)?,
                kv_b_bf16: None,
                indexer: None,
            })
        };
        let mut draft = Vec::with_capacity(3);
        for layer in 0..3 {
            let at = |leaf: &str| format!("layers.{layer}.{leaf}");
            let mix = |load: &mut Loader<'_, '_, '_>, sub: &str, norm: &str| {
                Ok::<_, String>(Mix {
                    projection: load.narrowed(&at(&format!("hc_{sub}_fn")), (mixes, flat))?,
                    scale: load.f32(&at(&format!("hc_{sub}_scale")), &[3])?,
                    base: load.f32(&at(&format!("hc_{sub}_base")), &[mixes])?,
                    norm: load.vector(&at(norm), dim)?,
                })
            };
            let attn_mix = mix(&mut load, "attn", "input_layernorm.weight")?;
            let ffn_mix = mix(&mut load, "ffn", "post_attention_layernorm.weight")?;
            let attn = absorbed(
                &mut load,
                &|leaf| at(&format!("self_attn.{leaf}")),
                ("q_a_proj.weight", "kv_a_proj_with_mqa.weight", dim),
            )?;
            let ffn = FfnTensors::Moe {
                router: load.bf16(&at("mlp.gate.weight"), (experts, dim), Cut::Whole)?,
                route: StatedRoute::Noaux {
                    bias: load.f32(&at("mlp.gate.e_score_correction_bias"), &[experts])?,
                    tables: [
                        load.experts(layer, "gate_proj", (inter, dim), Cut::Rows, experts)?,
                        load.experts(layer, "up_proj", (inter, dim), Cut::Rows, experts)?,
                        load.experts(layer, "down_proj", (dim, inter), Cut::Cols, experts)?,
                    ],
                    widths: Some((experts, config.num_experts_per_tok)),
                },
                shared: Some(Mlp {
                    gate: load.fp8(
                        &at("mlp.shared_experts.gate_proj.weight"),
                        (inter, dim),
                        Cut::Rows,
                    )?,
                    up: load.fp8(
                        &at("mlp.shared_experts.up_proj.weight"),
                        (inter, dim),
                        Cut::Rows,
                    )?,
                    down: load.fp8(
                        &at("mlp.shared_experts.down_proj.weight"),
                        (dim, inter),
                        Cut::Cols,
                    )?,
                }),
            };
            draft.push(DraftLayer {
                attn_mix,
                ffn_mix,
                attn,
                ffn,
            });
        }
        let corr = |leaf: &str| format!("hidden_correction.{leaf}");
        let correction = Correction {
            hidden_norm: load.vector(&corr("hidden_norm.weight"), dim)?,
            embed_norm: load.vector(&corr("embed_norm.weight"), dim)?,
            mlp: Mlp {
                gate: load.fp8(&corr("gate_proj.weight"), (corr_inter, 2 * dim), Cut::Rows)?,
                up: load.fp8(&corr("up_proj.weight"), (corr_inter, 2 * dim), Cut::Rows)?,
                down: load.fp8(&corr("down_proj.weight"), (dim, corr_inter), Cut::Cols)?,
            },
            inter: corr_inter / world,
            attn: absorbed(
                &mut load,
                &|leaf| corr(&format!("attention.{leaf}")),
                ("q_in.weight", "kv_in.weight", 2 * dim),
            )?,
            block_gate: load.bf16(
                &corr("attention.block_gate.weight"),
                (heads, 2 * dim),
                Cut::Rows,
            )?,
            gate_bias: load.wide(
                &corr("attention.block_gate_bias"),
                &[heads, BLOCK_SLOTS],
                Cut::Rows,
            )?,
            rel_bias: load.wide(
                &corr("attention.block_rel_bias"),
                &[heads, BLOCK_SLOTS],
                Cut::Rows,
            )?,
            sink: load.wide(&corr("attention.block_sink"), &[heads], Cut::Rows)?,
        };
        let fusion = Fusion {
            enorm: load.vector("mtp_fusion.enorm.weight", dim)?,
            hnorm: load.vector("mtp_fusion.hnorm.weight", dim)?,
            eh: load.fp8("mtp_fusion.eh_proj.weight", (dim, 2 * dim), Cut::Whole)?,
            gate: load.vector("mtp_fusion.gate", dim)?,
        };
        let final_norm = load.vector("final_norm.weight", dim)?;
        let resident = load.resident;
        let mut allocations = load.allocations;

        let [quantize_e4m3, gemv, token_add] = KernelTable {
            image: Image::Token,
            symbols: [
                ("token_quantize_e4m3_rows", Precision::Bf16),
                ("token_gemv_tiled_e4m3", Precision::Fp8E4M3),
                ("token_add", Precision::F32),
            ],
        }
        .load(cuda)?;
        let head = quantize_lm_head_e4m3(
            cuda,
            arena,
            quantize_e4m3.kernel(),
            local_vocab,
            dim,
            &mut allocations,
        )?;
        let target_norm =
            device.stated_vector(arena, "norm.weight", (dim, false), &mut allocations)?;
        let table = resolve_embed_table(device, arena)?;
        let kernels = {
            let mut modules = Vec::new();
            let mut load = |file: &str, name: &'static str| -> Result<Kernel, String> {
                let (cubin, _sha) = cached_cubin(&kernel_dir.join(file))
                    .map_err(|error| format!("dfly2 glm: {error}"))?;
                let (module, kernel) = cuda.load_named(&cubin, name)?;
                modules.push(module);
                Ok(kernel)
            };
            let select = load(CUBIN, "dfly2_glm_select")?;
            let block_in = load(CUBIN, "dfly2_glm_block_in")?;
            let collapse = load(CUBIN, "dfly2_glm_collapse")?;
            let cat_norm = load(CUBIN, "dfly2_glm_cat_norm")?;
            let block_read = load(CUBIN, "dfly2_glm_block_read")?;
            let add = load(CUBIN, "dfly2_glm_add")?;
            let scan = load(CUBIN, "dfly2_scan")?;
            let copy = load(CUBIN, "dfly2_copy_u32")?;
            let fold = load("opt_draft_sm121.cubin", "opt_draft_fold_seqs")?;
            let pick = load("opt_draft_sm121.cubin", "opt_draft_pick_seqs")?;
            GlmKernels {
                _modules: modules,
                select,
                block_in,
                collapse,
                cat_norm,
                block_read,
                add,
                scan,
                copy,
                fold,
                pick,
                gemv_e4m3: gemv.kernel(),
                token_add,
            }
        };

        let stride = MAX_SELECTED_TOKENS;
        let slots = sparkflash_model::active_profile()
            .runtime
            .concurrency
            .unwrap_or(32)
            .max(1);
        let drafts = block - 1;
        let chunks = local_vocab.div_ceil(SCAN_CHUNK);
        let local_heads = geometry.heads;
        let mut scratch = 0usize;
        let mut alloc = |bytes: usize| -> Result<Deviceptr, String> {
            let pointer = cuda.alloc(bytes.max(4), &mut scratch)?;
            cuda.memset_d8_async(pointer, 0, bytes.max(4))?;
            allocations.push(pointer);
            Ok(pointer)
        };
        let chain = alloc(CHAIN_WORDS * 4)?;
        let tap = alloc((3 * R_MAX * stride + 3 * R_MAX) * 4)?;
        let lane_sel = alloc(slots * 3 * SEED_ROWS * stride * 4)?;
        let lane_cnt = alloc(slots * 3 * SEED_ROWS * 4)?;
        let lane_hidden = alloc(slots * SEED_ROWS * dim * 4)?;
        let streams = alloc(block * hc.hc_mult * dim * 4)?;
        let raw = alloc(block * mixes * 4)?;
        let coeffs_a = alloc(block * mixes * 4)?;
        let coeffs_b = alloc(block * mixes * 4)?;
        let discard = alloc(block * dim * 4)?;
        let h = alloc(block * dim * 4)?;
        let corrected = alloc(block * dim * 4)?;
        let fuse_cat = alloc(2 * dim * 4)?;
        let fused = alloc(dim * 4)?;
        let cat = alloc(block * 2 * dim * 4)?;
        let mlp_out = alloc(block * dim * 4)?;
        let gate_lin = alloc(block * local_heads * 4)?;
        let logits = alloc(drafts * local_vocab * 4)?;
        let scan = [
            alloc(drafts * chunks * 4)?,
            alloc(drafts * chunks * 4)?,
            alloc(drafts * chunks * 4)?,
        ];
        let partials = alloc(TILED_GEMV_PARTIALS * 4)?;
        let counters = alloc(TILED_GEMV_BLOCKS * 4)?;
        let params = cuda.alloc_host_mapped(32, &mut 0)?;
        eprintln!(
            "dfly2 glm: {shown} on rank {rank}: {} MiB resident (E4M3 projections and experts), \
             {} MiB scratch, blocks of {block}, layers {layers:?}, loaded in {:.1} s",
            resident >> 20,
            scratch >> 20,
            started.elapsed().as_secs_f64()
        );
        Ok(Self {
            kernels,
            block,
            layers,
            draft,
            fusion,
            correction,
            final_norm,
            target_norm,
            head,
            table,
            mask_id: config.mask_token_id,
            eps: values.norm_eps as f32,
            score_div: (geometry.nope as f32).sqrt(),
            chain,
            params,
            tap,
            lane_sel,
            lane_cnt,
            lane_hidden,
            slots,
            ctx: RefCell::new(vec![None; slots]),
            streams,
            raw,
            coeffs_a,
            coeffs_b,
            discard,
            h,
            corrected,
            fuse_cat,
            fused,
            cat,
            mlp_out,
            gate_lin,
            logits,
            scan,
            partials,
            counters,
            tally: Cell::new(Tally::default()),
            allocations,
        })
    }

    /// The drafts a block proposes.
    pub(super) const fn drafts(&self) -> usize {
        self.block - 1
    }

    /// The selection tap for the rows state: the copy kernel, the buffer, and the paired layers,
    /// after whose attention the stated walk runs it.
    pub(super) fn sel_tap(&self) -> (Kernel, u64, [usize; 3]) {
        (self.kernels.copy, self.tap.0, self.layers)
    }

    /// The kept-rows slot of `lane` ([NO_LANE]: the selected lane).
    fn slot(&self, device: &DeviceLayer<'_>, lane: usize) -> Result<usize, String> {
        let slot = if lane == NO_LANE {
            device
                .lanes
                .as_ref()
                .map(|lanes| lanes.selected)
                .ok_or("dfly2 glm: the drafter keeps rows a lane, and no lanes are attached")?
        } else {
            lane
        };
        if slot >= self.slots {
            return Err(format!(
                "dfly2 glm: lane {slot} is past the {} lanes the drafter keeps rows for \
                 (runtime.concurrency)",
                self.slots
            ));
        }
        Ok(slot)
    }

    /// Whether slot `slot`'s kept rows hold the row before `pos` (the anchor's): its index.
    fn holds(&self, slot: usize, pos: usize) -> Option<usize> {
        let ctx = pos.checked_sub(1)?;
        let (first, kept) = self.ctx.borrow().get(slot).copied().flatten()?;
        (first..first + kept).contains(&ctx).then(|| ctx - first)
    }

    /// Whether the drafter can draft the anchor at `pos` of `lane`.
    pub(super) fn ready(&self, lane: usize, pos: usize) -> bool {
        lane < self.slots && self.holds(lane, pos).is_some()
    }

    /// Drops `lane`'s kept rows (its sequence changed under it).
    pub(super) fn forget(&self, lane: usize) {
        if let Some(entry) = self.ctx.borrow_mut().get_mut(lane) {
            *entry = None;
        }
    }

    fn sel_at(&self, slot: usize, index: usize, row: usize) -> u64 {
        self.lane_sel.0
            + ((((slot * 3 + index) * SEED_ROWS + row) * MAX_SELECTED_TOKENS) * 4) as u64
    }

    fn cnt_at(&self, slot: usize, index: usize, row: usize) -> u64 {
        self.lane_cnt.0 + (((slot * 3 + index) * SEED_ROWS + row) * 4) as u64
    }

    fn copy(&self, cuda: &Cuda, src: u64, dst: u64, words: usize) -> Result<(), String> {
        cuda.launch(
            self.kernels.copy,
            (words.div_ceil(256).min(1024) as u32, 1, 1),
            (256, 1, 1),
            &[src, dst, words as u64],
        )
    }

    /// Keeps the last [SEED_ROWS] rows of each of the step's sequences (rows p0..p0 + n): their
    /// picks at the paired layers (the tap) and their final-normed hiddens, which the next block
    /// of each reads at its anchor's previous row. A step the tap did not run on (a bulk or split
    /// chunk) leaves its sequences with no kept rows: their next step is a plain one.
    ///
    /// # Errors
    /// A lane past the kept slots, or the driver's refusal.
    pub(super) fn seed(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let segs = device.step_segs(p0, n);
        let tapped = rows.dfly2_sel.is_some() && n <= R_MAX && device.sp_rows(rows, n).is_none();
        if !tapped {
            for seg in &segs {
                let slot = self.slot(device, seg.lane)?;
                self.ctx.borrow_mut()[slot] = None;
            }
            return Ok(());
        }
        let stated = device
            .stated
            .as_ref()
            .ok_or("dfly2 glm seed: no stated device")?;
        let mixer = stated.residual.manifold("dfly2 glm seed")?;
        let dim = device.dim;
        let hc = mixer.geometry_of().hc_mult;
        let stride = MAX_SELECTED_TOKENS;
        let cuda = device.cuda;
        for seg in &segs {
            let slot = self.slot(device, seg.lane)?;
            let kept = seg.n.min(SEED_ROWS);
            let first = seg.row0 + seg.n - kept;
            for index in 0..3 {
                self.copy(
                    cuda,
                    self.tap.0 + ((index * R_MAX + first) * stride * 4) as u64,
                    self.sel_at(slot, index, 0),
                    kept * stride,
                )?;
                self.copy(
                    cuda,
                    self.tap.0 + ((3 * R_MAX * stride + index * R_MAX + first) * 4) as u64,
                    self.cnt_at(slot, index, 0),
                    kept,
                )?;
            }
            // The target's head fold: the streams' mean under its final norm.
            mixer
                .head(
                    &RowsCx::<TiledLinear<'_>>::new(cuda, kept, None),
                    (
                        Deviceptr(rows.b.stream + (first * hc * dim * 4) as u64),
                        self.target_norm,
                        self.lane_hidden.offset(slot * SEED_ROWS * dim * 4),
                    ),
                    (self.eps, true),
                )
                .map_err(|error| format!("dfly2 glm seed head: {error}"))?;
            self.ctx.borrow_mut()[slot] = Some((seg.p0 + seg.n - kept, kept));
        }
        Ok(())
    }

    /// Each block's drafts, up to `k`, the blocks one after another. `more`, the verify's depth
    /// rule over the probabilities so far, may end a single block's correction early.
    ///
    /// # Errors
    /// No device exchange, a block outside the run, a lane with no kept row before its anchor, or
    /// a body's or the driver's refusal.
    pub(super) fn draft_blocks(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        blocks: &[DraftBlock],
        k: usize,
        more: KeepDrafting<'_>,
    ) -> Result<Vec<Drafts>, String> {
        let exchange = device.device_exchange().ok_or(
            "dfly2 glm: the drafter's picks ride the device exchange, which this run does not \
             carry (diagnostics.device_gather)",
        )?;
        let more = if blocks.len() == 1 { more } else { None };
        blocks
            .iter()
            .map(|block| self.draft_block(device, rows, block, k, exchange, more))
            .collect()
    }

    /// dfly2_glm_collapse: the block's streams folded by `coeffs`' pre coefficients (copy 0 when
    /// null), normed by `norm` into `out`.
    fn collapse(
        &self,
        cuda: &Cuda,
        (coeffs, mixes, hc): (u64, usize, usize),
        norm: Deviceptr,
        out: u64,
        dim: usize,
    ) -> Result<(), String> {
        cuda.launch(
            self.kernels.collapse,
            (self.block as u32, 1, 1),
            (256, 1, 1),
            &[
                self.streams.0,
                coeffs,
                mixes as u64,
                norm.0,
                out,
                dim as u64,
                hc as u64,
                u64::from(self.eps.to_bits()),
            ],
        )
    }

    /// Each block row's selection from slot `slot`'s kept row `row` of draft layer `index`'s
    /// picks, then (with `append`) the block's positions up to its own.
    #[allow(clippy::too_many_arguments)]
    fn select(
        &self,
        cuda: &Cuda,
        (slot, row, index): (usize, usize, usize),
        (selected, count): (Deviceptr, Deviceptr),
        d: usize,
        append: bool,
    ) -> Result<(), String> {
        cuda.launch(
            self.kernels.select,
            (self.block as u32, 1, 1),
            (256, 1, 1),
            &[
                self.sel_at(slot, index, row),
                self.cnt_at(slot, index, row),
                selected.0,
                count.0,
                MAX_SELECTED_TOKENS as u64,
                d as u64,
                u64::from(append),
            ],
        )
    }

    /// The E4M3 head over `input`'s draft rows (all but the anchor's) and the picks into the
    /// chain: each rank's chunk maxima, folded, exchanged, and picked over the ranks.
    fn head_pick(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        input: Deviceptr,
        (world, rank): (usize, usize),
    ) -> Result<(), String> {
        let dim = device.dim;
        let drafts = self.block - 1;
        let gemv_device = StatedDraftDevice {
            device,
            rows,
            partials: self.partials,
            counters: self.counters,
            reduce_in: Deviceptr(0),
            reduce_out: Deviceptr(0),
            reduce_f32: Deviceptr(0),
            embed_kernel: None,
            add_kernel: None,
        };
        gemv_e4m3(
            &gemv_device,
            self.kernels.gemv_e4m3,
            &self.head,
            input.offset(dim * 4),
            self.logits,
            drafts,
        )
        .map_err(|error| format!("dfly2 glm head: {error}"))?;
        let vocab = crate::plan::vocab_per_rank();
        let chunks = vocab.div_ceil(SCAN_CHUNK);
        let slots = rows.b.argmax_gather;
        let cuda = device.cuda;
        cuda.launch(
            self.kernels.scan,
            (chunks as u32, drafts as u32, 1),
            (512, 1, 1),
            &[
                self.logits.0,
                vocab as u64,
                vocab as u64,
                self.scan[0].0,
                self.scan[1].0,
                self.scan[2].0,
                self.params.device().0,
                (rank * vocab) as u64,
                SCAN_CHUNK as u64,
            ],
        )?;
        cuda.launch(
            self.kernels.fold,
            (drafts as u32, 1, 1),
            (32, 1, 1),
            &[
                self.scan[0].0,
                self.scan[1].0,
                self.scan[2].0,
                chunks as u64,
                slots + (rank * drafts * 12) as u64,
            ],
        )?;
        device.exchange_slots(slots, 6 * drafts, rank, "dfly2 glm argmax gather")?;
        cuda.launch(
            self.kernels.pick,
            (drafts as u32, 1, 1),
            (32, 1, 1),
            &[
                slots,
                world as u64,
                vocab as u64,
                drafts as u64,
                self.chain.0 + 4,
                1,
                PICK_PROBS_OFFSET,
                0,
            ],
        )
    }

    /// The three draft layers over the block's streams, then the final norm into [Self::h].
    #[allow(clippy::too_many_arguments)]
    fn layers_forward(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        (stated, state): (&StatedDevice, &StatedRows),
        (lane, d, slot, row): (usize, usize, usize, usize),
        share: Option<sparkflash_model::TpPlan>,
    ) -> Result<(), String> {
        let cuda = device.cuda;
        let b = rows.b;
        let n = self.block;
        let dim = device.dim;
        let mixer = stated.residual.manifold("dfly2 glm")?;
        let (mixes, hc) = (mixer.mixes(), mixer.geometry_of().hc_mult);
        let values = crate::plan::description().values();
        let what = |error: BackendError| format!("dfly2 glm: {error}");
        let pooled = state
            .pooled
            .ok_or("dfly2 glm: the rows carve no selection for the draft layers")?;
        let cx = RowsCx::<TiledLinear<'_>>::new(cuda, n, share);
        let enter = |mix: &Mix, coeffs: Deviceptr| {
            mixer
                .enter(
                    &cx,
                    &ManifoldWeights {
                        projection: &TiledLinear {
                            body: &stated.tiled,
                            scratch: &state.scratch,
                            matrix: mix.projection,
                            exact: false,
                            held: false,
                            stage: None,
                        },
                        scale: mix.scale,
                        base: mix.base,
                    },
                    ManifoldRows {
                        raw: self.raw,
                        coeffs,
                    },
                    (self.streams, mix.norm, self.discard),
                    (self.eps, true),
                )
                .map_err(what)
        };
        let reduce = || {
            device.reduce_layer_rows(
                rows,
                "dfly2_glm_reduce",
                span(b.attn_out, n * dim * 2),
                span(b.reduced, n * dim * 2),
                n,
            )
        };
        for (index, (&layer, tensors)) in self.layers.iter().zip(&self.draft).enumerate() {
            // Attention: the input through the previous sublayer's mix (copy 0 at the first),
            // this sublayer's coefficients from the streams as they stand.
            let previous = if index == 0 { 0 } else { self.coeffs_b.0 };
            self.collapse(
                cuda,
                (previous, mixes, hc),
                tensors.attn_mix.norm,
                b.normed,
                dim,
            )?;
            enter(&tensors.attn_mix, self.coeffs_a)?;
            self.select(
                cuda,
                (slot, row, index),
                (pooled.selected, pooled.count),
                d,
                true,
            )?;
            let (attention, indexer) = device.absorbed_segments(
                layer,
                &[Seg {
                    lane,
                    p0: d,
                    n,
                    row0: 0,
                }],
            )?;
            device.stated_absorbed_exec(
                (stated, state),
                &tensors.attn,
                (&attention, &indexer),
                Deviceptr(b.normed),
                n,
                "dfly2 glm attention",
                true,
            )?;
            cx.call(
                stated.token[3],
                calls::narrow(b.attn_out, state.branch.0, n * dim),
            )
            .map_err(what)?;
            reduce()?;
            mixer
                .leave(
                    &cx,
                    (self.streams, Deviceptr(b.reduced), self.coeffs_a),
                    (true, true),
                )
                .map_err(what)?;
            // FFN: the input through the attention's mix, the coefficients from the streams now.
            self.collapse(
                cuda,
                (self.coeffs_a.0, mixes, hc),
                tensors.ffn_mix.norm,
                b.normed,
                dim,
            )?;
            enter(&tensors.ffn_mix, self.coeffs_b)?;
            device.stated_ffn(
                (stated, state),
                &tensors.ffn,
                b,
                values.n_layers + index,
                n,
                share,
                true,
            )?;
            reduce()?;
            mixer
                .leave(
                    &cx,
                    (self.streams, Deviceptr(b.reduced), self.coeffs_b),
                    (true, true),
                )
                .map_err(what)?;
        }
        self.collapse(
            cuda,
            (self.coeffs_b.0, mixes, hc),
            self.final_norm,
            self.h.0,
            dim,
        )
    }

    /// One correction pass over the block: `[hidden_norm(h); embed_norm(embed(prev))]` (the
    /// hidden half on the first pass only), the SwiGLU and the attention (its context read of
    /// the last paired layer and the gated block read), their sum over the ranks added to h,
    /// the head over the corrected draft rows and the picks.
    #[allow(clippy::too_many_arguments)]
    fn correct(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        (stated, state): (&StatedDevice, &StatedRows),
        (lane, d, slot, row): (usize, usize, usize, usize),
        first: bool,
        share: Option<sparkflash_model::TpPlan>,
        exchange: (usize, usize),
    ) -> Result<(), String> {
        let cuda = device.cuda;
        let b = rows.b;
        let n = self.block;
        let dim = device.dim;
        let what = |error: BackendError| format!("dfly2 glm correction: {error}");
        let c = &self.correction;
        cuda.launch(
            self.kernels.cat_norm,
            (n as u32, 2, 1),
            (256, 1, 1),
            &[
                self.cat.0,
                dim as u64,
                u64::from(self.eps.to_bits()),
                if first { 3 } else { 2 },
                self.table.0,
                self.h.0,
                0,
                c.hidden_norm.0,
                0,
                self.chain.0,
                c.embed_norm.0,
            ],
        )?;
        let linear = |matrix: TiledMatrix, held: bool| TiledLinear {
            body: &stated.tiled,
            scratch: &state.scratch,
            matrix,
            exact: true,
            held,
            stage: None,
        };
        let cx = RowsCx::<TiledLinear<'_>>::new(cuda, n, share);
        // The SwiGLU, unclamped (the correction's limit is 0).
        let (gate, up, down) = (
            linear(c.mlp.gate, false),
            linear(c.mlp.up, false),
            linear(c.mlp.down, true),
        );
        cx.project(&gate, self.cat, state.gate, n).map_err(what)?;
        cx.project(&up, self.cat, state.up, n).map_err(what)?;
        cx.call(
            stated.token[1],
            calls::swiglu_held(state.gate.0, state.up.0, state.act.0, n * c.inter, 0.0),
        )
        .map_err(what)?;
        cx.project(&down, state.act, self.mlp_out, n)
            .map_err(what)?;
        // The attention: the latents of the block rows (cached nowhere), the context read through
        // the last paired layer's picks of the anchor's previous row, and the gated block read.
        let body = stated
            .absorbed
            .ok_or("dfly2 glm correction: no absorbed attention was opened")?;
        let scratch = state
            .absorbed
            .ok_or("dfly2 glm correction: no absorbed rows were carved")?;
        let pooled = state
            .pooled
            .ok_or("dfly2 glm correction: the rows carve no selection")?;
        let (q_a, kv_a, q_b, out) = (
            linear(c.attn.q_a, true),
            linear(c.attn.kv_a, true),
            linear(c.attn.q_b, true),
            linear(c.attn.out, true),
        );
        let weights = AbsorbedWeights {
            q_a: &q_a,
            kv_a: &kv_a,
            q_b: &q_b,
            out: &out,
            norms: c.attn.norms,
            kv_b: c.attn.kv_b,
            kv_b_bf16: None,
        };
        body.cache(
            &cx,
            &weights,
            &scratch,
            self.cat,
            (self.eps, stated.e4m3_latent, true),
        )
        .map_err(what)?;
        self.select(
            cuda,
            (slot, row, 2),
            (pooled.selected, pooled.count),
            d,
            false,
        )?;
        cx.project(&linear(c.block_gate, true), self.cat, self.gate_lin, n)
            .map_err(what)?;
        let (attention, _) = device.absorbed_segments(
            self.layers[2],
            &[Seg {
                lane,
                p0: d,
                n,
                row0: 0,
            }],
        )?;
        let heads = body.geometry_of().heads;
        let latent = body.geometry_of().latent;
        let block_read = |first: u64, len: u32| -> Result<(), BackendError> {
            cuda.launch(
                self.kernels.block_read,
                (heads as u32, len, 1),
                (256, 1, 1),
                &[
                    scratch.absorbed.0,
                    scratch.latent.0,
                    self.gate_lin.0,
                    c.gate_bias.0,
                    c.rel_bias.0,
                    c.sink.0,
                    scratch.mixed.0,
                    first,
                    n as u64,
                    latent as u64,
                    u64::from(self.score_div.to_bits()),
                ],
            )
            .map_err(|error| BackendError::new("dfly2 glm block read", error))
        };
        body.attend_with(
            &RowsCx::<TiledLinear<'_>>::new(cuda, n, share).with_segments(&attention),
            &weights,
            &scratch,
            (pooled.selected, pooled.count),
            state.branch,
            (stated.e4m3_latent, true, false),
            Some(&block_read),
        )
        .map_err(what)?;
        cx.call(
            self.kernels.token_add,
            calls::add(state.branch.0, self.mlp_out.0, n * dim),
        )
        .map_err(what)?;
        cx.call(
            stated.token[3],
            calls::narrow(b.attn_out, state.branch.0, n * dim),
        )
        .map_err(what)?;
        device.reduce_layer_rows(
            rows,
            "dfly2_glm_reduce",
            span(b.attn_out, n * dim * 2),
            span(b.reduced, n * dim * 2),
            n,
        )?;
        cuda.launch(
            self.kernels.add,
            ((n * dim).div_ceil(256).min(1024) as u32, 1, 1),
            (256, 1, 1),
            &[self.h.0, b.reduced, self.corrected.0, (n * dim) as u64],
        )?;
        self.head_pick(device, rows, self.corrected, exchange)
    }

    /// One block's drafts: the fusion, the draft layers, the uncorrected head's picks, then the
    /// correction passes until the first `k` drafts are the chain's (or `more` stops them).
    fn draft_block(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        block: &DraftBlock,
        k: usize,
        exchange: (usize, usize),
        more: KeepDrafting<'_>,
    ) -> Result<Drafts, String> {
        let started = std::time::Instant::now();
        let cuda = device.cuda;
        let n = self.block;
        let drafts = n - 1;
        let d = block.d;
        let dim = device.dim;
        if k == 0 || k > drafts || d + n > device.max_positions {
            return Err(format!(
                "dfly2 glm: a block at {d} with {k} drafts is outside the run or the block's \
                 {drafts} drafts"
            ));
        }
        let stated = device
            .stated
            .as_ref()
            .ok_or("dfly2 glm: no stated device")?;
        let state = rows.stated.as_ref().ok_or("dfly2 glm: no stated rows")?;
        let share = device.stated_share()?;
        let slot = self.slot(device, block.lane)?;
        let row = self.holds(slot, d).ok_or_else(|| {
            format!(
                "dfly2 glm: lane {slot} keeps no row before position {d}; its step must be a \
                 plain one"
            )
        })?;
        let (inv_t, seed) = block.sampler.draft_noise();
        let params: Vec<u8> = [
            inv_t as u32,
            seed as u32,
            (seed >> 32) as u32,
            (d + 1) as u32,
            block.anchor,
        ]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
        self.params.write_at(0, &params)?;
        // The fusion: [enorm(embed(anchor)); hnorm(h)] through eh_proj, gated into row 0.
        let hidden = self.lane_hidden.offset((slot * SEED_ROWS + row) * dim * 4);
        cuda.launch(
            self.kernels.cat_norm,
            (1, 2, 1),
            (256, 1, 1),
            &[
                self.fuse_cat.0,
                dim as u64,
                u64::from(self.eps.to_bits()),
                3,
                self.table.0,
                0,
                self.params.device().0 + 16,
                self.fusion.enorm.0,
                hidden.0,
                0,
                self.fusion.hnorm.0,
            ],
        )?;
        RowsCx::<TiledLinear<'_>>::new(cuda, 1, share)
            .project(
                &TiledLinear {
                    body: &stated.tiled,
                    scratch: &state.scratch,
                    matrix: self.fusion.eh,
                    exact: true,
                    held: true,
                    stage: None,
                },
                self.fuse_cat,
                self.fused,
                1,
            )
            .map_err(|error| format!("dfly2 glm fusion: {error}"))?;
        let hc = stated.residual.manifold("dfly2 glm")?.geometry_of().hc_mult;
        cuda.launch(
            self.kernels.block_in,
            (dim.div_ceil(256) as u32, n as u32, 1),
            (256, 1, 1),
            &[
                self.params.device().0,
                u64::from(self.mask_id),
                self.table.0,
                self.fusion.gate.0,
                self.fused.0,
                self.discard.0,
                self.streams.0,
                self.chain.0,
                hc as u64,
                dim as u64,
            ],
        )?;
        let at = (block.lane, d, slot, row);
        self.layers_forward(device, rows, (stated, state), at, share)?;
        // The uncorrected head's drafts start the iteration.
        self.head_pick(device, rows, self.h, exchange)?;
        let mut words = [0u32; CHAIN_WORDS];
        let mut passes = 0u64;
        let mut first_read = None;
        let mut handed = k;
        for pass in 0..drafts {
            self.copy(
                cuda,
                self.chain.0 + 8,
                self.chain.0 + (CHAIN_USED * 4) as u64,
                drafts,
            )?;
            self.correct(
                device,
                rows,
                (stated, state),
                at,
                pass == 0,
                share,
                exchange,
            )?;
            passes += 1;
            let mut bytes = [0u8; CHAIN_WORDS * 4];
            cuda.copy_dtoh(&mut bytes, &self.chain)?;
            for (word, chunk) in words.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *word = u32::from_le_bytes(*chunk);
            }
            first_read.get_or_insert_with(std::time::Instant::now);
            // Draft i is exact once the drafts before it were the pass's inputs.
            let exact = 1
                + (0..drafts - 1)
                    .take_while(|&i| words[CHAIN_USED + i] == words[2 + i])
                    .count();
            if exact >= k {
                break;
            }
            if let Some(keep) = more {
                let probs: Vec<f32> = words[CHAIN_PROBS..CHAIN_PROBS + exact]
                    .iter()
                    .map(|&bits| f32::from_bits(bits))
                    .collect();
                if !keep(&probs) {
                    handed = exact;
                    break;
                }
            }
        }
        let ended = std::time::Instant::now();
        let first = first_read.unwrap_or(ended);
        let mut tally = self.tally.get();
        tally.blocks += 1;
        tally.passes += passes;
        tally.drafts += handed as u64;
        tally.stopped += u64::from(handed < k);
        tally.first_ms += (first - started).as_secs_f64() * 1e3;
        tally.later_ms += (ended - first).as_secs_f64() * 1e3;
        self.tally.set(tally);
        if tally.blocks.is_multiple_of(256) && exchange.1 == 0 {
            let blocks = tally.blocks as f64;
            eprintln!(
                "dfly2 glm: {} blocks, {:.2} correction passes and {:.2} drafts a block ({:.1}% \
                 ended by the depth rule), {:.2} ms to the first pass's read, {:.2} ms a later \
                 pass",
                tally.blocks,
                tally.passes as f64 / blocks,
                tally.drafts as f64 / blocks,
                100.0 * tally.stopped as f64 / blocks,
                tally.first_ms / blocks,
                tally.later_ms / (tally.passes - tally.blocks).max(1) as f64,
            );
        }
        Ok((
            words[2..2 + handed].to_vec(),
            words[CHAIN_PROBS..CHAIN_PROBS + handed]
                .iter()
                .map(|&bits| f32::from_bits(bits))
                .collect(),
        ))
    }

    pub(super) fn release(self, cuda: &Cuda) {
        let borrowed: Vec<&Deviceptr> = self.allocations.iter().collect();
        cuda.free_buffers(&borrowed);
        cuda.free_host_mapped(&self.params);
    }
}
