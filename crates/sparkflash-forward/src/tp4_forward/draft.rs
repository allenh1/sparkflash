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

//! The on-device DSpark drafter: the three `mtp.{s}` stages over a block of [`draft_block`] rows, the
//! shared head and the Markov head, all on the device and tensor-parallel like the backbone.
//!
//! Each stage is a decoder block with the backbone's tensor names and geometry, so it runs on the
//! multi-row step's kernels and buffers ([`RowsState`]): the same seams, GEMVs, rope, KV kernel,
//! output projection, rank-split shared expert and one-shot reduces. What differs is the drafter's
//! own (kernels/opt_draft_sm121.cu): the attention reads the stage's linear ring, which holds the
//! main rows' KV at their positions and the block's own rows at `d..d + draft_block`; the router and the
//! fused MoE are the top-3-of-128 instantiations; and the head adds the Markov bias one draft at a
//! time, each step's argmax feeding the next step's bias (forward/mtp.rs dspark_forward_observed).
//!
//! The drafter only has to draft well: its arithmetic follows the reference's operations but is not
//! held to the verify step's bit-exactness. The verify step alone decides what is emitted.
//!
//! Several sequences' blocks can share one pass ([DeviceLayer::draft_blocks]): their rows run back
//! to back through the stages, each block attending to its own lane's rings, and each Markov step
//! picks every sequence's draft at once. Every row's arithmetic is the one-block pass's, so a
//! sequence drafts the same ids either way; the pass reads the weights once for all of them.

use super::lanes::{NO_LANE, Seg};
use super::rows::{R_MAX, RowsState};
use super::*;
use crate::layer_device::DeviceSpan;
use sparkflash_kernels::cuda_driver::{HostMapped, Kernel, Module};
use sparkflash_kernels::dense_format::{
    DenseFormat, DenseGroups, DenseIo, DenseMatrix, DenseRows, RowForm,
};
use sparkflash_kernels::moe_routed_device::{
    OPT_MOE_DOWN_DEDUP_ARGS, OPT_MOE_GATE_UP_DEDUP_ARGS, OPT_MOE_PLAN_ARGS, plan_in_cta_from,
};
use sparkflash_kernels::mxfp8_gemv_launch::{OptArgs, OptKind, launch_opt};

/// Whether DSpark's D6 fusions run: the rank sum deferred into the post
/// (`opt_rows_mhc_post_partials_ranks` in place of `opt_sum_ranks_bf16` + `rows_post` +
/// `rows_seam`) and the shared expert's MXFP8 SwiGLU with an `fp8a` down.
///
/// **On by default.** The earlier `-31.2%` window (`/tmp/sf_d6/20261210T004336Z`) was caused by
/// the shared expert's down projection calling `Fp8aBf16o` into an `f32` `b.shared_out` buffer
/// instead of `launch_decode_mma_fp8a_f32o`. With that fixed (window
/// `/tmp/sf_d6/20261210T013627Z`, 4 ranks, 8 prompts, A/B/C/A/B/C): acceptance is identical
/// (`2.7434` vs `2.7434` on all 8 prompts, 8/8 byte-identical text) and throughput edges up
/// `79.47 -> 79.63 tok/s` (`+0.20%`, spread `0.01`). `SPARKFLASH_DRAFT_FUSE=0` turns both off.
/// D14a (opt-in): selective post-Markov BF16 `<a, head_weight>` rescoring inside Cauchy-Schwarz
/// Markov survivors paired with a 20-byte global `max_lb` exchange across TP=4 ranks so non-winning
/// ranks prune against Rank 0's true global lower bound (`SPARKFLASH_DRAFT_HEAD_FP4_POST_RESCORE=1`).
fn draft_fp4_post_rescore() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("SPARKFLASH_DRAFT_HEAD_FP4_POST_RESCORE").as_deref(),
            Ok("1") | Ok("on")
        )
    })
}

fn draft_fp4_rescore_k() -> usize {
    static RESCORE_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *RESCORE_K.get_or_init(|| {
        std::env::var("SPARKFLASH_DRAFT_HEAD_FP4_RESCORE_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64)
            .min(128)
    })
}

fn draft_fuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SPARKFLASH_DRAFT_FUSE").as_deref(),
            Ok("0") | Ok("off")
        )
    })
}
/// The draft block's row count, read at open from the plan's `dspark_block_size`.
pub(super) fn draft_block() -> usize {
    crate::plan::active_draft_block()
}
/// The most sequences one draft pass serves (opt_draft's OD_MAX_SEQS).
pub(super) const MAX_SEQS: usize = 16;
/// The most a pass serves through opt_draft_markov_seqs (OD_SIMT_SEQS), whose per-sequence state
/// in registers spills past eight.
const SIMT_SEQS: usize = 8;
/// The rows of a pass over [MAX_SEQS] blocks, read at open.
pub(super) fn draft_rows() -> usize {
    MAX_SEQS * draft_block()
}
/// The rows the FP4 head's rescore scratch holds: every row a head pass can score (a rows step's
/// R_MAX, or a full multi-lane pass).
fn rescore_rows() -> usize {
    draft_rows().max(R_MAX)
}
/// u32 words between two sequences' ids: `[block + 1]` ids, then `[block + 1]` f32 probabilities.
fn draft_ids_stride() -> usize {
    2 * (draft_block() + 1)
}
/// The pass parameters: `[MAX_SEQS]` anchors, then `[MAX_SEQS][inv_t bits, seed lo, seed hi, pos0]`.
const PARAM_WORDS: usize = 5 * MAX_SEQS;
/// The DSpark stages, read at open from the plan's `n_mtp_layers`.
fn stage_count() -> usize {
    crate::plan::n_mtp_layers()
}
/// The drafter's routed expert count and top-k, read at open from the plan.
fn draft_experts() -> usize {
    crate::plan::dspark_n_routed_experts()
}
fn draft_top_k() -> usize {
    crate::plan::dspark_n_activated_experts()
}
/// opt_moe_sm121.cu's OPT_MOE_PLAN_MAX, read from the instance entry that compiled the body.
fn moe_plan_max() -> usize {
    sparkflash_kernels::instances::capacities::OPT_MOE_SM121_PLAN_ROWS
}
/// opt_moe_sm121.cu's OptMoePlan (a count, then MOE_PLAN_MAX experts, one more start and
/// MOE_PLAN_MAX rows, u32).
fn moe_plan_bytes() -> usize {
    let rows = moe_plan_max();
    (1 + rows + (rows + 1) + rows) * 4
}
/// The tap width: the draft block's target layer count, read at open.
fn draft_taps() -> usize {
    crate::plan::tap_layers().len()
}
/// The head logits' blocks: one per GB10 SM (each strides over the vocabulary slice), so every SM
/// streams the head; the 32 chunks of the slice left a third of them idle.
const LOGITS_BLOCKS: u32 = 48;
/// The most rows one opt_draft_logits launch scores (its OD_LM_GROUP).
const LOGITS_GROUP: usize = 20;
/// The Markov head's rank, read at open from the plan.
fn markov_rank() -> usize {
    crate::plan::dspark_markov_rank()
}
/// The expert intermediate rows on this rank, read at open from the plan's width over the world.
pub(super) fn local_inter() -> usize {
    crate::plan::moe_inter_dim() / crate::plan::world()
}
/// The transport sequence range the draft argmax gathers use.
const DRAFT_GATHER_SEQ: u64 = u64::MAX - 0xD_0000;

/// Kernel handles for D2 Cauchy-Schwarz certified Markov shortlist & Jacobi collapse.
#[derive(Clone, Copy)]
pub(super) struct CsMarkovKernels {
    pub(super) norms: Kernel,
    pub(super) bound: Kernel,
    pub(super) mma: Kernel,
    pub(super) base_max: Kernel,
    pub(super) pick_jacobi_s0: Kernel,
    pub(super) pick_jacobi_wave: Kernel,
    pub(super) top2_cs: Option<Kernel>,
    pub(super) pick_top2: Option<Kernel>,
    pub(super) base_topk: Option<Kernel>,
    pub(super) pick_jacobi_s0_top2: Option<Kernel>,
    pub(super) pick_jacobi_wave_top2: Option<Kernel>,
}

/// Device buffers for D2 Cauchy-Schwarz certified Markov shortlist, Jacobi collapse, and D1 tree.
pub(super) struct CsMarkovState {
    pub(super) head_norm: u64,
    pub(super) embed_norm: u64,
    pub(super) chunk_b_val: u64,
    pub(super) chunk_b_arg: u64,
    pub(super) chunk_lb: u64,
    pub(super) extra_b_val: u64,
    pub(super) extra_b_arg: u64,
    pub(super) row_steps: u64,
    pub(super) tree_steps: u64,
    pub(super) row_tokens: u64,
    pub(super) step_params: u64,
    pub(super) extra_slots: u64,
    pub(super) jacobi_cand: u64,
    pub(super) top2_b1: u64,
    pub(super) top2_i1: u64,
    pub(super) top2_b2: u64,
    pub(super) top2_i2: u64,
    pub(super) top2_sum: u64,
    pub(super) top2_out_ids: u64,
    pub(super) top2_out_probs: u64,
    pub(super) status: HostMapped,
    pub(super) top2_valid: Cell<bool>,
}

/// One node in a D1 speculative token tree (parent index < self index strictly).
#[derive(Clone, Copy, Debug)]
pub(super) struct TreeNode {
    pub(super) token: u32,
    pub(super) parent: Option<usize>,
    pub(super) depth: usize,
    pub(super) joint_prob: f32,
}

/// Speculative token tree of up to 15 nodes sharing one m16 MMA verification tile.
#[derive(Clone, Debug)]
pub(super) struct TokenTree {
    pub(super) nodes: Vec<TreeNode>,
    /// Row `y`, offset `off = 0..=depth[y]`: node index at depth `off` along root-to-`y` branch.
    pub(super) anc: [u32; 256],
}

impl TokenTree {
    /// Builds `anc` from parent pointers of `nodes` (max 16 nodes).
    pub(super) fn from_nodes(nodes: Vec<TreeNode>) -> Self {
        let mut anc = [0u32; 256];
        for (y, _node) in nodes.iter().enumerate().take(16) {
            let mut cur = Some(y);
            while let Some(u) = cur {
                let d = nodes[u].depth;
                if d < 16 {
                    anc[y * 16 + d] = u as u32;
                }
                cur = nodes[u].parent;
            }
        }
        Self { nodes, anc }
    }

    pub(super) fn linear(anchor: u32, drafts: &[u32], probs: &[f32]) -> Self {
        let mut nodes = Vec::with_capacity(1 + drafts.len());
        nodes.push(TreeNode {
            token: anchor,
            parent: None,
            depth: 0,
            joint_prob: 1.0,
        });
        let mut joint = 1.0f32;
        for (i, &tok) in drafts.iter().enumerate() {
            joint *= probs.get(i).copied().unwrap_or(1.0);
            nodes.push(TreeNode {
                token: tok,
                parent: Some(i),
                depth: i + 1,
                joint_prob: joint,
            });
        }
        Self::from_nodes(nodes)
    }

    #[allow(dead_code)]
    pub(super) fn max_depth(&self) -> usize {
        self.nodes.iter().map(|n| n.depth).max().unwrap_or(0)
    }
}

pub(super) struct DraftKernels {
    pub(super) _modules: Vec<Module>,
    pub(super) taps: Kernel,
    pub(super) norm_quant: Kernel,
    /// The same body also writing the normed rows, for the dense format route; None on the
    /// released dense class.
    pub(super) norm_quant_normed: Option<Kernel>,
    pub(super) attn: Kernel,
    pub(super) logits: Kernel,
    pub(super) head_quant: Kernel,
    logits_fp8: Kernel,
    /// The head logits on the tensor cores over the E4M3 copy, and whether its rows go in as
    /// E4M3 codes (opt_mma_fp8_rowscale_f32o) rather than bf16 (opt_mma_bf16a_fp8row_f32o).
    pub(super) logits_mma: Option<(Kernel, bool)>,
    /// opt_draft_head_fp8t and opt_mma_head_fp8t_f32o: the E4M3 copy in 128-entry tiles and the
    /// head logits over it at every row count, opt_mma_bf16a_fp8row_f32o's bits at twice its rate
    /// (None in an older cubin, with SPARKFLASH_DRAFT_LOGITS_MMA set, or with
    /// SPARKFLASH_DRAFT_HEAD_TILED=0).
    pub(super) head_tiled: Option<(Kernel, Kernel)>,
    /// opt_draft_head_fp4t and opt_mma_head_fp4t_f32o: the head copy in MXFP4 instead of
    /// MXFP8 -- half the bytes a step streams -- with the same tiled MMA around it. DSpark's
    /// drafter is lossy-licenced, so a coarser code per 32-value block is allowed (None in an
    /// older cubin, or with SPARKFLASH_DRAFT_HEAD_FP4=0).
    pub(super) head_fp4: Option<(Kernel, Kernel)>,
    /// opt_mma_head_fp4t_m16_f32o: decode-specialised (tokens <= 16) register-decoded MXFP4 head.
    pub(super) head_fp4_m16: Option<Kernel>,
    /// Exact BF16 top-K rescoring after MXFP4 head screening: `(opt_draft_logits_topk, opt_draft_logits_rescore)`.
    pub(super) head_rescore: Option<(Kernel, Kernel)>,
    pub(super) markov: Kernel,
    pub(super) fold_prob: Kernel,
    pub(super) pick_prob: Kernel,
    pub(super) embed_blocks: Kernel,
    pub(super) markov_seqs: Kernel,
    pub(super) markov_fold_seqs_mma: Option<Kernel>,
    /// The sequences a pass takes: MAX_SEQS on the tensor-core Markov kernel, SIMT_SEQS on the
    /// warp-sum one, at most SPARKFLASH_DRAFT_SEQS.
    pub(super) pass_seqs: usize,
    pub(super) fold_seqs: Kernel,
    pub(super) pick_seqs: Kernel,
    pub(super) router: Kernel,
    pub(super) router_split: Option<[Kernel; 2]>,
    pub(super) gate_up: Kernel,
    pub(super) down: Kernel,
    /// opt_moe_gate_up_dedup_k3, opt_moe_down_dedup, opt_moe_combine_k3: the routed FFN reading
    /// each distinct expert once for all its rows, bit-identical to gate_up + down (None under
    /// SPARKFLASH_DRAFT_MOE_DEDUP=0).
    pub(super) dedup: Option<[Kernel; 3]>,
    pub(super) dedup_mma: Option<[Kernel; 2]>,
    /// opt_moe_plan_sm121: the hoisted grouping the dedup chain reads (None with [Self::dedup]).
    pub(super) plan: Option<Kernel>,
    pub(super) markov_cs: Option<CsMarkovKernels>,
}

/// One stage's resident operands: arena pointers (B12x weights and their scale grids), its expert
/// pointer table and its ring.
pub(super) struct Stage {
    pub(super) attn_seam: [u64; 4],
    pub(super) ffn_seam: [u64; 4],
    pub(super) wq_a: (u64, u64),
    pub(super) wkv: (u64, u64),
    pub(super) q_norm: u64,
    pub(super) wq_b: (u64, u64),
    pub(super) kv_norm: u64,
    pub(super) sink: u64,
    pub(super) wo_a: (u64, u64),
    pub(super) wo_b: (u64, u64),
    pub(super) gate: u64,
    pub(super) bias: u64,
    pub(super) shared: [(u64, u64); 3],
    /// `[gate, up, down][draft_experts()][weight, scales]`.
    pub(super) table: u64,
    /// The stage's index: its layer on the format route.
    pub(super) index: usize,
    pub(super) ring_codes: u64,
    pub(super) ring_scales: u64,
}

/// Where the draft block's anchor row comes from.
pub(super) enum AnchorRow<'a> {
    /// Its f32 embedding, gathered on the host.
    Host(&'a [f32]),
    /// Gathered on the device from the owners' shards of `embed` over the exchange.
    Device {
        embed: u64,
        exchange: (usize, usize),
    },
}

/// A block's drafts and the draft's softmax probability of each.
pub(super) type Drafts = (Vec<u32>, Vec<f32>);

/// Whether a drafter that drafts a token a pass drafts another after the chain's probabilities
/// so far: the verify's depth rule, asking for a draft only while it would verify every draft
/// drafted. `None` drafts the whole chain.
pub(super) type KeepDrafting<'a> = Option<&'a dyn Fn(&[f32]) -> bool>;

/// One sequence's block in a several-sequence pass ([DeviceLayer::draft_blocks]).
pub(super) struct DraftBlock {
    /// The sequence's lane: its rings.
    pub(super) lane: usize,
    /// The anchor's position, the row after the lane's last seeded one.
    pub(super) d: usize,
    pub(super) anchor: u32,
    pub(super) sampler: super::sample::Sampler,
}

/// The DSpark drafter's run-scope state.
pub(super) struct DSparkState {
    pub(super) kernels: DraftKernels,
    pub(super) stages: Vec<Stage>,
    pub(super) main_proj: (u64, u64),
    pub(super) main_norm: u64,
    pub(super) head_norm: u64,
    pub(super) markov_head_full: u64,
    pub(super) markov_head: u64,
    pub(super) markov_embed: u64,
    /// `[R_MAX][draft_taps()][dim]` f32: the rows' taps, written by the rows step's tap hook.
    pub(super) taps: u64,
    pub(super) main_x: u64,
    /// `[world][R_MAX][dim / world]` f32: each rank's columns of main_proj for the rows, exchanged
    /// (draft_seed's split form).
    pub(super) seed_slices: u64,
    pub(super) main_codes: u64,
    pub(super) main_scales: u64,
    pub(super) h_codes: u64,
    pub(super) h_scales: u64,
    /// The dedup chain's row grouping (opt_moe_sm121.cu's OptMoePlan) and its `[draft_rows() *
    /// draft_top_k()][dim]` f32 slot values.
    pub(super) moe_plan: u64,
    pub(super) slot_val: u64,
    pub(super) logits: u64,
    /// Per sequence of a pass (`draft_ids_stride()` words apart; the one-block pass uses the first):
    /// `[draft_block() + 1]` u32 ids (the anchor then the drafts), then `[draft_block() + 1]` f32: the draft's
    /// softmax probability of each draft (slot 0 unused).
    pub(super) ids: u64,
    /// A several-sequence pass's parameters (`PARAM_WORDS`), written before its launches: the last
    /// pass that read them is done (its drafts were read back).
    pub(super) params: HostMapped,
    /// A several-sequence pass's row table (`[draft_rows()]` {lane offset, position} u64 pairs, as
    /// opt_rows_kv reads it), written like `params`: the per-block launches then run once over
    /// every block.
    pub(super) row_tab: HostMapped,
    pub(super) block_max: u64,
    pub(super) block_arg: u64,
    pub(super) block_sum: u64,
    pub(super) value: u64,
    pub(super) index: u64,
    pub(super) ticket: u64,
    pub(super) fold_done: u64,
    /// The head slice as E4M3 codes and ue8m0 scales for the draft logits (half the bf16 head's
    /// bytes), filled from the verify head at the first draft; None under
    /// SPARKFLASH_DSPARK_HEAD_FP8=0. The verify keeps the bf16 head.
    head_fp8: Option<(u64, u64)>,
    head_fp8_ready: Cell<bool>,
    /// The same head slice in MXFP4: packed E2M1 nibbles (half the E4M3 copy's bytes) and one
    /// ue8m0 scale a 32-value block. `head_fp4` is (quantiser, tiled MMA); the two buffers are
    /// filled at the first draft when the kernels are present and the profile allows it.
    head_fp4: Option<(u64, u64)>,
    head_fp4_ready: Cell<bool>,
    /// `[rescore_rows()][128]` u32 candidate indices + `[rescore_rows()]` u32 counts for exact
    /// BF16 top-K rescoring.
    rescore_idx: u64,
    rescore_count: u64,
    /// Last BF16 LM head weight device address seen by `draft_head_logits` (for fused post-Markov
    /// BF16 rescoring inside `opt_draft_markov_cs_mma` / `opt_draft_markov_top2_cs`).
    head_weight_bf16: Cell<u64>,
    /// When set by `draft_head`, skips pre-Markov `opt_draft_logits_topk + rescore` because
    /// post-Markov BF16 rescoring runs directly inside `cs_mma` / `top2_cs`.
    skip_pre_rescore: Cell<bool>,
    /// The noise token's embedding row (f32), gathered once at open, and its device copy.
    pub(super) noise_row: Vec<f32>,
    pub(super) noise: u64,
    pub(super) ring_rows: usize,
    pub(super) allocations: Vec<Deviceptr>,
    pub(super) gathers: Cell<u64>,
    /// The stages' routed experts on the format route, when the release stores them in a format
    /// the released MXFP4 bodies do not read (one route layer a stage).
    pub(super) routed_format: Option<sparkflash_kernels::routed_format::RoutedFormatDevice>,
    /// The stages' dense projections (attention, shared expert, main_proj) on the dense format
    /// route, when the release stores the dense class in a format the released MXFP8 bodies do
    /// not read.
    pub(super) dense: Option<sparkflash_kernels::dense_format::DenseFormat>,
    /// The stages' dense weights are BF16 whatever the plan's dense class is (the DFly2 release's
    /// own class): the grouped wo_a's group stride is two bytes a value and it has no scales.
    dense_bf16: bool,
    /// The DFly2 drafter's read of the target's caches and its correction
    /// (docs/models/ds41-dfly2-b6.md): its stages are paired with target layers whose window and
    /// selected keys they attend to instead of rings of their own.
    pub(super) dfly2: Option<Box<super::dfly2::Dfly2Read>>,
    pub(super) cs_markov: Option<CsMarkovState>,
}

impl DSparkState {
    /// Resolves the three stages' operands from the arena, retiles main_proj for the GEMV, carves
    /// the drafter's buffers and the stage rings, and loads opt_draft / the top-3 router and MoE.
    ///
    /// # Errors
    /// A missing tensor or kernel, or a load or allocation failure.
    pub(super) fn open(
        device: &DeviceLayer<'_>,
        arena: &sparkflash_device::arena::ResidentArena,
        kernel_dir: &Path,
        noise_row: Vec<f32>,
        shared_head_fp8t: Option<(u64, u64)>,
    ) -> Result<Self, String> {
        let cuda = device.cuda;
        let dim = device.dim;
        // The dedup plan's row capacity is a kernel bound (OPT_MOE_PLAN_MAX). The block's routed
        // rows are the plan's block size times its top-k; a plan that does not fit is refused here
        // rather than by a compile-time literal.
        let routed_rows = draft_rows() * draft_top_k();
        if routed_rows > moe_plan_max() {
            return Err(format!(
                "draft: the block's {routed_rows} routed rows ({} sequences x block {} x top-{}) do not fit the dedup plan's {}",
                MAX_SEQS,
                draft_block(),
                draft_top_k(),
                moe_plan_max(),
            ));
        }
        let (kernels, route_combine) = load_draft_kernels(cuda, kernel_dir)?;
        let drafter = &sparkflash_model::active_profile().drafter;
        let dense_class = crate::plan::description().plan().dense_stored_format();

        let ptr = |name: String| -> Result<u64, String> {
            arena
                .device_ptr(&name)
                .map(|pointer| pointer.0)
                .ok_or_else(|| format!("draft: the arena holds no {name}"))
        };
        // An unscaled dense class (BF16) stores no scale plane beside its weights.
        let unscaled = crate::plan::description()
            .plan()
            .dense_stored_format()
            .is_unscaled();
        let pair = |base: String| -> Result<(u64, u64), String> {
            let weight = ptr(format!("{base}.weight"))?;
            let scales = if unscaled {
                0
            } else {
                ptr(format!("{base}.scale"))?
            };
            Ok((weight, scales))
        };
        let mut allocations = Vec::new();
        let mut total = 0usize;
        let mut alloc = |bytes: usize| -> Result<u64, String> {
            let pointer = cuda.alloc(bytes.max(4), &mut total)?;
            cuda.copy_htod(&pointer, &vec![0u8; bytes.max(4)])?;
            allocations.push(pointer);
            Ok(pointer.0)
        };
        // The stage rings' rows (what a lane lays out), and the rows of this state's own rings:
        // fewer when lanes hold every sequence's rings instead.
        let ring_rows = device.max_positions + draft_block() + 1;
        let own_rows = device.sequence_rows + draft_block() + 1;
        let latent = device.head_width as usize;
        let mut stages = Vec::with_capacity(stage_count());
        for stage in 0..stage_count() {
            let mut words = Vec::with_capacity(3 * draft_experts() * 2);
            for leaf in ["w1", "w3", "w2"] {
                for expert in 0..draft_experts() {
                    // A routed expert keeps its own plane whatever the dense class is.
                    let base =
                        crate::plan::mtp_prefix(stage, &format!("ffn.experts.{expert}.{leaf}"))
                            .to_owned();
                    let (weight, scales) = (
                        ptr(format!("{base}.weight"))?,
                        ptr(format!("{base}.scale"))?,
                    );
                    words.push(weight);
                    words.push(scales);
                }
            }
            let table_bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            let table = alloc(table_bytes.len())?;
            cuda.copy_htod(&Deviceptr(table), &table_bytes)?;
            stages.push(Stage {
                attn_seam: [
                    ptr(crate::plan::mtp_claim(stage, "hc_attn_fn").to_owned())?,
                    ptr(crate::plan::mtp_claim(stage, "hc_attn_base").to_owned())?,
                    ptr(crate::plan::mtp_claim(stage, "hc_attn_scale").to_owned())?,
                    ptr(crate::plan::mtp_claim(stage, "attn_norm.weight").to_owned())?,
                ],
                ffn_seam: [
                    ptr(crate::plan::mtp_claim(stage, "hc_ffn_fn").to_owned())?,
                    ptr(crate::plan::mtp_claim(stage, "hc_ffn_base").to_owned())?,
                    ptr(crate::plan::mtp_claim(stage, "hc_ffn_scale").to_owned())?,
                    ptr(crate::plan::mtp_claim(stage, "ffn_norm.weight").to_owned())?,
                ],
                wq_a: pair(crate::plan::mtp_prefix(stage, "attn.wq_a").to_owned())?,
                wkv: pair(crate::plan::mtp_prefix(stage, "attn.wkv").to_owned())?,
                q_norm: ptr(crate::plan::mtp_claim(stage, "attn.q_norm.weight").to_owned())?,
                wq_b: pair(crate::plan::mtp_prefix(stage, "attn.wq_b").to_owned())?,
                kv_norm: ptr(crate::plan::mtp_claim(stage, "attn.kv_norm.weight").to_owned())?,
                sink: ptr(crate::plan::mtp_claim(stage, "attn.attn_sink").to_owned())?,
                wo_a: pair(crate::plan::mtp_prefix(stage, "attn.wo_a").to_owned())?,
                wo_b: pair(crate::plan::mtp_prefix(stage, "attn.wo_b").to_owned())?,
                gate: ptr(crate::plan::mtp_claim(stage, "ffn.gate.weight").to_owned())?,
                bias: ptr(crate::plan::mtp_claim(stage, "ffn.gate.bias").to_owned())?,
                shared: [
                    pair(crate::plan::mtp_prefix(stage, "ffn.shared_experts.w1").to_owned())?,
                    pair(crate::plan::mtp_prefix(stage, "ffn.shared_experts.w3").to_owned())?,
                    pair(crate::plan::mtp_prefix(stage, "ffn.shared_experts.w2").to_owned())?,
                ],
                table,
                index: stage,
                ring_codes: alloc(own_rows * latent)?,
                ring_scales: alloc(own_rows * latent / 32)?,
            });
        }

        let dense = if super::released_dense(dense_class) {
            None
        } else {
            Some(super::open_dense_format(
                cuda,
                kernel_dir,
                None,
                sparkflash_model::Part::Mtp,
                dense_class,
                "the drafter's stages",
            )?)
        };
        // main_proj is stored row-major (it is replicated, not a B12x shard): tile it once here
        // for the B12x bodies; the dense format route reads it as stored.
        let (proj_codes, proj_scales) = pair("mtp.0.main_proj".to_owned())?;
        let inner = draft_taps() * dim;
        let main_proj_tiled = if dense.is_some() {
            proj_codes
        } else {
            let mut row_major = vec![0u8; dim * inner];
            cuda.copy_dtoh(&mut row_major, &Deviceptr(proj_codes))?;
            let tiled = sparkflash_device::arena::tile_b12x(&row_major, dim, inner)
                .map_err(|error| format!("draft: main_proj tiling: {error}"))?;
            drop(row_major);
            let main_proj_tiled = alloc(tiled.len())?;
            cuda.copy_htod(&Deviceptr(main_proj_tiled), &tiled)?;
            main_proj_tiled
        };

        let vocab = crate::plan::vocab_per_rank();
        let chunks = crate::tp4_tail::chunks_per_rank();
        // The Markov head, the head norm and the Markov embedding are the last DSpark stage's
        // tensors, as the host reference derives them; the stage is the plan's, not the released
        // model's three-stage index.
        let last = crate::plan::mtp_last_stage()?;
        let markov_head_full =
            ptr(crate::plan::mtp_claim(last, "markov_head.head.weight").to_owned())?;
        let markov_head = markov_head_full + (device.tp_rank * vocab * markov_rank() * 2) as u64;
        let (head_fp8, head_fp8_ready) = if let Some((codes, scales)) =
            shared_head_fp8t.filter(|_| drafter.head_fp8() && drafter.head_tiled())
        {
            (Some((codes, scales)), true)
        } else if drafter.head_fp8() {
            // Whole 128-entry tiles, for the tiled copy.
            let entries = vocab.next_multiple_of(128);
            (
                Some((alloc(entries * dim)?, alloc(entries * dim / 32)?)),
                false,
            )
        } else {
            (None, false)
        };
        // The MXFP4 copy is the drafter's own: 16 bytes a 32-value block where the E4M3 one is
        // 32, and the same scale grid (one ue8m0 a block). It is only carved when the kernels
        // are there, so a cubin without them costs nothing.
        let head_fp4 = if kernels.head_fp4.is_some() && head_fp8.is_some() {
            let entries = vocab.next_multiple_of(128);
            Some((alloc(entries * dim / 2)?, alloc(entries * dim / 32)?))
        } else {
            None
        };
        let (rescore_idx, rescore_count) = if head_fp4.is_some() && kernels.head_rescore.is_some() {
            (alloc(rescore_rows() * 128 * 4)?, alloc(rescore_rows() * 4)?)
        } else {
            (0, 0)
        };
        let routed_format = open_routed_format(device, arena, kernel_dir, route_combine)?;
        let markov_embed =
            ptr(crate::plan::mtp_claim(last, "markov_head.embed.weight").to_owned())?;
        let cs_markov = if let Some(cs) = kernels.markov_cs {
            let full_vocab = crate::plan::vocab();
            let head_norm = alloc(vocab * 4)?;
            let embed_norm = alloc(full_vocab * 4)?;
            let chunk_b_val = alloc(MAX_SEQS * chunks * 4)?;
            let chunk_b_arg = alloc(MAX_SEQS * chunks * 4)?;
            let chunk_lb = alloc(MAX_SEQS * chunks * 4)?;
            let extra_b_val = alloc(4 * chunks * 4)?;
            let extra_b_arg = alloc(4 * chunks * 4)?;
            let row_steps = alloc(MAX_SEQS * 4)?;
            let step_bytes: Vec<u8> = (0..MAX_SEQS as u32).flat_map(|s| s.to_le_bytes()).collect();
            cuda.copy_htod(&Deviceptr(row_steps), &step_bytes)?;
            let tree_steps = alloc(MAX_SEQS * 4)?;
            let row_tokens = alloc(MAX_SEQS * 4)?;
            let step_params = alloc(MAX_SEQS * 16)?;
            let extra_slots = alloc(MAX_SEQS * 20)?;
            let jacobi_cand = alloc(16 * (5 + 16 * 4) * 4)?;
            let top2_chunks = chunks.max(96);
            let top2_b1 = alloc(MAX_SEQS * top2_chunks * 4)?;
            let top2_i1 = alloc(MAX_SEQS * top2_chunks * 4)?;
            let top2_b2 = alloc(MAX_SEQS * top2_chunks * 4)?;
            let top2_i2 = alloc(MAX_SEQS * top2_chunks * 4)?;
            let top2_sum = alloc(MAX_SEQS * top2_chunks * 4)?;
            let top2_out_ids = alloc(MAX_SEQS * 8)?;
            let top2_out_probs = alloc(MAX_SEQS * 8)?;
            let status = cuda.alloc_host_mapped(16, &mut 0)?;
            // Precompute exact L2 row norms of markov_head and markov_embed once at open with a
            // 1.001x + 1e-3 guard so BF16/FP32 rounding never under-bounds Cauchy-Schwarz.
            let scale_bits = u64::from(1.001f32.to_bits());
            let eps_bits = u64::from(1e-3f32.to_bits());
            cuda.launch(
                cs.norms,
                ((vocab.div_ceil(8)) as u32, 1, 1),
                (256, 1, 1),
                &[markov_head, head_norm, vocab as u64, scale_bits, eps_bits],
            )?;
            cuda.launch(
                cs.norms,
                ((full_vocab.div_ceil(8)) as u32, 1, 1),
                (256, 1, 1),
                &[
                    markov_embed,
                    embed_norm,
                    full_vocab as u64,
                    scale_bits,
                    eps_bits,
                ],
            )?;
            Some(CsMarkovState {
                head_norm,
                embed_norm,
                chunk_b_val,
                chunk_b_arg,
                chunk_lb,
                extra_b_val,
                extra_b_arg,
                row_steps,
                tree_steps,
                row_tokens,
                step_params,
                extra_slots,
                jacobi_cand,
                top2_b1,
                top2_i1,
                top2_b2,
                top2_i2,
                top2_sum,
                top2_out_ids,
                top2_out_probs,
                status,
                top2_valid: Cell::new(false),
            })
        } else {
            None
        };
        let r = R_MAX;
        Ok(Self {
            routed_format,
            dense,
            kernels,
            stages,
            main_proj: (main_proj_tiled, proj_scales),
            main_norm: ptr("mtp.0.main_norm.weight".to_owned())?,
            head_norm: ptr(crate::plan::mtp_claim(last, "norm.weight").to_owned())?,
            markov_head_full,
            markov_head,
            markov_embed,
            taps: alloc(r * draft_taps() * dim * 4)?,
            main_x: alloc(r * dim * 4)?,
            seed_slices: alloc(r * dim * 4)?,
            main_codes: alloc(r * dim)?,
            main_scales: alloc(r * dim / 32)?,
            h_codes: alloc(draft_rows() * draft_top_k() * local_inter())?,
            h_scales: alloc(draft_rows() * draft_top_k() * local_inter() / 32)?,
            moe_plan: alloc(moe_plan_bytes())?,
            slot_val: alloc(draft_rows() * draft_top_k() * dim * 4)?,
            logits: alloc(draft_rows() * vocab * 4)?,
            ids: alloc(MAX_SEQS * draft_ids_stride() * 4)?,
            params: cuda.alloc_host_mapped(PARAM_WORDS * 4, &mut 0)?,
            row_tab: cuda.alloc_host_mapped(draft_rows() * 16, &mut 0)?,
            block_max: alloc(MAX_SEQS * chunks * 4)?,
            block_arg: alloc(MAX_SEQS * chunks * 4)?,
            block_sum: alloc(MAX_SEQS * chunks * 4)?,
            value: alloc(4)?,
            index: alloc(4)?,
            ticket: alloc(4)?,
            fold_done: alloc(MAX_SEQS * 4)?,
            noise: {
                let bytes: Vec<u8> = noise_row.iter().flat_map(|v| v.to_le_bytes()).collect();
                let noise = alloc(bytes.len())?;
                cuda.copy_htod(&Deviceptr(noise), &bytes)?;
                noise
            },
            noise_row,
            ring_rows,
            allocations,
            head_fp8,
            head_fp8_ready: Cell::new(head_fp8_ready),
            head_fp4,
            head_fp4_ready: Cell::new(false),
            rescore_idx,
            rescore_count,
            head_weight_bf16: Cell::new(0),
            skip_pre_rescore: Cell::new(false),
            gathers: Cell::new(0),
            dense_bf16: false,
            dfly2: None,
            cs_markov,
        })
    }

    /// The DFly2 drafter's core: `stages` (resident BF16 projections, MXFP4 expert tables) on the
    /// decode-rows dense route, `head_norm` its final norm, `noise_row` the mask token's
    /// embedding, and its read of the target's caches. It keeps no rings (ring_rows 0).
    ///
    /// # Errors
    /// A missing kernel, or an allocation failure.
    pub(super) fn open_dfly2(
        device: &DeviceLayer<'_>,
        kernel_dir: &Path,
        stages: Vec<Stage>,
        head_norm: u64,
        noise_row: Vec<f32>,
        read: super::dfly2::Dfly2Read,
    ) -> Result<Self, String> {
        let cuda = device.cuda;
        let dim = device.dim;
        let (kernels, _) = load_draft_kernels(cuda, kernel_dir)?;
        let (rows_cubin, _sha) = cached_cubin(&kernel_dir.join(DenseFormat::ROWS_CUBIN))
            .map_err(|error| format!("dfly2: {error}"))?;
        let dense = DenseFormat::rows_only(cuda, &rows_cubin)?;
        let mut allocations = Vec::new();
        let mut total = 0usize;
        let mut alloc = |bytes: usize| -> Result<u64, String> {
            let pointer = cuda.alloc(bytes.max(4), &mut total)?;
            cuda.copy_htod(&pointer, &vec![0u8; bytes.max(4)])?;
            allocations.push(pointer);
            Ok(pointer.0)
        };
        let vocab = crate::plan::vocab_per_rank();
        let chunks = crate::tp4_tail::chunks_per_rank();
        let drafter = &sparkflash_model::active_profile().drafter;
        let head_fp8 = if drafter.head_fp8() {
            let entries = vocab.next_multiple_of(128);
            Some((alloc(entries * dim)?, alloc(entries * dim / 32)?))
        } else {
            None
        };
        Ok(Self {
            routed_format: None,
            dense: Some(dense),
            kernels,
            stages,
            main_proj: (0, 0),
            main_norm: 0,
            head_norm,
            markov_head_full: 0,
            markov_head: 0,
            markov_embed: 0,
            taps: alloc(4)?,
            main_x: alloc(4)?,
            seed_slices: alloc(4)?,
            main_codes: alloc(4)?,
            main_scales: alloc(4)?,
            h_codes: alloc(draft_rows() * draft_top_k() * local_inter())?,
            h_scales: alloc(draft_rows() * draft_top_k() * local_inter() / 32)?,
            moe_plan: alloc(moe_plan_bytes())?,
            slot_val: alloc(draft_rows() * draft_top_k() * dim * 4)?,
            logits: alloc(draft_rows() * vocab * 4)?,
            ids: alloc(MAX_SEQS * draft_ids_stride() * 4)?,
            params: cuda.alloc_host_mapped(PARAM_WORDS * 4, &mut 0)?,
            row_tab: cuda.alloc_host_mapped(draft_rows() * 16, &mut 0)?,
            block_max: alloc(MAX_SEQS * chunks * 4)?,
            block_arg: alloc(MAX_SEQS * chunks * 4)?,
            block_sum: alloc(MAX_SEQS * chunks * 4)?,
            value: alloc(4)?,
            index: alloc(4)?,
            ticket: alloc(4)?,
            fold_done: alloc(MAX_SEQS * 4)?,
            noise: {
                let bytes: Vec<u8> = noise_row.iter().flat_map(|v| v.to_le_bytes()).collect();
                let noise = alloc(bytes.len())?;
                cuda.copy_htod(&Deviceptr(noise), &bytes)?;
                noise
            },
            noise_row,
            ring_rows: 0,
            allocations,
            head_fp8,
            head_fp8_ready: Cell::new(false),
            head_fp4: None,
            head_fp4_ready: Cell::new(false),
            rescore_idx: 0,
            rescore_count: 0,
            head_weight_bf16: Cell::new(0),
            skip_pre_rescore: Cell::new(false),
            gathers: Cell::new(0),
            dense_bf16: true,
            dfly2: Some(Box::new(read)),
            cs_markov: None,
        })
    }

    /// The most sequences one [DeviceLayer::draft_blocks] pass takes.
    pub(super) fn pass_seqs(&self) -> usize {
        self.kernels.pass_seqs
    }

    /// The stage rings' rows (slot = position): the lanes lay theirs out with as many.
    pub(super) fn ring_rows(&self) -> usize {
        self.ring_rows
    }

    /// `[draft_block() + 1]` u32: the draft's ids, the anchor then the k drafts.
    pub(super) fn ids(&self) -> u64 {
        self.dfly2
            .as_ref()
            .map_or(self.ids, |read| read.verify_ids())
    }

    /// The tap kernel and buffer the rows step's hook writes.
    pub(super) fn tap_sink(&self) -> (Kernel, u64) {
        (self.kernels.taps, self.taps)
    }

    /// Frees the drafter's buffers (the modules drop with the state).
    pub(super) fn release(self, cuda: &Cuda) {
        if let Some(route) = self.routed_format {
            route.release(cuda);
        }
        if let Some(read) = self.dfly2 {
            read.release(cuda);
        }
        let borrowed: Vec<&Deviceptr> = self.allocations.iter().collect();
        cuda.free_buffers(&borrowed);
        cuda.free_host_mapped(&self.params);
        cuda.free_host_mapped(&self.row_tab);
        if let Some(cs) = self.cs_markov {
            cuda.free_host_mapped(&cs.status);
        }
    }
}

/// The drafter's kernels from `kernel_dir` (DSpark's and the DFly2 core's alike), and the top-k
/// combine the routed format route sums its slots with (None on the released MXFP4 stages).
fn load_draft_kernels(
    cuda: &Cuda,
    kernel_dir: &Path,
) -> Result<(DraftKernels, Option<Kernel>), String> {
    let mut modules = Vec::new();
    let mut load = |file: &str, name: &'static str| -> Result<Kernel, String> {
        // A rows-family cubin moves to its twin set when the plan is of another width; the
        // draft's own cubins keep their names (they carry no compiled-in row stride).
        let stem = file.strip_suffix(".cubin").unwrap_or(file);
        let resolved = if crate::rows_family::STEMS.contains(&stem) {
            crate::rows_family::stem(stem)
        } else {
            stem.to_owned()
        };
        let (cubin, _sha) = cached_cubin(&kernel_dir.join(format!("{resolved}.cubin")))
            .map_err(|error| format!("draft: {error}"))?;
        let (module, kernel) = cuda.load_named(&cubin, name)?;
        modules.push(module);
        Ok(kernel)
    };
    let taps = load("opt_draft_sm121.cubin", "opt_draft_taps")?;
    let norm_quant = load("opt_draft_sm121.cubin", "opt_draft_norm_quant")?;
    // The stages' dense class: the released MXFP8 grid runs the B12x bodies, any other class
    // the dense format route the plan's Mtp instance claims entries for. That route reads the
    // normed rows unquantised, from the norm body's second entry in its own cubin, so the
    // released cubin keeps its bytes.
    let dense_class = crate::plan::description().plan().dense_stored_format();
    let norm_quant_normed = if super::released_dense(dense_class) {
        None
    } else {
        Some(load(
            "opt_draft_dense_sm121.cubin",
            "opt_draft_norm_quant_normed",
        )?)
    };
    let attn = load("opt_draft_sm121.cubin", "opt_draft_attn")?;
    let logits = load("opt_draft_sm121.cubin", "opt_draft_logits")?;
    let head_quant = load("opt_draft_sm121.cubin", "opt_draft_head_fp8")?;
    let logits_fp8 = load("opt_draft_sm121.cubin", "opt_draft_logits_fp8")?;
    let drafter = &sparkflash_model::active_profile().drafter;
    // The head logits on the tensor cores from the profile's row threshold
    // ([sparkflash_model::DrafterProfile::min_logits_rows]); [DraftLogitsKernel::Simt] is the
    // CUDA-core form at every row count, and [DraftLogitsKernel::Fp8] feeds the rows as E4M3
    // codes into the block-scaled MMA.
    let logits_mma = match drafter.logits_kernel() {
        sparkflash_model::DraftLogitsKernel::Simt => None,
        sparkflash_model::DraftLogitsKernel::Fp8 => Some((
            load("opt_mma_sm121.cubin", "opt_mma_fp8_rowscale_f32o")?,
            true,
        )),
        sparkflash_model::DraftLogitsKernel::Bf16 => Some((
            load("opt_mma_sm121.cubin", "opt_mma_bf16a_fp8row_f32o")?,
            false,
        )),
    };
    let head_tiled = if drafter.head_tiled() {
        load("opt_draft_sm121.cubin", "opt_draft_head_fp8t")
            .and_then(|quant| {
                Ok((
                    quant,
                    load("opt_mma_sm121.cubin", "opt_mma_head_fp8t_f32o")?,
                ))
            })
            .ok()
    } else {
        None
    };
    // The same head tiles in MXFP4: half the head's bytes a step, at the four-bit code per
    // 32-value block DSpark's lossy drafter licences.
    // On by default when the D14a top-K BF16 rescore kernels are present (`SPARKFLASH_DRAFT_HEAD_FP4=0`
    // disables; `=1` forces raw FP4 even on an older cubin). Two A/B/A windows on `.80` measured
    // 80.59 vs 79.94 tok/s (`+0.81%`, `8/8` parity) with `K=64` rescore (`20.4 us`) restoring
    // acceptance from `2.6176` to `2.7144`.
    let head_fp4_env = std::env::var("SPARKFLASH_DRAFT_HEAD_FP4").ok();
    let head_fp4_off = matches!(head_fp4_env.as_deref(), Some("0" | "off"));
    let head_fp4_force = matches!(head_fp4_env.as_deref(), Some("1" | "on"));
    let head_rescore = if head_tiled.is_some() && !head_fp4_off {
        load("opt_draft_sm121.cubin", "opt_draft_logits_topk")
            .and_then(|topk| {
                Ok((
                    topk,
                    load("opt_draft_sm121.cubin", "opt_draft_logits_rescore")?,
                ))
            })
            .ok()
    } else {
        None
    };
    let head_fp4 =
        if head_tiled.is_some() && !head_fp4_off && (head_rescore.is_some() || head_fp4_force) {
            load("opt_draft_sm121.cubin", "opt_draft_head_fp4t")
                .and_then(|quant| {
                    Ok((
                        quant,
                        load("opt_mma_sm121.cubin", "opt_mma_head_fp4t_f32o")?,
                    ))
                })
                .ok()
        } else {
            None
        };
    let head_fp4_m16 = if head_fp4.is_some() {
        load("opt_mma_sm121.cubin", "opt_mma_head_fp4t_m16_f32o").ok()
    } else {
        None
    };
    let head_rescore = head_rescore.filter(|_| head_fp4.is_some());
    let markov = load("opt_draft_sm121.cubin", "opt_draft_markov")?;
    let fold_prob = load("opt_draft_sm121.cubin", "opt_draft_fold_prob")?;
    let pick_prob = load("opt_draft_sm121.cubin", "opt_draft_pick_prob")?;
    let embed_blocks = load("opt_draft_sm121.cubin", "opt_draft_embed_blocks")?;
    // The Markov biases on the tensor cores, or a warp sum per sequence and entry, the
    // one-sequence kernel's bits, when the profile says not.
    let simt = !drafter.markov_mma();
    let (markov_seqs, markov_fold_seqs_mma, pass_seqs) = if simt {
        (
            load("opt_draft_sm121.cubin", "opt_draft_markov_seqs")?,
            None,
            SIMT_SEQS,
        )
    } else {
        let fold = if std::env::var("SPARKFLASH_DRAFT_MARKOV_FOLD").as_deref() == Ok("0") {
            None
        } else {
            load("opt_draft_sm121.cubin", "opt_draft_markov_fold_seqs_mma").ok()
        };
        (
            load("opt_draft_sm121.cubin", "opt_draft_markov_seqs_mma")?,
            fold,
            MAX_SEQS,
        )
    };
    let pass_seqs = drafter
        .seqs
        .map_or(pass_seqs, |seqs| seqs.clamp(1, pass_seqs));
    let fold_seqs = load("opt_draft_sm121.cubin", "opt_draft_fold_seqs")?;
    let pick_seqs = load("opt_draft_sm121.cubin", "opt_draft_pick_seqs")?;
    let router = load("opt_router_sm121.cubin", crate::plan::handles().mtp_router)?;
    let router_split = if crate::plan::handles().mtp_router == "opt_router_e128k3_sm121" {
        load("opt_router_sm121.cubin", "opt_router_stage1_e128_sm121")
            .and_then(|s1| {
                Ok([
                    s1,
                    load("opt_router_sm121.cubin", "opt_router_stage2_e128k3_sm121")?,
                ])
            })
            .ok()
    } else {
        None
    };
    let gate_up = load("opt_moe_sm121.cubin", crate::plan::handles().mtp_gate_up)?;
    let down = load(
        "opt_moe_sm121.cubin",
        crate::plan::handles().mtp_down_combine,
    )?;
    let (dedup, dedup_mma, plan) = if drafter.moe_dedup() {
        let dedup_mma =
            if crate::plan::handles().mtp_gate_up_dedup == "opt_moe_gate_up_dedup_k3_sm121" {
                load("opt_moe_sm121.cubin", "opt_moe_gate_up_dedup_k3_mma_sm121")
                    .and_then(|gu| {
                        Ok([
                            gu,
                            load("opt_moe_sm121.cubin", "opt_moe_down_dedup_mma_sm121")?,
                        ])
                    })
                    .ok()
            } else {
                None
            };
        (
            Some([
                load(
                    "opt_moe_sm121.cubin",
                    crate::plan::handles().mtp_gate_up_dedup,
                )?,
                load("opt_moe_sm121.cubin", crate::plan::handles().mtp_down_dedup)?,
                load("opt_moe_sm121.cubin", crate::plan::handles().mtp_combine)?,
            ]),
            dedup_mma,
            Some(load(
                "opt_moe_sm121.cubin",
                crate::plan::handles().mtp_plan,
            )?),
        )
    } else {
        (None, None, None)
    };
    // The format route sums its slots with the drafter's own top-k combine: the dedup chain's
    // when it runs, else loaded for the route alone (the released MXFP4 stages load none).
    let route_combine = if released_experts() {
        None
    } else if let Some([_, _, combine]) = dedup {
        Some(combine)
    } else {
        Some(load(
            "opt_moe_sm121.cubin",
            crate::plan::handles().mtp_combine,
        )?)
    };
    let markov_cs = load("opt_draft_sm121.cubin", "opt_draft_markov_norms")
        .and_then(|norms| {
            Ok(CsMarkovKernels {
                norms,
                bound: load("opt_draft_sm121.cubin", "opt_draft_markov_cs_bound")?,
                mma: load("opt_draft_sm121.cubin", "opt_draft_markov_cs_mma")?,
                base_max: load("opt_draft_sm121.cubin", "opt_draft_base_logits_max")?,
                pick_jacobi_s0: load("opt_draft_sm121.cubin", "opt_draft_pick_jacobi_s0")?,
                pick_jacobi_wave: load("opt_draft_sm121.cubin", "opt_draft_pick_jacobi_wave")?,
                top2_cs: load("opt_draft_sm121.cubin", "opt_draft_markov_top2_cs").ok(),
                pick_top2: load("opt_draft_sm121.cubin", "opt_draft_pick_top2").ok(),
                base_topk: load("opt_draft_sm121.cubin", "opt_draft_base_logits_topk").ok(),
                pick_jacobi_s0_top2: load("opt_draft_sm121.cubin", "opt_draft_pick_jacobi_s0_top2")
                    .ok(),
                pick_jacobi_wave_top2: load(
                    "opt_draft_sm121.cubin",
                    "opt_draft_pick_jacobi_wave_top2",
                )
                .ok(),
            })
        })
        .ok();
    let kernels = DraftKernels {
        _modules: modules,
        taps,
        norm_quant,
        norm_quant_normed,
        attn,
        logits,
        head_quant,
        logits_fp8,
        logits_mma,
        head_tiled,
        head_fp4,
        head_fp4_m16,
        head_rescore,
        markov,
        fold_prob,
        pick_prob,
        embed_blocks,
        markov_seqs,
        markov_fold_seqs_mma,
        pass_seqs,
        fold_seqs,
        pick_seqs,
        router,
        router_split,
        gate_up,
        down,
        dedup,
        dedup_mma,
        plan,
        markov_cs,
    };
    Ok((kernels, route_combine))
}

/// Active run-scope drafter state: DeepSeek's DSpark stages or a stated stack's drafter
/// (GLM's MTP layer or DFlash 2).
pub(super) enum DraftState {
    DSpark(Box<DSparkState>),
    Stated(Box<super::stated_draft::StatedDraftState>),
}

impl DraftState {
    pub(super) fn open(
        device: &DeviceLayer<'_>,
        arena: &sparkflash_device::arena::ResidentArena,
        kernel_dir: &Path,
        noise_row: Vec<f32>,
        shared_head_fp8t: Option<(u64, u64)>,
    ) -> Result<Self, String> {
        Ok(Self::DSpark(Box::new(DSparkState::open(
            device,
            arena,
            kernel_dir,
            noise_row,
            shared_head_fp8t,
        )?)))
    }

    /// The DFly2 drafter of release `dir` (docs/models/ds41-dfly2-b6.md).
    pub(super) fn open_dfly2(
        device: &DeviceLayer<'_>,
        kernel_dir: &Path,
        dir: &Path,
        target_config: Option<&Path>,
        target_norm: (u64, f32),
    ) -> Result<Self, String> {
        Ok(Self::DSpark(Box::new(super::dfly2::open(
            device,
            kernel_dir,
            dir,
            target_config,
            target_norm,
        )?)))
    }

    /// What drafts: the kind the ledger and the boot line name.
    pub(super) fn kind(&self) -> sparkflash_model::drafters::DraftKind {
        use sparkflash_model::drafters::DraftKind;
        match self {
            Self::DSpark(d) if d.dfly2.is_some() => DraftKind::Dfly2,
            Self::DSpark(_) => DraftKind::Dspark,
            Self::Stated(s) => s.kind(),
        }
    }

    /// The DFly2 drafter's selection tap (copy kernel, `[3][R_MAX][selected_stride]` u32
    /// buffer, the layers whose seam it runs before), for the decode rows state.
    pub(super) fn dfly2_sel_tap(&self) -> Option<(Kernel, u64, [usize; 3])> {
        match self {
            Self::DSpark(d) => d.dfly2.as_ref().map(|read| read.sel_tap()),
            Self::Stated(s) => s.dfly2_sel_tap(),
        }
    }

    /// Whether the drafter can draft the anchor at `pos` of the selected lane: DFly2 reads the
    /// target's row pos - 1, which a seed must have captured; the others always can.
    pub(super) fn ready(&self, lane: usize, pos: usize) -> bool {
        match self {
            Self::DSpark(d) => d.dfly2.as_ref().is_none_or(|read| read.ready(lane, pos)),
            Self::Stated(s) => s.ready(lane, pos),
        }
    }

    pub(super) fn open_stated(
        device: &DeviceLayer<'_>,
        (arena, rows): (&sparkflash_device::arena::ResidentArena, &RowsState),
        pick: &sparkflash_model::drafters::Pick,
        dflare: Option<(&std::path::Path, &sparkflash_ops::dflare::DflareConfig)>,
        max_rows: usize,
        kernel_dir: &std::path::Path,
    ) -> Result<Self, String> {
        Ok(Self::Stated(Box::new(
            super::stated_draft::StatedDraftState::open(
                device,
                (arena, rows),
                pick,
                dflare,
                max_rows,
                kernel_dir,
            )?,
        )))
    }

    /// A DFlare drafter's tap sink, which the walks fill.
    pub(super) fn dflare_tap(&self) -> Option<sparkflash_ops::dflare::TapSink> {
        match self {
            Self::DSpark(_) => None,
            Self::Stated(s) => s.dflare_tap(),
        }
    }

    /// A DFlare drafter's lane memory.
    pub(super) fn dflare_lane(&self) -> Option<super::stated_dflare::DflareLaneNeeds> {
        match self {
            Self::DSpark(_) => None,
            Self::Stated(s) => s.dflare_lane(),
        }
    }

    pub(super) fn pass_seqs(&self) -> usize {
        match self {
            Self::DSpark(d) if d.dfly2.is_some() => 1,
            Self::DSpark(d) => d.pass_seqs(),
            Self::Stated(_) => MAX_SEQS,
        }
    }

    pub(super) fn ring_rows(&self) -> usize {
        match self {
            Self::DSpark(d) => d.ring_rows(),
            Self::Stated(_) => 0,
        }
    }

    pub(super) fn ids(&self) -> u64 {
        match self {
            Self::DSpark(d) => d.ids(),
            Self::Stated(s) => s.ids(),
        }
    }

    pub(super) fn tap_sink(&self) -> Option<(Kernel, u64)> {
        match self {
            Self::DSpark(d) if d.dfly2.is_some() => None,
            Self::DSpark(d) => Some(d.tap_sink()),
            Self::Stated(_) => None,
        }
    }

    pub(super) fn dflash_tap(&self) -> Option<(Kernel, Deviceptr, Vec<usize>, usize)> {
        match self {
            Self::DSpark(_) => None,
            Self::Stated(s) => s.dflash_tap(),
        }
    }

    pub(super) fn release(self, cuda: &Cuda) {
        match self {
            Self::DSpark(d) => d.release(cuda),
            Self::Stated(s) => s.release(cuda),
        }
    }
}

/// Whether the drafter's stages store their experts as the released MXFP4, which the released
/// bodies read (no format route).
fn released_experts() -> bool {
    crate::plan::description()
        .values()
        .expert_format()
        .same_arithmetic(sparkflash_model::format::StoredFormat::MXFP4_ROW_32)
}

/// The drafter's format route, when its stages' expert format is not the released MXFP4.
///
/// A stage's experts take the class's format (the ranges a joint declaration states are the
/// backbone's). The entries are the backbone's: the format's gate/up and down claimed on the MoE
/// part, the shared plan and SwiGLU, and the drafter's own top-k combine, which sums slot
/// partials as the route lays them out.
fn open_routed_format(
    device: &DeviceLayer<'_>,
    arena: &sparkflash_device::arena::ResidentArena,
    kernel_dir: &Path,
    combine: Option<Kernel>,
) -> Result<Option<sparkflash_kernels::routed_format::RoutedFormatDevice>, String> {
    use sparkflash_kernels::routed_format::{
        CUBIN, FormatEntries, RoutedFormatDevice, RoutedFormatGeometry, SWIGLU_CUBIN,
        SharedKernels, matrix_words,
    };
    let description = crate::plan::description();
    let format = description.values().expert_format();
    if released_experts() {
        return Ok(None);
    }
    let cuda = device.cuda;
    let what = format!(
        "draft: the stages store their experts as {}",
        format.describe()
    );
    let image = |file: &str| {
        cached_cubin(&kernel_dir.join(file))
            .map(|(cubin, _sha)| cubin)
            .map_err(|error| format!("{what}, which only the format route reads: {error}"))
    };
    let cubin = image(CUBIN)?;
    // The MoE part claims the format entries; any backbone block's instance names them.
    let entry = |prefix: &str| -> Result<&'static str, String> {
        (0..description.values().n_layers)
            .find_map(|block| {
                description
                    .symbol_decoding(Some(block), sparkflash_model::Part::Moe, prefix, format)
                    .ok()
            })
            .ok_or_else(|| format!("{what}: the plan claims no `{prefix}*` entry decoding it"))
    };
    let entries = FormatEntries::load(
        cuda,
        &cubin,
        entry("routed_format_gate_up_")?,
        entry("routed_format_down_")?,
    )
    .map_err(|error| format!("{what}: {error}"))?;
    let combine = combine
        .ok_or_else(|| format!("{what}: the drafter loaded no top-k combine for the route"))?;
    let shared = SharedKernels::load(
        cuda,
        &cubin,
        &image(SWIGLU_CUBIN)?,
        combine,
        sparkflash_model::active_profile().plan.block_threads(),
    )
    .map_err(|error| format!("{what}: {error}"))?;
    let ptr = |name: &str| -> Result<Deviceptr, String> {
        arena
            .device_ptr(name)
            .ok_or_else(|| format!("{what}: the arena holds no {name}"))
    };
    let wide = format.tensor_wide();
    let mut table = Vec::new();
    for stage in 0..stage_count() {
        for expert in 0..draft_experts() {
            for leaf in ["w1", "w3", "w2"] {
                let base = crate::plan::mtp_prefix(stage, &format!("ffn.experts.{expert}.{leaf}"))
                    .to_owned();
                let factor = match wide.leaves() {
                    None => 0.0,
                    Some(leaves) => {
                        let mut values = [0f32; 2];
                        for (value, leaf) in values.iter_mut().zip(leaves) {
                            let mut word = [0u8; 4];
                            cuda.copy_dtoh(&mut word, &ptr(&format!("{base}.{leaf}"))?)
                                .map_err(|error| format!("{what}: factor read: {error}"))?;
                            *value = f32::from_le_bytes(word);
                        }
                        wide.factor(values[0], values[1])
                    }
                };
                table.extend(matrix_words(
                    ptr(&format!("{base}.weight"))?,
                    ptr(&format!("{base}.scale"))?,
                    factor,
                ));
            }
        }
    }
    RoutedFormatDevice::open(
        cuda,
        RoutedFormatGeometry {
            dim: device.dim,
            local_inter: local_inter(),
            experts: draft_experts(),
            top_k: draft_top_k(),
        },
        shared,
        vec![Some(entries); stage_count()],
        &table,
        draft_rows(),
        device.swiglu_limit,
    )
    .map(Some)
}

pub(super) fn span(device: u64, len: usize) -> DeviceSpan {
    DeviceSpan::new(device, len)
}

/// The fewest head rows the tensor-core logits serve
/// ([sparkflash_model::DrafterProfile::min_logits_rows], 16 by default): below it, the
/// CUDA-core form, which one sequence's block reads faster.
fn logits_mma_rows() -> usize {
    sparkflash_model::active_profile().drafter.min_logits_rows()
}

/// [launch_opt] over the drafter's rows: up to [draft_rows()] stay on the GEMV, so a several-block
/// pass keeps each row's bits; a bulk seed's rows take the GEMMs.
fn draft_launch(cuda: &Cuda, kind: OptKind, args: &OptArgs) -> Result<(), String> {
    super::rows::launch_opt_rows(cuda, kind, args, draft_rows())
}

impl DeviceLayer<'_> {
    /// One Fp8a/Bf16o GEMV over `tokens` rows of a B12x weight.
    #[allow(clippy::too_many_arguments)]
    fn draft_gemv(
        &self,
        kind: OptKind,
        a: u64,
        a_scales: u64,
        w: (u64, u64),
        out: u64,
        cols: usize,
        inner: usize,
        tokens: usize,
    ) -> Result<(), String> {
        draft_launch(
            self.cuda,
            kind,
            &OptArgs {
                a,
                a_scales,
                w: w.0,
                ws: w.1,
                out,
                cols: cols as u32,
                inner: inner as u32,
                tokens: tokens as u32,
                a_tok_stride: inner as u64,
                out_tok_stride: cols as u64,
                groups: 1,
                a_grp_stride: 0,
                w_grp_stride: 0,
                s_grp_stride: 0,
                out_grp_stride: 0,
                k_stride_blocks: 0,
            },
        )
    }

    /// One drafter projection on the dense format route: `out = a @ W^T` over `n` rows of the
    /// stored (row-major) weight, in the reference's unquantised arithmetic.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_dense(
        &self,
        route: &DenseFormat,
        io: DenseIo,
        w: (u64, u64),
        (a, a_stride): (u64, usize),
        (out, out_stride): (u64, usize),
        (cols, inner): (usize, usize),
        n: usize,
        groups: DenseGroups,
    ) -> Result<(), String> {
        route.project(
            self.cuda,
            io,
            &DenseMatrix {
                weight: w.0,
                scales: w.1,
                cols,
                inner,
            },
            &DenseRows {
                a,
                a_stride,
                out,
                out_stride,
                tokens: n,
            },
            groups,
        )
    }

    /// The plain rope table pair (the MTP stages are window-only, compress ratio 0).
    fn draft_rope(&self) -> (u64, u64) {
        let span = self.buffers.workspace.rope_tables_plain;
        let table_bytes = self.max_positions * self.rope_pairs as usize * 4;
        (span.device, span.device + table_bytes as u64)
    }

    /// The stated drafter, whose own lane state may travel with a lane's
    /// ([super::stated_draft::StatedDraftState::kept]); a DSpark block keeps its rings in the
    /// lane's memory.
    pub(super) fn stated_draft(
        draft: &DraftState,
    ) -> Option<&super::stated_draft::StatedDraftState> {
        match draft {
            DraftState::DSpark(_) => None,
            DraftState::Stated(s) => Some(s),
        }
    }

    /// Lane `lane` took its positions from a state store: the drafter's own record of the lane
    /// is dropped, as an adoption from a lane with none drops it.
    pub(super) fn draft_forget(&self, draft: &DraftState, lane: usize) {
        match draft {
            DraftState::DSpark(d) => {
                if let Some(read) = d.dfly2.as_ref() {
                    read.forget(lane);
                }
            }
            DraftState::Stated(s) => s.forget_lane(lane),
        }
    }

    /// Writes rows p0..p0+n's window KV into every stage's ring: main_x = main_norm(main_proj(taps))
    /// (model.py:1128-1135), then each stage's wkv, kv_norm, rope and window round trip at the
    /// rows' own positions (dspark_seed_ring).
    /// The resume point a lane adopting `src`'s prefix (`shared` positions) at `start` can take
    /// with its drafter: DSpark's rings are the lane's memory, which the lane copy carries.
    pub(super) fn draft_adopt_start(
        &self,
        draft: &DraftState,
        src: usize,
        start: usize,
        shared: usize,
    ) -> usize {
        match draft {
            DraftState::DSpark(_) => start,
            DraftState::Stated(s) => s.adopt_start(src, start, shared),
        }
    }

    /// Carries the drafter's lane state from `src` to `own` for an adoption at `start`.
    pub(super) fn draft_adopt(
        &self,
        draft: &DraftState,
        own: usize,
        src: usize,
        start: usize,
    ) -> Result<(), String> {
        match draft {
            DraftState::DSpark(d) => {
                // DFly2's lane context is the target's row before the anchor, which the adopted
                // prefix does not carry: the lane's first step after it is a plain one.
                if let Some(read) = d.dfly2.as_ref() {
                    read.forget(own);
                }
                Ok(())
            }
            DraftState::Stated(s) => s.adopt(self, own, src, start),
        }
    }

    pub(super) fn draft_seed(
        &self,
        rows: &RowsState,
        draft: Option<&DraftState>,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        // A release without a drafter seeds nothing.
        let Some(draft) = draft else {
            return Ok(());
        };
        let draft = match draft {
            DraftState::DSpark(d) if d.dfly2.is_some() => return self.dfly2_seed(rows, d, p0, n),
            DraftState::DSpark(d) => &**d,
            DraftState::Stated(s) => return s.seed(self, rows, p0, n),
        };
        let b = rows.b;
        let dim = self.dim;
        if n == 0 || n > rows.cap || p0 + n > self.max_positions {
            return Err(format!(
                "draft seed: rows {p0}..{} are outside the run",
                p0 + n
            ));
        }
        // A split chunk's taps are its own rows' ([DeviceLayer::sp_rows]): this rank seeds those
        // rows, then every stage's ring entries of the chunk are gathered.
        let sp = self.sp_rows(rows, n);
        let (first, p0, n) = sp.map_or((0, p0, n), |sp| (sp.first, p0 + sp.first, sp.count));
        // The taps are the rows state's (a bulk state has its own), and a bulk chunk's main rows
        // use that state's per-layer scratch (free once the layers ran).
        let taps = rows.taps.as_ref().map_or(draft.taps, |(_, taps, _)| *taps)
            + (first * draft_taps() * dim * 4) as u64;
        let (main_x, main_codes, main_scales) = if rows.bulk.is_some() && n > R_MAX {
            (b.normed, b.act_codes, b.act_scales)
        } else {
            (draft.main_x, draft.main_codes, draft.main_scales)
        };
        // A decode step's rows split main_proj's columns over the ranks (each reads a quarter of
        // the 79 MB weight) and exchange the slices; a profile that turns the split off runs it
        // whole on every rank. The columns' arithmetic is the whole run's.
        let split = match (sp, self.device_exchange()) {
            (None, Some((world, rank)))
                if n <= R_MAX
                    && dim.is_multiple_of(32 * world)
                    && sparkflash_model::active_profile().drafter.seed_split() =>
            {
                Some((world, rank))
            }
            _ => None,
        };
        let (cols, first_tile, out, out_stride) = match split {
            Some((world, rank)) => {
                let chunk = dim / world;
                (
                    chunk,
                    rank * chunk / 32,
                    draft.seed_slices + (rank * n * chunk * 4) as u64,
                    chunk,
                )
            }
            None => (dim, 0, main_x, dim),
        };
        let inner = draft_taps() * dim;
        if let Some(route) = draft.dense.as_ref() {
            // The stored weight is row-major: a rank's columns start `first column` rows in, and
            // its scale rows `first column / block` grid rows in.
            let format = crate::plan::description().plan().dense_stored_format();
            let first_col = first_tile * 32;
            let block = format.block().max(1);
            if split.is_some() && !first_col.is_multiple_of(block) {
                return Err(format!(
                    "draft main_proj: a rank's first column {first_col} is not on the {block}-wide \
                     scale grid of the dense class {}",
                    format.describe()
                ));
            }
            let weight =
                draft.main_proj.0 + (first_col * inner * format.values().bytes_per_value()) as u64;
            let scales = if format.is_unscaled() {
                0
            } else {
                draft.main_proj.1
                    + ((first_col / block) * inner.div_ceil(block) * format.scale_bytes()) as u64
            };
            self.draft_dense(
                route,
                DenseIo::new(RowForm::F32, RowForm::F32),
                (weight, scales),
                (taps, inner),
                (out, out_stride),
                (cols, inner),
                n,
                DenseGroups::ONE,
            )
            .map_err(|error| format!("draft main_proj: {error}"))?;
        } else {
            // The tiled weight: tile t's K-blocks at t * k_blocks * 1024 bytes, its scales at
            // t * k_blocks.
            let k_blocks = inner / 32;
            launch_opt(
                self.cuda,
                OptKind::F32aF32o,
                &OptArgs {
                    a: taps,
                    a_scales: 0,
                    w: draft.main_proj.0 + (first_tile * k_blocks * 1024) as u64,
                    ws: draft.main_proj.1 + (first_tile * k_blocks) as u64,
                    out,
                    cols: cols as u32,
                    inner: (draft_taps() * dim) as u32,
                    tokens: n as u32,
                    a_tok_stride: (draft_taps() * dim) as u64,
                    out_tok_stride: out_stride as u64,
                    groups: 1,
                    a_grp_stride: 0,
                    w_grp_stride: 0,
                    s_grp_stride: 0,
                    out_grp_stride: 0,
                    k_stride_blocks: 0,
                },
            )
            .map_err(|error| format!("draft main_proj: {error}"))?;
        }
        if let Some((world, rank)) = split {
            let chunk = dim / world;
            self.exchange_slots(
                draft.seed_slices,
                n * chunk * 2,
                rank,
                "draft seed exchange",
            )?;
            let vecs = (chunk * 4 / 16) as u32;
            self.cuda.launch(
                rows.kernels.rank_permute,
                ((world as u32 * n as u32 * vecs).div_ceil(256), 1, 1),
                (256, 1, 1),
                &[
                    draft.seed_slices,
                    main_x,
                    n as u64,
                    u64::from(vecs),
                    world as u64,
                    u64::from(vecs),
                    world as u64 * u64::from(vecs),
                ],
            )?;
        }
        let norm_args = [
            main_x,
            draft.main_norm,
            u64::from(self.eps.to_bits()),
            main_codes,
            main_scales,
            // The dense format route reads the normed rows unquantised: written in place.
            main_x,
        ];
        let (norm_kernel, norm_args) = match draft.kernels.norm_quant_normed {
            Some(normed) => (normed, &norm_args[..]),
            None => (draft.kernels.norm_quant, &norm_args[..5]),
        };
        self.cuda
            .launch(norm_kernel, (n as u32, 1, 1), (256, 1, 1), norm_args)?;
        let (cos, sin) = self.draft_rope();
        let latent = self.head_width as usize;
        let segs = self.step_segs(p0, n);
        // With the row table one kv launch writes every lane's rows (their stage rings sit at the
        // lanes' offsets, as the window rings do).
        let table = self.row_table(rows, &segs).filter(|_| sp.is_none());
        for (index, stage) in draft.stages.iter().enumerate() {
            if let Some(route) = draft.dense.as_ref() {
                self.draft_dense(
                    route,
                    DenseIo::new(RowForm::F32, RowForm::Bf16),
                    stage.wkv,
                    (main_x, dim),
                    (b.kv_latent, latent),
                    (latent, dim),
                    n,
                    DenseGroups::ONE,
                )
            } else {
                self.draft_gemv(
                    OptKind::Fp8aBf16o,
                    main_codes,
                    main_scales,
                    stage.wkv,
                    b.kv_latent,
                    latent,
                    dim,
                    n,
                )
            }
            .map_err(|error| format!("draft seed wkv: {error}"))?;
            if let (Some(table), Some(first)) = (table, segs.first()) {
                let ring = self.seg_draft_ring(stage, index, first);
                self.draft_kv(rows, draft, stage, ring, cos, sin, (0, first.p0, n), table)?;
                continue;
            }
            for seg in &segs {
                let ring = self.seg_draft_ring(stage, index, seg);
                self.draft_kv(
                    rows,
                    draft,
                    stage,
                    ring,
                    cos,
                    sin,
                    (seg.row0, seg.p0, seg.n),
                    0,
                )?;
                if let Some(sp) = sp {
                    // The chunk's slots from its first position, rank r's rows at block r
                    // (NCCL's in-place form); the last block's padding lands on slots past the
                    // chunk, which their own rows' seed writes before any draft reads them.
                    let start = seg.p0 - first;
                    for (base, row_bytes) in [(ring.0, latent), (ring.1, latent / 32)] {
                        let chunk = base + (start * row_bytes) as u64;
                        let mine = chunk + (first * row_bytes) as u64;
                        self.sp_seed_gather(rows, mine, chunk, sp.part * row_bytes / 2)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Stage `index`'s ring (codes, scales): the selected lane's when the run has lanes, else the
    /// drafter's own.
    fn stage_ring(&self, stage: &Stage, index: usize) -> (u64, u64) {
        self.draft_rings
            .as_ref()
            .and_then(|rings| rings.get(index).copied())
            .unwrap_or((stage.ring_codes, stage.ring_scales))
    }

    /// Stage `index`'s ring for the rows of `seg`: its lane's, or [Self::stage_ring] outside a
    /// multi-lane step.
    fn seg_draft_ring(&self, stage: &Stage, index: usize, seg: &super::lanes::Seg) -> (u64, u64) {
        match self.lanes.as_ref() {
            Some(lanes) if seg.lane != super::lanes::NO_LANE => {
                lanes.pointers(seg.lane).draft[index]
            }
            _ => self.stage_ring(stage, index),
        }
    }

    /// kv_norm, rope at p0.., the window round trip into `ring` (slot = position), over the step
    /// rows row0..row0+n; with a row table (else 0) each row's position and lane offset are its
    /// entry's.
    #[allow(clippy::too_many_arguments)]
    fn draft_kv(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        stage: &Stage,
        (ring_codes, ring_scales): (u64, u64),
        cos: u64,
        sin: u64,
        (row0, p0, n): (usize, usize, usize),
        table: u64,
    ) -> Result<(), String> {
        let b = rows.b;
        let row = (row0 * self.head_width as usize * 2) as u64;
        self.cuda.launch(
            rows.kernels.kv,
            (n as u32, 1, 1),
            (256, 1, 1),
            &[
                b.kv_latent + row,
                stage.kv_norm,
                u64::from(self.eps.to_bits()),
                cos,
                sin,
                b.kv_rotated + row,
                ring_codes,
                ring_scales,
                0,
                1,
                draft.ring_rows as u64,
                u64::from(self.head_width),
                u64::from(self.rope_head_dim),
                p0 as u64,
                table,
                u64::from(crate::plan::release_arithmetic()),
            ],
        )
    }

    /// Puts `id` in place of draft `at` of the block just drafted, in the ids its verify reads
    /// ([DraftState::ids]: the anchor, then the drafts). A stated drafter's block is written from
    /// the host, so one more id is too; a chain that writes its own on the device keeps them, and
    /// the answer is false.
    pub(super) fn replace_draft(
        &self,
        draft: &DraftState,
        at: usize,
        id: u32,
    ) -> Result<bool, String> {
        let DraftState::Stated(stated) = draft else {
            return Ok(false);
        };
        let slot = stated.ids() + ((at + 1) * std::mem::size_of::<u32>()) as u64;
        self.cuda.copy_htod(&Deviceptr(slot), &id.to_le_bytes())?;
        Ok(true)
    }

    /// One draft from the anchor `anchor` at position `d` (the row after the last seeded one):
    /// returns ids[1..=k], the drafts for positions d+1..=d+k, and the draft's softmax probability
    /// of each (1.0 on the host-gather path, which does not compute them). Under a sampling
    /// `sampler` each draft is a sample under the noise the verify head uses at its index.
    /// With `verify` rows (on the device path) the stream also embeds the verify's first `verify`
    /// rows, [anchor, drafts], right after the chain and before the host reads the drafts, so
    /// that exchange runs while the ranks are still in step rather than after the host's planning
    /// gap; the caller begins those rows with [Self::begin_rows_queued]. A drafter that drafts a
    /// token a pass stops early once `more` asks for no further draft ([KeepDrafting]); such a
    /// chain's length is known only after it ends, so it queues no verify rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_block(
        &self,
        rows: &RowsState,
        draft: &DraftState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        d: usize,
        anchor: u32,
        anchor_row: AnchorRow<'_>,
        k: usize,
        verify: usize,
        sampler: &super::sample::Sampler,
        more: KeepDrafting<'_>,
    ) -> Result<Drafts, String> {
        let b = rows.b;
        let dim = self.dim;
        let hc = self.hc_mult;
        if let DraftState::DSpark(state) = draft
            && state.dfly2.is_some()
        {
            let AnchorRow::Device { embed, exchange } = anchor_row else {
                return Err(
                    "dfly2: the drafter embeds its block on the device exchange \
                     (SPARKFLASH_DEVICE_GATHER)"
                        .to_owned(),
                );
            };
            return self.dfly2_block(
                rows,
                state,
                tail,
                (d, anchor),
                (embed, exchange),
                k,
                verify,
                sampler,
                more,
            );
        }
        let n = draft_block();
        if d + n > self.max_positions || k == 0 || k > draft_block() {
            return Err(format!(
                "draft: block at {d} with {k} drafts is outside the run"
            ));
        }
        if more.is_some() && verify > 0 {
            return Err(format!(
                "draft: a chain that may stop early queues no verify rows, not {verify}"
            ));
        }
        let verify_pair = match anchor_row {
            AnchorRow::Device { embed, exchange } if verify > 0 => Some((embed, verify, exchange)),
            _ => None,
        };
        let draft = match draft {
            DraftState::DSpark(d) => &**d,
            DraftState::Stated(s) => {
                let lane = self.lanes.as_ref().map_or(0, |l| l.selected);
                let block = DraftBlock {
                    lane,
                    d,
                    anchor,
                    sampler: *sampler,
                };
                let mut res = s.draft_blocks(self, rows, tail, transport, &[block], k, more)?;
                let (ids, probs) = res.pop().ok_or("stated draft: empty block result")?;
                // The verify reads [anchor, drafts] from DraftState::ids whether its rows are
                // queued here or begun by the step after the depth is chosen (an adaptive depth
                // queues none), so the ids are written on every block: a DSpark block's chain
                // writes its own on the device. Left unwritten, the verify ran its rows on stale
                // ids and every step rejected its drafts.
                let mut verify_ids = Vec::with_capacity(k + 1);
                verify_ids.push(anchor);
                verify_ids.extend_from_slice(&ids);
                let bytes: Vec<u8> = verify_ids.iter().flat_map(|id| id.to_le_bytes()).collect();
                self.cuda.copy_htod(&Deviceptr(s.ids()), &bytes)?;
                if let Some((embed, v_rows, exchange)) = verify_pair {
                    self.embed_rows_on_device(
                        rows,
                        embed,
                        s.ids(),
                        v_rows,
                        v_rows,
                        0,
                        exchange,
                        false,
                    )?;
                }
                return Ok((ids, probs));
            }
        };
        let verify = verify_pair.map(|(embed, v_rows, _)| (embed, v_rows));
        // The block's streams: [anchor, noise x 4], each copied over the hc axis; identity pre mix.
        match anchor_row {
            AnchorRow::Device { embed, exchange } => {
                self.cuda.launch(
                    rows.kernels.store,
                    (1, 1, 1),
                    (32, 1, 1),
                    &[draft.ids, u64::from(anchor)],
                )?;
                self.embed_rows_on_device(
                    rows,
                    embed,
                    draft.ids,
                    1,
                    n,
                    draft.noise,
                    exchange,
                    false,
                )?;
            }
            AnchorRow::Host(anchor_row) => {
                let mut stream = Vec::with_capacity(n * hc * dim * 4);
                let mut seed = Vec::with_capacity(n * hc * 4);
                for row in 0..n {
                    let source = if row == 0 {
                        anchor_row
                    } else {
                        &draft.noise_row
                    };
                    for _ in 0..hc {
                        for value in source {
                            stream.extend_from_slice(&value.to_le_bytes());
                        }
                    }
                    for copy in 0..hc {
                        seed.extend_from_slice(
                            &(if copy == 0 { 1.0f32 } else { 0.0 }).to_le_bytes(),
                        );
                    }
                }
                self.cuda.copy_htod(&Deviceptr(b.stream), &stream)?;
                self.cuda.copy_htod(&Deviceptr(b.pre_mix), &seed)?;
            }
        }
        self.draft_stages(
            rows,
            draft,
            &[Seg {
                lane: NO_LANE,
                p0: d,
                n,
                row0: 0,
            }],
        )?;
        self.draft_head(
            rows,
            draft,
            tail,
            transport,
            anchor,
            k,
            verify,
            (sampler, d + 1),
        )
    }

    /// [Self::draft_block] for several sequences in one pass (each its own lane, at most
    /// [MAX_SEQS], on the device exchange): block g is rows g * draft_block().., and each step of the Markov
    /// chain picks every block's draft. Every row's arithmetic is the one-block pass's, so each
    /// sequence's k drafts and probabilities are the ones it would draft alone.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_blocks(
        &self,
        rows: &RowsState,
        draft: &DraftState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        embed: u64,
        blocks: &[DraftBlock],
        k: usize,
    ) -> Result<Vec<Drafts>, String> {
        let draft = match draft {
            DraftState::DSpark(d) if d.dfly2.is_some() => {
                let exchange = self
                    .device_exchange()
                    .ok_or("dfly2: the drafter embeds its block on the device exchange")?;
                return blocks
                    .iter()
                    .map(|block| {
                        self.dfly2_block_lane(rows, d, tail, block, (embed, exchange), k, 0, None)
                    })
                    .collect();
            }
            DraftState::DSpark(d) => &**d,
            DraftState::Stated(s) => {
                if blocks.is_empty() {
                    return Ok(Vec::new());
                }
                if k == 0 || k > s.block_size() {
                    return Err(format!(
                        "stated draft: k={k} outside 1..={}",
                        s.block_size()
                    ));
                }
                return s.draft_blocks(self, rows, tail, transport, blocks, k, None);
            }
        };
        let b = rows.b;
        let dim = self.dim;
        let seqs = blocks.len();
        let (world, rank) = self
            .device_exchange()
            .ok_or("draft: several blocks need the device exchange")?;
        if seqs == 0
            || seqs > draft.pass_seqs()
            || k == 0
            || k > draft_block()
            || blocks
                .iter()
                .any(|block| block.d + draft_block() > self.max_positions)
        {
            return Err(format!(
                "draft: {seqs} blocks with {k} drafts are outside the pass or the run"
            ));
        }
        let vocab = crate::plan::vocab_per_rank();
        let chunks = crate::tp4_tail::chunks_per_rank();
        let mut words = [0u32; PARAM_WORDS];
        for (g, block) in blocks.iter().enumerate() {
            let (inv_t, seed) = block.sampler.draft_noise();
            words[g] = block.anchor;
            words[MAX_SEQS + 4 * g] = inv_t as u32;
            words[MAX_SEQS + 4 * g + 1] = seed as u32;
            words[MAX_SEQS + 4 * g + 2] = (seed >> 32) as u32;
            words[MAX_SEQS + 4 * g + 3] = (block.d + 1) as u32;
        }
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        draft.params.write_at(0, &bytes)?;
        let anchors = draft.params.device().0;
        let noise = anchors + (MAX_SEQS * 4) as u64;
        // The anchors' rows from this rank's whole table, or from their owners
        // (embed_rows_on_device over the anchors), then every block's streams: [anchor, noise x 4],
        // each copied over the hc axis; identity pre mix.
        let gather = match self.embed_table {
            Some(table) => table,
            None => {
                let gather = b.embed_gather;
                let count = seqs * dim;
                self.cuda.launch(
                    rows.kernels.embed_own,
                    (seqs as u32, 1, 1),
                    (256, 1, 1),
                    &[
                        embed,
                        anchors,
                        rank as u64,
                        vocab as u64,
                        gather + (rank * count * 2) as u64,
                    ],
                )?;
                self.exchange_slots(gather, count, rank, "draft embedding gather")?;
                gather
            }
        };
        self.cuda.launch(
            draft.kernels.embed_blocks,
            ((seqs * draft_block()) as u32, 1, 1),
            (256, 1, 1),
            &[
                gather,
                anchors,
                seqs as u64,
                draft_block() as u64,
                vocab as u64,
                draft.noise,
                b.stream,
                b.pre_mix,
                draft.ids,
                draft_ids_stride() as u64,
                u64::from(self.embed_table.is_some()),
            ],
        )?;
        let segs: Vec<Seg> = blocks
            .iter()
            .enumerate()
            .map(|(g, block)| Seg {
                lane: block.lane,
                p0: block.d,
                n: draft_block(),
                row0: g * draft_block(),
            })
            .collect();
        self.draft_stages(rows, draft, &segs)?;
        self.draft_logits(rows, draft, tail, (seqs, k, draft_block()))?;
        // [value, index, mass] per rank and block: 6 bf16 a block of the exchange.
        let slots = b.argmax_gather;
        for step in 0..k {
            if let Some(markov_fold) = draft.kernels.markov_fold_seqs_mma {
                self.cuda.launch(
                    markov_fold,
                    (chunks as u32, 1, 1),
                    (512, 1, 1),
                    &[
                        draft.logits,
                        draft.ids,
                        draft_ids_stride() as u64,
                        step as u64,
                        draft.markov_head,
                        draft.markov_embed,
                        draft.block_max,
                        draft.block_arg,
                        vocab as u64,
                        draft.block_sum,
                        noise,
                        seqs as u64,
                        k as u64,
                        (rank * vocab) as u64,
                        slots + (rank * seqs * 12) as u64,
                        draft.fold_done,
                    ],
                )?;
            } else {
                self.cuda.launch(
                    draft.kernels.markov_seqs,
                    (chunks as u32, 1, 1),
                    (512, 1, 1),
                    &[
                        draft.logits,
                        draft.ids,
                        draft_ids_stride() as u64,
                        step as u64,
                        draft.markov_head,
                        draft.markov_embed,
                        draft.block_max,
                        draft.block_arg,
                        vocab as u64,
                        draft.block_sum,
                        noise,
                        seqs as u64,
                        k as u64,
                        (rank * vocab) as u64,
                    ],
                )?;
                self.cuda.launch(
                    draft.kernels.fold_seqs,
                    (seqs as u32, 1, 1),
                    (32, 1, 1),
                    &[
                        draft.block_max,
                        draft.block_arg,
                        draft.block_sum,
                        chunks as u64,
                        slots + (rank * seqs * 12) as u64,
                    ],
                )?;
            }
            self.exchange_slots(slots, 6 * seqs, rank, "draft argmax gather")?;
            self.cuda.launch(
                draft.kernels.pick_seqs,
                (seqs as u32, 1, 1),
                (32, 1, 1),
                &[
                    slots,
                    world as u64,
                    vocab as u64,
                    seqs as u64,
                    draft.ids,
                    draft_ids_stride() as u64,
                    (draft_block() + 1) as u64,
                    step as u64,
                ],
            )?;
        }
        let mut bytes = vec![0u8; seqs * draft_ids_stride() * 4];
        self.cuda.copy_dtoh(&mut bytes, &Deviceptr(draft.ids))?;
        let word = |i: usize| {
            u32::from_le_bytes([
                bytes[4 * i],
                bytes[4 * i + 1],
                bytes[4 * i + 2],
                bytes[4 * i + 3],
            ])
        };
        Ok((0..seqs)
            .map(|g| {
                let base = g * draft_ids_stride();
                (
                    (1..=k).map(|i| word(base + i)).collect(),
                    (1..=k)
                        .map(|i| f32::from_bits(word(base + draft_block() + 1 + i)))
                        .collect(),
                )
            })
            .collect())
    }

    /// The pass's row table when `blocks` are several lanes' blocks of one size, back to back from
    /// row 0, whose stage rings all sit at the lane's offset from the first block's: each row's
    /// {lane offset, position} goes to `draft.row_tab`, which no launch still reads (the last pass
    /// that did was read back). None when the profile turns the table off.
    fn draft_row_table(&self, draft: &DSparkState, blocks: &[Seg]) -> Result<Option<u64>, String> {
        let off = !sparkflash_model::active_profile().drafter.build_row_table();
        let (Some(lanes), Some(first)) = (self.lanes.as_ref(), blocks.first()) else {
            return Ok(None);
        };
        if off
            || blocks.len() < 2
            || blocks.iter().map(|seg| seg.n).sum::<usize>() > draft_rows()
            || blocks
                .iter()
                .enumerate()
                .any(|(g, seg)| seg.lane == NO_LANE || seg.n != first.n || seg.row0 != g * first.n)
        {
            return Ok(None);
        }
        let base = lanes.pointers(first.lane).draft;
        let mut bytes = Vec::with_capacity(draft_rows() * 16);
        for seg in blocks {
            let rings = lanes.pointers(seg.lane).draft;
            let offset = rings[0].0.wrapping_sub(base[0].0);
            if rings
                .iter()
                .zip(&base)
                .any(|(&(codes, scales), &(c0, s0))| {
                    codes.wrapping_sub(c0) != offset || scales.wrapping_sub(s0) != offset
                })
            {
                return Ok(None);
            }
            for row in 0..seg.n {
                bytes.extend_from_slice(&offset.to_le_bytes());
                bytes.extend_from_slice(&((seg.p0 + row) as u64).to_le_bytes());
            }
        }
        draft.row_tab.write_at(0, &bytes)?;
        Ok(Some(draft.row_tab.device().0))
    }

    /// The three stages over the pass's rows: `blocks` are its blocks' segments, back to back from
    /// row 0, each at its own position and attending to its lane's rings (the selected rings for
    /// [NO_LANE]). Only rope, the KV round trip, the attention and inverse rope run per block, and
    /// with the pass's row table ([Self::draft_row_table]) once over every block.
    pub(super) fn draft_stages(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        blocks: &[Seg],
    ) -> Result<(), String> {
        let b = rows.b;
        let dim = self.dim;
        let hc = self.hc_mult;
        let n: usize = blocks.iter().map(|seg| seg.n).sum();
        let d = blocks.first().map_or(0, |seg| seg.p0);
        let (cos, sin) = self.draft_rope();
        let lora = rows_lora(self);
        let latent = self.head_width as usize;
        let q_cols = self.heads_per_rank as usize * latent;
        let (_, rope) = self.opt_rope.ok_or("draft: the opt rope is not loaded")?;
        let table = if draft.dfly2.is_some() {
            None
        } else {
            self.draft_row_table(draft, blocks)?
        };
        // D6: the fused post form needs the layer path's pieces, and it only exists for the
        // one-block (`n < 16`) rows a decode step drafts. Absent any of them the sequence below
        // is exactly the unfused one: the deferred reduce writes its output and rows_post_seam
        // falls back to rows_post + rows_seam.
        let fused_post = draft_fuse()
            && n < 16
            && rows.kernels.seam_split.is_some()
            && rows.kernels.post_partials_ranks.is_some()
            && rows.kernels.post_ranks.is_some();
        for (index, stage) in draft.stages.iter().enumerate() {
            // A stage boundary is one fused launch (the layer path's order: the FFN post and the
            // next attention seam, rows's `run_layer_attn_seam`). The previous stage left its
            // rank sum deferred, so this post spends no `opt_sum_ranks_bf16` and no round trip of
            // `moe_reduced`. `post[0]` is the residual that post would have read (the stream it
            // wrote in place), and the seam's HC rows land in that same stream.
            if index > 0 && fused_post {
                self.rows_post_seam(
                    rows,
                    n,
                    [b.stream, b.ffn_mix, b.moe_reduced],
                    b.stream,
                    b.pre_mix,
                    hc as u32,
                    stage.attn_seam,
                    b.attn_mix,
                    0,
                    b.normed,
                    b.act_codes,
                    b.act_scales,
                    0,
                    1,
                )?;
            } else {
                self.rows_seam(
                    rows,
                    n,
                    b.stream,
                    b.pre_mix,
                    hc as u32,
                    stage.attn_seam,
                    b.attn_mix,
                    0,
                    b.hc_rows,
                    b.normed,
                    b.act_codes,
                    b.act_scales,
                    0,
                    1,
                )?;
            }
            let dual_qkv_ran = if draft_fuse()
                && draft.dense.is_none()
                && n <= R_MAX
                && lora.is_multiple_of(32)
                && latent.is_multiple_of(32)
            {
                match sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_dual(
                    self.cuda,
                    n <= 16,
                    &sparkflash_kernels::mxfp8_gemv_launch::OptDualArgs {
                        a: b.act_codes,
                        a_scales: b.act_scales,
                        w0: stage.wq_a.0,
                        ws0: stage.wq_a.1,
                        out0: b.q_lora,
                        w1: stage.wkv.0,
                        ws1: stage.wkv.1,
                        out1: b.kv_latent,
                        cols0: lora as u32,
                        cols1: latent as u32,
                        inner: dim as u32,
                        tokens: n as u32,
                        a_tok_stride: dim as u64,
                    },
                ) {
                    Some(res) => {
                        res.map_err(|error| format!("draft [wq_a; wkv]: {error}"))?;
                        true
                    }
                    None => false,
                }
            } else {
                false
            };
            if !dual_qkv_ran {
                for (w, out, cols, what) in [
                    (stage.wq_a, b.q_lora, lora, "wq_a"),
                    (stage.wkv, b.kv_latent, latent, "wkv"),
                ] {
                    if let Some(route) = draft.dense.as_ref() {
                        self.draft_dense(
                            route,
                            DenseIo::new(RowForm::F32, RowForm::Bf16),
                            w,
                            (b.normed, dim),
                            (out, cols),
                            (cols, dim),
                            n,
                            DenseGroups::ONE,
                        )
                    } else {
                        self.draft_gemv(
                            OptKind::Fp8aBf16o,
                            b.act_codes,
                            b.act_scales,
                            w,
                            out,
                            cols,
                            dim,
                            n,
                        )
                    }
                    .map_err(|error| format!("draft {what}: {error}"))?;
                }
            }
            if draft_fuse()
                && draft.dense.is_none()
                && lora.is_multiple_of(32)
                && let Some(rmsnorm_quant) = rows.kernels.rmsnorm_quant
            {
                self.cuda.launch(
                    rmsnorm_quant,
                    (n as u32, 1, 1),
                    (256, 1, 1),
                    &[
                        b.q_lora,
                        stage.q_norm,
                        b.q_normed,
                        b.q_codes,
                        b.q_scales,
                        n as u64,
                        lora as u64,
                        u64::from(self.eps.to_bits()),
                    ],
                )?;
                self.draft_gemv(
                    OptKind::Fp8aBf16o,
                    b.q_codes,
                    b.q_scales,
                    stage.wq_b,
                    b.q,
                    q_cols,
                    lora,
                    n,
                )
                .map_err(|error| format!("draft wq_b: {error}"))?;
            } else {
                self.row_norm(
                    span(b.q_lora, n * lora * 2),
                    span(stage.q_norm, lora * 2),
                    span(b.q_normed, n * lora * 2),
                    n as u32,
                    lora as u32,
                    0,
                    d as u64,
                )?;
                if let Some(route) = draft.dense.as_ref() {
                    self.draft_dense(
                        route,
                        DenseIo::new(RowForm::Bf16, RowForm::Bf16),
                        stage.wq_b,
                        (b.q_normed, lora),
                        (b.q, q_cols),
                        (q_cols, lora),
                        n,
                        DenseGroups::ONE,
                    )
                } else {
                    rows.quantise_bf16(self.cuda, b.q_normed, b.q_codes, b.q_scales, lora, n)?;
                    self.draft_gemv(
                        OptKind::Fp8aBf16o,
                        b.q_codes,
                        b.q_scales,
                        stage.wq_b,
                        b.q,
                        q_cols,
                        lora,
                        n,
                    )
                }
                .map_err(|error| format!("draft wq_b: {error}"))?;
            }
            if let (Some(table), Some(first)) = (table, blocks.first()) {
                let ring = self.seg_draft_ring(stage, index, first);
                self.cuda.launch(
                    rope,
                    (self.heads_per_rank, n as u32, 1),
                    (32, 1, 1),
                    &[
                        b.q,
                        cos,
                        sin,
                        u64::from(self.head_width),
                        u64::from(self.rope_head_dim),
                        u64::from(self.heads_per_rank),
                        u64::from(self.rope_pairs),
                        table,
                    ],
                )?;
                self.draft_kv(rows, draft, stage, ring, cos, sin, (0, first.p0, n), table)?;
                self.cuda.launch(
                    draft.kernels.attn,
                    (self.heads_per_rank, n as u32, 1),
                    (256, 1, 1),
                    &[
                        b.q,
                        ring.0,
                        ring.1,
                        stage.sink,
                        b.attn_body,
                        first.p0 as u64,
                        table,
                        first.n as u64,
                    ],
                )?;
                self.cuda.launch(
                    rows.kernels.inv_rope,
                    (self.heads_per_rank, n as u32, 1),
                    (32, 1, 1),
                    &[
                        b.attn_body,
                        cos,
                        sin,
                        u64::from(self.head_width),
                        u64::from(self.rope_head_dim),
                        0,
                        table,
                        // the released o quantiser (the MTP block's Attention, D254: DeepSeek's five released BF16/fp8 boundaries)
                        u64::from(crate::plan::release_arithmetic()),
                    ],
                )?;
            } else {
                for seg in blocks {
                    if let Some(read) = draft.dfly2.as_deref() {
                        self.dfly2_stage_attn(rows, read, stage, index, seg)?;
                        continue;
                    }
                    let rows_at = (seg.row0 * q_cols * 2) as u64;
                    let pair_bytes = (self.rope_pairs as usize * 4 * seg.p0) as u64;
                    self.cuda.launch(
                        rope,
                        (self.heads_per_rank, seg.n as u32, 1),
                        (32, 1, 1),
                        &[
                            b.q + rows_at,
                            cos + pair_bytes,
                            sin + pair_bytes,
                            u64::from(self.head_width),
                            u64::from(self.rope_head_dim),
                            u64::from(self.heads_per_rank),
                            u64::from(self.rope_pairs),
                            0,
                        ],
                    )?;
                    let ring = self.seg_draft_ring(stage, index, seg);
                    self.draft_kv(
                        rows,
                        draft,
                        stage,
                        ring,
                        cos,
                        sin,
                        (seg.row0, seg.p0, seg.n),
                        0,
                    )?;
                    self.cuda.launch(
                        draft.kernels.attn,
                        (self.heads_per_rank, seg.n as u32, 1),
                        (256, 1, 1),
                        &[
                            b.q + rows_at,
                            ring.0,
                            ring.1,
                            stage.sink,
                            b.attn_body + rows_at,
                            seg.p0 as u64,
                            0,
                            0,
                        ],
                    )?;
                    self.cuda.launch(
                        rows.kernels.inv_rope,
                        (self.heads_per_rank, seg.n as u32, 1),
                        (32, 1, 1),
                        &[
                            b.attn_body + rows_at,
                            cos,
                            sin,
                            u64::from(self.head_width),
                            u64::from(self.rope_head_dim),
                            seg.p0 as u64,
                            0,
                            // the released o quantiser (the MTP block's Attention, D254: DeepSeek's five released BF16/fp8 boundaries)
                            u64::from(crate::plan::release_arithmetic()),
                        ],
                    )?;
                }
            }
            self.draft_output(rows, draft, stage, n)?;
            // D6: one fused post instead of `opt_sum_ranks_bf16` then `rows_post` then
            // `rows_seam`. The rank sum is left deferred and the post consumes it
            // (opt_rows_mhc_post_partials_ranks), so the collective's result is never written to
            // `reduced` and read back, and the seam's norm/quant tail still runs in the same
            // launch. The pieces it needs are the layer path's; when any is absent the deferred
            // reduce writes its output exactly as before and rows_post_seam falls back to the
            // three-launch form, so the fallback is bit-identical to the old sequence.
            if fused_post {
                self.draft_reduce_for_post(rows, "all_reduce", b.attn_out, b.reduced, n)?;
            } else {
                self.draft_reduce("all_reduce", b.attn_out, b.reduced, n)?;
            }
            self.rows_post_seam(
                rows,
                n,
                // The residual is the stream: an unfused seam copies it to `hc_rows` and
                // leaves it alone, so the two hold the same rows here, while a fused seam
                // writes its mix over them in place and refreshes only the stream.
                [b.stream, b.attn_mix, b.reduced],
                b.stream,
                b.attn_mix,
                24,
                stage.ffn_seam,
                b.ffn_mix,
                b.pre_mix,
                b.seam_row,
                b.ffn_codes,
                b.ffn_scales,
                b.ffn_x,
                0,
            )?;
            self.draft_moe(rows, draft, stage, n)?;
            // The last stage has no next attention seam to fuse with, so it posts plainly; every
            // earlier stage leaves its rank sum for the next iteration's fused post to consume.
            if fused_post && index + 1 < draft.stages.len() {
                self.draft_reduce_for_post(rows, "all_reduce_moe", b.delta_bf16, b.moe_reduced, n)?;
            } else {
                self.draft_reduce("all_reduce_moe", b.delta_bf16, b.moe_reduced, n)?;
                self.rows_post(rows, n, b.stream, b.ffn_mix, b.moe_reduced, b.stream)?;
            }
        }
        Ok(())
    }

    /// [Self::draft_reduce], but leaving the rank sum for the post to consume: the same
    /// collective as the layer path's ([DeviceLayer::reduce_layer_rows_for_post]) with `defer_sum`,
    /// so [`DeviceLayer::rows_post_seam`]'s `opt_rows_mhc_post_partials_ranks` sums the ranks
    /// while it applies the residual, and no `opt_sum_ranks_bf16` launch is spent on it.
    fn draft_reduce_for_post(
        &self,
        rows: &RowsState,
        stage: &'static str,
        input: u64,
        output: u64,
        n: usize,
    ) -> Result<(), String> {
        // The fused post is the `n < 16` one-block form; a wider chunk keeps the plain reduce.
        if n > R_MAX {
            return self.draft_reduce(stage, input, output, n);
        }
        let bytes = n * self.dim * 2;
        self.reduce_layer_rows_for_post(
            rows,
            stage,
            span(input, bytes),
            span(output, bytes),
            n,
            true,
        )
    }

    /// [Self::reduce_rows] over `n` rows in pieces of at most R_MAX, so each piece takes the
    /// one-block pass's collective and every row sums as it would there.
    pub(super) fn draft_reduce(
        &self,
        stage: &'static str,
        input: u64,
        output: u64,
        n: usize,
    ) -> Result<(), String> {
        let row_bytes = self.dim * 2;
        for row0 in (0..n).step_by(R_MAX) {
            let count = R_MAX.min(n - row0);
            let at = (row0 * row_bytes) as u64;
            self.reduce_rows(
                stage,
                span(input + at, count * row_bytes),
                span(output + at, count * row_bytes),
                count,
            )?;
        }
        Ok(())
    }

    /// wo_a over both groups, the bf16 quantiser, wo_b.
    pub(super) fn draft_output(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        stage: &Stage,
        n: usize,
    ) -> Result<(), String> {
        let b = rows.b;
        let geometry = self.out_geometry;
        let groups = geometry.groups as u64;
        let (cols, inner) = (geometry.o_lora_rank as u64, geometry.group_inner as u64);
        if let Some(route) = draft.dense.as_ref() {
            let format = crate::plan::description().plan().dense_stored_format();
            let io = DenseIo::new(RowForm::Bf16, RowForm::Bf16);
            let (c, k) = (cols as usize, inner as usize);
            self.draft_dense(
                route,
                io,
                stage.wo_a,
                (b.attn_body, k * groups as usize),
                (b.attn_lo, c * groups as usize),
                (c, k),
                n,
                DenseGroups {
                    count: groups as usize,
                    a: inner,
                    out: cols,
                    weight: if draft.dense_bf16 {
                        (c * k * 2) as u64
                    } else {
                        (c * k * format.values().bytes_per_value()) as u64
                    },
                    scales: if draft.dense_bf16 || format.is_unscaled() {
                        0
                    } else {
                        format.scale_count(c, k) as u64
                    },
                },
            )
            .map_err(|error| format!("draft wo_a: {error}"))?;
            let lo = c * groups as usize;
            return self
                .draft_dense(
                    route,
                    io,
                    stage.wo_b,
                    (b.attn_lo, lo),
                    (b.attn_out, geometry.hidden),
                    (geometry.hidden, lo),
                    n,
                    DenseGroups::ONE,
                )
                .map_err(|error| format!("draft wo_b: {error}"));
        }
        let wo_a_args = OptArgs {
            a: b.attn_body,
            a_scales: 0,
            w: stage.wo_a.0,
            ws: stage.wo_a.1,
            out: b.attn_lo,
            cols: cols as u32,
            inner: inner as u32,
            tokens: n as u32,
            a_tok_stride: inner * groups,
            out_tok_stride: cols * groups,
            groups: groups as u32,
            a_grp_stride: inner,
            w_grp_stride: cols * inner,
            s_grp_stride: (cols / 32) * (inner / 32),
            out_grp_stride: cols,
            k_stride_blocks: 0,
        };
        let lo = (cols * groups) as usize;
        let fp8q_done = if draft_fuse() {
            match sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_fp8q(
                self.cuda, &wo_a_args, b.o_codes, b.o_scales,
            ) {
                Some(result) => {
                    result.map_err(|error| format!("draft wo_a: {error}"))?;
                    true
                }
                None => false,
            }
        } else {
            false
        };
        if !fp8q_done {
            draft_launch(self.cuda, OptKind::Bf16aBf16o, &wo_a_args)
                .map_err(|error| format!("draft wo_a: {error}"))?;
            rows.quantise_bf16(self.cuda, b.attn_lo, b.o_codes, b.o_scales, lo, n)?;
        }
        self.draft_gemv(
            OptKind::Fp8aBf16o,
            b.o_codes,
            b.o_scales,
            stage.wo_b,
            b.attn_out,
            geometry.hidden,
            lo,
            n,
        )
        .map_err(|error| format!("draft wo_b: {error}"))
    }

    /// The top-3-of-128 router, the stage's rank-split shared expert and the fused routed experts.
    fn draft_moe(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        stage: &Stage,
        n: usize,
    ) -> Result<(), String> {
        let b = rows.b;
        let dim = self.dim;
        // Each row's picks are its own. The 128-expert gate is small enough that past four rows they
        // go two (four past sixteen rows) to a block row (gridDim.y), each re-reading it from L2.
        let mut draft_plan_fused = false;
        if let Some([stage1, stage2]) = draft.kernels.router_split {
            let groups = n.div_ceil(8) as u32;
            self.cuda.launch(
                stage1,
                ((draft_experts() / 4) as u32, groups, 1),
                (128, 1, 1),
                &[b.ffn_x, stage.gate, b.scores, n as u64],
            )?;
            let in_cta = plan_in_cta_from(
                sparkflash_model::active_profile()
                    .diagnostics
                    .moe_plan_in_cta
                    .as_deref(),
            );
            let fuse_plan = n > 1
                && n <= 8
                && !in_cta
                && draft.routed_format.is_none()
                && draft.kernels.dedup.is_some()
                && !std::env::var_os("SPARKFLASH_ROUTER_FUSE_PLAN")
                    .is_some_and(|v| v == "0" || v == "off");
            let (plan_ptr, plan_max) = if fuse_plan {
                draft_plan_fused = true;
                (draft.moe_plan, moe_plan_max() as u64)
            } else {
                (0, 0)
            };
            self.cuda.launch(
                stage2,
                (groups, 1, 1),
                (256, 1, 1),
                &[
                    b.scores,
                    stage.bias,
                    b.moe_ids,
                    b.moe_weights,
                    n as u64,
                    plan_ptr,
                    plan_max,
                    0,
                ],
            )?;
        } else {
            let groups = match n {
                0..=4 => 1,
                5..=16 => n.div_ceil(2),
                _ => n.div_ceil(4),
            };
            self.cuda.launch(
                draft.kernels.router,
                ((draft_experts() / 8) as u32, groups as u32, 1),
                (256, 1, 1),
                &[
                    b.ffn_x,
                    stage.gate,
                    stage.bias,
                    b.moe_ids,
                    b.moe_weights,
                    b.scores,
                    n as u64,
                    draft.ticket,
                ],
            )?;
        }
        let local = rows.shared_local;
        let [(w1, s1), (w3, s3), (w2, s2)] = stage.shared;
        if let Some(&route) = draft.dense.as_ref() {
            // The arena holds this rank's gate/up rows and its [dim][local] slice of the down
            // as stored.
            let io = DenseIo::new(RowForm::F32, RowForm::F32);
            let linear = |(weight, scales): (u64, u64), (cols, inner): (usize, usize)| {
                super::rows::RouteLinear {
                    route,
                    matrix: DenseMatrix {
                        weight,
                        scales,
                        cols,
                        inner,
                    },
                    io,
                }
            };
            self.gated_mlp(
                rows,
                [
                    &linear((w1, s1), (local, dim)),
                    &linear((w3, s3), (local, dim)),
                    &linear((w2, s2), (dim, local)),
                ],
                local,
                (b.seam_row, b.shared_out),
                n,
            )
            .map_err(|error| format!("draft shared expert: {error}"))?;
        } else {
            // The released shared expert (the MTP block's Expert, model.py:843-853, D254: DeepSeek's five released BF16/fp8 boundaries): gate
            // and up read the FFN rows' act_quant codes and write BF16, and the SwiGLU rounds to
            // BF16 and takes w2's quantiser. Any other stack's drafter keeps its f32 arm.
            let released = crate::plan::release_arithmetic();
            let fused = draft_fuse()
                && released
                && local.is_multiple_of(32)
                && dim.is_multiple_of(32)
                && rows.kernels.swiglu_fp8.is_some()
                && sparkflash_kernels::mxfp8_gemv_launch::fp8a_f32o_installed();
            static DRAFT_SHARED_FUSED_SWIGLU: std::sync::OnceLock<bool> =
                std::sync::OnceLock::new();
            let use_fused_swiglu = fused
                && n <= 8
                && local / 32 <= R_MAX
                && *DRAFT_SHARED_FUSED_SWIGLU.get_or_init(|| {
                    !std::env::var_os("SPARKFLASH_SHARED_FUSED_SWIGLU")
                        .is_some_and(|v| v == "0" || v == "off")
                });
            let fused_done = if use_fused_swiglu {
                let total = n * local;
                let codes = b.shared_swiglu;
                let scales = b.shared_swiglu + total.next_multiple_of(256) as u64;
                if let Some(res) =
                    sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_fp8a_swiglu_fp8o(
                        self.cuda,
                        b.ffn_codes,
                        b.ffn_scales,
                        w1,
                        s1,
                        w3,
                        s3,
                        b.shared_gate,
                        b.seam_tickets,
                        codes,
                        scales,
                        local as u32,
                        dim as u32,
                        n as u32,
                        dim as u64,
                        0,
                        self.swiglu_limit,
                    )
                {
                    res.map_err(|error| format!("draft shared fused gate/up swiglu fp8: {error}"))?;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !fused_done {
                draft_launch(
                    self.cuda,
                    if released {
                        OptKind::Fp8aBf16o
                    } else {
                        OptKind::F32aF32o
                    },
                    &OptArgs {
                        a: if released { b.ffn_codes } else { b.seam_row },
                        a_scales: if released { b.ffn_scales } else { 0 },
                        w: w1,
                        ws: s1,
                        out: b.shared_gate,
                        cols: local as u32,
                        inner: dim as u32,
                        tokens: n as u32,
                        a_tok_stride: dim as u64,
                        out_tok_stride: local as u64,
                        groups: 2,
                        a_grp_stride: 0,
                        w_grp_stride: w3.wrapping_sub(w1),
                        s_grp_stride: s3.wrapping_sub(s1),
                        out_grp_stride: (n * local) as u64,
                        k_stride_blocks: 0,
                    },
                )
                .map_err(|error| format!("draft shared gate/up: {error}"))?;
            }
            // D6: the same fused shared-expert arm the layer path runs ([`DeviceLayer::rows_shared`]):
            // SwiGLU straight to MXFP8 (opt_rows_shared_swiglu_fp8) and w2 reading fp8a, instead of
            // a bf16 SwiGLU round trip plus an unscaled f32a down. The stage's shared expert is the
            // MTP block's, so it takes w2's quantiser exactly as the layers do; the f32 arm below
            // stays for stacks without the release arithmetic.
            if fused {
                // codes at shared_swiglu, the block's scales one 256-aligned run past them
                // (the buffer is d * mlp_local * 4 bytes, exactly this layout's worst case).
                let total = n * local;
                let codes = b.shared_swiglu;
                let scales = b.shared_swiglu + total.next_multiple_of(256) as u64;
                if !fused_done {
                    self.cuda
                        .launch(
                            rows.kernels
                                .swiglu_fp8
                                .ok_or("draft: the fused swiglu is not loaded")?,
                            (total.div_ceil(256) as u32, 1, 1),
                            (256, 1, 1),
                            &[
                                b.shared_gate,
                                b.shared_gate + (total * 2) as u64,
                                codes,
                                scales,
                                u64::from(self.swiglu_limit.to_bits()),
                                total as u64,
                            ],
                        )
                        .map_err(|error| format!("draft shared swiglu fp8: {error}"))?;
                }
                let fp8_down = OptArgs {
                    a: codes,
                    a_scales: scales,
                    w: w2,
                    ws: s2,
                    out: b.shared_out,
                    cols: dim as u32,
                    inner: local as u32,
                    tokens: n as u32,
                    a_tok_stride: local as u64,
                    out_tok_stride: dim as u64,
                    groups: 1,
                    a_grp_stride: 0,
                    w_grp_stride: 0,
                    s_grp_stride: 0,
                    out_grp_stride: 0,
                    k_stride_blocks: 0,
                };
                sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_fp8a_f32o(
                    self.cuda, &fp8_down,
                )
                .ok_or("draft: fp8a_f32o is not installed")?
                .map_err(|error| format!("draft shared down fp8: {error}"))?;
            } else {
                if released {
                    rows.swiglu_released(
                        self.cuda,
                        (
                            b.shared_gate,
                            b.shared_gate + (n * local * 2) as u64,
                            b.shared_swiglu,
                        ),
                        self.swiglu_limit,
                        n * local,
                    )
                } else {
                    rows.swiglu(
                        self.cuda,
                        b.shared_gate,
                        b.shared_gate + (n * local * 4) as u64,
                        b.shared_swiglu,
                        self.swiglu_limit,
                        n * local,
                    )
                }
                .map_err(|error| format!("draft shared swiglu: {error}"))?;
                draft_launch(
                    self.cuda,
                    OptKind::F32aF32o,
                    &OptArgs {
                        a: b.shared_swiglu,
                        a_scales: 0,
                        w: w2,
                        ws: s2,
                        out: b.shared_out,
                        cols: dim as u32,
                        inner: local as u32,
                        tokens: n as u32,
                        a_tok_stride: local as u64,
                        out_tok_stride: dim as u64,
                        groups: 1,
                        a_grp_stride: 0,
                        w_grp_stride: 0,
                        s_grp_stride: 0,
                        out_grp_stride: 0,
                        k_stride_blocks: 0,
                    },
                )
                .map_err(|error| format!("draft shared down: {error}"))?;
            }
        }
        if let Some(route) = draft.routed_format.as_ref() {
            return route.run(
                self.cuda,
                stage.index,
                n,
                &sparkflash_kernels::routed_format::RoutedFormatRows {
                    x: b.seam_row,
                    ids: b.moe_ids,
                    weights: b.moe_weights,
                    delta_f32: b.delta_f32,
                    delta_bf16: b.delta_bf16,
                    addend: b.shared_out,
                },
            );
        }
        let matrix = (draft_experts() * 2 * 8) as u64;
        if let Some([gate_up, down, combine]) = draft.kernels.dedup.filter(|_| n > 1) {
            let routed = (n * draft_top_k()) as u32;
            // The grouping is hoisted here too (opt_moe_plan_sm121), like the serving path: the
            // dedup blocks read one plan instead of each rebuilding it. The in-block build stays
            // behind `diagnostics.moe_plan_in_cta=1` as the A/B arm, and the two produce the same
            // plan bytes. When hoisted, the gate/up launch's `plan_out` is unused (the down launch
            // reads the buffer the plan kernel just wrote); when in-block, it writes it.
            let in_cta = plan_in_cta_from(
                sparkflash_model::active_profile()
                    .diagnostics
                    .moe_plan_in_cta
                    .as_deref(),
            );
            if !in_cta && !draft_plan_fused {
                let plan_kernel = draft
                    .kernels
                    .plan
                    .ok_or("draft routed: no plan kernel for the hoisted grouping")?;
                let args: [u64; OPT_MOE_PLAN_ARGS] = [
                    b.moe_ids,
                    u64::from(routed),
                    draft_experts() as u64,
                    draft.moe_plan,
                    0,
                ];
                self.cuda
                    .launch(plan_kernel, (1, 1, 1), (128, 1, 1), &args)?;
            }
            let plan_in = if in_cta { 0 } else { draft.moe_plan };
            let (use_gu_mma, use_down_mma) = if !in_cta {
                sparkflash_kernels::moe_routed_device::moe_dedup_mma_flags()
            } else {
                (false, false)
            };
            let (gu_kernel, down_kernel, down_threads) = match draft.kernels.dedup_mma {
                Some([gu_mma, down_mma]) => (
                    if use_gu_mma { gu_mma } else { gate_up },
                    if use_down_mma { down_mma } else { down },
                    if use_down_mma {
                        256
                    } else {
                        u32::try_from(local_inter() / 2).map_err(|_| {
                            "draft routed: the dedup down block does not fit a launch word"
                                .to_owned()
                        })?
                    },
                ),
                None => (
                    gate_up,
                    down,
                    u32::try_from(local_inter() / 2).map_err(|_| {
                        "draft routed: the dedup down block does not fit a launch word".to_owned()
                    })?,
                ),
            };
            let args: [u64; OPT_MOE_GATE_UP_DEDUP_ARGS] = [
                stage.table,
                stage.table + matrix,
                b.moe_ids,
                b.moe_weights,
                b.ffn_codes,
                b.ffn_scales,
                draft.h_codes,
                draft.h_scales,
                u64::from(routed),
                draft_experts() as u64,
                u64::from(self.swiglu_limit.to_bits()),
                draft.moe_plan,
                plan_in,
                // The drafter's experts read their raw scale planes (no scale records).
                0,
                0,
            ];
            let gu_threads = if use_gu_mma { 128 } else { 256 };
            self.cuda.launch(
                gu_kernel,
                ((local_inter() / 32) as u32, routed, 1),
                (gu_threads, 1, 1),
                &args,
            )?;
            let down_args: [u64; OPT_MOE_DOWN_DEDUP_ARGS] = [
                stage.table + 2 * matrix,
                draft.moe_plan,
                draft.h_codes,
                draft.h_scales,
                draft.slot_val,
                0,
            ];
            self.cuda.launch(
                down_kernel,
                ((dim / 64) as u32, routed, 1),
                (down_threads, 1, 1),
                &down_args,
            )?;
            return self.cuda.launch(
                combine,
                ((dim / 256) as u32, n as u32, 1),
                (256, 1, 1),
                &[
                    b.moe_ids,
                    draft.slot_val,
                    b.delta_f32,
                    b.delta_bf16,
                    n as u64,
                    b.shared_out,
                ],
            );
        }
        self.cuda.launch(
            draft.kernels.gate_up,
            ((local_inter() / 32) as u32, (n * draft_top_k()) as u32, 1),
            (128, 1, 1),
            &[
                stage.table,
                stage.table + matrix,
                b.moe_ids,
                b.moe_weights,
                b.ffn_codes,
                b.ffn_scales,
                draft.h_codes,
                draft.h_scales,
                (n * draft_top_k()) as u64,
                draft_experts() as u64,
                u64::from(self.swiglu_limit.to_bits()),
            ],
        )?;
        self.cuda.launch(
            draft.kernels.down,
            ((dim / 32) as u32, n as u32, 1),
            (256, 1, 1),
            &[
                stage.table + 2 * matrix,
                b.moe_ids,
                draft.h_codes,
                draft.h_scales,
                b.delta_f32,
                b.delta_bf16,
                n as u64,
                draft_experts() as u64,
                b.shared_out,
            ],
        )
    }

    /// forward_head's shared part (model.py:1137-1149) for the first `k` pass rows of each of
    /// `groups` blocks `stride` rows apart: hc_pre with the last stage's FFN pre mix, that stage's
    /// norm and
    /// the shared head over the rank's vocabulary slice, block g's row r's logits at draft.logits
    /// row g k + r.
    pub(super) fn draft_logits(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        tail: &crate::tp4_tail::TailStage,
        (groups, k, stride): (usize, usize, usize),
    ) -> Result<(), String> {
        let b = rows.b;
        let dim = self.dim;
        let n = groups * k;
        rows.hc_collapse(
            self.cuda,
            b.pre_mix,
            b.stream,
            b.lm_hidden,
            tail.buffers.certified_count.0,
            (groups, k, stride),
        )?;
        let norm = sparkflash_kernels::rmsnorm_launch::RmsNormLaunchParams {
            x: Deviceptr(b.lm_hidden),
            weight: Deviceptr(draft.head_norm),
            out: Deviceptr(b.lm_normed),
            rows: n as u32,
            cols: dim as u32,
            eps: tail.eps,
            trace_ring: 0,
            layer_id: 0,
            step_seq: 0,
        };
        sparkflash_kernels::rmsnorm_launch::launch(self.cuda, self.row_norm.1, &norm)?;
        self.draft_head_logits(rows, draft, tail, b.lm_normed, n)
    }

    /// The shared head over `n` BF16 rows at `a` (`dim` values apart) into draft.logits, on the
    /// rank's vocabulary slice.
    pub(super) fn draft_head_logits(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        tail: &crate::tp4_tail::TailStage,
        a: u64,
        n: usize,
    ) -> Result<(), String> {
        let b = rows.b;
        let dim = self.dim;
        let vocab = crate::plan::vocab_per_rank();
        // D6: the MXFP4 copy first. It is the same tiled pass over half the bytes, so it wins on
        // the head's bandwidth (`~330 MB/step` across the ranks becomes `~176`) at the four-bit
        // code a 32-value block DSpark's drafter is allowed to carry. The E4M3 form below stays
        // for a cubin without the MXFP4 bodies, or when the profile disables it at open.
        if let (Some((codes, scales)), Some((quant, mma))) =
            (draft.head_fp4, draft.kernels.head_fp4)
        {
            draft.head_weight_bf16.set(tail.head_weight.0);
            if !draft.head_fp4_ready.get() {
                self.cuda.launch(
                    quant,
                    (vocab.next_multiple_of(128) as u32, 1, 1),
                    (256, 1, 1),
                    &[tail.head_weight.0, codes, scales, vocab as u64],
                )?;
                draft.head_fp4_ready.set(true);
            }
            if n <= 16
                && let Some(mma_m16) = draft.kernels.head_fp4_m16
            {
                self.cuda.launch(
                    mma_m16,
                    (vocab.div_ceil(32) as u32, 1, 1),
                    (256, 1, 1),
                    &[
                        a,
                        codes,
                        scales,
                        draft.logits,
                        vocab as u64,
                        dim as u64,
                        n as u64,
                        dim as u64,
                        vocab as u64,
                    ],
                )?;
            } else {
                self.cuda.launch(
                    mma,
                    (n.div_ceil(64) as u32, vocab.div_ceil(128) as u32, 1),
                    (256, 1, 1),
                    &[
                        a,
                        codes,
                        scales,
                        draft.logits,
                        vocab as u64,
                        dim as u64,
                        n as u64,
                        dim as u64,
                        vocab as u64,
                    ],
                )?;
            }
            let rescore_k = draft_fp4_rescore_k();
            if rescore_k > 0
                && !draft.skip_pre_rescore.get()
                && draft.rescore_idx != 0
                && let Some((topk_k, rescore_k_fn)) = draft.kernels.head_rescore
            {
                if n > rescore_rows() {
                    return Err(format!(
                        "draft head: {n} rows pass the {}-row FP4 rescore scratch",
                        rescore_rows()
                    ));
                }
                self.cuda.launch(
                    topk_k,
                    (n as u32, 1, 1),
                    (512, 1, 1),
                    &[
                        draft.logits,
                        vocab as u64,
                        rescore_k as u64,
                        draft.rescore_idx,
                        draft.rescore_count,
                    ],
                )?;
                self.cuda.launch(
                    rescore_k_fn,
                    (rescore_k as u32, n as u32, 1),
                    (256, 1, 1),
                    &[
                        a,
                        tail.head_weight.0,
                        draft.rescore_idx,
                        draft.rescore_count,
                        draft.logits,
                        vocab as u64,
                        rescore_k as u64,
                        dim as u64,
                    ],
                )?;
            }
            return Ok(());
        }
        if let (Some((codes, scales)), Some((quant, mma))) =
            (draft.head_fp8, draft.kernels.head_tiled)
        {
            if !draft.head_fp8_ready.get() {
                self.cuda.launch(
                    quant,
                    (vocab.next_multiple_of(128) as u32, 1, 1),
                    (256, 1, 1),
                    &[tail.head_weight.0, codes, scales, vocab as u64],
                )?;
                draft.head_fp8_ready.set(true);
            }
            // A pipelined pass over the tiles: the head's bytes once at any row count, faster than
            // the CUDA-core form even for one sequence's block.
            if n <= 16
                && let Some(mma_m16) = draft.kernels.head_fp4_m16
            {
                self.cuda.launch(
                    mma_m16,
                    (vocab.div_ceil(32) as u32, 1, 1),
                    (256, 1, 1),
                    &[
                        a,
                        codes,
                        scales,
                        draft.logits,
                        vocab as u64,
                        dim as u64,
                        n as u64,
                        dim as u64,
                        vocab as u64,
                    ],
                )?;
            } else {
                self.cuda.launch(
                    mma,
                    (n.div_ceil(64) as u32, vocab.div_ceil(128) as u32, 1),
                    (256, 1, 1),
                    &[
                        a,
                        codes,
                        scales,
                        draft.logits,
                        vocab as u64,
                        dim as u64,
                        n as u64,
                        dim as u64,
                        vocab as u64,
                    ],
                )?;
            }
            return Ok(());
        }
        if let Some((codes, scales)) = draft.head_fp8 {
            if !draft.head_fp8_ready.get() {
                self.cuda.launch(
                    draft.kernels.head_quant,
                    (vocab as u32, 1, 1),
                    (256, 1, 1),
                    &[tail.head_weight.0, codes, scales],
                )?;
                draft.head_fp8_ready.set(true);
            }
            if let Some((mma, fp8_rows)) = draft.kernels.logits_mma
                && n >= logits_mma_rows()
            {
                // One tensor-core pass over the head for all the rows: the CUDA-core form re-reads
                // every row per vocabulary entry, which costs more than the head's bytes once
                // several sequences draft. The bf16 rows go in as they are (the head's E4M3 codes
                // times their scales are exact in bf16); E4M3 rows cost the drafts accuracy.
                if fp8_rows {
                    rows.quantise_bf16(self.cuda, a, b.ffn_codes, b.ffn_scales, dim, n)?;
                    self.cuda.launch(
                        mma,
                        (n.div_ceil(128) as u32, vocab.div_ceil(128) as u32, 1),
                        (256, 1, 1),
                        &[
                            b.ffn_codes,
                            b.ffn_scales,
                            codes,
                            scales,
                            draft.logits,
                            vocab as u64,
                            dim as u64,
                            n as u64,
                            dim as u64,
                            vocab as u64,
                        ],
                    )?;
                } else {
                    self.cuda.launch(
                        mma,
                        (vocab.div_ceil(128) as u32, n.div_ceil(128) as u32, 1),
                        (256, 1, 1),
                        &[
                            a,
                            codes,
                            scales,
                            draft.logits,
                            vocab as u64,
                            dim as u64,
                            n as u64,
                            dim as u64,
                            vocab as u64,
                        ],
                    )?;
                }
                return Ok(());
            }
            self.cuda.launch(
                draft.kernels.logits_fp8,
                (LOGITS_BLOCKS, 1, 1),
                (512, 1, 1),
                &[a, codes, scales, draft.logits, vocab as u64, n as u64],
            )?;
        } else {
            for y0 in (0..n).step_by(LOGITS_GROUP) {
                self.cuda.launch(
                    draft.kernels.logits,
                    (LOGITS_BLOCKS, 1, 1),
                    (512, 1, 1),
                    &[
                        a + (y0 * dim * 2) as u64,
                        tail.head_weight.0,
                        draft.logits + (y0 * vocab * 4) as u64,
                        vocab as u64,
                        LOGITS_GROUP.min(n - y0) as u64,
                    ],
                )?;
            }
        }
        Ok(())
    }

    /// forward_head (model.py:1137-1156): the shared head over the block's first k rows
    /// ([Self::draft_logits]), then the Markov steps: draft i is the argmax of row i's logits plus
    /// the bias of ids[i], gathered across the ranks. Under a sampling sampler step i's value
    /// carries the noise at sequence index `index0 + i`. `verify` (embed, rows): see
    /// [Self::draft_block].
    #[allow(clippy::too_many_arguments)]
    fn draft_head(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        anchor: u32,
        k: usize,
        verify: Option<(u64, usize)>,
        (sampler, index0): (&super::sample::Sampler, usize),
    ) -> Result<Drafts, String> {
        let want_post_rescore = draft_fp4_post_rescore()
            && draft.head_fp4.is_some()
            && draft.kernels.head_fp4.is_some()
            && self.device_exchange().is_some()
            && draft.kernels.markov_cs.is_some()
            && draft.cs_markov.is_some()
            && !std::env::var_os("SPARKFLASH_DRAFT_CS").is_some_and(|v| v == "0" || v == "off");
        draft.skip_pre_rescore.set(want_post_rescore);
        let logits_res = self.draft_logits(rows, draft, tail, (1, k, 0));
        draft.skip_pre_rescore.set(false);
        logits_res?;
        let (post_a, post_w) = if want_post_rescore {
            (rows.b.lm_normed, draft.head_weight_bf16.get())
        } else {
            (0u64, 0u64)
        };
        let use_global_lb = want_post_rescore && post_w != 0;
        if let Some(cs_s) = draft.cs_markov.as_ref() {
            cs_s.top2_valid.set(false);
        }
        let vocab = crate::plan::vocab_per_rank();
        let chunks = crate::tp4_tail::chunks_per_rank();
        let (inv_t, seed) = sampler.draft_noise();
        if let Some((world, rank)) = self.device_exchange() {
            // The whole Markov chain stays on the stream: each step's pick writes ids[step + 1],
            // which the next step's bias reads, and its probability; the host reads the k drafts
            // and their probabilities once at the end.
            self.cuda.launch(
                rows.kernels.store,
                (1, 1, 1),
                (32, 1, 1),
                &[draft.ids, u64::from(anchor)],
            )?;
            let probs = draft.ids + ((draft_block() + 1) * 4) as u64;
            // [value, index, mass] per rank: 6 bf16 of the exchange.
            let gather = rows.b.argmax_gather;
            // The steps run as a one-sequence pass of the several-sequence kernel: its warps keep
            // more of the Markov head's rows in flight than the one-block kernel's.
            let words = [
                inv_t as u32,
                seed as u32,
                (seed >> 32) as u32,
                index0 as u32,
            ];
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            draft.params.write_at(MAX_SEQS * 4, &bytes)?;
            let noise = draft.params.device().0 + (MAX_SEQS * 4) as u64;
            let use_cs =
                !std::env::var_os("SPARKFLASH_DRAFT_CS").is_some_and(|v| v == "0" || v == "off");
            let use_jacobi = use_cs
                && k > 2
                && !std::env::var_os("SPARKFLASH_DRAFT_JACOBI")
                    .is_some_and(|v| v == "0" || v == "off");
            let tail_margin_bits = u64::from(
                std::env::var("SPARKFLASH_DRAFT_CS_TAIL")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(10.0f32)
                    .to_bits(),
            );
            if let (Some(cs_k), Some(cs_s)) = (
                draft.kernels.markov_cs.filter(|_| use_cs),
                draft.cs_markov.as_ref(),
            ) {
                let run_cs_single = |step: usize| -> Result<(), String> {
                    let row_steps_ptr = cs_s.row_steps + (step * 4) as u64;
                    let tok_ptr = draft.ids + (step * 4) as u64;
                    self.cuda.launch(
                        cs_k.bound,
                        (chunks as u32, 1, 1),
                        (512, 1, 1),
                        &[
                            draft.logits,
                            row_steps_ptr,
                            tok_ptr,
                            cs_s.head_norm,
                            cs_s.embed_norm,
                            noise,
                            vocab as u64,
                            1,
                            (rank * vocab) as u64,
                            cs_s.chunk_b_val,
                            cs_s.chunk_b_arg,
                            cs_s.chunk_lb,
                            0,
                            0,
                            cs_s.extra_b_val,
                            cs_s.extra_b_arg,
                            if use_global_lb {
                                gather + (rank * 4) as u64
                            } else {
                                0
                            },
                            if use_global_lb { draft.fold_done } else { 0 },
                            step as u64,
                        ],
                    )?;
                    if use_global_lb {
                        self.exchange_slots(gather, 2, rank, "draft cs global lb single")?;
                    }
                    self.cuda.launch(
                        cs_k.mma,
                        (chunks as u32, 1, 1),
                        (512, 1, 1),
                        &[
                            draft.logits,
                            row_steps_ptr,
                            tok_ptr,
                            draft.markov_head,
                            draft.markov_embed,
                            cs_s.head_norm,
                            cs_s.embed_norm,
                            cs_s.chunk_b_val,
                            cs_s.chunk_b_arg,
                            cs_s.chunk_lb,
                            draft.block_max,
                            draft.block_arg,
                            draft.block_sum,
                            vocab as u64,
                            noise,
                            1,
                            (rank * vocab) as u64,
                            tail_margin_bits,
                            gather + (rank * 12) as u64,
                            draft.fold_done,
                            step as u64,
                            post_a,
                            post_w,
                            if use_global_lb { gather } else { 0 },
                            world as u64,
                        ],
                    )?;
                    self.exchange_slots(gather, 6, rank, "draft argmax gather")?;
                    self.cuda.launch(
                        draft.kernels.pick_prob,
                        (1, 1, 1),
                        (32, 1, 1),
                        &[
                            gather,
                            world as u64,
                            vocab as u64,
                            draft.ids + ((step + 1) * 4) as u64,
                            probs + ((step + 1) * 4) as u64,
                        ],
                    )
                };
                let use_fused_top2 = use_jacobi
                    && draft.markov_head_full != 0
                    && !std::env::var_os("SPARKFLASH_DRAFT_FUSED_TOP2")
                        .is_some_and(|v| v == "0" || v == "off");
                if let (
                    true,
                    Some(top2_cs),
                    Some(base_topk),
                    Some(pick_s0_top2),
                    Some(pick_wave_top2),
                ) = (
                    use_fused_top2,
                    cs_k.top2_cs,
                    cs_k.base_topk,
                    cs_k.pick_jacobi_s0_top2,
                    cs_k.pick_jacobi_wave_top2,
                ) {
                    let extra_steps = (k - 2).min(4);
                    let stride_u32 = 5 + 16 * extra_steps;
                    self.cuda.launch(
                        cs_k.bound,
                        (chunks as u32, 1, 1),
                        (512, 1, 1),
                        &[
                            draft.logits,
                            cs_s.row_steps,
                            draft.ids,
                            cs_s.head_norm,
                            cs_s.embed_norm,
                            noise,
                            vocab as u64,
                            1,
                            (rank * vocab) as u64,
                            cs_s.chunk_b_val,
                            cs_s.chunk_b_arg,
                            cs_s.chunk_lb,
                            extra_steps as u64,
                            1,
                            cs_s.extra_b_val,
                            cs_s.extra_b_arg,
                            if use_global_lb {
                                gather + (rank * 4) as u64
                            } else {
                                0
                            },
                            if use_global_lb { draft.fold_done } else { 0 },
                            0,
                        ],
                    )?;
                    if use_global_lb {
                        self.exchange_slots(gather, 2, rank, "draft cs global lb s0")?;
                    }
                    let top2_grid = if vocab >= 96 * 32 {
                        96u32
                    } else {
                        chunks as u32
                    };
                    self.cuda.launch(
                        top2_cs,
                        (top2_grid, 1, 1),
                        (256, 1, 1),
                        &[
                            draft.logits,
                            cs_s.row_steps,
                            draft.ids,
                            draft.markov_head,
                            draft.markov_embed,
                            cs_s.head_norm,
                            cs_s.embed_norm,
                            cs_s.chunk_b_val,
                            cs_s.chunk_b_arg,
                            cs_s.chunk_lb,
                            vocab as u64,
                            noise,
                            1,
                            (rank * vocab) as u64,
                            tail_margin_bits,
                            cs_s.top2_b1,
                            cs_s.top2_i1,
                            cs_s.top2_b2,
                            cs_s.top2_i2,
                            cs_s.top2_sum,
                            cs_s.extra_slots,
                            draft.fold_done,
                            0,
                            post_a,
                            post_w,
                            if use_global_lb { gather } else { 0 },
                            world as u64,
                        ],
                    )?;
                    let use_rescore_topk = inv_t == 0
                        && !want_post_rescore
                        && !draft.skip_pre_rescore.get()
                        && draft.rescore_idx != 0
                        && draft.rescore_count != 0
                        && draft_fp4_rescore_k() > 0;
                    self.cuda.launch(
                        base_topk,
                        (1, 1, 1),
                        (256, 1, 1),
                        &[
                            cs_s.extra_b_val,
                            cs_s.extra_b_arg,
                            chunks as u64,
                            extra_steps as u64,
                            cs_s.extra_slots,
                            gather + (rank * stride_u32 * 4) as u64,
                            if use_rescore_topk { draft.logits } else { 0 },
                            if use_rescore_topk {
                                draft.rescore_idx
                            } else {
                                0
                            },
                            if use_rescore_topk {
                                draft.rescore_count
                            } else {
                                0
                            },
                            if use_rescore_topk {
                                draft_fp4_rescore_k() as u64
                            } else {
                                0
                            },
                            vocab as u64,
                        ],
                    )?;
                    self.exchange_slots(
                        gather,
                        stride_u32 * 2,
                        rank,
                        "draft jacobi s0 top2 gather",
                    )?;
                    self.cuda.launch(
                        pick_s0_top2,
                        (1, 1, 1),
                        (256, 1, 1),
                        &[
                            gather,
                            world as u64,
                            vocab as u64,
                            stride_u32 as u64,
                            extra_steps as u64,
                            draft.markov_head_full,
                            draft.markov_embed,
                            draft.ids,
                            probs,
                            cs_s.top2_out_ids,
                            cs_s.top2_out_probs,
                            cs_s.row_tokens,
                            cs_s.tree_steps,
                            cs_s.step_params,
                            noise,
                            cs_s.jacobi_cand,
                            0,
                        ],
                    )?;
                    let wave_rows = 1 + extra_steps;
                    let wave_steps_ptr = cs_s.row_steps + 4;
                    self.cuda.launch(
                        cs_k.bound,
                        (chunks as u32, 1, 1),
                        (512, 1, 1),
                        &[
                            draft.logits,
                            wave_steps_ptr,
                            cs_s.row_tokens,
                            cs_s.head_norm,
                            cs_s.embed_norm,
                            cs_s.step_params,
                            vocab as u64,
                            wave_rows as u64,
                            (rank * vocab) as u64,
                            cs_s.chunk_b_val,
                            cs_s.chunk_b_arg,
                            cs_s.chunk_lb,
                            0,
                            0,
                            cs_s.extra_b_val,
                            cs_s.extra_b_arg,
                            if use_global_lb {
                                gather + (rank * wave_rows * 4) as u64
                            } else {
                                0
                            },
                            if use_global_lb { draft.fold_done } else { 0 },
                            1,
                        ],
                    )?;
                    if use_global_lb {
                        self.exchange_slots(
                            gather,
                            wave_rows * 2,
                            rank,
                            "draft cs global lb wave",
                        )?;
                    }
                    self.cuda.launch(
                        top2_cs,
                        (top2_grid, 1, 1),
                        (256, 1, 1),
                        &[
                            draft.logits,
                            wave_steps_ptr,
                            cs_s.row_tokens,
                            draft.markov_head,
                            draft.markov_embed,
                            cs_s.head_norm,
                            cs_s.embed_norm,
                            cs_s.chunk_b_val,
                            cs_s.chunk_b_arg,
                            cs_s.chunk_lb,
                            vocab as u64,
                            cs_s.step_params,
                            wave_rows as u64,
                            (rank * vocab) as u64,
                            tail_margin_bits,
                            cs_s.top2_b1,
                            cs_s.top2_i1,
                            cs_s.top2_b2,
                            cs_s.top2_i2,
                            cs_s.top2_sum,
                            gather + (rank * 20 * wave_rows) as u64,
                            draft.fold_done,
                            1,
                            post_a,
                            post_w,
                            if use_global_lb { gather } else { 0 },
                            world as u64,
                        ],
                    )?;
                    self.exchange_slots(
                        gather,
                        wave_rows * 10,
                        rank,
                        "draft jacobi wave top2 gather",
                    )?;
                    self.cuda.launch(
                        pick_wave_top2,
                        (1, 1, 1),
                        (32, 1, 1),
                        &[
                            gather,
                            world as u64,
                            vocab as u64,
                            wave_rows as u64,
                            1,
                            cs_s.row_tokens,
                            draft.ids,
                            probs,
                            cs_s.top2_out_ids,
                            cs_s.top2_out_probs,
                            cs_s.status.device().0,
                        ],
                    )?;
                    self.cuda.synchronize()?;
                    let mut st_bytes = [0u8; 4];
                    cs_s.status.read_at(0, &mut st_bytes)?;
                    let mut next_step = (u32::from_le_bytes(st_bytes) as usize).clamp(2, k);
                    if next_step + 1 < k {
                        // Batched Wave-2 Jacobi: warm-start remaining steps next_step..k from
                        // ids[next_step] using the saved top-8/rank candidates, collapsing 2-3
                        // serial tail passes into one batched bound + top2_cs + exchange.
                        let w2_rows = k - next_step;
                        let w2_steps_ptr = cs_s.row_steps + (next_step * 4) as u64;
                        self.cuda.launch(
                            pick_s0_top2,
                            (1, 1, 1),
                            (256, 1, 1),
                            &[
                                cs_s.jacobi_cand,
                                world as u64,
                                vocab as u64,
                                stride_u32 as u64,
                                extra_steps as u64,
                                draft.markov_head_full,
                                draft.markov_embed,
                                draft.ids,
                                probs,
                                cs_s.top2_out_ids,
                                cs_s.top2_out_probs,
                                cs_s.row_tokens,
                                cs_s.tree_steps,
                                cs_s.step_params,
                                noise,
                                0,
                                next_step as u64,
                            ],
                        )?;
                        self.cuda.launch(
                            cs_k.bound,
                            (chunks as u32, 1, 1),
                            (512, 1, 1),
                            &[
                                draft.logits,
                                w2_steps_ptr,
                                cs_s.row_tokens,
                                cs_s.head_norm,
                                cs_s.embed_norm,
                                cs_s.step_params,
                                vocab as u64,
                                w2_rows as u64,
                                (rank * vocab) as u64,
                                cs_s.chunk_b_val,
                                cs_s.chunk_b_arg,
                                cs_s.chunk_lb,
                                0,
                                0,
                                cs_s.extra_b_val,
                                cs_s.extra_b_arg,
                                if use_global_lb {
                                    gather + (rank * w2_rows * 4) as u64
                                } else {
                                    0
                                },
                                if use_global_lb { draft.fold_done } else { 0 },
                                2,
                            ],
                        )?;
                        if use_global_lb {
                            self.exchange_slots(
                                gather,
                                w2_rows * 2,
                                rank,
                                "draft cs global lb wave2",
                            )?;
                        }
                        self.cuda.launch(
                            top2_cs,
                            (top2_grid, 1, 1),
                            (256, 1, 1),
                            &[
                                draft.logits,
                                w2_steps_ptr,
                                cs_s.row_tokens,
                                draft.markov_head,
                                draft.markov_embed,
                                cs_s.head_norm,
                                cs_s.embed_norm,
                                cs_s.chunk_b_val,
                                cs_s.chunk_b_arg,
                                cs_s.chunk_lb,
                                vocab as u64,
                                cs_s.step_params,
                                w2_rows as u64,
                                (rank * vocab) as u64,
                                tail_margin_bits,
                                cs_s.top2_b1,
                                cs_s.top2_i1,
                                cs_s.top2_b2,
                                cs_s.top2_i2,
                                cs_s.top2_sum,
                                gather + (rank * 20 * w2_rows) as u64,
                                draft.fold_done,
                                2,
                                post_a,
                                post_w,
                                if use_global_lb { gather } else { 0 },
                                world as u64,
                            ],
                        )?;
                        self.exchange_slots(
                            gather,
                            w2_rows * 10,
                            rank,
                            "draft jacobi wave2 top2 gather",
                        )?;
                        self.cuda.launch(
                            pick_wave_top2,
                            (1, 1, 1),
                            (32, 1, 1),
                            &[
                                gather,
                                world as u64,
                                vocab as u64,
                                w2_rows as u64,
                                next_step as u64,
                                cs_s.row_tokens,
                                draft.ids,
                                probs,
                                cs_s.top2_out_ids,
                                cs_s.top2_out_probs,
                                cs_s.status.device().0,
                            ],
                        )?;
                        self.cuda.synchronize()?;
                        cs_s.status.read_at(0, &mut st_bytes)?;
                        next_step = (u32::from_le_bytes(st_bytes) as usize).clamp(next_step + 1, k);
                    }
                    for step in next_step..k {
                        let row_steps_ptr = cs_s.row_steps + (step * 4) as u64;
                        let tok_ptr = draft.ids + (step * 4) as u64;
                        self.cuda.launch(
                            cs_k.bound,
                            (chunks as u32, 1, 1),
                            (512, 1, 1),
                            &[
                                draft.logits,
                                row_steps_ptr,
                                tok_ptr,
                                cs_s.head_norm,
                                cs_s.embed_norm,
                                noise,
                                vocab as u64,
                                1,
                                (rank * vocab) as u64,
                                cs_s.chunk_b_val,
                                cs_s.chunk_b_arg,
                                cs_s.chunk_lb,
                                0,
                                0,
                                cs_s.extra_b_val,
                                cs_s.extra_b_arg,
                                if use_global_lb {
                                    gather + (rank * 4) as u64
                                } else {
                                    0
                                },
                                if use_global_lb { draft.fold_done } else { 0 },
                                step as u64,
                            ],
                        )?;
                        if use_global_lb {
                            self.exchange_slots(gather, 2, rank, "draft cs global lb tail")?;
                        }
                        self.cuda.launch(
                            top2_cs,
                            (top2_grid, 1, 1),
                            (256, 1, 1),
                            &[
                                draft.logits,
                                row_steps_ptr,
                                tok_ptr,
                                draft.markov_head,
                                draft.markov_embed,
                                cs_s.head_norm,
                                cs_s.embed_norm,
                                cs_s.chunk_b_val,
                                cs_s.chunk_b_arg,
                                cs_s.chunk_lb,
                                vocab as u64,
                                noise,
                                1,
                                (rank * vocab) as u64,
                                tail_margin_bits,
                                cs_s.top2_b1,
                                cs_s.top2_i1,
                                cs_s.top2_b2,
                                cs_s.top2_i2,
                                cs_s.top2_sum,
                                gather + (rank * 20) as u64,
                                draft.fold_done,
                                step as u64,
                                post_a,
                                post_w,
                                if use_global_lb { gather } else { 0 },
                                world as u64,
                            ],
                        )?;
                        self.exchange_slots(gather, 10, rank, "draft argmax top2 gather")?;
                        self.cuda.launch(
                            pick_wave_top2,
                            (1, 1, 1),
                            (32, 1, 1),
                            &[
                                gather,
                                world as u64,
                                vocab as u64,
                                1,
                                step as u64,
                                cs_s.row_tokens,
                                draft.ids,
                                probs,
                                cs_s.top2_out_ids,
                                cs_s.top2_out_probs,
                                cs_s.status.device().0,
                            ],
                        )?;
                    }
                    cs_s.top2_valid.set(true);
                } else if use_jacobi {
                    let extra_steps = (k - 2).min(4);
                    let stride_u32 = 3 + 2 * extra_steps;
                    self.cuda.launch(
                        cs_k.bound,
                        (chunks as u32, 1, 1),
                        (512, 1, 1),
                        &[
                            draft.logits,
                            cs_s.row_steps,
                            draft.ids,
                            cs_s.head_norm,
                            cs_s.embed_norm,
                            noise,
                            vocab as u64,
                            1,
                            (rank * vocab) as u64,
                            cs_s.chunk_b_val,
                            cs_s.chunk_b_arg,
                            cs_s.chunk_lb,
                            extra_steps as u64,
                            1,
                            cs_s.extra_b_val,
                            cs_s.extra_b_arg,
                            if use_global_lb {
                                gather + (rank * 4) as u64
                            } else {
                                0
                            },
                            if use_global_lb { draft.fold_done } else { 0 },
                            0,
                        ],
                    )?;
                    if use_global_lb {
                        self.exchange_slots(gather, 2, rank, "draft cs global lb jacobi s0")?;
                    }
                    self.cuda.launch(
                        cs_k.mma,
                        (chunks as u32, 1, 1),
                        (512, 1, 1),
                        &[
                            draft.logits,
                            cs_s.row_steps,
                            draft.ids,
                            draft.markov_head,
                            draft.markov_embed,
                            cs_s.head_norm,
                            cs_s.embed_norm,
                            cs_s.chunk_b_val,
                            cs_s.chunk_b_arg,
                            cs_s.chunk_lb,
                            draft.block_max,
                            draft.block_arg,
                            draft.block_sum,
                            vocab as u64,
                            noise,
                            1,
                            (rank * vocab) as u64,
                            tail_margin_bits,
                            cs_s.extra_slots,
                            draft.fold_done,
                            0,
                            post_a,
                            post_w,
                            if use_global_lb { gather } else { 0 },
                            world as u64,
                        ],
                    )?;
                    self.cuda.launch(
                        cs_k.base_max,
                        (1, 1, 1),
                        (256, 1, 1),
                        &[
                            cs_s.extra_b_val,
                            cs_s.extra_b_arg,
                            chunks as u64,
                            extra_steps as u64,
                            cs_s.extra_slots,
                            gather + (rank * stride_u32 * 4) as u64,
                        ],
                    )?;
                    self.exchange_slots(gather, stride_u32 * 2, rank, "draft jacobi s0 gather")?;
                    self.cuda.launch(
                        cs_k.pick_jacobi_s0,
                        (1, 1, 1),
                        (32, 1, 1),
                        &[
                            gather,
                            world as u64,
                            vocab as u64,
                            stride_u32 as u64,
                            extra_steps as u64,
                            draft.ids,
                            probs,
                            cs_s.row_tokens,
                            cs_s.extra_slots,
                            cs_s.step_params,
                            noise,
                        ],
                    )?;
                    let wave_rows = 1 + extra_steps;
                    let wave_steps_ptr = cs_s.row_steps + 4;
                    self.cuda.launch(
                        cs_k.bound,
                        (chunks as u32, 1, 1),
                        (512, 1, 1),
                        &[
                            draft.logits,
                            wave_steps_ptr,
                            cs_s.row_tokens,
                            cs_s.head_norm,
                            cs_s.embed_norm,
                            cs_s.step_params,
                            vocab as u64,
                            wave_rows as u64,
                            (rank * vocab) as u64,
                            cs_s.chunk_b_val,
                            cs_s.chunk_b_arg,
                            cs_s.chunk_lb,
                            0,
                            0,
                            cs_s.extra_b_val,
                            cs_s.extra_b_arg,
                            if use_global_lb {
                                gather + (rank * wave_rows * 4) as u64
                            } else {
                                0
                            },
                            if use_global_lb { draft.fold_done } else { 0 },
                            1,
                        ],
                    )?;
                    if use_global_lb {
                        self.exchange_slots(
                            gather,
                            wave_rows * 2,
                            rank,
                            "draft cs global lb jacobi wave",
                        )?;
                    }
                    self.cuda.launch(
                        cs_k.mma,
                        (chunks as u32, 1, 1),
                        (512, 1, 1),
                        &[
                            draft.logits,
                            wave_steps_ptr,
                            cs_s.row_tokens,
                            draft.markov_head,
                            draft.markov_embed,
                            cs_s.head_norm,
                            cs_s.embed_norm,
                            cs_s.chunk_b_val,
                            cs_s.chunk_b_arg,
                            cs_s.chunk_lb,
                            draft.block_max,
                            draft.block_arg,
                            draft.block_sum,
                            vocab as u64,
                            cs_s.step_params,
                            wave_rows as u64,
                            (rank * vocab) as u64,
                            tail_margin_bits,
                            gather + (rank * 12 * wave_rows) as u64,
                            draft.fold_done,
                            1,
                            post_a,
                            post_w,
                            if use_global_lb { gather } else { 0 },
                            world as u64,
                        ],
                    )?;
                    self.exchange_slots(gather, wave_rows * 6, rank, "draft jacobi wave gather")?;
                    self.cuda.launch(
                        cs_k.pick_jacobi_wave,
                        (1, 1, 1),
                        (32, 1, 1),
                        &[
                            gather,
                            world as u64,
                            vocab as u64,
                            wave_rows as u64,
                            cs_s.row_tokens,
                            draft.ids,
                            probs,
                            cs_s.status.device().0,
                        ],
                    )?;
                    self.cuda.synchronize()?;
                    let mut st_bytes = [0u8; 4];
                    cs_s.status.read_at(0, &mut st_bytes)?;
                    let next_step = (u32::from_le_bytes(st_bytes) as usize).clamp(2, k);
                    for step in next_step..k {
                        run_cs_single(step)?;
                    }
                } else {
                    for step in 0..k {
                        run_cs_single(step)?;
                    }
                }
            } else {
                for step in 0..k {
                    if let Some(markov_fold) = draft.kernels.markov_fold_seqs_mma {
                        self.cuda.launch(
                            markov_fold,
                            (chunks as u32, 1, 1),
                            (512, 1, 1),
                            &[
                                draft.logits,
                                draft.ids,
                                draft_ids_stride() as u64,
                                step as u64,
                                draft.markov_head,
                                draft.markov_embed,
                                draft.block_max,
                                draft.block_arg,
                                vocab as u64,
                                draft.block_sum,
                                noise,
                                1,
                                k as u64,
                                (rank * vocab) as u64,
                                gather + (rank * 12) as u64,
                                draft.fold_done,
                            ],
                        )?;
                    } else {
                        self.cuda.launch(
                            draft.kernels.markov_seqs,
                            (chunks as u32, 1, 1),
                            (512, 1, 1),
                            &[
                                draft.logits,
                                draft.ids,
                                draft_ids_stride() as u64,
                                step as u64,
                                draft.markov_head,
                                draft.markov_embed,
                                draft.block_max,
                                draft.block_arg,
                                vocab as u64,
                                draft.block_sum,
                                noise,
                                1,
                                k as u64,
                                (rank * vocab) as u64,
                            ],
                        )?;
                        self.cuda.launch(
                            draft.kernels.fold_prob,
                            (1, 1, 1),
                            (32, 1, 1),
                            &[
                                draft.block_max,
                                draft.block_arg,
                                draft.block_sum,
                                chunks as u64,
                                gather + (rank * 12) as u64,
                            ],
                        )?;
                    }
                    self.exchange_slots(gather, 6, rank, "draft argmax gather")?;
                    self.cuda.launch(
                        draft.kernels.pick_prob,
                        (1, 1, 1),
                        (32, 1, 1),
                        &[
                            gather,
                            world as u64,
                            vocab as u64,
                            draft.ids + ((step + 1) * 4) as u64,
                            probs + ((step + 1) * 4) as u64,
                        ],
                    )?;
                }
            }
            if let Some((embed, verify)) = verify {
                self.embed_rows_on_device(
                    rows,
                    embed,
                    draft.ids,
                    verify,
                    verify,
                    0,
                    (world, rank),
                    false,
                )?;
            }
            let mut words = vec![0u8; (draft_block() + 1) * 8];
            self.cuda.copy_dtoh(&mut words, &Deviceptr(draft.ids))?;
            let word = |i: usize| {
                u32::from_le_bytes([
                    words[4 * i],
                    words[4 * i + 1],
                    words[4 * i + 2],
                    words[4 * i + 3],
                ])
            };
            return Ok((
                (1..=k).map(word).collect(),
                (1..=k)
                    .map(|i| f32::from_bits(word(draft_block() + 1 + i)))
                    .collect(),
            ));
        }
        if !sampler.is_greedy() {
            return Err(
                "draft head: sampling needs the device exchange (SPARKFLASH_DEVICE_GATHER)"
                    .to_owned(),
            );
        }
        let mut ids = vec![anchor];
        let world = transport.world_size();
        for step in 0..k {
            let words: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            self.cuda.copy_htod(&Deviceptr(draft.ids), &words)?;
            self.cuda.launch(
                draft.kernels.markov,
                (chunks as u32, 1, 1),
                (512, 1, 1),
                &[
                    draft.logits,
                    draft.ids,
                    step as u64,
                    draft.markov_head,
                    draft.markov_embed,
                    draft.block_max,
                    draft.block_arg,
                    vocab as u64,
                    draft.block_sum,
                    0,
                    0,
                    0,
                    0,
                ],
            )?;
            self.cuda.launch(
                rows.kernels.fold,
                (1, 1, 1),
                (32, 1, 1),
                &[
                    draft.block_max,
                    draft.block_arg,
                    chunks as u64,
                    draft.value,
                    draft.index,
                ],
            )?;
            let mut value = [0u8; 4];
            let mut index = [0u8; 4];
            self.cuda.copy_dtoh(&mut value, &Deviceptr(draft.value))?;
            self.cuda.copy_dtoh(&mut index, &Deviceptr(draft.index))?;
            let bits = f32::from_le_bytes(value).to_bits();
            let index = u32::from_le_bytes(index);
            let local = [
                (bits >> 16) as u16,
                bits as u16,
                (index >> 16) as u16,
                index as u16,
            ];
            let mut gathered = vec![0u16; world * 4];
            let call = draft.gathers.get();
            draft.gathers.set(call.wrapping_add(1));
            transport
                .all_gather_bf16(
                    &local,
                    &mut gathered,
                    DRAFT_GATHER_SEQ.wrapping_sub(call % 0x1_0000),
                )
                .map_err(|error| format!("draft argmax all-gather: {error}"))?;
            let mut winner = (f32::NEG_INFINITY, 0u32, false);
            for rank in 0..world {
                let w = &gathered[rank * 4..rank * 4 + 4];
                let value = f32::from_bits((u32::from(w[0]) << 16) | u32::from(w[1]));
                let index = ((u32::from(w[2]) << 16) | u32::from(w[3])) + (rank * vocab) as u32;
                if !winner.2 || value > winner.0 {
                    winner = (value, index, true);
                }
            }
            ids.push(winner.1);
        }
        Ok((ids[1..].to_vec(), vec![1.0; k]))
    }

    /// Expands primary trunk `[anchor, drafts..]` into a probability-maximizing token tree of at
    /// most 15 nodes using zero extra MTP passes (reusing `draft.logits`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_tree_expand(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        anchor: u32,
        drafts: &[u32],
        probs: &[f32],
        sampler: &super::sample::Sampler,
        index0: usize,
    ) -> Result<TokenTree, String> {
        let mut tree = TokenTree::linear(anchor, drafts, probs);
        let (Some((world, rank)), Some(cs_k), Some(cs_s)) = (
            self.device_exchange(),
            draft.kernels.markov_cs.as_ref(),
            draft.cs_markov.as_ref(),
        ) else {
            return Ok(tree);
        };
        let (Some(top2_cs), Some(pick_top2)) = (cs_k.top2_cs, cs_k.pick_top2) else {
            return Ok(tree);
        };
        #[derive(Clone, Copy)]
        struct TreeConfig {
            adaptive: bool,
            multi_depth: bool,
            min_joint: f32,
            max_nodes: usize,
            alt1_min_joint: f32,
            row_ms: f32,
            max_thresh: f32,
            max_seqs: usize,
            w1_discount: f32,
            w2_discount: f32,
        }
        static CFG: std::sync::OnceLock<TreeConfig> = std::sync::OnceLock::new();
        let cfg = *CFG.get_or_init(|| {
            let adaptive = std::env::var_os("SPARKFLASH_TREE_ADAPTIVE")
                .is_some_and(|v| v == "1" || v == "on" || v == "true");
            let multi_depth = !std::env::var_os("SPARKFLASH_TREE_MULTI_DEPTH")
                .is_some_and(|v| v == "0" || v == "off" || v == "false");
            let min_joint = std::env::var("SPARKFLASH_TREE_MIN_JOINT")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.18f32);
            let max_nodes = std::env::var("SPARKFLASH_TREE_MAX_NODES")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(if adaptive { 9usize } else { 7usize })
                .clamp(2, 15);
            let alt1_min_joint = std::env::var("SPARKFLASH_TREE_ALT1_MIN_JOINT")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.24f32);
            let row_ms = std::env::var("SPARKFLASH_TREE_ROW_MS")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(2.4f32);
            let max_thresh = std::env::var("SPARKFLASH_TREE_MAX_THRESH")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.28f32)
                .clamp(0.11, 0.40);
            let max_seqs = std::env::var("SPARKFLASH_TREE_SEQS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4usize)
                .clamp(1, 5);
            let w1_discount = std::env::var("SPARKFLASH_TREE_W1_DISCOUNT")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(1.0f32)
                .clamp(0.2, 1.0);
            let w2_discount = std::env::var("SPARKFLASH_TREE_W2_DISCOUNT")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(1.0f32)
                .clamp(0.2, 1.0);
            TreeConfig {
                adaptive,
                multi_depth,
                min_joint,
                max_nodes,
                alt1_min_joint,
                row_ms,
                max_thresh,
                max_seqs,
                w1_discount,
                w2_discount,
            }
        });
        let adaptive = cfg.adaptive;
        let min_joint = cfg.min_joint;
        let max_nodes = cfg.max_nodes;
        let alt1_min_joint = cfg.alt1_min_joint;
        let row_ms = cfg.row_ms;
        let max_thresh = cfg.max_thresh;
        const BASE_STEP_MS: f32 = 22.8;
        let mut e_acc = 1.0f32 + tree.nodes[1..].iter().map(|n| n.joint_prob).sum::<f32>();
        let ev_threshold = |acc: f32, vrows: usize| -> f32 {
            (row_ms * acc / (BASE_STEP_MS + row_ms * vrows as f32)).clamp(0.11, max_thresh)
        };
        let gate_min_joint = if adaptive {
            ev_threshold(e_acc, tree.nodes.len())
        } else {
            min_joint
        };
        let seqs = drafts.len().min(cfg.max_seqs);
        if seqs == 0 || tree.nodes.len() >= max_nodes {
            return Ok(tree);
        }
        // Rank-2 prob p2 satisfies p2 <= min(p1, 1 - p1); skip top-2 kernel + collective when
        // no depth can mathematically achieve `gate_min_joint`.
        let can_branch = (0..seqs).any(|s| {
            let p1 = probs[s].clamp(0.0, 1.0);
            tree.nodes[s].joint_prob * p1.min(1.0 - p1) >= gate_min_joint - 1e-4
        });
        if !can_branch {
            return Ok(tree);
        }
        let vocab = crate::plan::vocab_per_rank();
        let chunks = crate::tp4_tail::chunks_per_rank();
        let (inv_t, seed) = sampler.draft_noise();
        let gather = rows.b.argmax_gather;
        let tail_margin_bits = u64::from(10.0f32.to_bits());
        let use_cached_top2 = cs_s.top2_valid.replace(false);
        if !use_cached_top2 {
            let mut parent_tokens = Vec::with_capacity(seqs);
            parent_tokens.push(anchor);
            parent_tokens.extend_from_slice(&drafts[..seqs - 1]);
            let tok_bytes: Vec<u8> = parent_tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
            self.cuda
                .copy_htod(&Deviceptr(cs_s.row_tokens), &tok_bytes)?;
            let mut p_words = Vec::with_capacity(seqs * 4);
            for _ in 0..seqs {
                p_words.extend_from_slice(&[
                    inv_t as u32,
                    seed as u32,
                    (seed >> 32) as u32,
                    index0 as u32,
                ]);
            }
            let p_bytes: Vec<u8> = p_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            self.cuda
                .copy_htod(&Deviceptr(cs_s.step_params), &p_bytes)?;
            self.cuda.launch(
                cs_k.bound,
                (chunks as u32, 1, 1),
                (512, 1, 1),
                &[
                    draft.logits,
                    cs_s.row_steps,
                    cs_s.row_tokens,
                    cs_s.head_norm,
                    cs_s.embed_norm,
                    cs_s.step_params,
                    vocab as u64,
                    seqs as u64,
                    (rank * vocab) as u64,
                    cs_s.chunk_b_val,
                    cs_s.chunk_b_arg,
                    cs_s.chunk_lb,
                    0,
                    0,
                    cs_s.extra_b_val,
                    cs_s.extra_b_arg,
                    0,
                    0,
                    0,
                ],
            )?;
            let top2_grid = if vocab >= 96 * 32 {
                96u32
            } else {
                chunks as u32
            };
            self.cuda.launch(
                top2_cs,
                (top2_grid, 1, 1),
                (256, 1, 1),
                &[
                    draft.logits,
                    cs_s.row_steps,
                    cs_s.row_tokens,
                    draft.markov_head,
                    draft.markov_embed,
                    cs_s.head_norm,
                    cs_s.embed_norm,
                    cs_s.chunk_b_val,
                    cs_s.chunk_b_arg,
                    cs_s.chunk_lb,
                    vocab as u64,
                    cs_s.step_params,
                    seqs as u64,
                    (rank * vocab) as u64,
                    tail_margin_bits,
                    cs_s.top2_b1,
                    cs_s.top2_i1,
                    cs_s.top2_b2,
                    cs_s.top2_i2,
                    cs_s.top2_sum,
                    gather + (rank * seqs * 20) as u64,
                    draft.fold_done,
                    (MAX_SEQS - 1) as u64,
                    0,
                    0,
                    0,
                    world as u64,
                ],
            )?;
            self.exchange_slots(gather, seqs * 10, rank, "draft tree top2")?;
            self.cuda.launch(
                pick_top2,
                (seqs as u32, 1, 1),
                (32, 1, 1),
                &[
                    gather,
                    world as u64,
                    vocab as u64,
                    seqs as u64,
                    cs_s.top2_out_ids,
                    cs_s.top2_out_probs,
                ],
            )?;
        }
        let mut id_bytes = vec![0u8; seqs * 8];
        let mut pr_bytes = vec![0u8; seqs * 8];
        self.cuda
            .copy_dtoh(&mut id_bytes, &Deviceptr(cs_s.top2_out_ids))?;
        self.cuda
            .copy_dtoh(&mut pr_bytes, &Deviceptr(cs_s.top2_out_probs))?;
        let mut candidates = Vec::new();
        for s in 0..seqs {
            let i2 = u32::from_le_bytes(id_bytes[8 * s + 4..8 * s + 8].try_into().unwrap());
            let p2 = f32::from_le_bytes(pr_bytes[8 * s + 4..8 * s + 8].try_into().unwrap());
            if i2 != drafts[s] && p2 >= 0.02 {
                let p_joint = tree.nodes[s].joint_prob * p2;
                if p_joint >= gate_min_joint {
                    candidates.push((p_joint, s, s + 1, i2));
                }
            }
        }
        candidates.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.3.cmp(&b.3))
        });
        let mut alt1_child_hook: Option<(usize, u32, f32)> = None;
        let mut added_alts: Vec<(usize, u32, usize, f32)> = Vec::new();
        for (p_joint, parent, depth, tok) in candidates {
            if tree.nodes.len() >= max_nodes {
                break;
            }
            let req = if adaptive {
                ev_threshold(e_acc, tree.nodes.len())
            } else {
                min_joint
            };
            if p_joint < req {
                break;
            }
            let idx = tree.nodes.len();
            tree.nodes.push(TreeNode {
                token: tok,
                parent: Some(parent),
                depth,
                joint_prob: p_joint,
            });
            e_acc += p_joint;
            if depth < drafts.len() {
                added_alts.push((idx, tok, depth, p_joint));
            }
            let alt1_req = if adaptive {
                (req + 0.04).min(max_thresh)
            } else {
                alt1_min_joint
            };
            if depth == 1 && alt1_child_hook.is_none() && p_joint >= alt1_req && drafts.len() >= 2 {
                alt1_child_hook = Some((idx, tok, p_joint));
            }
        }
        // Batched multi-step top-2 evaluation for up to 4 heterogeneous-depth tree parents in ONE
        // CS-Markov + collective pass (zero extra MTP passes).
        let eval_wave_top2 = |parents: &[(usize, u32, usize, f32)],
                              done_slot: u64,
                              tag: &str|
         -> Result<Vec<(u32, f32, u32, f32)>, String> {
            let m = parents.len();
            let step_bytes: Vec<u8> = parents
                .iter()
                .flat_map(|&(_, _, depth, _)| (depth as u32).to_le_bytes())
                .collect();
            let tok_bytes: Vec<u8> = parents
                .iter()
                .flat_map(|&(_, tok, _, _)| tok.to_le_bytes())
                .collect();
            let mut p_words = Vec::with_capacity(m * 4);
            for _ in 0..m {
                p_words.extend_from_slice(&[
                    inv_t as u32,
                    seed as u32,
                    (seed >> 32) as u32,
                    index0 as u32,
                ]);
            }
            let p_bytes: Vec<u8> = p_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            self.cuda
                .copy_htod(&Deviceptr(cs_s.tree_steps), &step_bytes)?;
            self.cuda
                .copy_htod(&Deviceptr(cs_s.row_tokens), &tok_bytes)?;
            self.cuda
                .copy_htod(&Deviceptr(cs_s.step_params), &p_bytes)?;
            self.cuda.launch(
                cs_k.bound,
                (chunks as u32, 1, 1),
                (512, 1, 1),
                &[
                    draft.logits,
                    cs_s.tree_steps,
                    cs_s.row_tokens,
                    cs_s.head_norm,
                    cs_s.embed_norm,
                    cs_s.step_params,
                    vocab as u64,
                    m as u64,
                    (rank * vocab) as u64,
                    cs_s.chunk_b_val,
                    cs_s.chunk_b_arg,
                    cs_s.chunk_lb,
                    0,
                    0,
                    cs_s.extra_b_val,
                    cs_s.extra_b_arg,
                    0,
                    0,
                    0,
                ],
            )?;
            let top2_grid = if vocab >= 96 * 32 {
                96u32
            } else {
                chunks as u32
            };
            self.cuda.launch(
                top2_cs,
                (top2_grid, 1, 1),
                (256, 1, 1),
                &[
                    draft.logits,
                    cs_s.tree_steps,
                    cs_s.row_tokens,
                    draft.markov_head,
                    draft.markov_embed,
                    cs_s.head_norm,
                    cs_s.embed_norm,
                    cs_s.chunk_b_val,
                    cs_s.chunk_b_arg,
                    cs_s.chunk_lb,
                    vocab as u64,
                    cs_s.step_params,
                    m as u64,
                    (rank * vocab) as u64,
                    tail_margin_bits,
                    cs_s.top2_b1,
                    cs_s.top2_i1,
                    cs_s.top2_b2,
                    cs_s.top2_i2,
                    cs_s.top2_sum,
                    gather + (rank * m * 20) as u64,
                    draft.fold_done,
                    done_slot,
                    0,
                    0,
                    0,
                    world as u64,
                ],
            )?;
            self.exchange_slots(gather, m * 10, rank, tag)?;
            self.cuda.launch(
                pick_top2,
                (m as u32, 1, 1),
                (32, 1, 1),
                &[
                    gather,
                    world as u64,
                    vocab as u64,
                    m as u64,
                    cs_s.top2_out_ids,
                    cs_s.top2_out_probs,
                ],
            )?;
            let mut w_ids = vec![0u8; m * 8];
            let mut w_prs = vec![0u8; m * 8];
            self.cuda
                .copy_dtoh(&mut w_ids, &Deviceptr(cs_s.top2_out_ids))?;
            self.cuda
                .copy_dtoh(&mut w_prs, &Deviceptr(cs_s.top2_out_probs))?;
            let mut out = Vec::with_capacity(m);
            for i in 0..m {
                let i1 = u32::from_le_bytes(w_ids[8 * i..8 * i + 4].try_into().unwrap());
                let i2 = u32::from_le_bytes(w_ids[8 * i + 4..8 * i + 8].try_into().unwrap());
                let p1 = f32::from_le_bytes(w_prs[8 * i..8 * i + 4].try_into().unwrap());
                let p2 = f32::from_le_bytes(w_prs[8 * i + 4..8 * i + 8].try_into().unwrap());
                out.push((i1, p1, i2, p2));
            }
            Ok(out)
        };
        if cfg.multi_depth {
            if tree.nodes.len() < max_nodes && !added_alts.is_empty() {
                let req_now = if adaptive {
                    ev_threshold(e_acc, tree.nodes.len())
                } else {
                    min_joint
                };
                // Upper-bound prune with off-trunk discount: child p_joint <= p_parent * w1_discount.
                let mut wave1: Vec<(usize, u32, usize, f32)> = added_alts
                    .into_iter()
                    .filter(|&(_, _, depth, p_parent)| {
                        depth < drafts.len() && p_parent * cfg.w1_discount >= req_now
                    })
                    .collect();
                wave1.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.0.cmp(&b.0)));
                wave1.truncate(4);
                if !wave1.is_empty() {
                    let top2 = eval_wave_top2(&wave1, (MAX_SEQS - 2) as u64, "draft tree wave1")?;
                    let mut child_cands: Vec<(f32, usize, usize, u32)> = Vec::new();
                    for (&(parent_idx, _, parent_depth, p_parent), (i1, p1, i2, p2)) in
                        wave1.iter().zip(top2)
                    {
                        if p1 >= 0.02 {
                            let pj1 = p_parent * p1 * cfg.w1_discount;
                            if pj1 >= req_now {
                                child_cands.push((pj1, parent_idx, parent_depth + 1, i1));
                            }
                        }
                        if i2 != i1 && p2 >= 0.02 {
                            let pj2 = p_parent * p2 * cfg.w1_discount;
                            if pj2 >= req_now {
                                child_cands.push((pj2, parent_idx, parent_depth + 1, i2));
                            }
                        }
                    }
                    child_cands.sort_by(|a, b| {
                        b.0.total_cmp(&a.0)
                            .then_with(|| a.1.cmp(&b.1))
                            .then_with(|| a.3.cmp(&b.3))
                    });
                    let mut wave2_pool: Vec<(usize, u32, usize, f32)> = Vec::new();
                    for (pj, parent_idx, depth, tok) in child_cands {
                        if tree.nodes.len() >= max_nodes {
                            break;
                        }
                        let req = if adaptive {
                            ev_threshold(e_acc, tree.nodes.len())
                        } else {
                            min_joint
                        };
                        if pj < req {
                            break;
                        }
                        let idx = tree.nodes.len();
                        tree.nodes.push(TreeNode {
                            token: tok,
                            parent: Some(parent_idx),
                            depth,
                            joint_prob: pj,
                        });
                        e_acc += pj;
                        if depth < drafts.len() {
                            wave2_pool.push((idx, tok, depth, pj));
                        }
                    }
                    if tree.nodes.len() < max_nodes && !wave2_pool.is_empty() {
                        let req2_now = if adaptive {
                            ev_threshold(e_acc, tree.nodes.len())
                        } else {
                            min_joint
                        };
                        wave2_pool.retain(|&(_, _, depth, pj)| {
                            depth < drafts.len() && pj * cfg.w2_discount >= req2_now
                        });
                        wave2_pool.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.0.cmp(&b.0)));
                        wave2_pool.truncate(4);
                        if !wave2_pool.is_empty() {
                            let top2_w2 = eval_wave_top2(
                                &wave2_pool,
                                (MAX_SEQS - 3) as u64,
                                "draft tree wave2",
                            )?;
                            let mut grand_cands: Vec<(f32, usize, usize, u32)> = Vec::new();
                            for (&(parent_idx, _, parent_depth, p_parent), (i1, p1, i2, p2)) in
                                wave2_pool.iter().zip(top2_w2)
                            {
                                if p1 >= 0.02 {
                                    let pj1 = p_parent * p1 * cfg.w2_discount;
                                    if pj1 >= req2_now {
                                        grand_cands.push((pj1, parent_idx, parent_depth + 1, i1));
                                    }
                                }
                                if i2 != i1 && p2 >= 0.02 {
                                    let pj2 = p_parent * p2 * cfg.w2_discount;
                                    if pj2 >= req2_now {
                                        grand_cands.push((pj2, parent_idx, parent_depth + 1, i2));
                                    }
                                }
                            }
                            grand_cands.sort_by(|a, b| {
                                b.0.total_cmp(&a.0)
                                    .then_with(|| a.1.cmp(&b.1))
                                    .then_with(|| a.3.cmp(&b.3))
                            });
                            for (pj, parent_idx, depth, tok) in grand_cands {
                                if tree.nodes.len() >= max_nodes {
                                    break;
                                }
                                let req = if adaptive {
                                    ev_threshold(e_acc, tree.nodes.len())
                                } else {
                                    min_joint
                                };
                                if pj < req {
                                    break;
                                }
                                tree.nodes.push(TreeNode {
                                    token: tok,
                                    parent: Some(parent_idx),
                                    depth,
                                    joint_prob: pj,
                                });
                                e_acc += pj;
                            }
                        }
                    }
                }
            }
        } else if let Some((parent_idx, tok, p_parent)) = alt1_child_hook
            && tree.nodes.len() < max_nodes
        {
            if use_cached_top2 {
                let p_words = [
                    inv_t as u32,
                    seed as u32,
                    (seed >> 32) as u32,
                    index0 as u32,
                ];
                let p_bytes: Vec<u8> = p_words.iter().flat_map(|w| w.to_le_bytes()).collect();
                self.cuda
                    .copy_htod(&Deviceptr(cs_s.step_params), &p_bytes)?;
            }
            self.cuda
                .copy_htod(&Deviceptr(cs_s.row_tokens), &tok.to_le_bytes())?;
            self.cuda.launch(
                cs_k.bound,
                (chunks as u32, 1, 1),
                (512, 1, 1),
                &[
                    draft.logits,
                    cs_s.row_steps + 4,
                    cs_s.row_tokens,
                    cs_s.head_norm,
                    cs_s.embed_norm,
                    cs_s.step_params,
                    vocab as u64,
                    1,
                    (rank * vocab) as u64,
                    cs_s.chunk_b_val,
                    cs_s.chunk_b_arg,
                    cs_s.chunk_lb,
                    0,
                    0,
                    cs_s.extra_b_val,
                    cs_s.extra_b_arg,
                    0,
                    0,
                    0,
                ],
            )?;
            self.cuda.launch(
                cs_k.mma,
                (chunks as u32, 1, 1),
                (512, 1, 1),
                &[
                    draft.logits,
                    cs_s.row_steps + 4,
                    cs_s.row_tokens,
                    draft.markov_head,
                    draft.markov_embed,
                    cs_s.head_norm,
                    cs_s.embed_norm,
                    cs_s.chunk_b_val,
                    cs_s.chunk_b_arg,
                    cs_s.chunk_lb,
                    draft.block_max,
                    draft.block_arg,
                    draft.block_sum,
                    vocab as u64,
                    cs_s.step_params,
                    1,
                    (rank * vocab) as u64,
                    tail_margin_bits,
                    gather + (rank * 12) as u64,
                    draft.fold_done,
                    (MAX_SEQS - 2) as u64,
                    0,
                    0,
                    0,
                    world as u64,
                ],
            )?;
            self.exchange_slots(gather, 6, rank, "draft tree alt1 child")?;
            self.cuda.launch(
                draft.kernels.pick_prob,
                (1, 1, 1),
                (32, 1, 1),
                &[
                    gather,
                    world as u64,
                    vocab as u64,
                    cs_s.top2_out_ids,
                    cs_s.top2_out_probs,
                ],
            )?;
            let mut c_id = [0u8; 4];
            let mut c_pr = [0u8; 4];
            self.cuda
                .copy_dtoh(&mut c_id, &Deviceptr(cs_s.top2_out_ids))?;
            self.cuda
                .copy_dtoh(&mut c_pr, &Deviceptr(cs_s.top2_out_probs))?;
            let cid = u32::from_le_bytes(c_id);
            let cpr = f32::from_le_bytes(c_pr);
            if tree.nodes.len() < max_nodes {
                tree.nodes.push(TreeNode {
                    token: cid,
                    parent: Some(parent_idx),
                    depth: 2,
                    joint_prob: p_parent * cpr,
                });
            }
        }
        Ok(TokenTree::from_nodes(tree.nodes))
    }
}

/// The q_lora width of the layer's projections.
pub(super) fn rows_lora(device: &DeviceLayer<'_>) -> usize {
    device.projections[0].cols as usize
}

/// One node of the candidate DAG [`opt_tree`] selects a verification tree from.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
struct CandNode {
    token: u32,
    parent: Option<usize>,
    depth: usize,
    /// `P(prefix)` under the drafter's raw probabilities, which is each ancestor's edge times
    /// its own.
    raw_joint: f32,
    /// `P(prefix) / P(parent prefix)`: the edge's own probability.
    edge_prob: f32,
    /// `raw_joint`, blended with the sequence's calibrated acceptance where a caller has one.
    cal_joint: f64,
    is_spine: bool,
}

/// Selects a prefix-closed verification tree of at most `max_nodes` nodes and `max_depth` below
/// the anchor from the candidate DAG `cands` (whose node 0 is the anchor), maximising the
/// expected emitted drafts net of what the rows cost.
///
/// A step emits `1 + m` tokens when `m` drafts are accepted, so the expected emissions of a tree
/// `T` are `sum_{u in T} P_joint(u)` over the drafts - every node is emitted exactly on the paths
/// that pass through it. Each added row costs `rate_tok_per_ms * d12_marginal_moe_ms(nodes)`
/// tokens of throughput at the sequence's observed rate, and a row is only worth adding if it
/// carries `min_branch_joint` of calibrated probability (the floor the depth policy prices).
///
/// The candidates are visited in descending joint probability, which is an upper bound on each
/// subtree's total: a candidate whose bound cannot beat the price of the row it would add ends
/// the fill - and with it every later candidate. The spine's first `min_linear_depth` drafts are
/// admitted up front whenever an adaptive policy asked for some, because a narrower step than the
/// depth policy chose would be a regression at the very confidence it chose those depths for.
#[allow(dead_code)]
fn opt_tree(
    cands: &[CandNode],
    min_linear_depth: usize,
    max_nodes: usize,
    max_depth: usize,
    rate_tok_per_ms: f64,
    min_branch_joint: f64,
    adaptive: bool,
) -> TokenTree {
    let max_nodes = max_nodes.clamp(1, 15);
    if cands.is_empty() {
        return TokenTree::from_nodes(Vec::new());
    }
    let mut included = vec![false; cands.len()];
    included[0] = true;
    let mut selected = 1usize;
    let required = if adaptive {
        min_linear_depth.min(max_depth)
    } else {
        max_depth
    };
    for (i, c) in cands.iter().enumerate().skip(1) {
        if selected == max_nodes {
            break;
        }
        if c.is_spine && required >= c.depth {
            included[i] = true;
            selected += 1;
        }
    }
    let mut order: Vec<usize> = cands
        .iter()
        .enumerate()
        .filter(|&(i, c)| i != 0 && !included[i] && c.depth <= max_depth)
        .map(|(i, _)| i)
        .collect();
    order.sort_by(|&a, &b| {
        cands[b]
            .cal_joint
            .total_cmp(&cands[a].cal_joint)
            .then_with(|| cands[a].depth.cmp(&cands[b].depth))
            .then_with(|| cands[a].token.cmp(&cands[b].token))
            .then_with(|| a.cmp(&b))
    });
    // The tree fills past the spine's depth on the strength of an off-spine fork, which a
    // verification row only pays for once it out-prices the rows above it. The first `max_depth`
    // rows are therefore priced at the same `rate * row_ms` as the depth policy, the ones the
    // spine fills without a fork, and every row past them at what an off-spine row costs.
    let threshold = |n: usize| {
        if n <= max_depth {
            min_branch_joint
        } else {
            (rate_tok_per_ms * d12_marginal_moe_ms(n)).max(min_branch_joint)
        }
    };
    for &i in &order {
        if selected >= max_nodes || cands[i].cal_joint < threshold(selected) {
            break;
        }
        let mut ancestor = cands[i].parent;
        let mut reachable = true;
        while let Some(p) = ancestor {
            if !included[p] {
                reachable = false;
                break;
            }
            ancestor = cands[p].parent;
        }
        if reachable {
            included[i] = true;
            selected += 1;
        }
    }
    let mut remap = vec![usize::MAX; cands.len()];
    remap[0] = 0;
    let mut nodes = Vec::with_capacity(selected);
    for (i, c) in cands.iter().enumerate() {
        if !included[i] {
            continue;
        }
        remap[i] = if i == 0 { 0 } else { nodes.len() };
        nodes.push(TreeNode {
            token: c.token,
            parent: c.parent.map(|p| remap[p]),
            depth: c.depth,
            joint_prob: c.raw_joint,
        });
    }
    TokenTree::from_nodes(nodes)
}

/// The marginal MoE and seam cost (ms) of a verify row at `current_nodes` rows, whose experts
/// overlap the ones the previous rows already read: `0.85 + 2.35 * 0.80^r`.
#[allow(dead_code)]
pub(super) fn d12_marginal_moe_ms(current_nodes: usize) -> f64 {
    0.85 + 2.35 * 0.80_f64.powi(current_nodes.min(15) as i32)
}

#[cfg(test)]
mod d11_d12_tests {
    use super::{CandNode, d12_marginal_moe_ms, opt_tree};

    fn node(token: u32, parent: usize, depth: usize, joint: f32, spine: bool) -> CandNode {
        CandNode {
            token,
            parent: Some(parent),
            depth,
            raw_joint: joint,
            edge_prob: joint,
            cal_joint: f64::from(joint),
            is_spine: spine,
        }
    }

    #[test]
    fn opt_tree_keeps_the_spine_and_prices_branches() {
        let cands = vec![
            CandNode {
                token: 100,
                parent: None,
                depth: 0,
                raw_joint: 1.0,
                edge_prob: 1.0,
                cal_joint: 1.0,
                is_spine: true,
            },
            node(1, 0, 1, 0.55, true),
            node(2, 1, 2, 0.275, true),
            node(10, 0, 1, 0.35, false),
            node(11, 2, 3, 0.19, false),
            node(99, 0, 1, 0.05, false),
        ];
        let folded = opt_tree(&cands, 3, 15, 3, 0.08, 0.14, true);
        assert!(folded.nodes.len() > 4, "a 0.35 fork is worth a row");
        assert!(folded.nodes.iter().any(|n| n.token == 10));
        assert!(!folded.nodes.iter().any(|n| n.token == 99));
        for (i, n) in folded.nodes.iter().enumerate().skip(1) {
            assert!(n.parent.unwrap() < i);
        }
        // The same fork at a rate only the rows behind it pay for: 0.35 is under 0.30 * 2.73 but
        // over what a fifth row reads (0.30 * 1.74), so the lean tree stops one node short.
        let lean = opt_tree(&cands, 3, 15, 3, 0.30, 0.14, true);
        assert_eq!(
            lean.nodes.len(),
            4,
            "a 0.35 fork pays for the row that opens it, not the next"
        );
        assert!(lean.nodes.iter().any(|n| n.token == 10));
        assert!(!lean.nodes.iter().any(|n| n.token == 11));
        // A pinned floor is still honoured.
        // A fixed policy verifies the whole chain: three spine nodes and the fork that fits beside
        // them, priced by the row 0.35 pays for at 0.30 tok/ms.
        assert_eq!(opt_tree(&cands, 0, 15, 3, 0.30, 0.14, false).nodes.len(), 4);
        assert!((d12_marginal_moe_ms(1) - 2.73).abs() < 1e-9);
        assert!(d12_marginal_moe_ms(8) < d12_marginal_moe_ms(1));
    }
}
